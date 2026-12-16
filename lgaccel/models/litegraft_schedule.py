"""Hand-written LiteGRAFT v2 schedule (the v3.3.5 ``lg_program.py`` model).

Builds the complete stereo inference program: matching encoder L/R, context
encoder, three ConvGRU scales with the context projections folded into the
gate convolutions, motion encoder, flow head, correlation lookup, disparity
update over N iterations, and the convex 4x upsampler. It is kept as the
reference schedule: ``tests/test_regression.py`` checks that it reproduces
the original generator byte for byte, and the PyTorch compiler is checked
against its encoder commands.
"""
import numpy as np

from ..isa import ACT_HSIG, ACT_HTANH, ACT_NONE, ACT_RELU, GRU_Q, GRU_R
from ..program import Program, cdiv

def build(h_img, w_img, iters, prog, upsample=True, pack4=True):
    P = prog
    assert h_img % 4 == 0 and w_img % 4 == 0
    left = P.tensor('left', h_img, w_img, 3)
    right = P.tensor('right', h_img, w_img, 3)

    def sp(seps, bn=None):
        return dict(seps=seps, bn=bn)

    def resblock(prefix, x, cout, stride, mod=None):
        mod = mod or prefix          # PyTorch module path of this block
        # v3.3.5: a P4 input at stride 1 with <= 8 output channels stays P4
        po = pack4 and x.p4 and stride == 1 and cout <= 8
        if stride != 1 or x.ch != cout:
            sc = P.conv(prefix + '.downsample', [x], prefix + '.sc', cout, k=1, stride=stride,
                        fspec=sp([mod + '.downsample.0'], mod + '.downsample.1'), p4o=po)
        else:
            sc = x
        t = P.conv(prefix + '.conv1', [x], prefix + '.t', cout, k=3, stride=stride, act=ACT_RELU,
                   fspec=sp([mod + '.conv1'], mod + '.norm1'), p4o=po)
        return P.conv(prefix + '.conv2', [t], prefix + '.out', cout, k=3, relu_pre=True, aux=sc,
                      act=ACT_RELU, fspec=sp([mod + '.conv2'], mod + '.norm2'), p4o=po)

    def fnet(tag, img):
        x = P.conv(f'fnet_{tag}.conv1', [img], f'fnet_{tag}.stem', 8, k=7, act=ACT_RELU,
                   fspec=sp(['fnet.conv1'], 'fnet.norm1'), p4o=pack4)   # repacked to P4 at the write
        for li, (c, s) in enumerate([(8, 1), (16, 2), (32, 2)], 1):
            x = resblock(f'fnet_{tag}.layer{li}.0', x, c, s, f'fnet.layer{li}.0')
            x = resblock(f'fnet_{tag}.layer{li}.1', x, c, 1, f'fnet.layer{li}.1')
        return P.conv(f'fnet_{tag}.conv2', [x], f'fmap_{tag}', 64, k=1, fspec=sp(['fnet.conv2']))

    # ---- context encoder (left image)
    x = P.conv('cnet.conv1', [left], 'cnet.stem', 24, k=7, act=ACT_RELU,
               fspec=sp(['cnet.conv1'], 'cnet.norm1'))
    x = resblock('cnet.layer1', x, 24, 1)
    x = resblock('cnet.layer2', x, 32, 2)
    x = resblock('cnet.layer3', x, 40, 2)
    hf = P.conv('cnet.outputs08.0', [x], 'h08', 40, act=ACT_HTANH, fspec=sp(['cnet.outputs08.0']))
    cf = P.conv('cnet.outputs08.1', [x], 'ctx08', 40, act=ACT_RELU, fspec=sp(['cnet.outputs08.1']))
    y = resblock('cnet.layer4', x, 48, 2)
    hm = P.conv('cnet.outputs16.0', [y], 'h16', 40, act=ACT_HTANH, fspec=sp(['cnet.outputs16.0']))
    cm = P.conv('cnet.outputs16.1', [y], 'ctx16', 40, act=ACT_RELU, fspec=sp(['cnet.outputs16.1']))
    z = resblock('cnet.layer5', y, 48, 2)
    hc = P.conv('cnet.outputs32.0', [z], 'h32', 40, act=ACT_HTANH, fspec=sp(['cnet.outputs32.0']))
    cc = P.conv('cnet.outputs32.1', [z], 'ctx32', 40, act=ACT_RELU, fspec=sp(['cnet.outputs32.1']))
    # ---- matching encoder
    fl = fnet('L', left)
    fr = fnet('R', right)
    Hf, Wf = fl.h, fl.w
    disp = P.raw('disparity_q8', Hf * cdiv(Wf, 8))
    corr = P.tensor('corr18', Hf, Wf, 18)
    flow = P.tensor('flow2', Hf, Wf, 2)
    mp = P.tensor('pool16to32', hc.h, hc.w, 40)
    fp = P.tensor('pool08to16', hm.h, hm.w, 40)
    ic = P.tensor('interp32to16', hm.h, hm.w, 40)
    im = P.tensor('interp16to08', Hf, Wf, 40)
    zt = {s: P.tensor(f'z{s}', t.h, t.w, 40) for s, t in (('32', hc), ('16', hm), ('08', hf))}
    rt = {s: P.tensor(f'rh{s}', t.h, t.w, 40) for s, t in (('32', hc), ('16', hm), ('08', hf))}
    c1 = P.tensor('motion.c1', Hf, Wf, 48); c2 = P.tensor('motion.c2', Hf, Wf, 48)
    f1 = P.tensor('motion.f1', Hf, Wf, 48); f2 = P.tensor('motion.f2', Hf, Wf, 48)
    mo = P.tensor('motion.out94', Hf, Wf, 94)
    hd1 = P.tensor('head.h1', Hf, Wf, 96); dl = P.tensor('head.delta', Hf, Wf, 2)

    def gru(tag, h, xs, ctx, zt_, rt_):
        srcs = [h] + xs + [ctx]
        i = {'08': 0, '16': 1, '32': 2}[tag]
        g = f'update_block.gru{tag}'
        P.conv(f'it{it}.gru{tag}.z', srcs, None, 40, act=ACT_HSIG, dst=zt_,
               fspec=sp([g + '.convz', f'z_convs.{i}']))
        P.conv(f'it{it}.gru{tag}.r', srcs, None, 40, act=ACT_HSIG, gru=GRU_R, aux=h, dst=rt_,
               fspec=sp([g + '.convr', f'r_convs.{i}']))
        P.conv(f'it{it}.gru{tag}.q', [rt_] + xs + [ctx], None, 40, act=ACT_HTANH, gru=GRU_Q,
               aux=zt_, auxb=h, dst=h, fspec=sp([g + '.convq', f'q_convs.{i}']))

    for it in range(iters):
        P.corr(f'it{it}.corr', fl, fr, disp, corr, flow, corr_shift=16, flow_shift=4)
        P.conv(f'it{it}.pool16', [hm], None, 40, k=3, stride=2, dst=mp, pool=True, ident=True,
               fspec=dict(pool=True))
        gru('32', hc, [mp], cc, zt['32'], rt['32'])
        P.conv(f'it{it}.pool08', [hf], None, 40, k=3, stride=2, dst=fp, pool=True, ident=True,
               fspec=dict(pool=True))
        P.resize(f'it{it}.interp32', hc, ic)
        gru('16', hm, [fp, ic], cm, zt['16'], rt['16'])
        E = 'update_block.encoder.'
        P.conv(f'it{it}.motion.convc1', [corr], None, 48, k=1, act=ACT_RELU, dst=c1, fspec=sp([E + 'convc1']))
        P.conv(f'it{it}.motion.convc2', [c1], None, 48, act=ACT_RELU, dst=c2, fspec=sp([E + 'convc2']))
        P.conv(f'it{it}.motion.convf1', [flow], None, 48, k=7, act=ACT_RELU, dst=f1, fspec=sp([E + 'convf1']))
        P.conv(f'it{it}.motion.convf2', [f1], None, 48, act=ACT_RELU, dst=f2, fspec=sp([E + 'convf2']))
        P.conv(f'it{it}.motion.conv', [c2, f2], None, 94, act=ACT_RELU, dst=mo, fspec=sp([E + 'conv']))
        P.resize(f'it{it}.interp16', hm, im)
        gru('08', hf, [mo, flow, im], cf, zt['08'], rt['08'])
        P.conv(f'it{it}.flow_head.conv1', [hf], None, 96, act=ACT_RELU, dst=hd1,
               fspec=sp(['update_block.flow_head.conv1']))
        P.conv(f'it{it}.flow_head.conv2', [hd1], None, 2, dst=dl,
               fspec=sp(['update_block.flow_head.conv2']))
        P.disp(f'it{it}.disp_update', dl, disp, shift=4)
    if upsample:
        # v3.3: mask head (3 conv commands; 144 ch > LG_MAX_CGO) + one UPS command
        mk1 = P.tensor('mask.h1', Hf, Wf, 96)
        mka = P.tensor('mask.out_a', Hf, Wf, 128); mkb = P.tensor('mask.out_b', Hf, Wf, 16)
        P.conv('mask.0', [hf], None, 96, act=ACT_RELU, dst=mk1, fspec=sp(['update_block.mask.0']))
        P.conv('mask.2a', [mk1], None, 128, k=1, dst=mka, fspec=sp(['update_block.mask.2']))
        P.conv('mask.2b', [mk1], None, 16, k=1, dst=mkb, fspec=sp(['update_block.mask.2']))
        up = P.raw('disparity_full_q4', 4 * Hf * cdiv(cdiv(Wf, 2), 2))
        P.ups('upsample', mka, mkb, disp, up, mask_scale=0.25 * 9.0 / 127)
    return dict(left=left, right=right, disp=disp, hf=hf)


def init_inputs(seed):
    def fn(P, arena):
        r = np.random.default_rng(seed + 7)
        for nm in ('left', 'right'):
            t = P.tensors[nm]
            bw = cdiv(t.w, 2)
            v = arena[t.base * 32:(t.base + t.beats) * 32].reshape(t.h, bw, 2, 16)
            img = r.integers(-100, 101, size=(t.h, bw * 2, 3)).astype(np.int8)
            img[:, t.w:, :] = 0
            v[:, :, :, :3] = img.reshape(t.h, bw, 2, 3).view(np.uint8)
        d = P.tensors['disparity_q8']
        Hf = P.tensors['flow2'].h; Wf = P.tensors['flow2'].w; DB = cdiv(Wf, 8)
        dv = np.zeros((Hf, DB * 8), np.int32)
        dv[:, :Wf] = r.integers(-24 * 256, 1, size=(Hf, Wf))
        arena[d.base * 32:(d.base + d.beats) * 32] = dv.view(np.uint8).ravel()
    return fn


