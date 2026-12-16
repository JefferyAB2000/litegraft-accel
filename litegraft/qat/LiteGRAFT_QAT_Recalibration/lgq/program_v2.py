"""LiteGRAFT v2 command graph for the v3.2 shared-engine accelerator.

This is the schedule of ``lg_program_v32.build`` (the one the HLS was
synthesised and co-simulated with), recorded as plain Python data so the
same command list can be

* executed by the PyTorch integer model (``intmodel.py``), and
* packed into ``prm.bin`` with trained INT8 parameters (``export_hls.py``).

Differences from lg_program_v32.build, all runtime fields only (no change to
the synthesised hardware):

* ``corr_shift``, ``flow_shift`` and ``disp_shift`` come from calibration
  instead of the fixed 16 / 4 / 4 placeholders;
* optional ``mask_head``: two extra CONV commands after the last iteration
  (update_block.mask.0 and .mask.2) so the host can do the convex 4x
  upsampling. Without them the host only has the 1/4-resolution disparity.
"""
from dataclasses import dataclass, field
from typing import Optional

ACT_NONE, ACT_RELU, ACT_HSIG, ACT_HTANH = 0, 1, 2, 3
GRU_NONE, GRU_R, GRU_Q = 0, 1, 2


def cdiv(a, b):
    return -(-a // b)


@dataclass
class T:
    name: str
    h: int
    w: int
    ch: int

    @property
    def cg(self):
        return cdiv(self.ch, 16)


@dataclass
class Cmd:
    name: str
    op: str                      # conv | corr | resize | disp
    srcs: list
    dst: str
    co: int = 0
    k: int = 1
    stride: int = 1
    act: int = ACT_NONE
    gru: int = GRU_NONE
    relu_pre: bool = False
    aux: Optional[str] = None
    auxb: Optional[str] = None
    pool: bool = False
    ident: bool = False
    seps: list = field(default_factory=list)   # [(module, n_sources_consumed)]
    bn: Optional[str] = None
    out_key: Optional[str] = None               # calibration key for the output scale
    out_slice: Optional[tuple] = None           # (start, stop) of the PyTorch output channels
    extra: dict = field(default_factory=dict)


class Graph:
    def __init__(self):
        self.tensors = {}
        self.cmds = []

    def tensor(self, name, h, w, ch):
        t = T(name, h, w, ch)
        self.tensors[name] = t
        return t

    def conv(self, name, srcs, dst_name, co, k=3, stride=1, act=ACT_NONE, relu_pre=False,
             aux=None, gru=GRU_NONE, auxb=None, dst=None, pool=False, ident=False,
             seps=None, bn=None, out_key=None, out_slice=None):
        H, W = srcs[0].h, srcs[0].w
        assert all(s.h == H and s.w == W for s in srcs), name
        Ho, Wo = (H - 1) // stride + 1, (W - 1) // stride + 1
        if dst is None:
            dst = self.tensor(dst_name, Ho, Wo, co)
        assert (dst.h, dst.w) == (Ho, Wo), name
        self.cmds.append(Cmd(name, 'conv', [s.name for s in srcs], dst.name, co, k, stride, act, gru,
                             relu_pre, aux.name if aux is not None else None,
                             auxb.name if auxb is not None else None, pool, ident,
                             seps or [], bn, out_key, out_slice))
        return dst

    def corr(self, name, fl, fr, disp, dst, flow, corr_shift, flow_shift):
        self.cmds.append(Cmd(name, 'corr', [fl.name, fr.name], dst.name, aux=disp.name,
                             extra=dict(flow=flow.name, corr_shift=corr_shift, flow_shift=flow_shift)))

    def resize(self, name, src, dst):
        self.cmds.append(Cmd(name, 'resize', [src.name], dst.name))

    def disp(self, name, delta, disp, shift):
        self.cmds.append(Cmd(name, 'disp', [delta.name], disp.name, aux=disp.name, extra=dict(shift=shift)))


def build(h_img, w_img, iters, corr_shift=16, flow_shift=4, disp_shift=4, mask_head=True,
          mask_every_iter=False):
    """Return a Graph. Command order and tensors follow lg_program_v32.build."""
    assert h_img % 4 == 0 and w_img % 4 == 0
    G = Graph()
    left = G.tensor('left', h_img, w_img, 3)
    right = G.tensor('right', h_img, w_img, 3)

    def norm3_key(mod):
        return mod + '.norm3'

    def resblock(prefix, x, cout, stride, mod=None):
        mod = mod or prefix
        if stride != 1 or x.ch != cout:
            sc = G.conv(prefix + '.downsample', [x], prefix + '.sc', cout, k=1, stride=stride,
                        seps=[(mod + '.downsample.0', 1)], bn=norm3_key(mod),
                        out_key=norm3_key(mod))
        else:
            sc = x
        t = G.conv(prefix + '.conv1', [x], prefix + '.t', cout, k=3, stride=stride, act=ACT_RELU,
                   seps=[(mod + '.conv1', 1)], bn=mod + '.norm1', out_key=mod + '.norm1')
        return G.conv(prefix + '.conv2', [t], prefix + '.out', cout, k=3, relu_pre=True, aux=sc,
                      act=ACT_RELU, seps=[(mod + '.conv2', 1)], bn=mod + '.norm2', out_key=mod)

    def fnet(tag, img):
        x = G.conv(f'fnet_{tag}.conv1', [img], f'fnet_{tag}.stem', 8, k=7, act=ACT_RELU,
                   seps=[('fnet.conv1', 1)], bn='fnet.norm1', out_key='fnet.norm1')
        for li, (c, s) in enumerate([(8, 1), (16, 2), (32, 2)], 1):
            x = resblock(f'fnet_{tag}.layer{li}.0', x, c, s, f'fnet.layer{li}.0')
            x = resblock(f'fnet_{tag}.layer{li}.1', x, c, 1, f'fnet.layer{li}.1')
        return G.conv(f'fnet_{tag}.conv2', [x], f'fmap_{tag}', 64, k=1,
                      seps=[('fnet.conv2', 1)], out_key='fnet.conv2')

    x = G.conv('cnet.conv1', [left], 'cnet.stem', 24, k=7, act=ACT_RELU,
               seps=[('cnet.conv1', 1)], bn='cnet.norm1', out_key='cnet.norm1')
    x = resblock('cnet.layer1', x, 24, 1)
    x = resblock('cnet.layer2', x, 32, 2)
    x = resblock('cnet.layer3', x, 40, 2)
    hf = G.conv('cnet.outputs08.0', [x], 'h08', 40, act=ACT_HTANH, seps=[('cnet.outputs08.0', 1)])
    cf = G.conv('cnet.outputs08.1', [x], 'ctx08', 40, act=ACT_RELU, seps=[('cnet.outputs08.1', 1)],
                out_key='cnet.outputs08.1')
    y = resblock('cnet.layer4', x, 48, 2)
    hm = G.conv('cnet.outputs16.0', [y], 'h16', 40, act=ACT_HTANH, seps=[('cnet.outputs16.0', 1)])
    cm = G.conv('cnet.outputs16.1', [y], 'ctx16', 40, act=ACT_RELU, seps=[('cnet.outputs16.1', 1)],
                out_key='cnet.outputs16.1')
    z = resblock('cnet.layer5', y, 48, 2)
    hc = G.conv('cnet.outputs32.0', [z], 'h32', 40, act=ACT_HTANH, seps=[('cnet.outputs32.0', 1)])
    cc = G.conv('cnet.outputs32.1', [z], 'ctx32', 40, act=ACT_RELU, seps=[('cnet.outputs32.1', 1)],
                out_key='cnet.outputs32.1')
    fl = fnet('L', left)
    fr = fnet('R', right)
    Hf, Wf = fl.h, fl.w
    disp = G.tensor('disparity_q8', Hf, Wf, 1)
    corr = G.tensor('corr18', Hf, Wf, 18)
    flow = G.tensor('flow2', Hf, Wf, 2)
    mp = G.tensor('pool16to32', hc.h, hc.w, 40)
    fp = G.tensor('pool08to16', hm.h, hm.w, 40)
    ic = G.tensor('interp32to16', hm.h, hm.w, 40)
    im = G.tensor('interp16to08', Hf, Wf, 40)
    zt = {s: G.tensor(f'z{s}', t.h, t.w, 40) for s, t in (('32', hc), ('16', hm), ('08', hf))}
    rt = {s: G.tensor(f'rh{s}', t.h, t.w, 40) for s, t in (('32', hc), ('16', hm), ('08', hf))}
    c1 = G.tensor('motion.c1', Hf, Wf, 48); c2 = G.tensor('motion.c2', Hf, Wf, 48)
    f1 = G.tensor('motion.f1', Hf, Wf, 48); f2 = G.tensor('motion.f2', Hf, Wf, 48)
    mo = G.tensor('motion.out94', Hf, Wf, 94)
    hd1 = G.tensor('head.h1', Hf, Wf, 96); dl = G.tensor('head.delta', Hf, Wf, 2)
    # 144 mask channels exceed LG_MAX_CGO (128): two commands, two tensors.
    mk1 = G.tensor('mask.h1', Hf, Wf, 96)
    mka = G.tensor('mask.out_a', Hf, Wf, 128); mkb = G.tensor('mask.out_b', Hf, Wf, 16)

    def gru(it, tag, h, xs, ctx, zt_, rt_):
        srcs = [h] + xs + [ctx]
        i = {'08': 0, '16': 1, '32': 2}[tag]
        g = f'update_block.gru{tag}'
        n = len(srcs) - 1
        G.conv(f'it{it}.gru{tag}.z', srcs, None, 40, act=ACT_HSIG, dst=zt_,
               seps=[(g + '.convz', n), (f'z_convs.{i}', 1)])
        G.conv(f'it{it}.gru{tag}.r', srcs, None, 40, act=ACT_HSIG, gru=GRU_R, aux=h, dst=rt_,
               seps=[(g + '.convr', n), (f'r_convs.{i}', 1)])
        G.conv(f'it{it}.gru{tag}.q', [rt_] + xs + [ctx], None, 40, act=ACT_HTANH, gru=GRU_Q,
               aux=zt_, auxb=h, dst=h, seps=[(g + '.convq', n), (f'q_convs.{i}', 1)])

    E = 'update_block.encoder.'
    for it in range(iters):
        G.corr(f'it{it}.corr', fl, fr, disp, corr, flow, corr_shift, flow_shift)
        G.conv(f'it{it}.pool16', [hm], None, 40, k=3, stride=2, dst=mp, pool=True, ident=True)
        gru(it, '32', hc, [mp], cc, zt['32'], rt['32'])
        G.conv(f'it{it}.pool08', [hf], None, 40, k=3, stride=2, dst=fp, pool=True, ident=True)
        G.resize(f'it{it}.interp32', hc, ic)
        gru(it, '16', hm, [fp, ic], cm, zt['16'], rt['16'])
        G.conv(f'it{it}.motion.convc1', [corr], None, 48, k=1, act=ACT_RELU, dst=c1,
               seps=[(E + 'convc1', 1)], out_key=E + 'convc1')
        G.conv(f'it{it}.motion.convc2', [c1], None, 48, act=ACT_RELU, dst=c2,
               seps=[(E + 'convc2', 1)], out_key=E + 'convc2')
        G.conv(f'it{it}.motion.convf1', [flow], None, 48, k=7, act=ACT_RELU, dst=f1,
               seps=[(E + 'convf1', 1)], out_key=E + 'convf1')
        G.conv(f'it{it}.motion.convf2', [f1], None, 48, act=ACT_RELU, dst=f2,
               seps=[(E + 'convf2', 1)], out_key=E + 'convf2')
        G.conv(f'it{it}.motion.conv', [c2, f2], None, 94, act=ACT_RELU, dst=mo,
               seps=[(E + 'conv', 2)], out_key=E + 'conv')
        G.resize(f'it{it}.interp16', hm, im)
        gru(it, '08', hf, [mo, flow, im], cf, zt['08'], rt['08'])
        G.conv(f'it{it}.flow_head.conv1', [hf], None, 96, act=ACT_RELU, dst=hd1,
               seps=[('update_block.flow_head.conv1', 1)], out_key='update_block.flow_head.conv1')
        G.conv(f'it{it}.flow_head.conv2', [hd1], None, 2, dst=dl,
               seps=[('update_block.flow_head.conv2', 1)], out_key='@delta')
        G.disp(f'it{it}.disp_update', dl, disp, disp_shift)
        if mask_head and (mask_every_iter or it == iters - 1):
            G.conv(f'it{it}.mask.0', [hf], None, 96, act=ACT_RELU, dst=mk1,
                   seps=[('update_block.mask.0', 1)], out_key='update_block.mask.0')
            G.conv(f'it{it}.mask.2a', [mk1], None, 128, k=1, dst=mka,
                   seps=[('update_block.mask.2', 1)], out_key='@mask', out_slice=(0, 128))
            G.conv(f'it{it}.mask.2b', [mk1], None, 16, k=1, dst=mkb,
                   seps=[('update_block.mask.2', 1)], out_key='@mask', out_slice=(128, 144))
    return G
