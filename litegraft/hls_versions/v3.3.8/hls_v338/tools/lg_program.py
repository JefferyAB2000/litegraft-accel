#!/usr/bin/env python3
"""LiteGRAFT v2 -> lg_accel command program generator.

Builds the complete inference schedule (matching encoder L/R, context
encoder, three ConvGRU scales with the context projections folded into the
gate convolutions, motion encoder, flow head, correlation lookup and
disparity update, N refinement iterations) for the shared-engine HLS top
in hls/src/lg_accel.cpp, allocates every tensor in one DDR arena, packs the
parameter blob, and estimates cycles per frame.

Outputs (in --out):
  prm.bin          command list (4 beats each, END-terminated) + parameter blob
  arena_init.bin   arena with input images and initial disparity filled in
  manifest.json    tensor map, command list with names, cycle estimate

Weights: --weights synthetic (default) produces deterministic random INT8
parameters with sensible scales for structural/C-sim verification. The
quantised export of a trained checkpoint (BN folding + per-channel scales)
plugs in through ParamSource; see docs/ARCHITECTURE.md.
"""
import argparse, json, math, os, struct
import numpy as np

# Must match hls/src/lg_accel.h
LG_MAX_W, LG_MAX_CGI, LG_MAX_CGO = 784, 16, 8
LG_LB_DEPTH, LG_PWW_DEPTH, LG_CORR_MAXW, LG_RS_MAXBEATS = 576, 64, 256, 1024
OP_END, OP_CONV, OP_CORR, OP_RESIZE, OP_DISP, OP_UPS = 0, 1, 2, 3, 4, 5
UPS_LANES = 2   # must match LG_UPS_LANES in lg_accel.h
ACT_NONE, ACT_RELU, ACT_HSIG, ACT_HTANH = 0, 1, 2, 3
GRU_NONE, GRU_R, GRU_Q = 0, 1, 2
F_RELU_PRE, F_AUX_ADD = 1, 2
F_P4I, F_P4O = 1 << 6, 1 << 7   # v3.3.5 4-pixel packing (4 px x 8 ch per beat)
C = dict(OP=0, H=1, W=2, K=3, STRIDE=4, CGI=5, NSRC=6, SRC0=7, SRCCG0=12, CO=17,
         DST=18, AUXA=19, AUXB=20, FLAGS=21, DWSHIFT=22, EPSHIFT=23, AUXMULT=24,
         PRM=25, X0=26, X1=27, X2=28, X3=29, X4=30, X5=31)

cdiv = lambda a, b: -(-a // b)
PW_OL = 48                 # PW output lanes (LG_OL in lg_accel.h; v3.3.5, was 32)
PW_PEAK = 2 * 16 * PW_OL   # PW MACs per cycle: 2 px x 16 in x PW_OL out (2 MAC/DSP)


class Tensor:
    def __init__(self, name, h, w, ch, base, p4=False):
        self.name, self.h, self.w, self.ch, self.base = name, h, w, ch, base
        self.cg = cdiv(ch, 16)
        self.p4 = p4              # P4 layout: byte (x%4)*8 + ch, W/4 beats per row
        if p4:
            assert ch <= 8 and w % 4 == 0, name
            self.beats = h * (w // 4)
        else:
            self.beats = h * cdiv(w, 2) * self.cg


class Program:
    def __init__(self, seed=1):
        self.tensors, self.arena_beats = {}, 0
        self.cmds, self.names = [], []
        self.params = []          # list of np.uint8 arrays (multiple of 32 B)
        self.prm_beats = 0        # parameter blob size (beats), offset later
        self.rng = np.random.default_rng(seed)
        self.est = []
        self.fspecs = {}          # command index -> float semantics (PyTorch module names)

    # ------------------------------------------------------------ memory
    def tensor(self, name, h, w, ch, p4=False):
        t = Tensor(name, h, w, ch, self.arena_beats, p4)
        self.arena_beats += t.beats
        self.tensors[name] = t
        return t

    def raw(self, name, beats):
        t = Tensor(name, 1, 2, 16, self.arena_beats)
        t.beats = beats
        self.arena_beats += beats
        self.tensors[name] = t
        return t

    def _blob(self, arr):
        a = np.asarray(arr, dtype=np.uint8).ravel()
        assert a.size % 32 == 0
        off = self.prm_beats
        self.params.append(a)
        self.prm_beats += a.size // 32
        return off

    # ------------------------------------------------ synthetic parameters
    def _layer_params(self, cin_map, co, k, act, gru, pool=False, ident=False, p4=False):
        """cin_map: list of booleans per padded input channel (True = real)."""
        cgi = len(cin_map) // 16
        cgo, co32 = cdiv(co, 16), cdiv(co, PW_OL)
        real = np.array(cin_map, dtype=bool)
        r = self.rng
        parts = []
        dw_shift = ep_shift = 16
        sig_in = 30.0
        if k == 3:
            w = r.integers(-31, 32, size=(cgi * 16, 9)) if not pool else np.ones((cgi * 16, 9), int)
            w[~real] = 0
            if p4:
                w[8:16] = w[0:8]      # lanes 8..15 = pixels 1/3 of channels 0..7
            blk = np.zeros((cgi, 160), np.int8)
            for g in range(cgi):
                blk[g, :144] = w[g * 16:(g + 1) * 16].T.ravel()   # bytes tap*16+lane
            parts.append(blk.view(np.uint8).ravel())
        elif k == 7:
            w = r.integers(-31, 32, size=(4, 49))
            w[3:] = 0
            blk = np.zeros(224, np.int8)
            blk[:196] = w.T.ravel()                                # bytes tap*4+lane
            parts.append(blk.view(np.uint8).ravel())
        if k != 1:
            ntap = 9 if k == 3 else 49
            sig = math.sqrt(ntap) * sig_in * 18.0
            M = int(round(65536 * sig_in / sig)) if not pool else 7282
            m = np.full(cgi * 16, M, np.int16)
            b = r.integers(-2000, 2001, size=cgi * 16).astype(np.int32) + (1 << 15)
            if pool:
                b[:] = 1 << 15
            m[~real] = 0; b[~real] = 0
            if p4:
                m[8:16] = m[0:8]; b[8:16] = b[0:8]
            parts.append(m.view(np.uint8))
            parts.append(b.view(np.uint8))
        # pointwise
        if ident:
            pw = np.zeros((co32 * PW_OL, cgi * 16), np.int8)
            for o in range(min(co, cgi * 16)):
                pw[o, o] = 1
        else:
            pw = r.integers(-31, 32, size=(co32 * PW_OL, cgi * 16)).astype(np.int8)
            pw[:, ~real] = 0
            pw[co:, :] = 0
        if p4:
            pw[:, 8:16] = pw[:, 0:8]
        blk = np.zeros((co32, cgi, PW_OL, 16), np.int8)
        for og in range(co32):
            for ig in range(cgi):
                blk[og, ig] = pw[og * PW_OL:(og + 1) * PW_OL, ig * 16:(ig + 1) * 16]
        parts.append(blk.view(np.uint8).ravel())
        # epilogue: real scale r -> (M, shift) with shift in {24, 16, 8}
        nreal = max(1, int(real.sum()))
        target = 20.0 if act in (ACT_HSIG, ACT_HTANH) else 30.0
        r_scale = 1.0 if ident else target / (math.sqrt(nreal) * sig_in * 18.0)
        ep_shift = next(sh for sh in (24, 16, 8) if round(r_scale * (1 << sh)) <= 32767)
        M = max(1, int(round(r_scale * (1 << ep_shift))))
        if ident:
            b = np.full(cgo * 16, 1 << (ep_shift - 1), np.int32)
        else:
            b = (r.integers(-60000, 60001, size=cgo * 16) * (1 << ep_shift) // 65536).astype(np.int32) \
                + (1 << (ep_shift - 1))
        m = np.full(cgo * 16, M, np.int16)
        m[co:] = 0; b[co:] = 0
        if p4:
            m[8:16] = m[0:8]; b[8:16] = b[0:8]
        parts.append(m.view(np.uint8))
        parts.append(b.view(np.uint8))
        return self._blob(np.concatenate(parts)), dw_shift, ep_shift

    # ------------------------------------------------------------ commands
    def _emit(self, name, words, est):
        w = [0] * 32
        for k_, v in words.items():
            if isinstance(v, list):
                for i, x in enumerate(v):
                    w[C[k_] + i] = int(x)
            else:
                w[C[k_]] = int(v)
        self.cmds.append(w)
        self.names.append(name)
        self.est.append(est)

    def conv(self, name, srcs, dst_name, co, k=3, stride=1, act=ACT_NONE,
             relu_pre=False, aux=None, aux_mult=256, gru=GRU_NONE, auxb=None,
             dst=None, pool=False, ident=False, src_real=None, fspec=None, p4o=False):
        H, W = srcs[0].h, srcs[0].w
        p4i = srcs[0].p4
        assert all(s.p4 == p4i for s in srcs), name
        if dst is not None:
            p4o = dst.p4
        if p4i:   # P4 in: one <=8-ch source, k 1/3; stride 1 -> P4 out, stride 2 -> normal out
            assert len(srcs) == 1 and k != 7 and (p4o == (stride == 1)), name
        if p4o:
            assert co <= 8 and (W // stride) % 4 == 0, name
            assert p4i or (aux is None and auxb is None and gru == GRU_NONE), name
        for t_ in (aux, auxb):
            assert t_ is None or t_.p4 == p4o, name
        p4 = p4i and p4o
        assert all(s.h == H and s.w == W for s in srcs)
        cgi = sum(s.cg for s in srcs)
        Ho, Wo = (H - 1) // stride + 1, (W - 1) // stride + 1
        BW = W // 4 if p4i else cdiv(W, 2)
        BWo = Wo // 4 if p4 else cdiv(Wo, 2)
        cgo, co32 = cdiv(co, 16), cdiv(co, PW_OL)
        assert k in (1, 3, 7) and (k != 7 or (cgi == 1 and stride == 1))
        assert cgi <= LG_MAX_CGI and cgo <= LG_MAX_CGO and W <= LG_MAX_W, name
        assert cdiv(BW, 3) * cgi <= LG_LB_DEPTH, name
        assert co32 * cgi <= LG_PWW_DEPTH, name
        assert len(srcs) <= 5
        cin = []
        for s in srcs:
            cin += [True] * s.ch + [False] * (s.cg * 16 - s.ch)
        if dst is None:
            dst = self.tensor(dst_name, Ho, Wo, co, p4=p4o)
        assert dst.h == Ho and dst.w == Wo and dst.cg == cgo, name
        prm, dws, eps = self._layer_params(cin, co, k, act, gru, pool, ident, p4)
        flags = (F_RELU_PRE if relu_pre else 0) | (F_AUX_ADD if (aux is not None and gru == GRU_NONE) else 0)
        flags |= (act << 2) | (gru << 4) | (F_P4I if p4i else 0) | (F_P4O if p4o else 0)
        words = dict(OP=OP_CONV, H=H, W=W, K=k, STRIDE=stride, CGI=cgi, NSRC=len(srcs),
                     SRC0=[s.base for s in srcs], SRCCG0=[s.cg for s in srcs], CO=co,
                     DST=dst.base, AUXA=aux.base if aux is not None else 0,
                     AUXB=auxb.base if auxb is not None else 0, FLAGS=flags,
                     DWSHIFT=dws, EPSHIFT=eps, AUXMULT=aux_mult, PRM=prm)
        # ---- cycle model of the dataflow engine
        pad = k // 2
        lag = pad + 1 if k != 7 else 4
        steps = (Ho - 1) * stride + lag + 1
        dw = 0
        for s_ in range(steps):
            rel = s_ - lag
            comp = rel >= 0 and rel % stride == 0 and rel // stride < Ho
            nl = BW * cgi if s_ < H else 0
            nc = (BWo * cgi + (2 if k == 7 else 0)) if comp else 0
            dw += max(nl, nc) + 12
        npb = Ho * BWo
        pw = npb * co32 * cgi
        ep = npb * cgo
        nparam = (cgi * 5 if k == 3 else 7 if k == 7 else 0) + (cgi * 3 if k != 1 else 0) + co32 * cgi * (PW_OL // 2) + cgo * 3
        est = max(dw, pw, ep) + nparam + 150
        nout = npb * cgo // (2 if (p4o and not p4i) else 1)   # repack halves the written beats
        bytes_ = 32 * (H * BW * cgi + nout + npb * cgo * ((1 if flags & F_AUX_ADD or gru else 0) + (1 if gru == GRU_Q else 0)))
        real_pw = Ho * Wo * sum(cin) * co
        real_dw = Ho * Wo * sum(cin) * (k * k if k > 1 else 0)
        bound = max((dw, 'dw/load'), (pw, 'pw'), (ep, 'epilogue'))[1]
        self._emit(name, words, dict(cycles=est, dw=dw, pw=pw, ep=ep, ddr_bytes=bytes_,
                                     real_pw_macs=real_pw, real_dw_macs=real_dw,
                                     param_beats=nparam, bound=bound,
                                     pw_util=real_pw / (est * PW_PEAK),
                                     pw_lane_fill=real_pw / max(1, pw * PW_PEAK),
                                     overhead=(nparam + 150) / est))
        self.fspecs[len(self.cmds) - 1] = fspec
        return dst

    def corr(self, name, fl, fr, disp, dst, flow, corr_shift, flow_shift):
        H, W = fl.h, fl.w
        assert W <= LG_CORR_MAXW and fl.cg == 4
        BW, DB = cdiv(W, 2), cdiv(W, 8)
        self._emit(name, dict(OP=OP_CORR, H=H, W=W, SRC0=[fl.base, fr.base], AUXA=disp.base,
                              DST=dst.base, X0=flow.base, X1=corr_shift, X2=flow_shift),
                   dict(cycles=H * (2 * BW * 4 + DB + 2 * BW * 8 + 3 * BW + 60) + 100,
                        ddr_bytes=32 * H * (8 * BW + DB + 3 * BW)))

    def resize(self, name, src, dst):
        ih, iw, oh, ow = src.h, src.w, dst.h, dst.w
        assert cdiv(iw, 2) * src.cg <= LG_RS_MAXBEATS and src.cg == dst.cg
        yd, xd = max(oh - 1, 1), max(ow - 1, 1)
        self._emit(name, dict(OP=OP_RESIZE, H=ih, W=iw, CGI=src.cg, SRC0=[src.base], DST=dst.base,
                              X0=oh, X1=ow, X2=(ih - 1) * 256 // yd, X3=(ih - 1) * 256 % yd,
                              X4=(iw - 1) * 256 // xd, X5=(iw - 1) * 256 % xd),
                   dict(cycles=oh * (2 * cdiv(iw, 2) * src.cg + cdiv(ow, 2) * src.cg * 2 + 40) + 100,
                        ddr_bytes=32 * oh * (2 * cdiv(iw, 2) + cdiv(ow, 2)) * src.cg))

    def disp(self, name, delta, disp, shift):
        H, W = delta.h, delta.w
        self._emit(name, dict(OP=OP_DISP, H=H, W=W, SRC0=[delta.base], AUXA=disp.base,
                              DST=disp.base, X1=shift),
                   dict(cycles=H * (cdiv(W, 8) * 5 + 30), ddr_bytes=32 * H * (cdiv(W, 2) + 2 * cdiv(W, 8))))

    def ups(self, name, mka, mkb, disp_t, dst, mask_scale):
        H, W = mka.h, mka.w
        assert mka.cg == 8 and mkb.cg == 1 and cdiv(W, 2) <= 128
        k = np.arange(256, dtype=np.float64)
        tab = np.floor(np.exp(-k * mask_scale) * 65536.0 + 0.5).astype('<i4')
        prm = self._blob(tab.view(np.uint8))
        BW, DB = cdiv(W, 2), cdiv(W, 8)
        self._emit(name, dict(OP=OP_UPS, H=H, W=W, SRC0=[mka.base, mkb.base], AUXA=disp_t.base,
                              DST=dst.base, PRM=prm),
                   dict(cycles=H * ((BW + 1) * max(12, 32 // UPS_LANES) + DB + 40) + 256 + 150,
                        ddr_bytes=32 * (H * BW * 9 + H * DB + 4 * H * cdiv(BW, 2))))

    # ---------------------------------------------------------- serialise
    def write(self, out, init_fn):
        os.makedirs(out, exist_ok=True)
        ncmd = len(self.cmds) + 1
        hdr = ncmd * 4
        cmds = []
        for w in self.cmds:
            w = list(w)
            if w[C['OP']] in (OP_CONV, OP_UPS):
                w[C['PRM']] += hdr
            cmds.append(w)
        cmds.append([0] * 32)
        blob = np.concatenate([np.array(cmds, dtype='<i4').view(np.uint8).ravel()] + self.params)
        blob.tofile(os.path.join(out, 'prm.bin'))
        arena = np.zeros(self.arena_beats * 32, np.uint8)
        init_fn(self, arena)
        arena.tofile(os.path.join(out, 'arena_init.bin'))
        return ncmd, blob.size // 32


# ================================================================= model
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--height', type=int, default=224)
    ap.add_argument('--width', type=int, default=784)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--clock-mhz', type=float, default=200.0)
    ap.add_argument('--out', default='generated')
    ap.add_argument('--no-upsample', action='store_true', help='v3.2 program (no mask head / UPS)')
    ap.add_argument('--no-pack4', action='store_true', help='v3.3.4 layout (no 4-pixel packing)')
    a = ap.parse_args()
    P = Program(a.seed)
    build(a.height, a.width, a.iters, P, upsample=not a.no_upsample, pack4=not a.no_pack4)
    ncmd, prm_beats = P.write(a.out, init_inputs(a.seed))
    tot = sum(e['cycles'] for e in P.est)
    ddr = sum(e['ddr_bytes'] for e in P.est)
    groups = {}
    for n, e in zip(P.names, P.est):
        key = n.split('.')[0] if not n.startswith('it') else 'iter:' + n.split('.')[1].rstrip('0123456789')
        groups[key] = groups.get(key, 0) + e['cycles']
    man = dict(height=a.height, width=a.width, iters=a.iters, n_cmd=ncmd, prm_beats=prm_beats,
               arena_beats=P.arena_beats,
               disparity=dict(base=P.tensors['disparity_q8'].base, h=P.tensors['flow2'].h,
                              w=P.tensors['flow2'].w),
               tensors={k: dict(base=t.base, h=t.h, w=t.w, ch=t.ch, beats=t.beats) for k, t in P.tensors.items()},
               commands=[dict(name=n, **e) for n, e in zip(P.names, P.est)],
               estimate=dict(cycles=tot, ms=tot / (a.clock_mhz * 1e3), fps=a.clock_mhz * 1e6 / tot,
                             ddr_MB=ddr / 1e6, ddr_GBps_at_fps=ddr * (a.clock_mhz * 1e6 / tot) / 1e9,
                             by_group=groups))
    with open(os.path.join(a.out, 'manifest.json'), 'w') as f:
        json.dump(man, f, indent=1)
    print(f'{ncmd - 1} commands, prm {prm_beats} beats ({prm_beats * 32 / 1e6:.2f} MB), '
          f'arena {P.arena_beats} beats ({P.arena_beats * 32 / 1e6:.1f} MB)')
    print(f'estimated {tot / 1e6:.2f} M cycles/frame -> {tot / (a.clock_mhz * 1e3):.1f} ms, '
          f'{a.clock_mhz * 1e6 / tot:.1f} fps @ {a.clock_mhz:.0f} MHz; DDR {ddr / 1e6:.0f} MB/frame')
    for k_, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f'  {k_:24s} {v / 1e6:6.2f} M cycles')
    # ---- PW-array (DSP) utilisation report
    convs = [(n, e) for n, e in zip(P.names, P.est) if 'pw_util' in e]
    ccyc = sum(e['cycles'] for _, e in convs)
    rpw = sum(e['real_pw_macs'] for _, e in convs)
    ovh = sum(e['overhead'] * e['cycles'] for _, e in convs)
    lines = [f'PW array ({PW_PEAK // 2} DSP, {PW_PEAK} MAC/cycle) utilisation, useful MACs / (cycles x peak):',
             f'  over conv commands : {rpw / (ccyc * PW_PEAK) * 100:5.1f} %  ({ccyc / 1e6:.2f} M conv cycles)',
             f'  over whole frame   : {rpw / (tot * PW_PEAK) * 100:5.1f} %  (corr/resize/disp cycles counted as idle)',
             f'  param load + fill/drain overhead: {ovh / ccyc * 100:4.1f} % of conv cycles',
             f'  {"command":30s} {"cycles":>9s} {"bound":>8s} {"PW util":>8s} {"lane fill":>9s} {"ovh":>6s}']
    seen = set()
    for n, e in convs:
        key = n.replace('fnet_R', 'fnet_L')
        key = key.split('.', 1)[1] if key.startswith('it') else key
        if key in seen:
            continue
        seen.add(key)
        lines.append(f'  {n:30s} {e["cycles"]:9d} {e["bound"]:>8s} {e["pw_util"] * 100:7.1f}% '
                     f'{e["pw_lane_fill"] * 100:8.1f}% {e["overhead"] * 100:5.1f}%')
    man['pw_utilisation'] = dict(conv=rpw / (ccyc * PW_PEAK), frame=rpw / (tot * PW_PEAK),
                                 overhead=ovh / ccyc)
    with open(os.path.join(a.out, 'manifest.json'), 'w') as f:
        json.dump(man, f, indent=1)
    with open(os.path.join(a.out, 'utilisation.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:4]))


if __name__ == '__main__':
    main()
