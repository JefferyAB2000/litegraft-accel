"""Back end: DDR arena allocation, command encoding, parameter packing and the
cycle model of the lg_accel engine.

This is the generic core of the LiteGRAFT ``lg_program.py`` generator. The
hand-written LiteGRAFT schedule (``lgaccel.models.litegraft_schedule``) and
the PyTorch compiler (``lgaccel.compiler``) both emit through ``Program``.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import isa
from .hw import DEFAULT, HwConfig
from .isa import (ACT_HSIG, ACT_HTANH, ACT_NONE, F_AUX_ADD, F_P4I, F_P4O, F_RELU_PRE,
                  GRU_NONE, GRU_Q, OP_CONV, OP_CORR, OP_DISP, OP_RESIZE, OP_UPS)

cdiv = lambda a, b: -(-a // b)


class Tensor:
    """An activation tensor placed in the DDR arena (units: 32-byte beats)."""

    def __init__(self, name, h, w, ch, base, p4=False):
        self.name, self.h, self.w, self.ch, self.base = name, h, w, ch, base
        self.cg = cdiv(ch, 16)
        self.p4 = p4              # P4 layout: byte (x%4)*8 + ch, W/4 beats per row
        if p4:
            assert ch <= 8 and w % 4 == 0, name
            self.beats = h * (w // 4)
        else:
            self.beats = h * cdiv(w, 2) * self.cg
        self.scale = None         # real value of one INT8 code (set by the compiler)

    def __repr__(self):
        return f'Tensor({self.name!r}, {self.ch}x{self.h}x{self.w}{", P4" if self.p4 else ""} @ {self.base})'


@dataclass
class ConvParams:
    """INT8 parameters of one CONV command, in padded lane order.

    cin = cgi*16 padded input lanes, cop = ceil(co/pw_ol)*pw_ol padded outputs.
      dw_w : (cin, k*k) int   (k=7: (k7_lanes, 49)); None for k=1
      dw_m : (cin,) int16, dw_b : (cin,) int32  (k != 1)
      pw_w : (cop, cin) int8
      ep_m : (cgo*16,) int16, ep_b : (cgo*16,) int32
    """
    pw_w: np.ndarray
    ep_m: np.ndarray
    ep_b: np.ndarray
    ep_shift: int = 16
    dw_w: Optional[np.ndarray] = None
    dw_m: Optional[np.ndarray] = None
    dw_b: Optional[np.ndarray] = None
    dw_shift: int = 16


def pack_conv_params(p: ConvParams, cgi: int, co: int, k: int, hw: HwConfig) -> np.ndarray:
    """ConvParams -> parameter blob bytes (layout documented in lg_accel.h)."""
    parts = []
    co32 = cdiv(co, hw.pw_ol)
    if k == 3:
        blk = np.zeros((cgi, 160), np.int8)
        for g in range(cgi):
            blk[g, :144] = p.dw_w[g * 16:(g + 1) * 16].T.ravel()       # bytes tap*16+lane
        parts.append(blk.view(np.uint8).ravel())
    elif k == 7:
        blk = np.zeros(224, np.int8)
        blk[:4 * 49] = np.asarray(p.dw_w)[:4].T.ravel()                 # bytes tap*4+lane
        parts.append(blk.view(np.uint8).ravel())
    if k != 1:
        parts.append(np.asarray(p.dw_m, np.int16).view(np.uint8))
        parts.append(np.asarray(p.dw_b, np.int32).view(np.uint8))
    pw = np.asarray(p.pw_w, np.int8)
    blk = np.zeros((co32, cgi, hw.pw_ol, 16), np.int8)
    for og in range(co32):
        for ig in range(cgi):
            blk[og, ig] = pw[og * hw.pw_ol:(og + 1) * hw.pw_ol, ig * 16:(ig + 1) * 16]
    parts.append(blk.view(np.uint8).ravel())
    parts.append(np.asarray(p.ep_m, np.int16).view(np.uint8))
    parts.append(np.asarray(p.ep_b, np.int32).view(np.uint8))
    return np.concatenate(parts)


class Program:
    """A command list, its parameter blob and the arena tensor map."""

    def __init__(self, hw: HwConfig = DEFAULT, seed: int = 1):
        self.hw = hw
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
    def synthetic_params(self, cin_map, co, k, act, gru, pool=False, ident=False, p4=False):
        """Deterministic random INT8 parameters with sensible scales (for
        structural / C-sim verification). cin_map: bool per padded input lane."""
        hw = self.hw
        cgi = len(cin_map) // 16
        cgo, co32 = cdiv(co, 16), cdiv(co, hw.pw_ol)
        real = np.array(cin_map, dtype=bool)
        r = self.rng
        sig_in = 30.0
        p = ConvParams(pw_w=None, ep_m=None, ep_b=None)
        if k == 3:
            w = r.integers(-31, 32, size=(cgi * 16, 9)) if not pool else np.ones((cgi * 16, 9), int)
            w[~real] = 0
            if p4:
                w[8:16] = w[0:8]      # lanes 8..15 = pixels 1/3 of channels 0..7
            p.dw_w = w
        elif k == 7:
            w = r.integers(-31, 32, size=(4, 49))
            w[3:] = 0
            p.dw_w = w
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
            p.dw_m, p.dw_b = m, b
        if ident:
            pw = np.zeros((co32 * hw.pw_ol, cgi * 16), np.int8)
            for o in range(min(co, cgi * 16)):
                pw[o, o] = 1
        else:
            pw = r.integers(-31, 32, size=(co32 * hw.pw_ol, cgi * 16)).astype(np.int8)
            pw[:, ~real] = 0
            pw[co:, :] = 0
        if p4:
            pw[:, 8:16] = pw[:, 0:8]
        p.pw_w = pw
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
        p.ep_m, p.ep_b, p.ep_shift, p.dw_shift = m, b, ep_shift, 16
        return p

    # ------------------------------------------------------------ commands
    def _emit(self, name, words, est):
        self.cmds.append(isa.encode(words, self.hw.cmd_words))
        self.names.append(name)
        self.est.append(est)

    def conv(self, name, srcs, dst_name, co, k=3, stride=1, act=ACT_NONE,
             relu_pre=False, aux=None, aux_mult=256, gru=GRU_NONE, auxb=None,
             dst=None, pool=False, ident=False, src_real=None, fspec=None, p4o=False,
             params: Optional[ConvParams] = None):
        """Fused DW(k) -> PW(co) -> epilogue command. ``params=None`` draws
        synthetic weights; otherwise ``params`` is packed as given."""
        hw = self.hw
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
        cgo, co32 = cdiv(co, 16), cdiv(co, hw.pw_ol)
        assert k in (1, 3, 7) and (k != 7 or (cgi == 1 and stride == 1)), name
        assert cgi <= hw.max_cgi and cgo <= hw.max_cgo and W <= hw.max_w, name
        assert cdiv(BW, 3) * cgi <= hw.lb_depth, name
        assert co32 * cgi <= hw.pww_depth, name
        assert len(srcs) <= hw.max_src, name
        cin = []
        for s in srcs:
            cin += [True] * s.ch + [False] * (s.cg * 16 - s.ch)
        if dst is None:
            dst = self.tensor(dst_name, Ho, Wo, co, p4=p4o)
        assert dst.h == Ho and dst.w == Wo and dst.cg == cgo, name
        if params is None:
            params = self.synthetic_params(cin, co, k, act, gru, pool, ident, p4)
        prm = self._blob(pack_conv_params(params, cgi, co, k, hw))
        dws, eps = params.dw_shift, params.ep_shift
        assert eps in isa.SHIFTS and (k == 1 or dws in isa.SHIFTS), name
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
        nparam = (cgi * 5 if k == 3 else 7 if k == 7 else 0) + (cgi * 3 if k != 1 else 0) \
            + co32 * cgi * hw.pw_wb + cgo * 3
        est = max(dw, pw, ep) + nparam + 150
        nout = npb * cgo // (2 if (p4o and not p4i) else 1)
        bytes_ = 32 * (H * BW * cgi + nout + npb * cgo * ((1 if flags & F_AUX_ADD or gru else 0) + (1 if gru == GRU_Q else 0)))
        real_pw = Ho * Wo * sum(cin) * co
        real_dw = Ho * Wo * sum(cin) * (k * k if k > 1 else 0)
        bound = max((dw, 'dw/load'), (pw, 'pw'), (ep, 'epilogue'))[1]
        self._emit(name, words, dict(cycles=est, dw=dw, pw=pw, ep=ep, ddr_bytes=bytes_,
                                     real_pw_macs=real_pw, real_dw_macs=real_dw,
                                     param_beats=nparam, bound=bound,
                                     pw_util=real_pw / (est * hw.pw_peak),
                                     pw_lane_fill=real_pw / max(1, pw * hw.pw_peak),
                                     overhead=(nparam + 150) / est))
        self.fspecs[len(self.cmds) - 1] = fspec
        return dst

    def corr(self, name, fl, fr, disp, dst, flow, corr_shift, flow_shift):
        """RAFT-style 1-D correlation lookup (2 levels x 9 taps) + flow tensor."""
        H, W = fl.h, fl.w
        assert W <= self.hw.corr_maxw and fl.cg == 4
        BW, DB = cdiv(W, 2), cdiv(W, 8)
        self._emit(name, dict(OP=OP_CORR, H=H, W=W, SRC0=[fl.base, fr.base], AUXA=disp.base,
                              DST=dst.base, X0=flow.base, X1=corr_shift, X2=flow_shift),
                   dict(cycles=H * (2 * BW * 4 + DB + 2 * BW * 8 + 3 * BW + 60) + 100,
                        ddr_bytes=32 * H * (8 * BW + DB + 3 * BW)))

    def resize(self, name, src, dst):
        """Bilinear, align_corners=True resize (same scale in and out)."""
        ih, iw, oh, ow = src.h, src.w, dst.h, dst.w
        assert cdiv(iw, 2) * src.cg <= self.hw.rs_maxbeats and src.cg == dst.cg
        yd, xd = max(oh - 1, 1), max(ow - 1, 1)
        self._emit(name, dict(OP=OP_RESIZE, H=ih, W=iw, CGI=src.cg, SRC0=[src.base], DST=dst.base,
                              X0=oh, X1=ow, X2=(ih - 1) * 256 // yd, X3=(ih - 1) * 256 % yd,
                              X4=(iw - 1) * 256 // xd, X5=(iw - 1) * 256 % xd),
                   dict(cycles=oh * (2 * cdiv(iw, 2) * src.cg + cdiv(ow, 2) * src.cg * 2 + 40) + 100,
                        ddr_bytes=32 * oh * (2 * cdiv(iw, 2) + cdiv(ow, 2)) * src.cg))
        return dst

    def disp(self, name, delta, disp, shift):
        """INT32 Q8 disparity += delta << shift."""
        H, W = delta.h, delta.w
        self._emit(name, dict(OP=OP_DISP, H=H, W=W, SRC0=[delta.base], AUXA=disp.base,
                              DST=disp.base, X1=shift),
                   dict(cycles=H * (cdiv(W, 8) * 5 + 30), ddr_bytes=32 * H * (cdiv(W, 2) + 2 * cdiv(W, 8))))

    def ups(self, name, mka, mkb, disp_t, dst, mask_scale):
        """Convex 4x upsampling of the disparity (RAFT mask, 9 taps)."""
        H, W = mka.h, mka.w
        assert mka.cg == 8 and mkb.cg == 1 and cdiv(W, 2) <= 128
        k = np.arange(256, dtype=np.float64)
        tab = np.floor(np.exp(-k * mask_scale) * 65536.0 + 0.5).astype('<i4')
        prm = self._blob(tab.view(np.uint8))
        BW, DB = cdiv(W, 2), cdiv(W, 8)
        self._emit(name, dict(OP=OP_UPS, H=H, W=W, SRC0=[mka.base, mkb.base], AUXA=disp_t.base,
                              DST=dst.base, PRM=prm),
                   dict(cycles=H * ((BW + 1) * max(12, 32 // self.hw.ups_lanes) + DB + 40) + 256 + 150,
                        ddr_bytes=32 * (H * BW * 9 + H * DB + 4 * H * cdiv(BW, 2))))

    # ---------------------------------------------------------- serialise
    def blob(self) -> np.ndarray:
        """Command list (END-terminated) + parameter blob, as bytes."""
        hdr = (len(self.cmds) + 1) * 4
        cmds = []
        for w in self.cmds:
            w = list(w)
            if w[isa.C['OP']] in (OP_CONV, OP_UPS):
                w[isa.C['PRM']] += hdr
            cmds.append(w)
        cmds.append([0] * self.hw.cmd_words)
        return np.concatenate([np.array(cmds, dtype='<i4').view(np.uint8).ravel()] + self.params)

    def write(self, out, init_fn=None, arena=None):
        """Write prm.bin and arena_init.bin (the files the HLS testbench reads)."""
        os.makedirs(out, exist_ok=True)
        blob = self.blob()
        blob.tofile(os.path.join(out, 'prm.bin'))
        if arena is None:
            arena = np.zeros(self.arena_beats * 32, np.uint8)
            if init_fn is not None:
                init_fn(self, arena)
        np.asarray(arena, np.uint8).tofile(os.path.join(out, 'arena_init.bin'))
        return len(self.cmds) + 1, blob.size // 32

    # ---------------------------------------------------------- reports
    def estimate(self):
        tot = sum(e['cycles'] for e in self.est)
        ddr = sum(e['ddr_bytes'] for e in self.est)
        mhz = self.hw.clock_mhz
        convs = [e for e in self.est if 'pw_util' in e]
        ccyc = sum(e['cycles'] for e in convs) or 1
        rpw = sum(e['real_pw_macs'] for e in convs)
        return dict(cycles=tot, ms=tot / (mhz * 1e3), fps=mhz * 1e6 / max(tot, 1),
                    ddr_MB=ddr / 1e6, clock_mhz=mhz,
                    pw_util_conv=rpw / (ccyc * self.hw.pw_peak),
                    pw_util_frame=rpw / (max(tot, 1) * self.hw.pw_peak))

    def manifest(self):
        return dict(hw=self.hw.__dict__, n_cmd=len(self.cmds) + 1, prm_beats=self.prm_beats + 4 * (len(self.cmds) + 1),
                    arena_beats=self.arena_beats,
                    tensors={k: dict(base=t.base, h=t.h, w=t.w, ch=t.ch, beats=t.beats, p4=t.p4,
                                     scale=t.scale) for k, t in self.tensors.items()},
                    commands=[dict(name=n, **isa.decode(w), est=e)
                              for n, w, e in zip(self.names, self.cmds, self.est)],
                    estimate=self.estimate())

    def summary(self, top=None):
        lines = [f'{"#":>3s} {"command":34s} {"op":6s} {"k":>2s} {"s":>2s} {"in":>12s} {"out":>4s} '
                 f'{"cycles":>9s} {"bound":>8s}']
        for i, (n, w, e) in enumerate(zip(self.names, self.cmds, self.est)):
            d = isa.decode(w)
            shape = f'{d["CGI"] * 16}x{d["H"]}x{d["W"]}' if d['OP'] == 'CONV' else f'{d["H"]}x{d["W"]}'
            lines.append(f'{i:3d} {n[:34]:34s} {d["OP"]:6s} {d["K"]:2d} {d["STRIDE"]:2d} {shape:>12s} '
                         f'{d["CO"]:4d} {e["cycles"]:9d} {e.get("bound", ""):>8s}')
            if top and i + 1 >= top:
                lines.append('...')
                break
        est = self.estimate()
        lines.append(f'total {est["cycles"] / 1e6:.3f} M cycles -> {est["ms"]:.2f} ms, {est["fps"]:.1f} fps '
                     f'@ {est["clock_mhz"]:.0f} MHz; DDR {est["ddr_MB"]:.1f} MB/frame; '
                     f'PW util {est["pw_util_conv"] * 100:.1f}% of conv cycles')
        return '\n'.join(lines)

    def write_manifest(self, out):
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'manifest.json'), 'w') as f:
            json.dump(self.manifest(), f, indent=1, default=float)
