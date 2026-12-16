"""Pack the integer v2 model into the v3.2 accelerator's prm.bin / arena_init.bin.

The command layout, parameter blob layout and arena layout are produced by
the unchanged ``lg_program_v32.Program`` (the generator the HLS was verified
with); only its synthetic ``_layer_params`` is replaced by the trained INT8
parameters from ``IntegerLiteGRAFT.conv_params``.
"""
import json
import os

import numpy as np
import torch

from . import lg_program_v32 as LP
from .intmodel import IntegerLiteGRAFT


def _np(t):
    return t.detach().cpu().numpy().astype(np.int64)


class TrainedProgram(LP.Program):
    def __init__(self):
        super().__init__(seed=1)
        self.pending = None

    def _layer_params(self, cin_map, co, k, act, gru, pool=False, ident=False):
        p, srcs = self.pending
        cgi = len(cin_map) // 16
        cgo, co32 = LP.cdiv(co, 16), LP.cdiv(co, 32)
        # real channel j (concatenated sources) -> padded lane index
        lanes, g = [], 0
        for s in srcs:
            lanes += [g * 16 + c for c in range(s.ch)]
            g += s.cg
        lanes = np.array(lanes)
        parts = []
        if k == 3:
            w = np.zeros((cgi * 16, 9), np.int64)
            w[lanes] = _np(p['dw_w']).reshape(len(lanes), 9)
            blk = np.zeros((cgi, 160), np.int8)
            for gi in range(cgi):
                blk[gi, :144] = w[gi * 16:(gi + 1) * 16].T.ravel()
            parts.append(blk.view(np.uint8).ravel())
        elif k == 7:
            assert len(lanes) <= LP.LG_K7_LANES if hasattr(LP, 'LG_K7_LANES') else 4
            w = np.zeros((4, 49), np.int64)
            w[lanes] = _np(p['dw_w']).reshape(len(lanes), 49)
            blk = np.zeros(224, np.int8)
            blk[:196] = w.T.ravel()
            parts.append(blk.view(np.uint8).ravel())
        if k != 1:
            m = np.zeros(cgi * 16, np.int64); b = np.zeros(cgi * 16, np.int64)
            m[lanes] = _np(p['dw_M']); b[lanes] = _np(p['dw_B'])
            assert m.max() <= 32767 and m.min() >= 0 and np.abs(b).max() < 2 ** 31
            parts += [m.astype(np.int16).view(np.uint8), b.astype(np.int32).view(np.uint8)]
        pw = np.zeros((co32 * 32, cgi * 16), np.int64)
        pw[:co, lanes] = _np(p['pw_w'])
        assert np.abs(pw).max() <= 127
        blk = np.zeros((co32, cgi, 32, 16), np.int8)
        for og in range(co32):
            for ig in range(cgi):
                blk[og, ig] = pw[og * 32:(og + 1) * 32, ig * 16:(ig + 1) * 16]
        parts.append(blk.view(np.uint8).ravel())
        m = np.zeros(cgo * 16, np.int64); b = np.zeros(cgo * 16, np.int64)
        m[:co] = _np(p['ep_M']); b[:co] = _np(p['ep_B'])
        assert m.max() <= 32767 and m.min() >= 0 and np.abs(b).max() < 2 ** 31
        parts += [m.astype(np.int16).view(np.uint8), b.astype(np.int32).view(np.uint8)]
        return self._blob(np.concatenate(parts)), p.get('dws', 16), p['ep']


def pack(q: IntegerLiteGRAFT, params=None):
    """Replay q.graph into a TrainedProgram. Returns the program."""
    params = params if params is not None else q.all_params()
    G, P = q.graph, TrainedProgram()
    for name, t in G.tensors.items():
        if name == 'disparity_q8':
            P.raw(name, t.h * LP.cdiv(t.w, 8))
            P.tensors[name].h, P.tensors[name].w = t.h, t.w
        else:
            P.tensor(name, t.h, t.w, t.ch)
    PT = P.tensors
    for c in G.cmds:
        if c.op == 'conv':
            srcs = [PT[n] for n in c.srcs]
            P.pending = (params[c.name], srcs)
            p = params[c.name]
            P.conv(c.name, srcs, None, c.co, k=c.k, stride=c.stride, act=c.act, relu_pre=c.relu_pre,
                   aux=PT[c.aux] if c.aux else None, aux_mult=int(p.get('auxmult', 256)), gru=c.gru,
                   auxb=PT[c.auxb] if c.auxb else None, dst=PT[c.dst], pool=c.pool, ident=c.ident)
        elif c.op == 'corr':
            P.corr(c.name, PT[c.srcs[0]], PT[c.srcs[1]], PT[c.aux], PT[c.dst], PT[c.extra['flow']],
                   corr_shift=c.extra['corr_shift'], flow_shift=c.extra['flow_shift'])
        elif c.op == 'resize':
            P.resize(c.name, PT[c.srcs[0]], PT[c.dst])
        elif c.op == 'disp':
            P.disp(c.name, PT[c.srcs[0]], PT[c.aux], shift=c.extra['shift'])
    return P


def arena_writer(L, R, d0):
    """Arena init: int8 images (pixel-major, 2 px x 16 ch beats) and int32 Q8 disparity."""
    L, R, d0 = (_np(x)[0] for x in (L, R, d0))

    def fn(P, arena):
        for nm, img in (('left', L), ('right', R)):
            t = P.tensors[nm]
            bw = LP.cdiv(t.w, 2)
            v = arena[t.base * 32:(t.base + t.beats) * 32].reshape(t.h, bw, 2, 16)
            hwc = np.zeros((t.h, bw * 2, 3), np.int8)
            hwc[:, :t.w] = img.transpose(1, 2, 0)
            v[:, :, :, :3] = hwc.reshape(t.h, bw, 2, 3).view(np.uint8)
        t = P.tensors['disparity_q8']
        db = LP.cdiv(t.w, 8)
        dv = np.zeros((t.h, db * 8), np.int32)
        dv[:, :t.w] = d0
        arena[t.base * 32:(t.base + t.beats) * 32] = dv.view(np.uint8).ravel()
    return fn


def read_tensor(arena, t):
    """Unpack a pixel-major int8 tensor from an arena (numpy uint8) -> [C,H,W] int."""
    bw = LP.cdiv(t.w, 2)
    v = arena[t.base * 32:(t.base + t.beats) * 32].view(np.int8).reshape(t.h, bw, t.cg, 2, 16)
    v = v.transpose(2, 4, 0, 1, 3).reshape(t.cg * 16, t.h, bw * 2)
    return v[:t.ch, :, :t.w].astype(np.int64)


def read_disp(arena, t):
    db = LP.cdiv(t.w, 8)
    return arena[t.base * 32:(t.base + t.beats) * 32].view(np.int32).reshape(t.h, db * 8)[:, :t.w].astype(np.int64)


def write(q, out, img1, img2, hint, params=None):
    """Write prm.bin, arena_init.bin, manifest.json for one stereo pair."""
    P = pack(q, params)
    L, R, d0 = q.quantize_inputs(img1, img2, hint)
    ncmd, prm_beats = P.write(out, arena_writer(L, R, d0))
    man = dict(n_cmd=ncmd, prm_beats=prm_beats, arena_beats=P.arena_beats, **q.summary(),
               tensors={k: dict(base=t.base, h=t.h, w=t.w, ch=t.ch, beats=t.beats) for k, t in P.tensors.items()},
               commands=P.names)
    with open(os.path.join(out, 'manifest.json'), 'w') as f:
        json.dump(man, f, indent=1)
    return P
