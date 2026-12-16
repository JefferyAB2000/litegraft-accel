"""Bit-exact NumPy model of the lg_accel command semantics.

A vectorised port of ``hls/tb/ref_model.cpp`` (the specification the HLS
engine is checked against in C-sim and co-simulation). ``run(blob, arena)``
executes a whole program in place. ``tests/test_sim_vs_cpp.py`` checks this
model against the C++ reference byte for byte.
"""
import numpy as np

from . import isa
from .hw import DEFAULT
from .isa import C

cdiv = lambda a, b: -(-a // b)

_HS = np.array([
    0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20,
    21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41,
    42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62,
    64, 65, 66, 67, 69, 70, 71, 73, 74, 75, 77, 78, 79, 81, 82, 83,
    85, 86, 87, 89, 90, 91, 93, 94, 95, 97, 98, 99, 101, 102, 103, 105,
    106, 107, 108, 110, 111, 112, 114, 115, 116, 118, 119, 120, 122, 123, 124, 126,
    127], np.int64)


def _s8(v):
    return np.clip(v, -127, 127)


def _s16(v):
    return np.clip(v, -32767, 32767)


def _rdiv127(n):
    m = np.abs(n)
    q = (2 * m + 127) // 254
    return np.where(n < 0, -q, q)


def _rpow2(v, sh):
    m = np.abs(v)
    r = (m + (1 << (sh - 1))) >> sh
    return np.where(v < 0, -r, r)


class _Mem:
    def __init__(self, prm, arena):
        self.prm = np.asarray(prm, np.uint8)
        self.ar = arena

    # --- activations (pixel-major layouts), returned as int64 (C, H, W)
    def get(self, base, H, W, CG, p4=False):
        if p4:
            t = self.ar[base * 32:(base + H * (W // 4)) * 32].view(np.int8).reshape(H, W // 4, 4, 8)
            out = np.zeros((CG * 16, H, W), np.int64)
            out[:8] = t.reshape(H, W, 8).transpose(2, 0, 1)
            return out
        BW = cdiv(W, 2)
        t = self.ar[base * 32:(base + H * BW * CG) * 32].view(np.int8).reshape(H, BW, CG, 2, 16)
        t = t.transpose(2, 4, 0, 1, 3).reshape(CG * 16, H, BW * 2)
        return t[:, :, :W].astype(np.int64)

    def put(self, base, v, CG, p4=False):
        """v: (CG*16, H, Wp) with Wp = 2*BW (or W for P4); writes every byte."""
        v = np.asarray(v).astype(np.int8)
        _, H, Wp = v.shape
        if p4:
            t = v[:8].transpose(1, 2, 0).reshape(H, Wp // 4, 4 * 8)
            self.ar[base * 32:(base + H * (Wp // 4)) * 32] = t.view(np.uint8).ravel()
            return
        BW = Wp // 2
        t = v.reshape(CG, 16, H, BW, 2).transpose(2, 3, 0, 4, 1)
        self.ar[base * 32:(base + H * BW * CG) * 32] = np.ascontiguousarray(t).view(np.uint8).ravel()

    # --- parameters
    def pbytes(self, beat, n):
        return self.prm[beat * 32:beat * 32 + n].view(np.int8).astype(np.int64)

    def p16(self, beat, n):
        return self.prm[beat * 32:beat * 32 + 2 * n].view('<i2').astype(np.int64)

    def p32(self, beat, n):
        return self.prm[beat * 32:beat * 32 + 4 * n].view('<i4').astype(np.int64)

    def a32(self, beat, n):
        return self.ar[beat * 32:beat * 32 + 4 * n].view('<i4')


def _conv(m, c, hw):
    H, W, k, st = c[C['H']], c[C['W']], c[C['K']], c[C['STRIDE']]
    cgi, co = c[C['CGI']], c[C['CO']]
    OL = hw.pw_ol
    cgo, co32 = cdiv(co, 16), cdiv(co, OL)
    Ho, Wo = (H - 1) // st + 1, (W - 1) // st + 1
    BWo = cdiv(Wo, 2)
    pad, CI = k // 2, cgi * 16
    flags = c[C['FLAGS']]
    p4i, p4o = bool(flags & isa.F_P4I), bool(flags & isa.F_P4O)
    CIpw = 8 if (p4i and p4o) else CI
    xs = [m.get(c[C['SRC0'] + s], H, W, c[C['SRCCG0'] + s], p4i) for s in range(c[C['NSRC']])]
    x = np.concatenate(xs, 0)
    p = c[C['PRM']]
    if k == 1:
        d = x[:, ::st, ::st][:, :Ho, :Wo]
    else:
        if k == 3:
            w = np.stack([m.pbytes(p + g * 5, 144).reshape(9, 16).T for g in range(cgi)]).reshape(CI, 9)
            p += cgi * 5
            nch = CI
        else:
            w = m.pbytes(p, 196).reshape(49, 4).T
            p += 7
            nch = hw.k7_lanes
        M = m.p16(p, cgi * 16)
        B = m.p32(p + cgi, cgi * 16)
        p += cgi * 3
        xp = np.zeros((nch, H + 2 * pad, W + 2 * pad), np.int64)
        xp[:, pad:pad + H, pad:pad + W] = x[:nch]
        acc = np.zeros((nch, Ho, Wo), np.int64)
        for ky in range(k):
            for kx in range(k):
                acc += xp[:, ky:ky + (Ho - 1) * st + 1:st, kx:kx + (Wo - 1) * st + 1:st] * \
                    w[:nch, ky * k + kx, None, None]
        d = np.zeros((CI, Ho, Wo), np.int64)
        d[:nch] = _s8((acc * M[:nch, None, None] + B[:nch, None, None]) >> c[C['DWSHIFT']])
    pwb = p
    p += co32 * cgi * hw.pw_wb
    EM = m.p16(p, cgo * 16)
    EB = m.p32(p + cgo, cgo * 16)
    wpw = m.pbytes(pwb, co32 * cgi * hw.pw_wb * 32).reshape(co32, cgi, OL, 16)
    wpw = wpw.transpose(0, 2, 1, 3).reshape(co32 * OL, CI)[:cgo * 16]
    acc = np.tensordot(wpw[:, :CIpw], d[:CIpw], axes=(1, 0))          # (cgo*16, Ho, Wo)
    v = _s16((acc * EM[:, None, None] + EB[:, None, None]) >> c[C['EPSHIFT']])
    if flags & isa.F_RELU_PRE:
        v = np.maximum(v, 0)
    act, gru = (flags >> isa.F_ACT_SHIFT) & 3, (flags >> isa.F_GRU_SHIFT) & 3
    use_a = bool(flags & isa.F_AUX_ADD) or gru
    xa = m.get(c[C['AUXA']], Ho, Wo, cgo, p4o) if use_a else 0
    if flags & isa.F_AUX_ADD:
        v = v + ((xa * c[C['AUXMULT']] + 128) >> 8)
    y = v
    if act == isa.ACT_RELU:
        y = np.maximum(v, 0)
    elif act == isa.ACT_HSIG:
        y = _HS[np.clip(v, -48, 48) + 48]
    elif act == isa.ACT_HTANH:
        y = np.clip(v, -16, 16)
    if gru == isa.GRU_R:
        y = _rdiv127(y * xa)
    elif gru == isa.GRU_Q:
        h = m.get(c[C['AUXB']], Ho, Wo, cgo, p4o)
        y = _rdiv127(127 * h + xa * (y - h))
    Wp = Wo if p4o else BWo * 2
    res = np.zeros((cgo * 16, Ho, Wp), np.int64)
    res[:, :, :Wo] = _s8(y)
    m.put(c[C['DST']], res, cgo, p4o)


def _resize(m, c):
    ih, iw, cg = c[C['H']], c[C['W']], c[C['CGI']]
    oh, ow = c[C['X0']], c[C['X1']]
    BWo = cdiv(ow, 2)
    x = m.get(c[C['SRC0']], ih, iw, cg)
    ys, xs = np.arange(oh), np.arange(ow)
    yq = (ys * (ih - 1) * 256) // (oh - 1) if oh > 1 else np.zeros(oh, np.int64)
    xq = (xs * (iw - 1) * 256) // (ow - 1) if ow > 1 else np.zeros(ow, np.int64)
    y0, x0, yf, xf = yq >> 8, xq >> 8, (yq & 255)[:, None], (xq & 255)[None, :]
    y1, x1 = np.minimum(y0 + 1, ih - 1), np.minimum(x0 + 1, iw - 1)
    g = lambda yy, xx: x[:, yy][:, :, xx]
    s = g(y0, x0) * (256 - yf) * (256 - xf) + g(y0, x1) * (256 - yf) * xf + \
        g(y1, x0) * yf * (256 - xf) + g(y1, x1) * yf * xf
    res = np.zeros((cg * 16, oh, 2 * BWo), np.int64)
    res[:, :, :ow] = _s8((s + 32768) >> 16)
    m.put(c[C['DST']], res, cg)


def _disp(m, c):
    H, W = c[C['H']], c[C['W']]
    DB = cdiv(W, 8)
    base = c[C['AUXA']]
    d = m.a32(base, H * DB * 8).reshape(H, DB * 8).astype(np.int64)
    delta = m.get(c[C['SRC0']], H, W, 1)[0]
    s = np.zeros_like(d)
    s[:, :W] = np.clip(d[:, :W] + (delta << c[C['X1']]), -2147483647, 2147483647)
    m.ar[base * 32:(base + H * DB) * 32] = s.astype('<i4').view(np.uint8).ravel()


def _corr(m, c):
    H, W = c[C['H']], c[C['W']]
    DB, BW = cdiv(W, 8), cdiv(W, 2)
    cs, fs = c[C['X1']], c[C['X2']]
    fl = m.get(c[C['SRC0']], H, W, 4)
    fr = m.get(c[C['SRC0'] + 1], H, W, 4)
    dmap = m.a32(c[C['AUXA']], H * DB * 8).reshape(H, DB * 8)[:, :W].astype(np.int64)
    out = np.zeros((32, H, 2 * BW), np.int64)
    flow = np.zeros((16, H, 2 * BW), np.int64)
    xs = np.arange(W)
    for y in range(H):
        dots = fl[:, y, :].T @ fr[:, y, :]               # (x, j)
        center = xs * 256 + dmap[y]
        for level in range(2):
            limit = W // 2 - 1 if level else W - 1
            for t in range(9):
                pos = center * (2 if level == 0 else 1) + 512 * (t - 4)
                lo = np.floor_divide(pos, 512)
                fr_ = pos - lo * 512
                neg, big = lo < 0, lo >= limit
                lo = np.where(neg, 0, np.where(big, limit, lo))
                fr_ = np.where(neg | big, 0, fr_)
                hi = np.minimum(lo + 1, limit)
                if level == 0:
                    a, b = dots[xs, lo], dots[xs, hi]
                else:
                    a = dots[xs, 2 * lo] + dots[xs, 2 * lo + 1]
                    b = dots[xs, 2 * hi] + dots[xs, 2 * hi + 1]
                wv = a * (512 - fr_) + b * fr_
                v = _rpow2(wv, 2 if level else 1)
                v = ((v + (1 << 31)) % (1 << 32)) - (1 << 31)     # (int32) cast
                out[level * 9 + t, y, :W] = _s8(v >> cs)
        flow[0, y, :W] = _s8(dmap[y] >> fs)
    m.put(c[C['DST']], out, 2)
    m.put(c[C['X0']], flow, 1)


def _ups(m, c):
    H, W = c[C['H']], c[C['W']]
    BW, DB = cdiv(W, 2), cdiv(W, 8)
    OB = cdiv(BW, 2)
    d = m.a32(c[C['AUXA']], H * DB * 8).reshape(H, DB * 8)[:, :W].astype(np.int64)
    q = np.where(d >= 0, (d + 2) >> 2, -((-d + 2) >> 2))
    dpad = np.zeros((H + 2, W + 2), np.int64)
    dpad[1:-1, 1:-1] = _s16(q)
    tab = m.p32(c[C['PRM']], 256)
    a = m.ar[c[C['SRC0']] * 32:(c[C['SRC0']] + H * BW * 8) * 32].view(np.int8).reshape(H, BW, 8, 2, 16)
    b = m.ar[c[C['SRC0'] + 1] * 32:(c[C['SRC0'] + 1] + H * BW) * 32].view(np.int8).reshape(H, BW, 1, 2, 16)
    mk = np.concatenate([a, b], 2).transpose(2, 0, 1, 3, 4).reshape(9, H, 2 * BW, 16)[:, :, :W].astype(np.int64)
    mx = mk.max(0)
    e = tab[mx[None] - mk]                                # (9, H, W, 16)
    nb = np.stack([dpad[t // 3:t // 3 + H, t % 3:t % 3 + W] for t in range(9)])
    num = (e * nb[..., None]).sum(0)
    den = e.sum(0)
    mag = (np.abs(num) + den // 2) // den
    o = _s16(np.where(num < 0, -mag, mag))                  # (H, W, 16) s = dy*4+dx
    full = np.zeros((H, 4, OB * 16), np.int64)
    o = o.reshape(H, W, 4, 4).transpose(0, 2, 1, 3).reshape(H, 4, W * 4)
    full[:, :, :W * 4] = o
    base = c[C['DST']]
    m.ar[base * 32:(base + H * 4 * OB) * 32] = full.astype('<i2').view(np.uint8).ravel()


def run(blob, arena, hw=DEFAULT, max_cmds=None, trace=None):
    """Execute the program in ``blob`` (prm.bin bytes) on ``arena`` (uint8,
    modified in place). Returns the number of commands executed.
    ``trace(i, cmd_words)`` is called after each command if given."""
    blob = np.asarray(blob, np.uint8)
    m = _Mem(blob, arena)
    n = 0
    while True:
        c = [int(v) for v in blob[n * 128:(n + 1) * 128].view('<i4')]
        if c[0] == isa.OP_END or (max_cmds is not None and n >= max_cmds):
            break
        {isa.OP_CONV: lambda: _conv(m, c, hw), isa.OP_RESIZE: lambda: _resize(m, c),
         isa.OP_DISP: lambda: _disp(m, c), isa.OP_CORR: lambda: _corr(m, c),
         isa.OP_UPS: lambda: _ups(m, c)}[c[0]]()
        n += 1
        if trace:
            trace(n - 1, c)
    return n
