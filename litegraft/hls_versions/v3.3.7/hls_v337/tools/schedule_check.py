#!/usr/bin/env python3
"""Float check of the lg_accel command schedule against the reference model.

Two independent float64 computations are compared:

  A. reference_forward(): a line-by-line numpy translation of the PyTorch
     reference (GRAFTStereoSimple.forward with BasicEncoder, MultiBasicEncoder,
     CorrBlock1D, BasicMultiUpdateBlock; eval-mode BatchNorm, Hardtanh,
     Hardsigmoid, grid_sample(border, align_corners=True), avg_pool2d with
     count_include_pad, bilinear interpolate align_corners=True).

  B. run_schedule(): executes the command list emitted by lg_program.build()
     exactly as the hardware sees it: it decodes every 32-word command
     (opcode, H, W, K, stride, source bases, CO, DST, AUXA/AUXB, FLAGS, GRU mode,
     resize sizes) and binds tensors only through those arena addresses. Each
     CONV takes its float weights from the same PyTorch state_dict names the
     generator attached to the command (fspec), with the context projections
     (z/r/q_convs) as the extra source of the gate convs.

If the schedule has a wrong layer order, a wrong source/destination, a stale
or premature tensor, a wrong kernel/stride, a missing ReLU/residual, a wrong
GRU blend or a wrong iteration structure, A and B disagree.

Both use the same random float weights (state_dict naming identical to
PyTorch), so a trained checkpoint exported to .npz can be dropped in with
--weights.
"""
import argparse, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lg_program as LG  # noqa: E402

# ------------------------------------------------------------------ weights
class Params(dict):
    """state_dict-style parameters, created on first use with given shapes."""
    def __init__(self, rng, loaded=None):
        super().__init__()
        self.rng, self.loaded = rng, loaded or {}

    def get(self, name, shape, kind):
        if name not in self:
            if name in self.loaded:
                a = np.asarray(self.loaded[name], np.float64)
                assert a.shape == tuple(shape), (name, a.shape, shape)
            elif kind == 'w':
                fan = int(np.prod(shape[1:]))
                a = self.rng.normal(0, math.sqrt(1.0 / fan), shape)
            elif kind == 'b':
                a = self.rng.normal(0, 0.05, shape)
            elif kind == 'bn_w':
                a = self.rng.uniform(0.6, 1.4, shape)
            elif kind == 'bn_b':
                a = self.rng.normal(0, 0.2, shape)
            elif kind == 'bn_m':
                a = self.rng.normal(0, 0.2, shape)
            elif kind == 'bn_v':
                a = self.rng.uniform(2.0, 6.0, shape)
            self[name] = a
        assert self[name].shape == tuple(shape), (name, self[name].shape, shape)
        return self[name]


# ------------------------------------------------------- float primitives
def dwconv(x, w, b, stride, pad):
    """depthwise conv, x (C,H,W), w (C,1,k,k)"""
    C, H, W = x.shape
    k = w.shape[-1]
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    Ho, Wo = (H + 2 * pad - k) // stride + 1, (W + 2 * pad - k) // stride + 1
    out = np.zeros((C, Ho, Wo))
    for ky in range(k):
        for kx in range(k):
            out += w[:, 0, ky, kx][:, None, None] * \
                xp[:, ky:ky + stride * (Ho - 1) + 1:stride, kx:kx + stride * (Wo - 1) + 1:stride]
    return out + b[:, None, None]


def pwconv(x, w, b, stride=1):
    x = x[:, ::stride, ::stride]
    return np.einsum('oc,chw->ohw', w[:, :, 0, 0], x) + b[:, None, None]


def make_conv(P, name, cin, cout, k, stride=1, pad=0):
    """separable_v2.make_conv: plain 1x1 conv, else depthwise -> pointwise."""
    if k == 1:
        w = P.get(name + '.weight', (cout, cin, 1, 1), 'w')
        b = P.get(name + '.bias', (cout,), 'b')
        return lambda x: pwconv(x, w, b, stride)
    dw = P.get(name + '.depthwise.weight', (cin, 1, k, k), 'w')
    db = P.get(name + '.depthwise.bias', (cin,), 'b')
    pw = P.get(name + '.pointwise.weight', (cout, cin, 1, 1), 'w')
    pb = P.get(name + '.pointwise.bias', (cout,), 'b')
    return lambda x: pwconv(dwconv(x, dw, db, stride, pad), pw, pb)


def bn(P, name, c):
    g = P.get(name + '.weight', (c,), 'bn_w'); be = P.get(name + '.bias', (c,), 'bn_b')
    m = P.get(name + '.running_mean', (c,), 'bn_m'); v = P.get(name + '.running_var', (c,), 'bn_v')
    return lambda x: (x - m[:, None, None]) / np.sqrt(v[:, None, None] + 1e-5) * g[:, None, None] + be[:, None, None]


relu = lambda x: np.maximum(x, 0)
hardtanh = lambda x: np.clip(x, -1, 1)
hardsigmoid = lambda x: np.clip(x + 3, 0, 6) / 6


def avg_pool3s2(x):
    """F.avg_pool2d(x, 3, stride=2, padding=1), count_include_pad=True"""
    w = np.ones((x.shape[0], 1, 3, 3)) / 9.0
    return dwconv(x, w, np.zeros(x.shape[0]), 2, 1)


def interp_ac(x, oh, ow):
    """F.interpolate(bilinear, align_corners=True)"""
    C, H, W = x.shape
    ys = np.arange(oh) * ((H - 1) / (oh - 1) if oh > 1 else 0)
    xs = np.arange(ow) * ((W - 1) / (ow - 1) if ow > 1 else 0)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, H - 1); x1 = np.minimum(x0 + 1, W - 1)
    fy = (ys - y0)[None, :, None]; fx = (xs - x0)[None, None, :]
    a = x[:, y0][:, :, x0]; b = x[:, y0][:, :, x1]
    c = x[:, y1][:, :, x0]; d = x[:, y1][:, :, x1]
    return a * (1 - fy) * (1 - fx) + b * (1 - fy) * fx + c * fy * (1 - fx) + d * fy * fx


def corr_lookup(f1, f2, disp, levels=2, radius=4):
    """CorrBlock1D (normalize=False) evaluated at coords_x = x + disp."""
    C, H, W = f1.shape
    vol = np.einsum('chw,chy->hwy', f1, f2)
    pyr = [vol]
    for _ in range(1, levels):
        w2 = vol.shape[-1] // 2
        vol = 0.5 * (vol[..., 0:2 * w2:2] + vol[..., 1:2 * w2:2])
        pyr.append(vol)
    center = np.arange(W)[None, :] + disp            # (H, W)
    out = []
    for lv, v in enumerate(pyr):
        wl = v.shape[-1]
        for off in range(-radius, radius + 1):
            x = center / 2 ** lv + off
            x = np.clip(x, 0, wl - 1)                # padding_mode='border'
            x0 = np.floor(x).astype(int); x1 = np.minimum(x0 + 1, wl - 1)
            f = x - x0
            a = np.take_along_axis(v, x0[..., None], -1)[..., 0]
            b = np.take_along_axis(v, x1[..., None], -1)[..., 0]
            out.append(a * (1 - f) + b * f)
    return np.stack(out)


# ------------------------------------------------- A: reference forward
def resblock_ref(P, name, x, cin, cout, stride):
    y = make_conv(P, name + '.conv1', cin, cout, 3, stride, 1)(x)
    y = relu(bn(P, name + '.norm1', cout)(y))
    y = make_conv(P, name + '.conv2', cout, cout, 3, 1, 1)(y)
    y = relu(bn(P, name + '.norm2', cout)(y))
    if not (stride == 1 and cin == cout):
        x = make_conv(P, name + '.downsample.0', cin, cout, 1, stride)(x)
        x = bn(P, name + '.downsample.1', cout)(x)
    return relu(x + y)


def fnet_ref(P, x, rec):
    x = relu(bn(P, 'fnet.norm1', 8)(make_conv(P, 'fnet.conv1', 3, 8, 7, 1, 3)(x)))
    cin = 8
    for li, (c, s) in enumerate([(8, 1), (16, 2), (32, 2)], 1):
        x = resblock_ref(P, f'fnet.layer{li}.0', x, cin, c, s)
        x = resblock_ref(P, f'fnet.layer{li}.1', x, c, c, 1)
        cin = c
    return make_conv(P, 'fnet.conv2', 32, 64, 1)(x)


def cnet_ref(P, x):
    x = relu(bn(P, 'cnet.norm1', 24)(make_conv(P, 'cnet.conv1', 3, 24, 7, 1, 3)(x)))
    x = resblock_ref(P, 'cnet.layer1', x, 24, 24, 1)
    x = resblock_ref(P, 'cnet.layer2', x, 24, 32, 2)
    x = resblock_ref(P, 'cnet.layer3', x, 32, 40, 2)
    o08 = [make_conv(P, f'cnet.outputs08.{i}', 40, 40, 3, 1, 1)(x) for i in range(2)]
    y = resblock_ref(P, 'cnet.layer4', x, 40, 48, 2)
    o16 = [make_conv(P, f'cnet.outputs16.{i}', 48, 40, 3, 1, 1)(y) for i in range(2)]
    z = resblock_ref(P, 'cnet.layer5', y, 48, 48, 2)
    o32 = [make_conv(P, f'cnet.outputs32.{i}', 48, 40, 3, 1, 1)(z) for i in range(2)]
    return [o08, o16, o32]


def convgru_ref(P, name, h, cz, cr, cq, xs, hid, inp):
    x = np.concatenate(xs, 0)
    hx = np.concatenate([h, x], 0)
    conv = lambda g: make_conv(P, f'{name}.{g}', hid + inp, hid, 3, 1, 1)
    z = hardsigmoid(conv('convz')(hx) + cz)
    r = hardsigmoid(conv('convr')(hx) + cr)
    q = hardtanh(conv('convq')(np.concatenate([r * h, x], 0)) + cq)
    return (1 - z) * h + z * q


def update_ref(P, net, inp, corr, flow):
    U = 'update_block'
    net = list(net)
    net[2] = convgru_ref(P, U + '.gru32', net[2], *inp[2], [avg_pool3s2(net[1])], 40, 40)
    net[1] = convgru_ref(P, U + '.gru16', net[1], *inp[1],
                         [avg_pool3s2(net[0]), interp_ac(net[2], *net[1].shape[1:])], 40, 80)
    E = U + '.encoder'
    cor = relu(make_conv(P, E + '.convc2', 48, 48, 3, 1, 1)(relu(make_conv(P, E + '.convc1', 18, 48, 1)(corr))))
    flo = relu(make_conv(P, E + '.convf2', 48, 48, 3, 1, 1)(relu(make_conv(P, E + '.convf1', 2, 48, 7, 1, 3)(flow))))
    learned = relu(make_conv(P, E + '.conv', 96, 94, 3, 1, 1)(np.concatenate([cor, flo], 0)))
    motion = np.concatenate([learned, flow], 0)
    net[0] = convgru_ref(P, U + '.gru08', net[0], *inp[0],
                         [motion, interp_ac(net[1], *net[0].shape[1:])], 40, 136)
    F_ = U + '.flow_head'
    delta = make_conv(P, F_ + '.conv2', 96, 2, 3, 1, 1)(relu(make_conv(P, F_ + '.conv1', 40, 96, 3, 1, 1)(net[0])))
    return net, delta


def reference_forward(P, left, right, disp0, iters):
    ctx = cnet_ref(P, left)
    states = [hardtanh(s[0]) for s in ctx]
    cin = [relu(s[1]) for s in ctx]
    cond = [[make_conv(P, f'{n}.{i}', 40, 40, 3, 1, 1)(x) for n in ('z_convs', 'r_convs', 'q_convs')]
            for i, x in enumerate(cin)]
    f1, f2 = fnet_ref(P, left, None), fnet_ref(P, right, None)
    disp = disp0.copy()                 # coords_x - origin_x (late hint, y component 0)
    trace = dict(fmap_L=f1, fmap_R=f2, h08_0=states[0], h16_0=states[1], h32_0=states[2],
                 ctx08=cin[0], ctx16=cin[1], ctx32=cin[2])
    for it in range(iters):
        corr = corr_lookup(f1, f2, disp)
        flow = np.stack([disp, np.zeros_like(disp)])
        states, delta = update_ref(P, states, cond, corr, flow)
        disp = disp + delta[0]          # delta[:, 1] is zeroed
        trace.update({f'it{it}.corr': corr, f'it{it}.h32': states[2], f'it{it}.h16': states[1],
                      f'it{it}.h08': states[0], f'it{it}.disp': disp.copy()})
    return disp, trace


# ------------------------------------------------- B: schedule executor
C = LG.C


def conv_layer_from_spec(P, spec, src_ch, co, k, stride):
    """Per-source folded (dw, db, pw) float weights for one CONV command."""
    seps = spec['seps']
    if len(seps) == 1:
        groups = [list(range(len(src_ch)))]
    else:                               # gate conv + context projection (last source)
        groups = [list(range(len(src_ch) - 1)), [len(src_ch) - 1]]
    layers = []
    for name, g in zip(seps, groups):
        cin = sum(src_ch[i] for i in g)
        pad = k // 2
        layers.append((g, make_conv(P, name, cin, co, k, stride, pad)))
    norm = bn(P, spec['bn'], co) if spec.get('bn') else None
    return layers, norm


def run_schedule(P, prog, left, right, disp0):
    T = {t.base: t for t in prog.tensors.values()}
    A = {}                                # base -> float tensor (C,H,W) with real channels
    A[prog.tensors['left'].base] = left
    A[prog.tensors['right'].base] = right
    dbase = prog.tensors['disparity_q8'].base
    A[dbase] = disp0.copy()
    get = lambda base: A[base]            # KeyError = read of a tensor never written
    trace = {}
    for idx, (w, name) in enumerate(zip(prog.cmds, prog.names)):
        op = w[C['OP']]
        if op == LG.OP_CONV:
            H, W, k, st = w[C['H']], w[C['W']], w[C['K']], w[C['STRIDE']]
            ns, co, fl = w[C['NSRC']], w[C['CO']], w[C['FLAGS']]
            srcs = [get(w[C['SRC0'] + i]) for i in range(ns)]
            for s, b in zip(srcs, w[C['SRC0']:C['SRC0'] + ns]):
                assert s.shape[1:] == (H, W), (name, s.shape, H, W)
                assert T[b].cg == w[C['SRCCG0'] + list(w[C['SRC0']:C['SRC0'] + ns]).index(b)]
            spec = prog.fspecs[idx]
            if spec.get('pool'):
                assert k == 3 and st == 2 and ns == 1
                y = avg_pool3s2(srcs[0])[:co]
            else:
                layers, norm = conv_layer_from_spec(P, spec, [s.shape[0] for s in srcs], co, k, st)
                y = sum(f(np.concatenate([srcs[i] for i in g], 0)) for g, f in layers)
                if norm is not None:
                    y = norm(y)
            act, gru = (fl >> 2) & 3, (fl >> 4) & 3
            if fl & LG.F_RELU_PRE:
                y = relu(y)
            if fl & LG.F_AUX_ADD:
                y = y + get(w[C['AUXA']])
            y = {LG.ACT_NONE: lambda v: v, LG.ACT_RELU: relu, LG.ACT_HSIG: hardsigmoid,
                 LG.ACT_HTANH: hardtanh}[act](y)
            if gru == LG.GRU_R:                       # emits r*h
                y = y * get(w[C['AUXA']])
            elif gru == LG.GRU_Q:                     # emits (1-z)h + zq
                z, h = get(w[C['AUXA']]), get(w[C['AUXB']])
                y = (1 - z) * h + z * y
            dst = T[w[C['DST']]]
            assert y.shape == (dst.ch, dst.h, dst.w), (name, y.shape, (dst.ch, dst.h, dst.w))
            A[dst.base] = y
        elif op == LG.OP_CORR:
            f1, f2 = get(w[C['SRC0']]), get(w[C['SRC0'] + 1])
            disp = get(w[C['AUXA']])
            A[w[C['DST']]] = corr_lookup(f1, f2, disp)
            A[w[C['X0']]] = np.stack([disp, np.zeros_like(disp)])
            trace[name] = A[w[C['DST']]]
        elif op == LG.OP_RESIZE:
            src, dst = get(w[C['SRC0']]), T[w[C['DST']]]
            assert (w[C['X0']], w[C['X1']]) == (dst.h, dst.w)
            A[dst.base] = interp_ac(src, w[C['X0']], w[C['X1']])
        elif op == LG.OP_DISP:
            assert w[C['DST']] == w[C['AUXA']] == dbase
            A[dbase] = get(dbase) + get(w[C['SRC0']])[0]
        else:
            raise ValueError(op)
        it = name.split('.')[0]
        if name.endswith('gru32.q'): trace[f'{it}.h32'] = A[w[C['DST']]].copy()
        if name.endswith('gru16.q'): trace[f'{it}.h16'] = A[w[C['DST']]].copy()
        if name.endswith('gru08.q'): trace[f'{it}.h08'] = A[w[C['DST']]].copy()
        if op == LG.OP_DISP: trace[f'{it}.disp'] = A[dbase].copy()
        for nm in ('fmap_L', 'fmap_R', 'ctx08', 'ctx16', 'ctx32'):
            if name.endswith(nm.replace('fmap_', 'fnet_') + '.conv2') or \
               (nm.startswith('ctx') and name == f'cnet.outputs{nm[3:]}.1'):
                trace[nm] = A[w[C['DST']]].copy()
        for s in ('08', '16', '32'):
            if name == f'cnet.outputs{s}.0':
                trace[f'h{s}_0'] = A[w[C['DST']]].copy()
    return A[dbase], trace


# ------------------------------------------- sensitivity (mutation) tests
def _find(prog, name):
    return prog.names.index(name)


def _mutations():
    def swap_x_order(p):        # gru16 inputs in the wrong order
        for n in ('it0.gru16.z', 'it0.gru16.r'):
            w = p.cmds[_find(p, n)]; w[C['SRC0'] + 1], w[C['SRC0'] + 2] = w[C['SRC0'] + 2], w[C['SRC0'] + 1]

    def drop_relu_pre(p):       # residual branch ReLU missing before the skip add
        p.cmds[_find(p, 'cnet.layer2.conv2')][C['FLAGS']] &= ~LG.F_RELU_PRE

    def stale_h32(p):           # gru16 uses h32 from before this iteration's gru32
        i, j = _find(p, 'it1.interp32'), _find(p, 'it1.gru32.z')
        for L in (p.cmds, p.names): L.insert(j, L.pop(i))
        p.fspecs = {k: v for k, v in p.fspecs.items()}
        spec = [p.fspecs.get(k) for k in range(len(p.cmds) + 1)]
        spec.insert(j, spec.pop(i)); p.fspecs = dict(enumerate(spec))

    def pool_after_update(p):   # gru32 pools the already-updated h16
        i, j = _find(p, 'it0.pool16'), _find(p, 'it0.gru16.q') + 1
        k = _find(p, 'it0.gru32.z')
        # move gru16 block (pool08..gru16.q) before pool16 / gru32
        blk = list(range(_find(p, 'it0.pool08'), j))
        for L in ('cmds', 'names'):
            seq = getattr(p, L); moved = [seq[t] for t in blk]
            rest = [x for t, x in enumerate(seq) if t not in blk]
            setattr(p, L, rest[:i] + moved + rest[i:])
        spec = [p.fspecs.get(t) for t in range(len(p.cmds))]
        moved = [spec[t] for t in blk]; rest = [x for t, x in enumerate(spec) if t not in blk]
        p.fspecs = dict(enumerate(rest[:i] + moved + rest[i:]))

    def swap_zh(p):             # GRU blend with z and h swapped
        w = p.cmds[_find(p, 'it2.gru08.q')]; w[C['AUXA']], w[C['AUXB']] = w[C['AUXB']], w[C['AUXA']]

    def no_ctx(p):              # context projection fed the hidden state instead of ctx
        w = p.cmds[_find(p, 'it0.gru08.r')]; w[C['SRC0'] + 4] = p.tensors['h08'].base

    def head_wrong_input(p):    # flow head reads ctx08 instead of the updated h08
        w = p.cmds[_find(p, 'it1.flow_head.conv1')]; w[C['SRC0']] = p.tensors['ctx08'].base

    return [swap_x_order, drop_relu_pre, stale_h32, pool_after_update, swap_zh, no_ctx, head_wrong_input]


def run_case(a, mutate=None):
    prog = LG.Program(1)
    LG.build(a.height, a.width, a.iters, prog, upsample=False)  # mask head + UPS: checked by tb_ups_golden
    if mutate:
        mutate(prog)
    rng = np.random.default_rng(a.seed)
    loaded = dict(np.load(a.weights)) if a.weights else None
    P = Params(rng, loaded)
    left = rng.uniform(-1, 1, (3, a.height, a.width))
    right = np.roll(left, -5, axis=2) + rng.normal(0, 0.05, left.shape)
    hf, wf = a.height // 4, a.width // 4
    disp0 = rng.uniform(-4, 0, (hf, wf))
    d_ref, tr_ref = reference_forward(P, left, right, disp0, a.iters)
    d_hw, tr_hw = run_schedule(P, prog, left, right, disp0)
    return prog, d_ref, tr_ref, d_hw, tr_hw, disp0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--height', type=int, default=64)
    ap.add_argument('--width', type=int, default=192)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--weights', help='optional .npz of a trained state_dict (PyTorch names)')
    a = ap.parse_args()
    hf, wf = a.height // 4, a.width // 4
    prog, d_ref, tr_ref, d_hw, tr_hw, disp0 = run_case(a)
    print(f'schedule: {len(prog.cmds)} commands, {a.iters} iterations, image {a.height}x{a.width}, '
          f'features {hf}x{wf}')
    worst = 0.0
    for key in tr_ref:
        r, s = tr_ref[key], tr_hw.get(key)
        if s is None:
            print(f'  {key:12s} MISSING in schedule trace'); worst = np.inf; continue
        err = float(np.max(np.abs(r - s))) / (float(np.max(np.abs(r))) + 1e-12)
        worst = max(worst, err)
        print(f'  {key:12s} shape {str(r.shape):16s} max|ref| {np.max(np.abs(r)):9.4f}  rel err {err:.2e}')
    # sanity: the check must be sensitive (non-trivial activations, saturation exercised)
    sat = [np.mean(np.abs(tr_ref[f'it{i}.h08']) >= 1 - 1e-9) for i in range(a.iters)]
    print(f'  disparity change over iterations: {np.abs(d_ref - disp0).mean():.3f} px (mean abs)')
    print(f'  fraction of h08 at hardtanh limits per iteration: {", ".join(f"{s:.2f}" for s in sat)}')
    ok = worst < 1e-9
    print('PASS: schedule == reference forward' if ok else f'FAIL: worst rel err {worst:.3e}')
    print('sensitivity: each deliberate schedule bug must be detected')
    for m in _mutations():
        try:
            _, dr, _, dh, _, _ = run_case(a, m)
            e = float(np.max(np.abs(dr - dh)))
            det = e > 1e-6
            msg = f'final disparity max abs diff {e:.3e} px'
        except (AssertionError, KeyError, ValueError) as ex:
            det, msg = True, f'rejected by executor ({type(ex).__name__})'
        print(f'  {m.__name__:18s} {"detected" if det else "NOT DETECTED"}: {msg}')
        ok &= det
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
