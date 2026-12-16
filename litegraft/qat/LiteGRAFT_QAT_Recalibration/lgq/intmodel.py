"""PyTorch integer model of the v3.2 lg_accel commands, driven by a live
LiteGRAFT v2 model and an activation-range table.

Forward: bit-exact with hls_v32/tb/ref_model.cpp (and therefore with the
HLS engine, which tb_full checks against ref_model). All integer arithmetic
is done on integer-valued float64 tensors: every product and sum stays below
2**53, so CPU and CUDA give identical codes regardless of summation order.

Backward: straight-through estimators. floor/round pass the gradient through,
saturation passes it inside the range only, the hard-sigmoid LUT uses the
hard-sigmoid slope, and INT8 weight codes pass their gradient to the live
FP32 weights (per-channel scales are treated as constants for each step).
This makes the same code the EPE simulator (no_grad) and the QAT forward.

Quantisation rules (one place, used for training and for HLS export):
  activations   int8, per-tensor scale absmax/127 from the calibration file
                (hidden states and gate pre-activations are fixed at 1/16 by
                the hardware LUTs; z/r gates are 0..127 = 0..1)
  DW stage      int8 per-channel weights, per-channel M (int16) + bias
                (int32), shared shift in {8,16,24}, output int8 at the
                calibrated depthwise scale
  PW stage      input-scale-folded int8 weights per output channel, BN
                folded, M (int16) + bias (int32), shift in {8,16,24}
  correlation   int8 features, exact dot products, Q9 interpolation,
                output >> corr_shift
  disparity     int32 Q8 at 1/4 resolution, delta << disp_shift
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .program_v2 import ACT_HSIG, ACT_HTANH, ACT_NONE, ACT_RELU, GRU_NONE, GRU_Q, GRU_R, build

HS = torch.tensor([
    0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20,
    21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41,
    42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62,
    64, 65, 66, 67, 69, 70, 71, 73, 74, 75, 77, 78, 79, 81, 82, 83,
    85, 86, 87, 89, 90, 91, 93, 94, 95, 97, 98, 99, 101, 102, 103, 105,
    106, 107, 108, 110, 111, 112, 114, 115, 116, 118, 119, 120, 122, 123, 124, 126,
    127], dtype=torch.float64)
SHIFTS = (24, 16, 8)
STATE_SCALE = 1.0 / 16           # hard-tanh range +-16 codes
IMG_SCALE = 1.0 / 127
DT = torch.float64


# ----------------------------------------------------------- STE primitives
def ste(x, exact):
    return x + (exact - x).detach()


def floor_ste(x):
    return ste(x, torch.floor(x))


def round_away(x):
    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


def round_ste(x):
    return ste(x, round_away(x))


def sat(x, lim):
    return torch.clamp(x, -lim, lim)


def asr(v, s):
    return floor_ste(v / float(1 << s))


def rdiv127(n):
    exact = torch.sign(n) * torch.floor((2 * torch.abs(n) + 127) / 254)
    return ste(n / 127.0, exact)


def rpow2(v, s):
    exact = torch.sign(v) * torch.floor((torch.abs(v) + float(1 << (s - 1))) / float(1 << s))
    return ste(v / float(1 << s), exact)


def hsig(v):
    c = torch.clamp(v, -48, 48)
    smooth = (c + 48) * (127.0 / 96.0)
    lut = HS.to(v.device)[(c.detach() + 48).long()]
    return ste(smooth, lut)


def pick_shift(maxval):
    for s in SHIFTS:
        if maxval * (1 << s) <= 32767:
            return s
    raise ValueError(f'multiplier ratio {maxval:.3g} too large for a 16-bit M even at shift 8')


# ------------------------------------------------------------- the model
class IntegerLiteGRAFT:
    """Integer v3.2 execution of a live GRAFTStereoSimple (v2) model."""

    def __init__(self, model, ranges, iters=3, corr_shift=None, flow_shift=None, disp_shift=None,
                 mask_every_iter=False, height=224, width=784):
        self.model = model
        self.r = ranges['ranges'] if 'ranges' in ranges else ranges
        self.iters = iters
        self.mods = dict(model.named_modules())
        s_f = self.amax('fnet.conv2') / 127
        self.s_f = s_f
        # correlation: int8 = dot * 256 >> cs, float = dot * s_f^2
        need = self.amax('update.input.corr', raw=True) / 127 * 256 / (s_f * s_f)
        self.corr_shift = corr_shift if corr_shift is not None else max(0, math.ceil(math.log2(need)))
        self.flow_shift = flow_shift if flow_shift is not None else self._pow2_shift('update.input.flow')
        self.disp_shift = disp_shift if disp_shift is not None else self._pow2_shift('update.output.delta')
        self.mask_every_iter = mask_every_iter
        self.graph = build(height, width, iters, self.corr_shift, self.flow_shift, self.disp_shift,
                           mask_head=True, mask_every_iter=mask_every_iter)
        self._scales()

    # ---------------------------------------------------------- scales
    def amax(self, key, raw=False):
        k = key if raw else key + '.output'
        if k not in self.r:
            raise KeyError(f'calibration file has no range for {k}')
        return max(float(self.r[k]['absmax']), 1e-8)

    def _pow2_shift(self, key):
        # value * 256 >> s must fit int8  ->  2^s >= absmax*256/127
        return max(0, math.ceil(math.log2(self.amax(key, raw=True) * 256 / 127)))

    def _scales(self):
        G, s = self.graph, {}
        s['left'] = s['right'] = IMG_SCALE
        s['corr18'] = (1 << self.corr_shift) * self.s_f ** 2 / 256
        s['flow2'] = (1 << self.flow_shift) / 256
        self.ep_scale = {}
        for c in G.cmds:
            if c.op == 'resize':
                s[c.dst] = s[c.srcs[0]]
            if c.op != 'conv':
                continue
            if c.pool:
                s[c.dst] = s[c.srcs[0]]
                continue
            if c.act in (ACT_HSIG, ACT_HTANH):
                ep = STATE_SCALE
                out = STATE_SCALE if c.act == ACT_HTANH or c.gru == GRU_R else 1.0 / 127
            elif c.out_key == '@delta':
                ep = out = (1 << self.disp_shift) / 256
            elif c.out_key == '@mask':
                ep = out = 0.25 * self.amax('update_block.mask.2') / 127
            else:
                ep = out = self.amax(c.out_key) / 127
            self.ep_scale[c.name] = ep
            s.setdefault(c.dst, out)
        self.scale = s

    # --------------------------------------------------- live parameters
    def _bn_fold(self, w, b, bn):
        m = self.mods[bn]
        g = m.weight.to(DT) / torch.sqrt(m.running_var.to(DT) + m.eps)
        return w * g[:, None], (b - m.running_mean.to(DT)) * g + m.bias.to(DT)

    def conv_params(self, c):
        """Integer parameters of one CONV command (differentiable w.r.t. the live model)."""
        G = self.graph
        srcs = [G.tensors[n] for n in c.srcs]
        if c.pool:
            CI = sum(t.ch for t in srcs)
            dev = next(self.model.parameters()).device
            one = torch.ones(CI, 1, 3, 3, dtype=DT, device=dev)
            return dict(dw_w=one, dw_M=torch.full((CI,), 7282., dtype=DT, device=dev),
                        dw_B=torch.full((CI,), 32768., dtype=DT, device=dev), dws=16,
                        pw_w=torch.eye(c.co, CI, dtype=DT, device=dev),
                        ep_M=torch.full((c.co,), 256., dtype=DT, device=dev),
                        ep_B=torch.full((c.co,), 128., dtype=DT, device=dev), ep=8, auxmult=256)
        sx = torch.cat([torch.full((t.ch,), self.scale[t.name], dtype=DT) for t in srcs])
        dw_w, dw_M_real, dw_B_real, pw_cols, s_d, biases = [], [], [], [], [], []
        start = 0
        for mod_name, nsrc in c.seps:
            m = self.mods[mod_name]
            nch = sum(t.ch for t in srcs[start:start + nsrc])
            sxi = sx[sum(t.ch for t in srcs[:start]):][:nch].to(m.weight.device if hasattr(m, 'weight') else 'cpu')
            start += nsrc
            if c.k == 1:
                pw = m.weight.to(DT).flatten(1)
                pb = m.bias.to(DT) if m.bias is not None else torch.zeros(pw.shape[0], dtype=DT, device=pw.device)
                assert pw.shape[1] == nch, (c.name, mod_name, pw.shape, nch)
                s_d.append(sxi.to(pw.device))
            else:
                dw, pwm = m.depthwise, m.pointwise
                assert dw.weight.shape[0] == nch, (c.name, mod_name, dw.weight.shape, nch)
                wd = dw.weight.to(DT).flatten(1)                       # [C, k*k]
                bd = dw.bias.to(DT) if dw.bias is not None else torch.zeros(nch, dtype=DT, device=wd.device)
                sdo = self.amax(mod_name + '.depthwise') / 127
                swd = (wd.detach().abs().amax(1) / 127).clamp_min(1e-12)
                wq = sat(round_ste(wd / swd[:, None]), 127)
                dw_w.append(wq)
                dw_M_real.append(sxi.to(wd.device) * swd / sdo)
                dw_B_real.append(bd / sdo)
                s_d.append(torch.full((nch,), sdo, dtype=DT, device=wd.device))
                pw = pwm.weight.to(DT).flatten(1)
                pb = pwm.bias.to(DT) if pwm.bias is not None else torch.zeros(pw.shape[0], dtype=DT, device=pw.device)
            pw_cols.append(pw)
            biases.append(pb)
        W = torch.cat(pw_cols, 1)
        b = sum(biases)
        if c.bn:
            W, b = self._bn_fold(W, b, c.bn)
        if c.out_key == '@mask':
            W, b = 0.25 * W, 0.25 * b
        if c.out_slice:
            W, b = W[c.out_slice[0]:c.out_slice[1]], b[c.out_slice[0]:c.out_slice[1]]
        assert W.shape[0] == c.co, (c.name, W.shape)
        sd = torch.cat(s_d)
        s_ep = self.ep_scale[c.name]
        eff = W * sd[None, :]
        sq = (eff.detach().abs().amax(1) / 127).clamp_min(1e-12)
        pw_w = sat(round_ste(eff / sq[:, None]), 127)
        ratio = (sq / s_ep).detach()
        ep = pick_shift(float(ratio.max()))
        ep_M = torch.round(ratio * (1 << ep))
        ep_B = round_ste(b / s_ep * (1 << ep)) + (1 << (ep - 1))
        out = dict(pw_w=pw_w, ep_M=ep_M, ep_B=ep_B, ep=ep)
        if c.k != 1:
            dmr = torch.cat(dw_M_real).detach()
            dws = pick_shift(float(dmr.max()))
            out.update(dw_w=torch.cat(dw_w), dw_M=torch.round(dmr * (1 << dws)),
                       dw_B=round_ste(torch.cat(dw_B_real) * (1 << dws)) + (1 << (dws - 1)), dws=dws)
        if c.aux is not None and c.gru == GRU_NONE:
            out['auxmult'] = int(round(256 * self.scale[c.aux] / s_ep))
        return out

    def all_params(self):
        return {c.name: self.conv_params(c) for c in self.graph.cmds if c.op == 'conv'}

    # -------------------------------------------------------- execution
    @staticmethod
    def _conv(c, p, x, aux, auxb):
        if c.k == 1:
            d = x[..., ::c.stride, ::c.stride]
        else:
            ci = x.shape[1]
            w = p['dw_w'].reshape(ci, 1, c.k, c.k)
            acc = F.conv2d(x, w, stride=c.stride, padding=c.k // 2, groups=ci)
            d = sat(asr(acc * p['dw_M'][None, :, None, None] + p['dw_B'][None, :, None, None], p['dws']), 127)
        acc = F.conv2d(d, p['pw_w'][:, :, None, None])
        v = sat(asr(acc * p['ep_M'][None, :, None, None] + p['ep_B'][None, :, None, None], p['ep']), 32767)
        if c.relu_pre:
            v = F.relu(v)
        if aux is not None and c.gru == GRU_NONE:
            v = v + asr(aux * p['auxmult'] + 128, 8)
        if c.act == ACT_RELU:
            v = F.relu(v)
        elif c.act == ACT_HSIG:
            v = hsig(v)
        elif c.act == ACT_HTANH:
            v = torch.clamp(v, -16, 16)
        if c.gru == GRU_R:
            v = rdiv127(v * aux)
        elif c.gru == GRU_Q:
            v = rdiv127(127 * auxb + aux * (v - auxb))
        return sat(v, 127)

    def _corr(self, fl, fr, disp, cs):
        """fl, fr [B,64,H,W] int; disp [B,H,W] int Q8 -> [B,18,H,W] int8."""
        B, _, H, W = fl.shape
        V0 = torch.einsum('bcyx,bcyj->byxj', fl, fr)                    # exact (< 2^21)
        V1 = V0[..., 0::2] + V0[..., 1::2]
        xs = torch.arange(W, device=fl.device, dtype=DT).view(1, 1, W)
        center = xs * 256 + disp.detach()
        outs = []
        for level, (V, limit, mul, sh) in enumerate(((V0, W - 1, 2, 1), (V1, W // 2 - 1, 1, 2))):
            for t in range(9):
                pos = center * mul + 512 * (t - 4)
                lo = torch.floor(pos / 512)
                frac = pos - lo * 512
                frac = torch.where(lo < 0, torch.zeros_like(frac), frac)
                lo = lo.clamp_min(0)
                frac = torch.where(lo >= limit, torch.zeros_like(frac), frac)
                lo = lo.clamp_max(limit)
                hi = (lo + 1).clamp_max(limit)
                a = torch.gather(V, 3, lo.long().unsqueeze(-1)).squeeze(-1)
                b = torch.gather(V, 3, hi.long().unsqueeze(-1)).squeeze(-1)
                v = rpow2(a * (512 - frac) + b * frac, sh)
                outs.append(sat(asr(v, cs), 127))
        return torch.stack(outs, 1)

    @staticmethod
    def _resize(x, oh, ow):
        B, C, ih, iw = x.shape

        def axis(o, i):
            q = [(k * (i - 1) * 256) // (o - 1) if o > 1 else 0 for k in range(o)]
            i0 = [v >> 8 for v in q]
            f = [v & 255 for v in q]
            i1 = [min(v + 1, i - 1) for v in i0]
            return i0, i1, torch.tensor(f, dtype=DT, device=x.device)
        y0, y1, yf = axis(oh, ih)
        x0, x1, xf = axis(ow, iw)
        yf = yf.view(1, 1, oh, 1)
        xf = xf.view(1, 1, 1, ow)
        g = lambda ys, xs_: x[:, :, ys][:, :, :, xs_]
        s = (g(y0, x0) * (256 - yf) * (256 - xf) + g(y0, x1) * (256 - yf) * xf +
             g(y1, x0) * yf * (256 - xf) + g(y1, x1) * yf * xf)
        return sat(floor_ste((s + 32768) / 65536), 127)

    def quantize_inputs(self, img1, img2, hint):
        """RGB 0..255 [B,3,H,W] and prefilled hint [B,1|2,H,W] -> int8 images, Q8 disparity."""
        q = lambda im: sat(round_away((2 * (im.to(DT) / 255.0) - 1) * 127), 127)
        H, W = img1.shape[-2:]
        h = F.interpolate(hint[:, :1].to(DT), size=(H // 4, W // 4), mode='nearest') / 4
        d0 = round_away(h[:, 0] * 256)
        return q(img1), q(img2), d0

    def forward(self, img1, img2, hint, params=None, keep=False):
        """Returns dict(disp=[per-iteration Q8 [B,h,w]], mask=[...], tensors=... if keep)."""
        params = params if params is not None else self.all_params()
        G = self.graph
        L, R, d = self.quantize_inputs(img1, img2, hint)
        dev = L.device
        T = {'left': L, 'right': R}
        disps, masks = [], []
        d = d.to(dev)
        for c in G.cmds:
            if c.op == 'conv':
                x = torch.cat([T[n] for n in c.srcs], 1)
                aux = T[c.aux] if c.aux else None
                auxb = T[c.auxb] if c.auxb else None
                T[c.dst] = self._conv(c, params[c.name], x, aux, auxb)
                if c.name.endswith('mask.2b'):
                    masks.append(torch.cat([T['mask.out_a'], T['mask.out_b']], 1))
            elif c.op == 'corr':
                d = d.detach()                    # coords.detach() in the FP32 model
                T[c.dst] = self._corr(T[c.srcs[0]], T[c.srcs[1]], d, c.extra['corr_shift'])
                fl = sat(floor_ste(d / float(1 << c.extra['flow_shift'])), 127)
                T[c.extra['flow']] = torch.stack([fl, torch.zeros_like(fl)], 1)
            elif c.op == 'resize':
                dst = G.tensors[c.dst]
                T[c.dst] = self._resize(T[c.srcs[0]], dst.h, dst.w)
            elif c.op == 'disp':
                d = torch.clamp(d + T[c.srcs[0]][:, 0] * float(1 << c.extra['shift']),
                                -2147483647, 2147483647)
                disps.append(d)
        out = dict(disp=disps, mask=masks)
        if keep:
            out['tensors'] = T
        return out

    # ------------------------------------------------------- host side
    def upsample(self, d_q8, mask_int):
        """Convex 4x upsampling on the host (float), same formula as the model."""
        flow = torch.stack([d_q8 / 256.0, torch.zeros_like(d_q8)], 1)
        mask = mask_int * self.scale['mask.out_a']
        return self.model.upsample_flow(flow.to(mask.dtype), mask)[:, :1]

    def predictions(self, out):
        """Full-resolution disparity per iteration that has a mask."""
        n = len(out['mask'])
        return [self.upsample(d, m) for d, m in zip(out['disp'][-n:], out['mask'])]

    def summary(self):
        return dict(corr_shift=self.corr_shift, flow_shift=self.flow_shift, disp_shift=self.disp_shift,
                    feature_scale=self.s_f, corr_scale=self.scale['corr18'],
                    flow_scale_px=self.scale['flow2'], delta_scale_px=(1 << self.disp_shift) / 256,
                    mask_scale=self.scale['mask.out_a'])
