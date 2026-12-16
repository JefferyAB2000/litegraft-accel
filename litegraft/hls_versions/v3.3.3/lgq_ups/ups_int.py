"""Integer convex 4x upsampler (UPS opcode, LiteGRAFT v3.3): golden model.

This is the exact arithmetic the HLS UPS opcode implements. Inputs are what the
v3.2 engine already holds in DDR after the last iteration:

  d_q8  : int32 [B,h,w]   1/4-resolution disparity, Q8 (px = code / 256)
  mask  : int8  [B,144,h,w] mask head output, channel = tap*16 + dy*4 + dx,
          real logit = code * mask_scale (mask_scale already contains the 0.25)

Steps per output subpixel (tap t = 0..8 row-major 3x3, zero padded):
  d16   = sat16(round_away(d_q8 / 4))                 Q6, int16
  e_t   = EXP[max_t(m) - m_t]                         EXP[k] = round(exp(-k*s) * 2^E), 17-bit
  num   = sum_t e_t * d16_t                           <= 36 bits signed
  den   = sum_t e_t                                   <= 21 bits, >= 2^E
  out   = sat16(round_half_away(num / den))           Q4 full-res disparity

Why it is the convex upsample: float = 4 * sum w_t * d_px = sum w_t * d16 / 16
(d_px = d16 / 64), so the Q4 output code is exactly sum w_t * d16.
"""
import numpy as np

FACTOR = 4
IN_SHIFT = 2          # Q8 -> Q6
OUT_FRAC = 4          # output Q4


def exp_table(mask_scale, exp_bits=16):
    k = np.arange(256, dtype=np.float64)
    return np.floor(np.exp(-k * float(mask_scale)) * (1 << exp_bits) + 0.5).astype(np.int64)


def _round_away_div(num, den):
    mag = (np.abs(num) + den // 2) // den
    return np.where(num < 0, -mag, mag)


def ups_int(d_q8, mask, mask_scale, exp_bits=16):
    """Returns int16 [B,1,4h,4w] Q4 disparity (px = code / 16)."""
    d = np.asarray(d_q8, np.int64)
    m = np.asarray(mask, np.int64)
    B, h, w = d.shape
    assert m.shape == (B, 9 * FACTOR * FACTOR, h, w), m.shape
    half = 1 << (IN_SHIFT - 1)
    d16 = np.where(d >= 0, (d + half) >> IN_SHIFT, -((-d + half) >> IN_SHIFT))
    d16 = np.clip(d16, -32767, 32767)
    p = np.pad(d16, ((0, 0), (1, 1), (1, 1)))
    patches = np.stack([p[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], 1)  # B,9,h,w
    m = m.reshape(B, 9, FACTOR * FACTOR, h, w)
    tab = exp_table(mask_scale, exp_bits)
    e = tab[m.max(1, keepdims=True) - m]                                     # B,9,16,h,w
    num = (e * patches[:, :, None]).sum(1)                                   # B,16,h,w
    den = e.sum(1)
    out = np.clip(_round_away_div(num, den), -32767, 32767).astype(np.int16)
    out = out.reshape(B, FACTOR, FACTOR, h, w).transpose(0, 3, 1, 4, 2).reshape(B, 1, h * FACTOR, w * FACTOR)
    return out


def ups_float(d_q8, mask, mask_scale):
    """Float convex upsample (the model's formula) in px, [B,1,4h,4w]."""
    d = np.asarray(d_q8, np.float64) / 256.0
    B, h, w = d.shape
    p = np.pad(d * FACTOR, ((0, 0), (1, 1), (1, 1)))
    patches = np.stack([p[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], 1)
    m = np.asarray(mask, np.float64).reshape(B, 9, FACTOR * FACTOR, h, w) * float(mask_scale)
    wgt = np.exp(m - m.max(1, keepdims=True)); wgt /= wgt.sum(1, keepdims=True)
    v = (wgt * patches[:, :, None]).sum(1)
    return v.reshape(B, FACTOR, FACTOR, h, w).transpose(0, 3, 1, 4, 2).reshape(B, 1, h * FACTOR, w * FACTOR)


def self_test():
    rng = np.random.default_rng(1)
    B, h, w = 2, 56, 196
    d = rng.integers(-2 * 256, 190 * 256, (B, h, w))
    m = rng.integers(-128, 128, (B, 144, h, w))
    worst = {}
    for s in (0.25 * 8 / 127, 0.25 * 20 / 127, 1 / 16):
        f = ups_float(d, m, s)
        for E in (16, 20):
            q = ups_int(d, m, s, E) / 16.0
            worst[(round(s, 4), E)] = float(np.abs(q - f).max())
    return worst


if __name__ == '__main__':
    for k, v in self_test().items():
        print('scale %.4f exp_bits %d  max |int - float| = %.4f px' % (k[0], k[1], v))
