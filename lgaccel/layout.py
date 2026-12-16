"""Activation layouts in the DDR arena.

Normal layout: one 256-bit beat = 2 horizontally adjacent pixels x 16 channels
    beat = base + (y * BW + x // 2) * CG + c // 16,  byte = (x % 2) * 16 + c % 16
P4 layout (<= 8 channels, W % 4 == 0): one beat = 4 pixels x 8 channels
    beat = base + y * (W // 4) + x // 4,           byte = (x % 4) * 8 + c
"""
import numpy as np

cdiv = lambda a, b: -(-a // b)


def beats(h, w, ch, p4=False):
    if p4:
        return h * (w // 4)
    return h * cdiv(w, 2) * cdiv(ch, 16)


def pack(x, p4=False):
    """int8 array (C, H, W) -> uint8 bytes in arena layout."""
    x = np.asarray(x, dtype=np.int8)
    C, H, W = x.shape
    if p4:
        assert C <= 8 and W % 4 == 0
        t = np.zeros((H, W // 4, 4, 8), np.int8)
        t[:, :, :, :C] = x.transpose(1, 2, 0).reshape(H, W // 4, 4, C)
        return t.view(np.uint8).ravel()
    cg, bw = cdiv(C, 16), cdiv(W, 2)
    t = np.zeros((H, bw * 2, cg * 16), np.int8)
    t[:, :W, :C] = x.transpose(1, 2, 0)
    t = t.reshape(H, bw, 2, cg, 16).transpose(0, 1, 3, 2, 4)  # H, BW, CG, px, lane
    return np.ascontiguousarray(t).view(np.uint8).ravel()


def unpack(buf, C, H, W, p4=False):
    """uint8 bytes in arena layout -> int8 array (C, H, W)."""
    b = np.asarray(buf, dtype=np.uint8).view(np.int8)
    if p4:
        t = b[:H * (W // 4) * 32].reshape(H, W // 4, 4, 8)[:, :, :, :C]
        return np.ascontiguousarray(t.reshape(H, W, C).transpose(2, 0, 1))
    cg, bw = cdiv(C, 16), cdiv(W, 2)
    t = b[:H * bw * cg * 32].reshape(H, bw, cg, 2, 16).transpose(0, 1, 3, 2, 4)
    t = t.reshape(H, bw * 2, cg * 16)[:, :W, :C]
    return np.ascontiguousarray(t.transpose(2, 0, 1))
