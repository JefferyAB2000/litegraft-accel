"""Differentiable row-wise correlation with border-clamped 1D sampling."""
import math
import torch
from torch.nn import functional as F


class CorrBlock1D:
    def __init__(self, fmap1, fmap2, num_levels=2, radius=4,
                 normalize=False, hint=None, valid_hint=None):
        if hint is not None:
            raise ValueError('Guidance enters through coordinates, not the cost volume.')
        if fmap1.shape != fmap2.shape:
            raise ValueError('The stereo features must have matching shapes.')
        b, c, h, w = fmap1.shape
        if w < 2 ** (num_levels - 1):
            raise ValueError('Feature width is too small for this correlation pyramid.')
        self.shape = (b, h, w)
        self.radius = radius
        corr = torch.einsum('bchw,bchy->bhwy', fmap1, fmap2)
        if normalize:
            corr = corr / math.sqrt(c)
        corr = corr.reshape(b * h * w, 1, 1, w)
        self.pyramid = [corr]
        for _ in range(1, num_levels):
            corr = F.avg_pool2d(corr, (1, 2), stride=(1, 2))
            self.pyramid.append(corr)

    def __call__(self, coords):
        b, h, w = self.shape
        if tuple(coords.shape) != (b, 2, h, w):
            raise ValueError(f'Expected coordinates {(b, 2, h, w)}, got {tuple(coords.shape)}')
        center = coords[:, 0].reshape(-1, 1, 1)
        offsets = torch.arange(-self.radius, self.radius + 1,
                               device=coords.device, dtype=coords.dtype).view(1, 1, -1)
        result = []
        for level, volume in enumerate(self.pyramid):
            x = center / (2 ** level) + offsets
            width = volume.shape[-1]
            xn = 2 * x / (width - 1) - 1 if width > 1 else x * 0
            grid = torch.stack([xn, torch.zeros_like(xn)], dim=-1)
            samples = F.grid_sample(volume, grid, mode='bilinear',
                                    padding_mode='border', align_corners=True)
            result.append(samples.reshape(b, h, w, -1))
        return torch.cat(result, dim=-1).permute(0, 3, 1, 2).contiguous()
