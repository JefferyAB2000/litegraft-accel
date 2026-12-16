"""Shared helpers: model loading and sample archives (export_pairs.py format)."""
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_model(checkpoint, cfg, module='core.graft_stereo_dw_pw_v2', cls='GRAFTStereoSimple', device='cpu'):
    sys.path.insert(0, str(Path.cwd()))
    C = getattr(importlib.import_module(module), cls)
    model = C.from_yaml(cfg)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for key in ('state_dict', 'model', 'model_state_dict'):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def iter_archive(path, limit=None):
    """Yield (name, dict of numpy arrays, split) for each pair."""
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read('manifest.json'))
        split = meta.get('metadata', {}).get('split', 'unspecified')
        names = sorted(n for n in z.namelist() if n.endswith('.npz'))[:limit]
        for n in names:
            with np.load(io.BytesIO(z.read(n)), allow_pickle=False) as t:
                yield n, {k: t[k] for k in t.files}, split


def to_inputs(t, device='cpu'):
    img1, img2, hint = (torch.as_tensor(t[k], device=device).float() for k in ('img1', 'img2', 'flow_hints_ipfilled'))
    if hint.ndim == 3:
        hint = hint[:, None]
    return img1, img2, hint[:, :1]


def load_pair(samples, h, w):
    """First pair of an archive, centre-cropped to h x w; synthetic if no archive."""
    if samples:
        _, t, _ = next(iter_archive(samples, 1))
        img1, img2, hint = to_inputs(t)
        H, W = img1.shape[-2:]
        y0, x0 = (H - h) // 2, (W - w) // 2
        c = lambda x: x[..., y0:y0 + h, x0:x0 + w].contiguous()
        return c(img1), c(img2), c(hint)
    g = torch.Generator().manual_seed(0)
    img1 = torch.randint(0, 256, (1, 3, h, w), generator=g).float()
    img1 = F.avg_pool2d(F.pad(img1, (1, 1, 1, 1), mode='replicate'), 3, 1)
    img2 = torch.roll(img1, -6, 3)
    hint = -6 + torch.rand((1, 1, h, w), generator=g)
    return img1, img2, hint


def epe(pred, gt, valid):
    """Pixel-weighted EPE terms as in the historical evaluator."""
    gt = np.asarray(gt); valid = np.asarray(valid)
    if gt.ndim == 4:
        gt = gt[:, 0]
    if valid.ndim == 4:
        valid = valid[:, 0]
    pred = np.asarray(pred)
    if pred.ndim == 4:
        pred = pred[:, 0]
    sel = (valid > 0) & np.isfinite(gt) & (np.abs(gt) < 192)
    if not sel.any():
        return 0.0, 0
    return float(np.abs(pred[sel] - gt[sel]).sum(dtype=np.float64)), int(sel.sum())
