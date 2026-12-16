#!/usr/bin/env python3
"""Measure FP32 activation ranges for a LiteGRAFT checkpoint (any width).

Writes the same JSON format the packed exporters read
(``litegraft-fp32-activation-ranges-v2``):

    {"format": ..., "checkpoint_sha256": ..., "samples_sha256": ...,
     "split": "training", "percentile": 100.0, "calibration_pairs": N,
     "ranges": {"<module>.output": {"absmax": a, "observed_max": m}, ...,
                "update.input.corr": ..., "update.input.flow": ...,
                "update.output.delta": ...}}

Unlike the historical table, nothing here is tied to the old 64-channel
network: a forward hook is put on every named sub-module of the model your
repository builds, so the 40-channel checkpoint gets its own keys
(e.g. ``cnet.layer1.conv1.pointwise.output`` instead of
``cnet.layer1.0.conv1.pointwise.output``). Recurrent modules are called once
per iteration; the stored value is the maximum over all iterations and pairs.

Run from the 3dmiles-software repository root on OSC, e.g.

    python -u LiteGRAFT_QAT_Recalibration/calibrate_ranges.py \
        --checkpoint checkpoints/<new>/<new>.pth \
        --cfg config_dw_pw_osc.yaml \
        --samples lite_graft_calibration.zip \
        --out lite_graft_activation_ranges_v2.json

``--samples`` is an archive written by export_pairs.py (one 224x784 pair per
NPZ, manifest split must be "training"). If the archive also holds GT
(``flow``/``valid``) the script prints FP32 EPE per pair as a sanity check that
the checkpoint loaded into the right architecture.
"""
import argparse
import hashlib
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SECTIONS = ("general_params", "training_params", "validation_params",
            "architecture_params", "augmentation_params")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(module_name, class_name, cfg_path):
    import yaml
    sys.path.insert(0, str(Path.cwd()))
    cls = getattr(importlib.import_module(module_name), class_name)
    if hasattr(cls, "from_yaml"):
        return cls.from_yaml(cfg_path)
    config = yaml.safe_load(Path(cfg_path).read_text())
    flat = {k: v for s in SECTIONS for k, v in (config.get(s) or {}).items()}
    if not flat:                      # flat YAML without sections
        flat = dict(config)
    return cls(SimpleNamespace(**flat))


def load_state(path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model", "model_state_dict"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state


class RangeRecorder:
    """Keeps max |x| (and optional per-call percentile) per key."""

    def __init__(self, percentile, max_elems=2_000_000, seed=0):
        self.percentile = percentile
        self.max_elems = max_elems
        self.observed = {}
        self.clipped = {}
        self.gen = None
        self.seed = seed

    def add(self, key, x):
        import torch
        if not torch.is_tensor(x) or not x.is_floating_point() or x.numel() == 0:
            return
        a = x.detach().abs().float().flatten()
        m = float(a.max())
        if not np.isfinite(m):
            raise FloatingPointError(f"Non-finite activation at {key}")
        self.observed[key] = max(self.observed.get(key, 0.0), m)
        if self.percentile < 100.0:
            if a.numel() > self.max_elems:
                if self.gen is None or self.gen.device != a.device:
                    self.gen = torch.Generator(device=a.device).manual_seed(self.seed)
                idx = torch.randint(a.numel(), (self.max_elems,), generator=self.gen, device=a.device)
                a = a[idx]
            q = float(torch.quantile(a, self.percentile / 100.0))
            self.clipped[key] = max(self.clipped.get(key, 0.0), q)

    def table(self):
        out = {}
        for k in sorted(self.observed):
            absmax = self.clipped.get(k, self.observed[k]) if self.percentile < 100 else self.observed[k]
            out[k] = {"absmax": absmax, "observed_max": self.observed[k]}
        return out


def first_tensor(out):
    import torch
    if torch.is_tensor(out):
        return out
    return None


def attach(model, rec):
    handles = []
    for name, mod in model.named_modules():
        if not name:
            continue

        def hook(_m, _inp, out, key=name + ".output"):
            t = first_tensor(out)
            if t is not None:
                rec.add(key, t)
        handles.append(mod.register_forward_hook(hook))

    ub = getattr(model, "update_block", None)
    if ub is None:
        raise AttributeError("Model has no update_block; cannot record update.* ranges")

    def pre(_m, args, kwargs):
        corr = kwargs.get("corr", args[2] if len(args) > 2 else None)
        flow = kwargs.get("flow", args[3] if len(args) > 3 else None)
        if corr is not None:
            rec.add("update.input.corr", corr)
        if flow is not None:
            rec.add("update.input.flow", flow)

    def post(_m, _args, _kwargs, out):
        if isinstance(out, (tuple, list)) and len(out) == 3:
            rec.add("update.output.delta", out[2])
    handles.append(ub.register_forward_pre_hook(pre, with_kwargs=True))
    handles.append(ub.register_forward_hook(post, with_kwargs=True))
    return handles


def score(pred, gt, valid):
    gt, valid = np.asarray(gt), np.asarray(valid)
    if gt.ndim == 4:
        gt = gt[:, 0]
    if valid.ndim == 4:
        valid = valid[:, 0]
    sel = (valid > 0) & np.isfinite(gt) & (np.abs(gt) < 192)
    if not sel.any():
        return None, 0
    return float(np.abs(pred[sel] - gt[sel]).sum(dtype=np.float64)), int(sel.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cfg", type=Path, required=True, help="model YAML used to train this checkpoint")
    p.add_argument("--samples", type=Path, required=True, help="training-split archive from export_pairs.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-module", default="core.graft_stereo_dw_pw_v2")
    p.add_argument("--model-class", default="GRAFTStereoSimple")
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--percentile", type=float, default=100.0,
                   help="100 = plain absmax (what the historical exporter used)")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cpu")
    p.add_argument("--allow-nontraining", action="store_true",
                   help="only for debugging; never calibrate on held-out data")
    a = p.parse_args()
    if a.out.exists():
        p.error(f"{a.out} exists; refusing to overwrite a calibration file")
    if not 0 < a.percentile <= 100:
        p.error("--percentile must be in (0, 100]")

    import torch
    torch.manual_seed(0)
    model = build_model(a.model_module, a.model_class, a.cfg)
    state = load_state(a.checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError("Checkpoint does not fit the model built from --cfg/--model-*:\n"
                           f"  missing: {missing[:8]}{'...' if len(missing) > 8 else ''}\n"
                           f"  unexpected: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
    model = model.eval().to(a.device)
    n_params = sum(v.numel() for v in model.parameters())
    print(f"Loaded {a.checkpoint.name}: {n_params} parameters, strict match", flush=True)

    rec = RangeRecorder(a.percentile)
    attach(model, rec)

    pairs, tot_err, tot_pix = 0, 0.0, 0
    with zipfile.ZipFile(a.samples) as z:
        meta = json.loads(z.read("manifest.json"))
        split = meta.get("metadata", {}).get("split", "unspecified")
        if split != "training" and not a.allow_nontraining:
            raise ValueError(f"Archive split is '{split}'; calibrate on TRAINING pairs only")
        names = sorted(n for n in z.namelist() if n.endswith(".npz"))[:a.limit]
        for name in names:
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as t:
                left, right, hint = (torch.as_tensor(t[k], device=a.device).float()
                                     for k in ("img1", "img2", "flow_hints_ipfilled"))
                if hint.ndim == 3:
                    hint = hint[:, None]
                if hint.shape[1] == 1:
                    hint = torch.cat((hint, torch.zeros_like(hint)), dim=1)
                with torch.inference_mode():
                    _, _, preds, *_ = model(left, right, iters=a.iters, flow_hint_ipfilled=hint,
                                            late_hint="ipfilled", test_mode=True)
                msg = f"{name}: recorded"
                if "flow" in t and "valid" in t:
                    err, pix = score(preds[-1].cpu().numpy()[:, 0], t["flow"], t["valid"])
                    if pix:
                        tot_err += err
                        tot_pix += pix
                        msg += f", FP32 EPE iter{a.iters} = {err / pix:.4f}"
                print(msg, flush=True)
                pairs += 1
    if not pairs:
        raise ValueError("No pairs in archive")
    for key in ("update.input.corr", "update.input.flow", "update.output.delta"):
        if key not in rec.observed:
            raise RuntimeError(f"{key} was never recorded; check update_block call signature")

    table = rec.table()
    doc = {
        "format": "litegraft-fp32-activation-ranges-v2",
        "checkpoint_sha256": digest(a.checkpoint),
        "samples_sha256": digest(a.samples),
        "split": split,
        "percentile": a.percentile,
        "calibration_pairs": pairs,
        "iterations": a.iters,
        "model": f"{a.model_module}.{a.model_class}",
        "model_parameters": n_params,
        "ranges": table,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(table)} ranges from {pairs} pairs to {a.out}")
    if tot_pix:
        print(f"Pixel-weighted FP32 EPE on these TRAINING pairs: {tot_err / tot_pix:.4f} (sanity check only)")
    for k in ("update.input.corr", "update.input.flow", "update.output.delta"):
        print(f"  {k:24s} absmax {table[k]['absmax']:.4f}")


if __name__ == "__main__":
    main()
