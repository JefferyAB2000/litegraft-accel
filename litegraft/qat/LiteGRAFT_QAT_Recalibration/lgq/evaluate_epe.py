#!/usr/bin/env python3
"""EPE of the FP32 model and of the bit-exact v3.2 integer model, per iteration.

Uses the same scoring as the historical evaluator: valid > 0, finite GT,
|GT| < 192, pixel-weighted over the whole archive.

  python -u LiteGRAFT_QAT_Recalibration/lgq/evaluate_epe.py \
     --checkpoint <v2.pth> --ranges lite_graft_activation_ranges_v2.json \
     --cfg config_dw_pw_osc.yaml --samples heldout_100_pairs_cropped.zip \
     --out int8_eval_v2 [--device cuda]

Writes <out>/summary.json and <out>/per_pair.csv. The integer prediction is
the hardware's Q8 1/4-resolution disparity upsampled on the host with the
hardware-computed (INT8) convex mask.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lgq.common import epe, iter_archive, load_model, to_inputs  # noqa: E402
from lgq.intmodel import IntegerLiteGRAFT  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--ranges', required=True)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--samples', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--model-module', default='core.graft_stereo_dw_pw_v2')
    ap.add_argument('--allow-training-smoke', action='store_true')
    ap.add_argument('--allow-ranges-mismatch', action='store_true',
                    help='ranges were calibrated on another checkpoint (e.g. QAT keeps the original ranges)')
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        ap.error(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)

    ranges = json.loads(Path(a.ranges).read_text())
    ck = sha(a.checkpoint)
    if ranges.get('checkpoint_sha256') != ck and not a.allow_ranges_mismatch:
        raise ValueError('ranges file was calibrated on a different checkpoint '
                         '(use the matching file, or --allow-ranges-mismatch for QAT checkpoints)')
    model = load_model(a.checkpoint, a.cfg, a.model_module, device=a.device)
    q = None
    rows, tot_fp, tot_int, npx = [], [0.0] * a.iters, [0.0] * a.iters, 0
    t0 = time.time()
    for name, t, split in iter_archive(a.samples, a.limit):
        if split == 'training' and not a.allow_training_smoke:
            raise ValueError('training archive: pass --allow-training-smoke (never report it as held-out)')
        img1, img2, hint = to_inputs(t, a.device)
        if q is None:
            H, W = img1.shape[-2:]
            q = IntegerLiteGRAFT(model, ranges, iters=a.iters, mask_every_iter=True, height=H, width=W)
            with torch.no_grad():
                params = q.all_params()
        with torch.no_grad():
            res = q.forward(img1, img2, hint, params=params)
            ip = [p.float().cpu().numpy() for p in q.predictions(res)]
            h2 = torch.cat([hint, torch.zeros_like(hint)], 1)
            _, _, fp, *_ = model(img1, img2, iters=a.iters, flow_hint_ipfilled=h2, late_hint='ipfilled', test_mode=True)
            fp = [p.cpu().numpy() for p in fp]
        if 'flow' not in t:
            raise ValueError(f'{name} has no GT (export with --include-gt)')
        row = dict(sample=name)
        for i in range(a.iters):
            ef, n = epe(fp[i], t['flow'], t['valid'])
            ei, _ = epe(ip[i], t['flow'], t['valid'])
            tot_fp[i] += ef; tot_int[i] += ei
            row[f'fp32_epe_it{i + 1}'] = ef / max(n, 1)
            row[f'int8_epe_it{i + 1}'] = ei / max(n, 1)
        row['valid_pixels'] = n
        npx += n
        rows.append(row)
        print(f"{name}: FP32 {row[f'fp32_epe_it{a.iters}']:.4f}  INT8 {row[f'int8_epe_it{a.iters}']:.4f}", flush=True)
    if not rows:
        raise ValueError('no pairs')
    summary = dict(checkpoint=a.checkpoint, checkpoint_sha256=ck, ranges=a.ranges, samples=a.samples,
                   split=split, pairs=len(rows), valid_pixels=npx,
                   fp32_epe_per_iter=[v / npx for v in tot_fp], int8_epe_per_iter=[v / npx for v in tot_int],
                   int8_vs_fp32_gap=tot_int[-1] / npx - tot_fp[-1] / npx,
                   hardware=q.summary(), seconds=time.time() - t0)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    with open(out / 'per_pair.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(json.dumps({k: summary[k] for k in ('pairs', 'fp32_epe_per_iter', 'int8_epe_per_iter', 'int8_vs_fp32_gap')}, indent=1))


if __name__ == '__main__':
    main()
