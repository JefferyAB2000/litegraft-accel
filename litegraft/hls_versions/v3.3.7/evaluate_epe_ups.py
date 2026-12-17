#!/usr/bin/env python3
"""EPE check for the v3.3 integer UPS upsampler.

Runs the bit-exact v3.2 integer model (lgq.intmodel) on the held-out pairs and
scores the final iteration three ways:

  fp32      : the FP32 model
  int_host  : integer network + float convex upsample on the host (the 0.404 number)
  int_ups   : integer network + integer UPS upsampler (what v3.3 hardware outputs),
              for each --exp-bits value

Usage (same arguments as lgq/evaluate_epe.py, plus --qat-dir):

  python -u LiteGRAFT_v3_3_UPS/evaluate_epe_ups.py \
     --qat-dir LiteGRAFT_QAT_Recalibration \
     --checkpoint <qat.pth> --ranges <ranges.json> --cfg <cfg.yaml> \
     --samples heldout_100_pairs_cropped.zip --out ups_eval \
     --allow-ranges-mismatch [--device cuda] [--limit 10]

Writes <out>/summary.json and <out>/per_pair.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lgq_ups.ups_int import ups_int  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--qat-dir', default=str(HERE.parent / 'LiteGRAFT_QAT_Recalibration'))
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--ranges', required=True)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--samples', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--model-module', default='core.graft_stereo_dw_pw_v2')
    ap.add_argument('--exp-bits', default='16,20')
    ap.add_argument('--no-fp32', action='store_true', help='skip the FP32 forward (faster)')
    ap.add_argument('--allow-training-smoke', action='store_true')
    ap.add_argument('--allow-ranges-mismatch', action='store_true')
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.qat_dir).resolve()))
    from lgq.common import epe, iter_archive, load_model, to_inputs
    from lgq.intmodel import IntegerLiteGRAFT

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        ap.error(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    ebits = [int(x) for x in a.exp_bits.split(',')]
    ranges = json.loads(Path(a.ranges).read_text())
    if not a.allow_ranges_mismatch and 'checkpoint_sha256' in ranges:
        import hashlib
        h = hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()
        if h != ranges['checkpoint_sha256']:
            raise ValueError('ranges were calibrated on another checkpoint; pass --allow-ranges-mismatch for QAT')
    model = load_model(a.checkpoint, a.cfg, a.model_module, device=a.device)

    keys = (['fp32'] if not a.no_fp32 else []) + ['int_host'] + [f'int_ups_e{e}' for e in ebits]
    tot = {k: 0.0 for k in keys}
    diff = {f'int_ups_e{e}': [0.0, 0.0] for e in ebits}   # sum |ups - host| px, max
    rows, npx, q, params, split = [], 0, None, None, None
    t0 = time.time()
    for name, t, split in iter_archive(a.samples, a.limit):
        if split == 'training' and not a.allow_training_smoke:
            raise ValueError('training archive: pass --allow-training-smoke (never report it as held-out)')
        if 'flow' not in t:
            raise ValueError(f'{name} has no GT (export with --include-gt)')
        img1, img2, hint = to_inputs(t, a.device)
        if q is None:
            H, W = img1.shape[-2:]
            q = IntegerLiteGRAFT(model, ranges, iters=a.iters, mask_every_iter=False, height=H, width=W)
            with torch.no_grad():
                params = q.all_params()
            mscale = float(q.scale['mask.out_a'])
        with torch.no_grad():
            res = q.forward(img1, img2, hint, params=params)
            d_q8, mk = res['disp'][-1], res['mask'][-1]
            preds = {'int_host': q.upsample(d_q8, mk).float().cpu().numpy()}
            dn = d_q8.round().to(torch.int64).cpu().numpy()
            mn = mk.round().to(torch.int64).cpu().numpy()
            for e in ebits:
                preds[f'int_ups_e{e}'] = ups_int(dn, mn, mscale, e).astype(np.float64) / 16.0
            if not a.no_fp32:
                h2 = torch.cat([hint, torch.zeros_like(hint)], 1)
                _, _, fp, *_ = model(img1, img2, iters=a.iters, flow_hint_ipfilled=h2,
                                     late_hint='ipfilled', test_mode=True)
                preds['fp32'] = fp[-1].cpu().numpy()
        row = dict(sample=name)
        n = 0
        for k in keys:
            s, n = epe(preds[k], t['flow'], t['valid'])
            tot[k] += s
            row[f'{k}_epe'] = s / max(n, 1)
        for k in diff:
            dd = np.abs(preds[k] - preds['int_host'])
            diff[k][0] += float(dd.mean()); diff[k][1] = max(diff[k][1], float(dd.max()))
        row['valid_pixels'] = n
        npx += n
        rows.append(row)
        print(name, '  '.join(f'{k} {row[k + "_epe"]:.4f}' for k in keys), flush=True)
    if not rows:
        raise ValueError('no pairs')
    summary = dict(checkpoint=a.checkpoint, samples=a.samples, split=split, pairs=len(rows), valid_pixels=npx,
                   iters=a.iters, mask_scale=mscale,
                   epe={k: tot[k] / npx for k in keys},
                   ups_vs_host_px={k: dict(mean=v[0] / len(rows), max=v[1]) for k, v in diff.items()},
                   ups_format='in Q8->Q6 int16, exp LUT 2^E, exact round-half-away divide, out Q4 int16',
                   seconds=time.time() - t0)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    with open(out / 'per_pair.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    print(json.dumps({k: summary[k] for k in ('pairs', 'epe', 'ups_vs_host_px')}, indent=1))


if __name__ == '__main__':
    main()
