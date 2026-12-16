#!/usr/bin/env python3
"""Integer-forward / STE QAT fine-tuning of LiteGRAFT v2 for the v3.2 accelerator.

Every step:
  1. INT8 parameters are derived from the LIVE FP32 weights (BN folded,
     per-channel scales, same rules as the HLS exporter);
  2. the forward is the bit-exact v3.2 integer execution (encoders, 3
     iterations x 3 GRU scales, motion encoder, correlation, disparity
     updates, mask head) on integer-valued float64 tensors;
  3. the loss is the original sequence loss on the host-upsampled
     full-resolution predictions of every iteration;
  4. gradients go back through straight-through estimators to every FP32
     weight and bias (feature, context, gates, update block, mask head);
  5. AdamW updates the FP32 weights.

This replaces the old split design (native packed C++ forward + FP32
surrogate backward): the forward IS the hardware arithmetic, so there is no
separate surrogate. Activation ranges and the three shifts stay fixed at the
calibration of the starting checkpoint (written to the run folder).

  python -u LiteGRAFT_QAT_Recalibration/lgq/train_qat.py --cfg LiteGRAFT_QAT_Recalibration/lgq/config_qat_v2.yaml
"""
import argparse
import hashlib
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lgq.common import iter_archive, load_model, to_inputs, epe  # noqa: E402
from lgq.intmodel import IntegerLiteGRAFT  # noqa: E402

SECTIONS = ('general_params', 'training_params', 'validation_params', 'architecture_params', 'augmentation_params')
GROUPS = ('fnet.', 'cnet.', 'z_convs.', 'r_convs.', 'q_convs.', 'update_block.encoder.', 'update_block.gru',
          'update_block.flow_head.', 'update_block.mask.')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sequence_loss(preds, gt, valid, gamma=0.9, max_flow=192):
    mask = (valid > 0) & torch.isfinite(gt) & (gt.abs() < max_flow)
    if not mask.any():
        return None, None
    n = len(preds)
    g = gamma if n == 1 else gamma ** (15 / (n - 1))
    loss = 0
    for i, p in enumerate(preds):
        loss = loss + g ** (n - i - 1) * (p[mask] - gt[mask]).abs().mean()
    return loss, [(p[mask] - gt[mask]).abs().mean().item() for p in preds]


def kitti_loader(cfg_path, batch_size, workers, seed):
    sys.path.insert(0, str(Path.cwd()))
    import core.datasets_v2 as datasets
    raw = yaml.safe_load(Path(cfg_path).read_text())
    flat = {k: v for s in SECTIONS for k, v in (raw.get(s) or {}).items()}
    c = SimpleNamespace(**flat)
    aug = dict(crop_size=c.image_size, min_scale=c.spatial_scale[0], max_scale=c.spatial_scale[1],
               do_flip=bool(getattr(c, 'do_flip', False)), yjitter=not c.noyjitter)
    ds = datasets.KITTI_completion(aug, image_set='training', args=c)
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                                       drop_last=True, generator=g, pin_memory=True)


def archive_loader(path, batch_size):
    pairs = []
    for name, t, split in iter_archive(path):
        if split != 'training':
            raise ValueError(f'{path}: split "{split}" - QAT may only train on training data')
        pairs.append(t)

    def gen():
        while True:
            random.shuffle(pairs)
            for i in range(0, len(pairs) - batch_size + 1, batch_size):
                yield {k: torch.as_tensor(np.concatenate([p[k] for p in pairs[i:i + batch_size]]))
                       for k in ('img1', 'img2', 'flow_hints_ipfilled', 'flow', 'valid')}
    return gen()


def batch_tensors(b, dev):
    t = {k: (v.numpy() if hasattr(v, 'numpy') else v) for k, v in b.items()}
    img1, img2, hint = to_inputs(t, dev)
    gt = torch.as_tensor(t['flow'], device=dev).float()
    valid = torch.as_tensor(t['valid'], device=dev).float()
    if gt.ndim == 3:
        gt = gt[:, None]
    if valid.ndim == 3:
        valid = valid[:, None]
    return img1, img2, hint, gt[:, :1], valid[:, :1]


def probe(q, path, n, dev):
    tot, px = 0.0, 0
    with torch.no_grad():
        params = q.all_params()
        for _, t, split in iter_archive(path, n):
            assert split == 'training'
            img1, img2, hint = to_inputs(t, dev)
            res = q.forward(img1, img2, hint, params=params)
            p = q.predictions(res)[-1].float().cpu().numpy()
            e, k = epe(p, t['flow'], t['valid'])
            tot += e; px += k
    return tot / max(px, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--steps', type=int, help='override config steps')
    a = ap.parse_args()
    C = SimpleNamespace(**yaml.safe_load(Path(a.cfg).read_text()))
    steps = a.steps or C.steps
    out = Path(C.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty; use a new output folder for every run')
    out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / 'train.log')])
    log = logging.info
    random.seed(C.seed); np.random.seed(C.seed); torch.manual_seed(C.seed)
    dev = torch.device(C.device if (C.device != 'cuda' or torch.cuda.is_available()) else 'cpu')

    ranges = json.loads(Path(C.ranges).read_text())
    ck_sha = sha(C.checkpoint)
    if ranges.get('checkpoint_sha256') != ck_sha and not getattr(C, 'allow_ranges_mismatch', False):
        raise ValueError('ranges were not calibrated on this checkpoint (set allow_ranges_mismatch: true '
                         'only when resuming QAT from a QAT checkpoint with its run ranges)')
    model = load_model(C.checkpoint, C.model_cfg, C.model_module, device=dev)
    model.eval()                     # BN running statistics stay frozen (they are folded)
    for p in model.parameters():
        p.requires_grad_(True)
    H, W = C.crop
    q = IntegerLiteGRAFT(model, ranges, iters=C.iterations, mask_every_iter=True, height=H, width=W,
                         corr_shift=getattr(C, 'corr_shift', None), flow_shift=getattr(C, 'flow_shift', None),
                         disp_shift=getattr(C, 'disp_shift', None))
    hw = q.summary()
    log(f'hardware fixed point: {json.dumps(hw)}')
    # the run's own fixed calibration (values unchanged; provenance records the start checkpoint)
    run_ranges = dict(ranges, qat_fixed_ranges=True, calibrated_checkpoint_sha256=ranges.get('checkpoint_sha256'),
                      hardware_shifts=hw)
    meta = dict(start_checkpoint=C.checkpoint, start_sha256=ck_sha, ranges=C.ranges, steps=steps,
                config=vars(C), torch=torch.__version__, device=str(dev))
    (out / 'run_metadata.json').write_text(json.dumps(meta, indent=2, default=str))

    opt = torch.optim.AdamW(model.parameters(), lr=C.learning_rate, weight_decay=C.weight_decay, eps=1e-8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, C.learning_rate, steps + 10, pct_start=0.05,
                                                cycle_momentum=False, anneal_strategy='linear')
    if C.training_source == 'kitti_completion':
        loader = iter(kitti_loader(C.model_cfg, C.batch_size, C.num_workers, C.seed))
        reload = lambda: iter(kitti_loader(C.model_cfg, C.batch_size, C.num_workers, C.seed + 1))
    else:
        loader = archive_loader(C.training_source, C.batch_size)
        reload = None
    wb = None
    if getattr(C, 'wandb_mode', 'disabled') != 'disabled':
        import wandb
        wb = wandb.init(project=C.wandb_project, entity=getattr(C, 'wandb_entity', None), name=C.run_name,
                        mode=C.wandb_mode, config=dict(meta, hardware=hw))
    if getattr(C, 'probe_samples', None):
        e0 = probe(q, C.probe_samples, C.probe_examples, dev)
        log(f'step 0 INT8 probe EPE (training pairs) {e0:.4f}')
    t0 = time.time()
    for step in range(1, steps + 1):
        try:
            b = next(loader)
        except StopIteration:
            loader = reload(); b = next(loader)
        img1, img2, hint, gt, valid = batch_tensors(b, dev)
        opt.zero_grad(set_to_none=True)
        params = q.all_params()
        res = q.forward(img1, img2, hint, params=params)
        preds = [p.float() for p in q.predictions(res)]
        loss, epes = sequence_loss(preds, gt, valid, C.loss_gamma)
        if loss is None:
            log(f'step {step}: batch without valid pixels, skipped'); continue
        loss.backward()
        if step == 1:
            report = {}
            for g in GROUPS:
                ps = [(n, p) for n, p in model.named_parameters() if n.startswith(g)]
                report[g] = sum(int(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
                                for _, p in ps), len(ps)
            log(f'gradient check (tensors with nonzero finite grad / total): {report}')
            dead = [g for g, (k, n) in report.items() if n and k == 0]
            if dead:
                raise RuntimeError(f'no gradient reaches {dead}')
            (out / 'gradient_check.json').write_text(json.dumps(report, indent=2))
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), C.grad_clip)
        if not torch.isfinite(gn):
            raise FloatingPointError(f'non-finite gradient norm at step {step}')
        opt.step(); sched.step()
        if step % C.print_freq == 0 or step == 1:
            rate = (time.time() - t0) / step
            log(f'Step {step}/{steps}: loss {loss.item():.4f}, int8 epe per iter '
                f'{", ".join(f"{e:.4f}" for e in epes)}, grad_norm {gn:.3f}, lr {sched.get_last_lr()[0]:.2e}, '
                f'{rate:.1f}s/step')
            if wb:
                wb.log({'loss': loss.item(), 'int8_epe': epes[-1], 'grad_norm': float(gn),
                        'lr': sched.get_last_lr()[0]}, step=step)
        if step % C.save_freq == 0 or step == steps:
            path = out / f'qat_step{step:06d}.pth'
            torch.save(model.state_dict(), path)
            r = dict(run_ranges, checkpoint_sha256=sha(path))
            (out / f'qat_step{step:06d}_ranges.json').write_text(json.dumps(r, indent=2))
            msg = f'saved {path.name}'
            if getattr(C, 'probe_samples', None):
                pe = probe(q, C.probe_samples, C.probe_examples, dev)
                msg += f'; INT8 probe EPE (training pairs) {pe:.4f}'
                if wb:
                    wb.log({'probe_int8_epe': pe}, step=step)
            log(msg)
    final = out / 'final_qat.pth'
    torch.save(model.state_dict(), final)
    (out / 'final_qat_ranges.json').write_text(json.dumps(dict(run_ranges, checkpoint_sha256=sha(final)), indent=2))
    log(f'done: {final}. Evaluate held-out EPE with evaluate_epe.py --checkpoint {final} '
        f'--ranges {out / "final_qat_ranges.json"}')


if __name__ == '__main__':
    main()
