# QAT and INT8 calibration

Turns the trained FP32 checkpoint into the INT8 parameter blob (`prm.bin`) the accelerator runs,
and keeps accuracy close to FP32.

| Item | What it is |
|---|---|
| `checkpoint/lite-graft-dw-pw-2levels-radius4-3iter_200k_Steps_11302026_v2.pth` | FP32 LiteGRAFT v2 checkpoint (167K params, hidden 40; sha256 d7a3d764...) |
| `LiteGRAFT_QAT_Recalibration/` and `.zip` | Current flow (same content, unpacked and zipped). Read its `README_START_HERE.md`. |
| `earlier_QAT_packages/` | Nov 2026 integer-QAT packages for the older 406K-param network (Consolidated QAT, Live Integer STE Trainer, KITTI hint geometry fix). They hard-code 64-channel sizes and do not fit the current checkpoint. Kept for reference. |

## Current flow (`LiteGRAFT_QAT_Recalibration/`)
1. `calibrate_ranges.py`: runs FP32 on calibration pairs and records activation ranges.
2. `lgq/intmodel.py`: PyTorch integer model with exactly the HLS arithmetic (bit-exact vs `ref_model.cpp` and HLS C-sim at 32x96, 64x208, 224x784; see `verification/`).
3. `lgq/evaluate_epe.py`: EPE per iteration, FP32 vs INT8.
4. `lgq/train_qat.py`: QAT with an integer forward pass and straight-through gradients (`config_qat_v2.yaml`).
5. `lgq/export_hls.py`: writes `prm.bin` for `lg_accel_top`.
6. `run_calibration_and_int8.sh`: runs steps 1, 3 and 5 end to end (on OSC, GPU).

Result (100 held-out pairs, final iteration): FP32 0.372 px, INT8 PTQ 0.475 px, **INT8 after QAT
0.404 px**. QAT checkpoints and logs: `../results/QAT_and_EPE/LiteGRAFT_v2_QAT_results_20261215.zip`.
