# LiteGRAFT v2 (0.17M) — INT8 calibration, hardware EPE and QAT for the v3.2 accelerator

## 1. What happened before (recovered from your Nov 18–19 zips)

| Package | What it did |
|---|---|
| Integer_Reference_QAT_Phase1 | INT8 rounding/requant ops, `export_quant_candidate.py`, historical packed C++ reference (old 64-ch model) |
| Phase3_Bridge (+1, identical) | 38 golden integer traces, forward-exact / FP32-backward bridge |
| Phase4 | repack INT8 weights from the live checkpoint each step (`refresh_integer_candidate.py`) |
| Phase5_Recurrent (+1) + CUDA_Forward_Fix | 29-stage integer Update STE; CUDA FP32 conv gave off-by-one codes → CPU float64 fix |
| Phase6_Live_Update | FP32 ↔ packed Update weight mapping (34 tensors) |
| Phase7_Integration + State_Gradient_Fix | 3-iteration state carry + gradient check |
| QAT_Pilot_Training (+1) → Consolidated_QAT | FP32-surrogate-backward training (your 0.50398 bar) |
| Live_Integer_STE_Trainer + KITTI_Hint_Geometry_Fix (1–4 identical) | integer-recurrent STE trainer, `mode: integer_ste` (your 0.48647 bar); hint fix = latest |

Calibration then was `lite_graft_activation_ranges.json` (absmax per layer on 8 training pairs,
hash-locked to the checkpoint) + a lookup-shift sweep that picked shift 4. The script that wrote
the ranges file was not in the zips.

**Why none of it runs on the new checkpoint:** `..._11302026_v2.pth` is LiteGRAFT v2
(166,632 parameters: hidden 40, context 24/32/40/48/48, one block per stage). The old packed
reference and every Phase 1–7 tool are hard-wired to the 0.41M 64-channel model (fixed 15.5 MB
Update arena, fixed weight table sizes). v2 is exactly the network the v3.2 HLS accelerator
implements, so this package uses the v3.2 command engine as the "software hardware" instead.

## 2. What is in this package

| File | Purpose |
|---|---|
| `calibrate_ranges.py` | FP32 activation ranges for any width (same JSON format as before) |
| `LiteGRAFT_v2_reference_model_0.17M.zip` | the `core/*_v2.py` model files (Nov 30) |
| `lgq/program_v2.py` | the v3.2 command schedule (same as `lg_program.py`) + mask head, calibrated shifts |
| `lgq/intmodel.py` | PyTorch integer model of the v3.2 engine; bit-exact forward, STE backward |
| `lgq/export_hls.py` | trained INT8 weights → `prm.bin` / `arena_init.bin` for the HLS |
| `lgq/verify_hls.py` | proves PyTorch == `ref_model.cpp` (and == HLS C-sim) on every tensor |
| `lgq/evaluate_epe.py` | FP32 vs INT8 EPE per iteration on an archive |
| `lgq/train_qat.py` + `config_qat_v2.yaml` | integer-forward STE QAT fine-tuning |
| `lgq/hls_v32/` | copy of the v3.2 `lg_accel.cpp/h`, `ref_model.cpp`, `tb_full.cpp` (+ `ref_only.cpp`) |
| `verification/` | bit-exact reports run with your new checkpoint |

Verified here with your checkpoint: 32×96 and 64×208 — PyTorch == ref_model.cpp == HLS engine
C-sim on all 75 tensors and the Q8 disparity; 224×784 — PyTorch == ref_model.cpp, 0 mismatches.
QAT smoke (CPU, 3 steps): gradients reach all 298 parameter tensors (fnet, cnet, z/r/q convs,
motion encoder, 3 GRUs, flow head, mask head), loss decreases, ~5 s/step/pair on CPU.

## 3. Run it on OSC

Everything runs from the repo root:
`/users/PAS2485/jefferyab2000/Vitis-AI_1/3dmiles-software`

### 3.0 Install (once)
```bash
cd /users/PAS2485/jefferyab2000/Vitis-AI_1/3dmiles-software
unzip -o LiteGRAFT_QAT_Recalibration.zip          # -> LiteGRAFT_QAT_Recalibration/
bash LiteGRAFT_QAT_Recalibration/run_calibration_and_int8.sh   # runs 3.1-3.4 in one go (see script header)
unzip -n LiteGRAFT_QAT_Recalibration/LiteGRAFT_v2_reference_model_0.17M.zip   # core/*_v2.py (skips existing)
module load pytorch/2.5.0
python smoke_test_litegraft_v2.py
# ap_int headers, only for verify_hls.py (no Vitis needed):
git clone --depth 1 https://github.com/Xilinx/HLS_arbitrary_Precision_Types.git ~/HLS_ap_types
ckpt=checkpoints/lite-graft-dw-pw-2levels-radius4-3iter_200k_Steps_11302026_v2/lite-graft-dw-pw-2levels-radius4-3iter_200k_Steps_11302026_v2.pth
```
Use a compute node (`salloc -A PAS2485 -N 1 -n 8 -t 02:00:00`, add `--gpus-per-node=1` for QAT).
Run long jobs inside `tmux` or with `sbatch`.

### 3.1 Calibration pairs (8 TRAINING pairs with GT)
Reuse your existing `lite_graft_calibration.zip` (images only, checkpoint-independent), or:
```bash
python LiteGRAFT_Corrected_Shift_Study/Historical_Lookup_Study/export_pairs.py \
  --cfg config_dw_pw_osc.yaml --samples 8 --include-gt --out lite_graft_calibration_v2.zip
```

### 3.2 Calibrate
```bash
python -u LiteGRAFT_QAT_Recalibration/calibrate_ranges.py \
  --checkpoint "$ckpt" --cfg config_dw_pw_osc.yaml \
  --samples lite_graft_calibration.zip --out lite_graft_activation_ranges_v2.json 2>&1 | tee calib_v2.log
```
Expect `166632 parameters, strict match` and ~251 ranges.

### 3.3 Prove the integer model matches the hardware (with your weights)
```bash
python LiteGRAFT_QAT_Recalibration/lgq/verify_hls.py --checkpoint "$ckpt" \
  --ranges lite_graft_activation_ranges_v2.json --cfg config_dw_pw_osc.yaml \
  --samples lite_graft_calibration.zip --ap-include ~/HLS_ap_types/include \
  --height 32 --width 96 --out verify_v2_small            # ref + HLS engine C-sim, ~1 min
python LiteGRAFT_QAT_Recalibration/lgq/verify_hls.py ... --height 224 --width 784 --ref-only --out verify_v2_full
```
Both must print `PASS`. `verify_v2_full/prm.bin` + `arena_init.bin` are a real trained program
for the HLS/board (tb_full / cosim take them unchanged).

### 3.4 "Calibrated INT8, before fine-tuning" EPE (first bar of your chart)
```bash
python -u LiteGRAFT_QAT_Recalibration/lgq/evaluate_epe.py --checkpoint "$ckpt" \
  --ranges lite_graft_activation_ranges_v2.json --cfg config_dw_pw_osc.yaml \
  --samples heldout_100_pairs_cropped.zip --device cuda --out eval_v2_int8_ptq
```
`summary.json` gives FP32 and INT8 EPE per iteration and the gap.

### 3.5 QAT fine-tuning (integer-recurrent STE, your third bar)
Edit `lgq/config_qat_v2.yaml` (checkpoint, output folder, steps), then
```bash
python -u LiteGRAFT_QAT_Recalibration/lgq/train_qat.py \
  --cfg LiteGRAFT_QAT_Recalibration/lgq/config_qat_v2.yaml 2>&1 | tee qat_v2.log
```
Step 1 prints a gradient check (all groups must be non-zero). Checkpoints every `save_freq`
steps come with a `_ranges.json` (same calibration values, new hash). Training data is the KITTI
training split; the 8 calibration pairs are only a probe. GPU memory ≈ 6 GB per pair (float64).

### 3.6 Held-out EPE after QAT
```bash
run=LiteGRAFT_QAT_Recalibration/runs/v2_int8_ste_001
python -u LiteGRAFT_QAT_Recalibration/lgq/evaluate_epe.py --checkpoint $run/final_qat.pth \
  --ranges $run/final_qat_ranges.json --cfg config_dw_pw_osc.yaml \
  --samples heldout_100_pairs_cropped.zip --device cuda --out eval_v2_int8_qat
```
Pick the checkpoint on training probes / steps decided in advance, not on the held-out set.

## 4. What the integer model is (and is not)

Bit-exact with the v3.2 C reference (`ref_model.cpp`), which tb_full checks against the HLS
engine: INT8 DW/PW with int16 M + int32 bias and shifts {8,16,24}, floor shifts, int8/int16
saturation, ReLU-before-residual with AUXMULT, 97-entry hard-sigmoid LUT, hard-tanh ±16, GRU r·h
and z-blend with round-half-away ÷127, 3×3/s2 average pool, Q8 bilinear resize, 2-level
correlation with Q9 interpolation and border clamp, int32 Q8 disparity update. Integer arithmetic
is done on integer-valued float64, so CPU and CUDA produce identical codes.

Not covered: post-route RTL / board behaviour; host-side steps the hardware does not do (image →
int8 ×127, hint → Q8 start disparity, float convex 4× upsampling) — the board host must do the
same; the two mask-head commands added after the last iteration are verified in C-sim but not in
the fps estimate. Hardware precision limits reproduced on purpose: hidden states 1/16 resolution,
per-iteration delta ≤ ~±8 px at disp_shift 4, flow input floored to 2^flow_shift/256 px.
