#!/usr/bin/env bash
# Calibration + bit-exact check + INT8 EPE for LiteGRAFT v2 on the v3.2 accelerator.
# Run from the 3dmiles-software repo root on an OSC compute node:
#   bash LiteGRAFT_QAT_Recalibration/run_calibration_and_int8.sh
set -euo pipefail
ckpt=${CKPT:-checkpoints/lite-graft-dw-pw-2levels-radius4-3iter_200k_Steps_11302026_v2/lite-graft-dw-pw-2levels-radius4-3iter_200k_Steps_11302026_v2.pth}
cfg=${CFG:-config_dw_pw_osc.yaml}
calib=${CALIB:-lite_graft_calibration.zip}          # 8 TRAINING pairs (with GT for the probe)
heldout=${HELDOUT:-heldout_100_pairs_cropped.zip}   # held-out pairs with GT
ranges=${RANGES:-lite_graft_activation_ranges_v2.json}
ap=${AP_INCLUDE:-$HOME/HLS_ap_types/include}
dev=${DEVICE:-cpu}
tag=${TAG:-v2_$(date +%Y%m%d_%H%M)}
P=LiteGRAFT_QAT_Recalibration

for f in "$ckpt" "$cfg" "$calib"; do [ -e "$f" ] || { echo "missing $f"; exit 2; }; done
mkdir -p "$P/results"

echo "== 1/4 calibration"
if [ -e "$ranges" ]; then echo "$ranges exists, reusing it"; else
  python -u $P/calibrate_ranges.py --checkpoint "$ckpt" --cfg "$cfg" --samples "$calib" \
    --out "$ranges" 2>&1 | tee "$P/results/calib_$tag.log"; fi

echo "== 2/4 bit-exact check, 32x96: PyTorch vs C++ reference vs HLS engine C-sim"
[ -d "$ap" ] || git clone --depth 1 https://github.com/Xilinx/HLS_arbitrary_Precision_Types.git "$(dirname "$ap")"
python $P/lgq/verify_hls.py --checkpoint "$ckpt" --ranges "$ranges" --cfg "$cfg" --samples "$calib" \
  --ap-include "$ap" --height 32 --width 96 --out "$P/results/verify_small_$tag"

echo "== 3/4 bit-exact check, 224x784: PyTorch vs C++ reference (writes the trained prm.bin)"
python $P/lgq/verify_hls.py --checkpoint "$ckpt" --ranges "$ranges" --cfg "$cfg" --samples "$calib" \
  --ap-include "$ap" --height 224 --width 784 --ref-only --out "$P/results/verify_full_$tag"

echo "== 4/4 FP32 vs INT8 EPE on held-out pairs"
if [ -e "$heldout" ]; then
  python -u $P/lgq/evaluate_epe.py --checkpoint "$ckpt" --ranges "$ranges" --cfg "$cfg" \
    --samples "$heldout" --device "$dev" --out "$P/results/eval_int8_$tag" 2>&1 | tee "$P/results/eval_int8_$tag.log"
else echo "no $heldout; set HELDOUT=<archive with GT>"; fi
echo "done: results in $P/results/"
