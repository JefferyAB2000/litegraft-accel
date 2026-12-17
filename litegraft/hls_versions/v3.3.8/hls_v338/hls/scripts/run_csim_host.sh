#!/usr/bin/env bash
# Plain g++ C-simulation (no Vitis needed). Needs the open-source Xilinx
# ap_int headers: git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types
#   AP_INCLUDE=/path/to/HLS_arbitrary_Precision_Types/include bash scripts/run_csim_host.sh
# (In a Vitis install, AP_INCLUDE=$XILINX_HLS/include works as well.)
set -euo pipefail
cd "$(dirname "$0")/.."
AP_INCLUDE=${AP_INCLUDE:?set AP_INCLUDE to the directory holding ap_int.h}
CXX="g++ -O2 -std=c++11 -w -I$AP_INCLUDE -Itb/host_shim"
mkdir -p build
$CXX tb/tb_ops.cpp tb/ref_model.cpp src/lg_accel.cpp -o build/tb_ops
$CXX tb/tb_full.cpp tb/ref_model.cpp src/lg_accel.cpp -o build/tb_full
$CXX tb/tb_ups_golden.cpp tb/ref_model.cpp src/lg_accel.cpp -o build/tb_ups_golden
./build/tb_ops
python3 ../tools/lg_program.py --height 32 --width 96 --out ../generated_small
./build/tb_full ../generated_small
echo "Full resolution (takes ~30 min in C-sim):"
echo "  python3 ../tools/lg_program.py --out ../generated_full && ./build/tb_full ../generated_full"
