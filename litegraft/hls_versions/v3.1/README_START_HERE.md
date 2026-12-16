# LiteGRAFT v2 — shared DW/PW engine HLS accelerator (v3 restructure)

One command-driven, fused **DW → PW → epilogue** engine runs every convolution of LiteGRAFT v2: matching encoder (L/R), context encoder, ConvGRU z/r/q gates (with the context projections folded in), motion encoder and flow head. The GRU blend runs on one DSP per lane. Correlation is computed on the fly. The target is a ZCU102 at 200 MHz.

Read `docs/DIAGNOSIS_AND_ARCHITECTURE.md` first. It covers why the previous top hit 122 % DSP, 132 % LUT and 98 MHz, why the R1 package doesn't fix that, and what the new design does.

```
hls/src/lg_accel.h, lg_accel.cpp   synthesizable top: lg_accel_top
hls/tb/ref_model.*                 independent reference model of the command semantics
hls/tb/tb_ops.cpp                  25 randomised per-command tests (Vitis csim testbench)
hls/tb/tb_full.cpp                 whole-program HLS-vs-reference test (csimfull / cosim)
hls/tb/host_shim/hls_stream.h      ONLY for g++ builds outside Vitis
hls/scripts/run_hls.tcl            Vitis HLS 2020.2 flow (csim / csimfull / csynth / cosim / export)
hls/scripts/run_csim_host.sh       g++ C-simulation without Vitis
tools/lg_program.py                schedule + memory map + parameter blob + cycle estimate + DSP utilisation
tools/schedule_check.py            float check of the schedule against the PyTorch reference
hls/scripts/check_ii.py            parses csynth reports: loop II, clock, utilisation, duplicated engines
docs/                              diagnosis, architecture, numbers
results/                           logs of the C-simulation runs done for this package
```

## OSU procedure: csim -> csynth -> cosim (use a fresh directory)
```bash
unzip LiteGRAFT_v3_shared_engine.zip && cd LiteGRAFT_v3_shared_engine
python3 tools/schedule_check.py                                             # float schedule vs PyTorch ref, seconds
python3 tools/lg_program.py --height 32 --width 96 --out generated_small   # program used by csimfull/cosim
python3 tools/lg_program.py --out generated_full                            # 224x784 estimate + utilisation.txt
cd hls
source /local/scratch/asareboateng.1/Vitis_HLS/2020.2/settings64.sh       # your Vitis HLS 2020.2 install
tmux new -s lg                                                              # csynth/cosim take a while
HLS_STEP=csim     vitis_hls -f scripts/run_hls.tcl 2>&1 | tee csim.log      # 25 op tests, ~2-5 min   -> "ALL TESTS PASSED"
HLS_STEP=csimfull vitis_hls -f scripts/run_hls.tcl 2>&1 | tee csimfull.log  # whole program 32x96, ~1 min -> "PASS"
HLS_GEN=../generated_full HLS_STEP=csimfull vitis_hls -f scripts/run_hls.tcl 2>&1 | tee csimfull_224x784.log  # full size, ~20-60 min
HLS_STEP=csynth   vitis_hls -f scripts/run_hls.tcl 2>&1 | tee csynth.log    # ~30-90 min (estimate)
python3 scripts/check_ii.py lg_accel_5ns/solution1                          # loop II, clock, utilisation, duplicates
HLS_STEP=cosim    vitis_hls -f scripts/run_hls.tcl 2>&1 | tee cosim.log     # re-runs csynth, then RTL sim of the
                                                                            # whole 32x96 program: hours (estimate)
```
* cosim runs the program **one command per call**: Vitis cosim gives each m_axi port its own memory, so a tensor written through `gout` would not be visible to `gin` in the same call. The testbench copies the arena between calls and still compares all bytes with the reference at the end ("PASS" in cosim.log, plus Vitis' own "C/RTL co-simulation finished: PASS"). `-DLG_COSIM` only shrinks the m_axi depths for the memory model; the RTL is the same.
* Full 224x784 is checked in C only (the HLS_GEN line above, or `build/tb_full ../generated_full` in g++, ~20 min); RTL cosim at that size would take days.

**Send back** for the II/resource review: `csynth.log`, the whole `lg_accel_5ns/solution1/syn/report/` folder (zip it), and the `check_ii.py` output; after cosim, `cosim.log` and `lg_accel_5ns/solution1/sim/report/lg_accel_top_cosim.rpt`.

What check_ii.py looks for:
1. **Exactly one instance** each of `pw_stage`, `dw3_rows`, `dw7_rows`, `ep_stage`, `corr_op`, `resize_op`.
2. `DW3_BEATS`, `DW7_BEATS`, `PW_LOOP` and `EP_LOOP` at **II=1**.
3. DSP about 1.2k, estimated clock ≤ 3.65 ns.

If one of these isn't met, send me the report and the `csynth.log`.

## Host / Vivado integration
* `lg_accel_top(prm, act_in, act_a, act_b, act_out, n_cmd, &status)`. Pass the **same DDR arena** pointer to `act_in`, `act_a`, `act_b` and `act_out`, and `prm.bin` to `prm`. Connect the 5 m_axi bundles to separate HP ports where possible (see bandwidth notes in the docs).
* Before each frame:
  * write the left/right images into the arena (`manifest.json → tensors.left/right`, pixel-major, 3 channels of 16, INT8 = pixel − 128, clamped to ±127)
  * write the initial disparity (LiDAR hint, INT32 Q8) to `disparity_q8`
  * start the core.
  
  The output is `disparity_q8` (56×196, INT32 Q8). Like the previous top, the weighted upsampler and mask head are excluded.

## Status
* Schedule matches the PyTorch reference in float (`python3 tools/schedule_check.py`), and 7 of 7 deliberate schedule bugs are caught.
* PW-array utilisation is 41.5 % of conv cycles; parameter load overhead is 0.6 % (`generated_full/utilisation.txt`).
* Bit-exact against the reference model: all 25 random command tests, the full program at 32×96, and the full program at 224×784 (see `results/`).
* **Not yet run:** Vitis csim, csynth, cosim, place-and-route. Resource and fps numbers are estimates.
* **Weights are synthetic.** A trained checkpoint needs a quantised export (BN folding, per-channel scales, Q4/Q7 GRU domains) into the parameter blob format documented in `hls/src/lg_accel.h`.
