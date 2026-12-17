# v3.3.8: correlation LUT trims on v3.3.7 (same speed, same results)
v3.3.7 csynth: 5 ns LUT 185,936 (67.8%), 4 ns 189,964 (69.3%); corr_op 31.9K.
- corr_shift / flow_shift used as unsigned 5-bit shifts (contract 0..31):
  a signed `int` shift made HLS build a left-shift path as well
  (20 x shl 32x32 + 20 x ashr 32x32, ~3.8K LUT).
- Dot-product buffer D is a shift register (4 new values per cycle) instead
  of 32 slot-addressed registers (write muxes).
- Widths: dot products 22-bit (|d| <= 64*127*127 < 2^21), interpolation
  36-bit (was 48), saturation on 32 bits.
- tb_ops: 2 new correlation cases at full INT8 range (43 tests).
- C-sim bit-exact: tb_ops 43/43, tb_full 32x96 FNV64 3eeaef0c23a9c300.

# v3.3.7: more LUT trims on v3.3.6 (same speed, same results)
v3.3.6 csynth: 5 ns LUT 201,906 (73.7%), 4 ns 206,862 (75.5%). Targets from
the operator report (ep_stage 36.9K, corr_op 33.9K, dw7 21.4K, pw 32.1K):
- ep_stage: accumulator read as 24 bits (|acc| < 2^22), so acc*M + B is one
  DSP multiply-add (was a 32x16 multiply + 48-bit fabric add per lane).
- ep_stage: round(n/127) = ((n + 63 + 127*516) * 132105 >> 24) - 516 on a
  DSP (exact for -65535..65476; GRU blend |n| <= 34290), was abs/compare chain.
- corr_op: rdiv_pow2 = (v + h - (v<0)) >> sh, no abs/negate/select (18 per pixel).
- dw7_rows: the pack2 decrement is computed once per window column
  (8 per beat instead of 196) and carried in a parallel window.
- pw_stage: 24-bit accumulators (were 32-bit).
- +32 DSP (div127). C-sim bit-exact: tb_ops 41/41, tb_full 32x96 FNV64
  3eeaef0c23a9c300 (unchanged), UPS golden.

# v3.3.6: LUT trims on v3.3.5 (same speed, same results)
Targets from the v3.3.5 csynth operator report (5 ns: LUT 216,592 = 79.0%;
4 ns: 80.2%). Expected saving ~12-16K LUT (estimate, to be confirmed by csynth).
- pack2 (2 INT8 into one DSP A port) is now a bit-concat plus an 8-bit
  decrement instead of a 27-bit fabric adder: 144 in dw3, ~196 in dw7,
  16 in pw, corr lanes.
- pw_stage: one unbroken 16-term DSP cascade per output again; outputs 0..7
  tap the chain after 8 terms for P4 (v3.3.5 split all 48 chains in two and
  re-joined them with 96 x 39-bit fabric adds).
- dw3_rows: one P4 column routing for stride 1 and 2, single validity mask
  after the layout mux (v3.3.5: 1,284 byte selects, 10.3K LUT).
  Contract change: P4 input at stride 2 requires PW weight rows 8..15 = 0
  (lg_program.py already emits them as 0; ref_model and tb_ops follow).
- C-sim bit-exact: tb_ops 41/41, tb_full 32x96 FNV64 3eeaef0c23a9c300
  (identical to v3.3.5), UPS golden.

# v3.3.5: speed (PW 16x48 + 4-pixel packing + 250 MHz option)
Full details, history and numbers: docs/OPTIMIZATION_LOG.md
- PW array 16x32 -> 16x48 (LG_OL=48): 40/48-ch outputs in one pass, 94/96 in two.
  +256 DSP. PW weight word = LG_OL/2 = 24 beats (blob layout changed).
- 4-pixel packing (LG_F_P4I / LG_F_P4O): fnet stem output repacked, layer1 runs
  4 px/beat, layer2.0 downsample/conv1 read packed input at stride 2.
  `lg_program.py --no-pack4` gives the unpacked program (same results).
- 250 MHz build: `HLS_CLK=4 HLS_STEP=csynth vitis_hls -f scripts/run_hls.tcl`
  (project lg_accel_4ns), then `python3 scripts/check_ii.py lg_accel_4ns/solution1 4`.
- Model at 224x784: 4.91 M cycles -> 40.7 fps @200 MHz, 50.9 fps @250 MHz
  (v3.3.4: 6.72 M, ~29.8 fps). DDR 223 MB/frame (was 259).
- C-sim bit-exact: tb_ops 41/41, tb_full 32x96, UPS golden, schedule_check.
- generated_small/ regenerated for this layout (cosim input).
- QAT export (lgq/export_hls.py) must follow the new PW word layout (48 outputs
  per word) and duplicate lanes 0..7 into 8..15 for the P4 layer1 convs.

# v3.3.4: UPS fixes on top of v3.3.3
- ups_asm: one stream write site (v3.3.2 csynth: UPS_ASM II=2 from two
  `so` writes in one iteration, HLS 200-880).
- ups_div: exact divide on DSPs (reciprocal ROM, 1 multiply, 1 multiply-back
  correction): ~4 DSP + 1 BRAM per lane instead of the 4.4K-LUT long divider.
  Exactness: tools/check_ups_recip.py (all denominators, extreme numerators).

# v3.3.3: LUT below 80% (v3.3.1 csynth: 235K LUT, 86%)
- dw7_rows: the weight unpack loop (49 taps) is now fully unrolled. Rolled,
  HLS built 1568-bit variable shifters/selects there: ~30K LUT of dw7's 54K
  (v3.2 and v3.3.1 reports, 8 x lshr 2,171 LUT + 1568-bit selects).
- dw7_rows: per-tap edge masks removed (columns outside the image are already
  zero in the window; odd-row pad pixel is zero by the tensor contract).
- disp_op: delta << shift is now a DSP multiply (shift 0..23) instead of
  8 x 48-bit variable shifters.
- Includes the v3.3.2 UPS trims. All C-sim checks bit-exact.

# v3.3.2: UPS LUT trim (v3.3.1 csynth: 3.65 ns, II=1, but UPS 28.7K LUT, total 86%)
- ups_front: mask beats in per-tap LUTRAM, triple-buffered per pixel pair
  (was 2 x 9 x 256-bit registers with load/select muxes).
- ups_div: long division on a 22-bit partial remainder (was 38-bit).
- ups_asm: each output-row beat is a shift register filled from the top
  (constant shift) instead of 64 individually addressed 16-bit slots.
- Bit-exact in C-sim (2 and 4 lanes); cycle count unchanged for 2 lanes.

# v3.3.1 = v3.2 + UPS opcode (convex 4x upsampling, once after iteration 3)

v3.3.1 fixes the v3.3 csynth result (42.7 ns in ups_core, UPS ~25K LUT):
- ups_core split into 4 dataflow stages: ups_front (window + logits),
  ups_lanes (max, exp LUT, 9-tap MAC on DSP), ups_div (16-step restoring
  divider with explicit stage registers: one 38-bit compare/subtract per
  cycle), ups_asm (output beats). No long combinational chain in any loop.
- 2 subpixel lanes (LG_UPS_LANES, 4 also supported): half the lane logic,
  18 DSP, 18 exp-LUT BRAMs; UPS 0.093 M cycles (was 0.054 M), ~0.15 fps.
- Logits picked from per-tap word arrays (16:1 x 16-bit muxes) instead of
  shifting 9 x 256-bit registers.


What changed vs v3.2 (everything else is byte-identical):
- `hls/src/lg_accel.{h,cpp}`: LG_OP_UPS = 5. Dataflow ups_op: 3 burst readers
  (mask taps 0..7, tap 8, Q8 disparity) -> ups_core (4 subpixel lanes, II=1,
  9 cycles per pixel pair) -> ups_wr (row-major full-res int16 Q4).
  17-bit exp LUT loaded per command from prm (36 BRAM copies), exact rounded
  divide as a 16-step restoring divider (no DSP, no 64-bit ops).
- `tools/lg_program.py`: adds the mask head (mask.0, mask.2a, mask.2b) and the
  UPS command after the last iteration (`--no-upsample` gives the v3.2 program).
- `hls/tb/tb_ops.cpp`: 4 UPS cases; `hls/tb/tb_ups_golden.cpp`: full 56x196
  HLS + C++ ref vs the Python golden model (../lgq_ups/ups_int.py).
- `tools/schedule_check.py`: unchanged network check (runs without the mask head).

Results in the cloud C-sim (g++ + Xilinx ap_int headers):
- tb_ops 29/29 PASS (LANES 2 and 4); tb_full 32x96 (123 cmds incl. mask head + UPS) PASS;
  tb_ups_golden 56x196: HLS == C++ ref == Python golden, 0 mismatches.
- EPE (100 held-out, OSC): int + float host upsample 0.4041, int + UPS 0.4041.
- Model: 6.72 M cycles (was 6.41 M); mask head 0.216 M, UPS 0.093 M.
  Cosim-calibrated ~6.90 M -> ~29.0 fps @ 200 MHz, 30 fps needs ~207 MHz.

Synthesis: same flow as v3.2 (`cd hls && vitis_hls -f scripts/run_hls.tcl`).

---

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
