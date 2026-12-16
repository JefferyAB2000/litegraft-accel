# LiteGRAFT v2 on ZCU102 — why the old top failed and how this one is built

## 1. Diagnosis of the 200 MHz full-model report (`lg_v2_full_preupsampler_hls`)

| | Used | ZCU102 | |
|---|---:|---:|---|
| DSP | 3,080 | 2,520 | **122 %** |
| LUT | 361,945 | 274,080 | **132 %** |
| FF | 399,679 | 548,160 | 72 % |
| BRAM18K | 582 | 1,824 | 31 % |
| Estimated clock | 10.20 ns (98 MHz) | 5.00 ns target | fails |

### 1.1 The convolution engines are duplicated, not shared
HLS builds one RTL instance of a function for each call site it can't merge. The report shows:

| Instance | DSP each | Copies | Where |
|---|---:|---:|---|
| `lg_pw_layer` (32×8 MAC tile) | 268 | **4** | `gate_pre`, `lg_v2_stage1_encoders`, `sep_core`, top |
| `lg_dw_layer` | 51 | **4** | same four places |
| stream4 `pw4` (4 px × 32 × 8) | 1,024 | 1 | encoder DW3/PW fusion |
| stream4 `dw3_4` | 288 | 1 | encoder |
| correlation `compute_row54` | 256 | 1 | cost-volume build |
| GRU `reset32` + `finalize32` | 96 | 1 | `gru_gate` |

That's about 1,300 DSPs of duplicated PW/DW hardware, plus the encoder's own 1,312-DSP stream4 engine. The encoder uses **one engine for DW3→PW** and a **different** engine for every other conv. The recurrent part uses yet another set of copies. In total, five separate conv datapaths exist where the intent was one.

### 1.2 Clock: AXI reads and writes chained combinationally
The critical paths are `bus read on port 'w32' → add → bus write on port 'w32'` (`full_hls.cpp:90-92`, `sep_core` requant loop) and `bus read 'w8' → bus write 'w8'` (`concat8`, `gru_gate`). Each is 3.65 + 3.65 ns at the 3.65 ns budget. Every intermediate (`work8`, `work32`) lives in DDR behind the same bundle it's written back to. HLS also reports II violations of 9–23 on `pool3` and `gru_gate` from the same read/write-on-one-port pattern.

### 1.3 Throughput: about 0.1 fps even if it fit
* `lg_pw_layer` reloads a 32×8 weight tile and an 8×4 activation tile from DDR **one byte per cycle** for every 4 pixels: `VITIS_LOOP_29_6` iteration latency is 333 cycles to do 4 cycles of MACs. The recurrent PW layers alone come to about **730 M cycles per frame**, which is 7.5 s at 98 MHz.
* The encoder runs BN, ReLU and residual add as separate full-resolution passes over DDR (opcodes 3/4/5) with 8-bit AXI accesses. That's 114 M elements moved at about 3 cycles each, before any convolution.
* Activations go through DDR as INT32 between DW and PW (`work32`), which doubles and quadruples traffic.
* The full 56×196×196 INT32 cost volume (13 MB) is written once and read back 3 times.

20 fps at 200 MHz allows **10 M cycles per frame**.

### 1.4 The "R1 resource optimisation" (8×8 recurrent PW + ALLOCATION) doesn't fix this
It's numerically identical: same C code, only a pragma changed. I verified it with the supplied test: 200 cases, 9 M outputs. But:
1. `UNROLL factor=8` sits inside a loop pipelined at II=1. HLS fully unrolls loops under a pipeline, so either the pragma is ignored or `PW_TILE` goes to II≈4.
2. `ALLOCATION ... limit=1` placed in the top function can't merge the copies that live inside `gru_gate`/`gate_pre`.
3. It doesn't touch the encoder (1,646 DSP), the AXI read→write timing path, or the 333-cycle tile reloads. So DSP/LUT stay over budget, the clock stays near 98 MHz, and the recurrent path gets slower.

## 2. The new architecture (`hls/src/lg_accel.cpp`)

```
             ┌──────────── command list in DDR (119 commands, 4 beats each) ────────────┐
lg_accel_top ─ load params ─► conv_engine [DATAFLOW, one instance]
                               rd_input ─► DW (3×3/1×1 · 7×7) ─► PW 16×32 ─► epilogue ─► wr_output
                               rd_aux A ──────────────────────────────────┘      ▲
                               rd_aux B ─────────────────────────────────────────┘
             ─ corr_op    (on-the-fly 18-tap 1-D correlation, no cost volume)
             ─ resize_op  (bilinear, align_corners)
             ─ disp_op    (disparity += Δ)
```

**One fused separable-conv engine runs every learned convolution:** matching encoder L/R, context encoder, all nine ConvGRU gate convolutions, motion encoder and flow head. Each function has a single call site, so HLS builds one instance of each.

* **Data format.** One 256-bit beat = 2 adjacent pixels × 16 channels, INT8, in pixel-major order (`(y·BW + bx)·CG + g`). Every tensor row is one contiguous AXI burst. Channel concatenation is free: a command lists up to 5 source tensors, and the reader streams them in sequence.
* **DW stage.** For 3×3 (stride 1/2) and 1×1 bypass: a 4-slot line buffer, each slot split in 3 banks by `beat mod 3`, so the three adjacent beats a window needs are always in different BRAMs. II=1, any channel count, with the load of the next row overlapped. 16 lanes × 9 taps × 2 px run on **144 DSPs** using INT8 DSP packing: the two pixels share each weight, `(x₁·2¹⁹ + x₀)·w`. A separate 4-lane 7×7 path handles the 3-channel stems and the 2-channel flow branch (196 DSPs, packed).
* **PW stage.** 16 in × 32 out × 2 px = **1,024 MAC/cycle on 512 DSPs**, packed. Weights stay on chip for the whole layer (≤ 64 × 4096-bit words). The input beats of a pixel are consumed once and replayed from a 16-entry LUTRAM for each further block of 32 output channels.
* **Epilogue.** One channel group per cycle:
  * BN-folded per-channel requant `(acc·M + B) >> s`, with `s` restricted to 8, 16 or 24 (a 3-way mux instead of a 48-bit barrel shifter per lane)
  * optional ReLU before the residual add, then the add (with a scale)
  * activation: ReLU, hard-sigmoid (Q4→Q7) or hard-tanh (Q4, ±16)
  * **GRU arithmetic**: R mode `r·h/127`; Q mode `(127h + z(q−h))/127`, which needs **one DSP per lane** instead of two.
  
  The z, r and q gates are three commands. The context projections `cz/cr/cq` are **folded into the gate convolutions** by appending the context tensor as an extra input source. This is exact for separable convs, since DW is per-channel and PW simply gets more input columns. It removes 9 conditioning layers and an extra aux stream.
* **Correlation.** For each pixel, the 10 level-0 and 10 level-1 (20 pair) right positions around the current disparity are dot-producted on the fly. That's 30 dots, 4 per cycle (2 packed DSP pairs, 128 DSPs), so 8 cycles per pixel. Rounding is the same as the Stage-2 `corr_cached` contract. The 13 MB cost volume is gone.
* **AXI.** 5 m_axi bundles instead of 15: `gprm` (program+weights), `gin`, `ga`, `gb` (reads) and `gout` (writes). All read and write ports are separate bundles, so no read→write chain exists on any bundle.

### Expected cost (hand estimate, csynth must confirm)
| Block | DSP |
|---|---:|
| PW 16×32×2 px (packed) | 512 |
| DW 3×3 16×9×2 px (packed) + requant | 176 |
| DW 7×7 4×49×2 px (packed) + requant | 204 |
| Epilogue (requant, residual scale, GRU) | 96 |
| Correlation (4 dots/cycle packed + bilinear) | ~164 |
| Resize | 64 |
| **Total** | **≈ 1,220 (48 %)** |

BRAM18K is about 480 (26 %): line buffers 192, PW weights 114, correlation rows 45, resize rows 32, FIFOs and AXI adapters. My LUT estimate is 90–130 K (33–47 %). The packed adder trees dominate it.

**Latency** (`tools/lg_program.py` cycle model, 224×784, 3 iterations): **6.4 M cycles → 32 ms → about 31 fps at 200 MHz.** ConvGRU 1.95 M, context encoder 1.21 M, matching encoder 2 × 0.82 M, motion 0.61 M, correlation 0.46 M.

DDR traffic is 252 MB per frame, which is 5 GB/s at 20 fps. Connect `gin`/`ga`/`gb`/`gout` to separate HP ports. The full-resolution encoder layers are bandwidth-bound at 6.4 GB/s per port while active, and a 128-bit HP port at 200 MHz gives 3.2 GB/s. If you only have 128-bit HP ports, those layers stretch by up to 2×, which is about 8–9 M cycles total. That still clears 20 fps but with little margin.

### Integer contract (changed vs. Stage-2)
All activations and weights are symmetric INT8 (±127), which the DSP packing needs. BN is folded into the per-channel requant. The ConvGRU keeps the provisional Q4/Q7 contract: the hard-sigmoid table is bit-identical to `HS96`, and hard-tanh clamps at ±16. This is **not bit-identical to the frozen Stage-2 encoder**, which used separate BN/ReLU passes and Q7 requant. A trained checkpoint needs a quantised export: BN folding, per-channel M/B/shift, and power-of-two scales for the GRU domains. That's the next step.

## 3. Verification done here (g++ C-simulation, open-source `ap_int` headers)
* `tb/tb_ops.cpp`: 25 randomised command tests (DW k1/3/7, stride 1/2, 1–5 concatenated sources, odd widths, CO 2…96, every epilogue and GRU mode, in-place GRU state update, correlation, resize, disparity) against an independent reference model (`tb/ref_model.cpp`). **All pass, bit-exact.** A mutation (one wrong DW tap index) fails 15 of them.
* `tb/tb_full.cpp`: the complete 119-command LiteGRAFT program, both encoders, 3 iterations, run through the HLS top and the reference model, comparing every byte of the 77 MB arena. **Bit-exact at 32×96**, and at full 224×784 (see `results/`).

* `tools/schedule_check.py`: float check of the schedule against the PyTorch reference (section 4.4). **Pass**, and all 7 deliberate schedule bugs are detected.

**Not done here:** Vitis csim, csynth, cosim, or Vivado place-and-route. Vitis isn't available in this environment. The resource and fps figures above are estimates until `csynth` and post-route timing confirm them.

## 4. Optimisation review (LUT, DSP use, II, schedule)

### 4.1 Keeping LUTs down
| Change | Why it saves LUTs |
|---|---|
| Requant shifts fixed to {8, 16, 24} (DW and epilogue) | A variable 48-bit shift per lane is a barrel shifter (≈ 6 mux levels × 48 bits). With 32 epilogue lanes and 32 DW lanes that is several thousand LUTs. A 3-way mux is about one LUT level. The generator picks the shift per layer and scales M and B to match. |
| `EXPRESSION_BALANCE off` in `dw3_rows`, `dw7_rows`, `pw_stage`, `corr_op` | HLS otherwise rebalances the 16-term MAC sums into LUT adder trees. Left as a chain, they map onto the DSP48E2 post-adder cascade (PCIN), so the adders cost no LUTs. |
| INT8 packing, 2 MACs per DSP | Halves the multiplier count and the number of partial sums to add. |
| Hard-sigmoid as `(n·10923)>>20` | Replaces a 97-entry ROM read 32 times per cycle (32 LUTRAM copies). Checked against HS96 for all 97 inputs. |
| GRU blend `(127h + z(q−h))/127` | One DSP and one constant divide per lane, instead of two multipliers and an adder. |
| Correlation rows built in shift registers | No read-modify-write on BRAM, so no extra address and enable logic. |
| No `ALLOCATION` sharing | Sharing a multiplier between call sites adds input muxes. Here every engine has one call site, so there is nothing to mux. |

### 4.2 DSP utilisation while tiles load
Tile and weight loading overlaps with compute:
* **Activations.** The DW line buffer loads row *y + lag* while row *y* is being computed, so the PW array never waits for a whole-tile load.
* **Weights.** The parameter load for a layer is 0.6 % of conv cycles (21 K beats per frame plus ≈ 150 cycles of fill and drain per command).

Useful MACs as a share of the 1,024 MAC/cycle PW peak (`results/pw_utilisation_224x784.txt`):
* **41.5 %** over conv commands
* **37.1 %** over the whole frame

The gap from 100 % comes from two places. The cycle loss is fixed by the network shape, not by stalls.

| Where | PW util | Reason |
|---|---:|---|
| `fnet` layer1 / layer2.0 at full and half resolution (8 or 16 ch) | 6–12 % | Load-bound at 2 px/cycle. 8 channels fill half of a 16-channel beat, and 8 outputs use 8 of 32 output lanes. |
| Stems (7×7, 3 in) and `convf1` (2 in) | 4–7 % | 3 or 2 real input channels |
| 40-channel layers (GRU gates, `outputs*`) | 47–53 % | 40 channels pad to 48 inputs per source and 64 output lanes |
| `motion.conv`, `fnet.conv2`, `cnet.layer2.conv2`, `fnet.layer3` | 90–99 % | Channel counts match the array |

**Alternative.** A 16-output-lane PW array (256 DSPs) raises PW utilisation to about 61 % and saves 256 DSPs, but the cycle model drops to **23.5 fps**. That is too close to the 20 fps target once DDR stalls are counted, so the package keeps 32 lanes (31 fps).

### 4.3 Pipelining and loop II
Every inner loop is pipelined at II=1, and each was checked for port and dependence conflicts:

| Loop (function) | Target II | Why II=1 holds |
|---|---:|---|
| param loads (`load_conv_params`, 5 loops) | 1 | One `gprm` read per cycle. Words are assembled in a shift register and written whole (no partial-word writes). |
| `rd_input`, `rd_aux`, `rd_aux_b`, `wr_output` | 1 | One beat per cycle, one burst per row and source |
| `DW3_BEATS` (`dw3_rows`) | 1 | 4 row slots × 3 banks, each a 1R1W BRAM. Each bank is read once and written at most once per cycle. `DEPENDENCE false` is safe because the slot being loaded is never one being read (lag = pad + 1). |
| `DW7_BEATS` (`dw7_rows`) | 1 | 8 row slots, 7 read and 1 written. A 5-beat register window removes column reads. |
| `PW_LOOP` (`pw_stage`) | 1 | One `pww` read. `xb` LUTRAM is 1W1R with RAW distance ≥ 2. When cgi = 1 a register is used instead. The 32-bit accumulate is the only loop-carried path, a single add. |
| `EP_LOOP` (`ep_stage`) | 1 | One `epm` and one `epb` read. No loop-carried data. |
| correlation row loads, `CORR_WR`, flow write | 1 | Shift-register assembly, sequential writes |
| `CORR_PIX` | 1 | `rfa` and `rfb` take 2 reads each (dual-port). `lf` takes 1. `dr` is cyclic-8 partitioned for the `x` and `x−1` reads. `D` is in registers. |
| `RS_LD`, `RS_PIX` (`resize_op`) | 1 | `ra` and `rb` take 2 reads each (dual-port). The x/y steppers are add-compare-subtract. |
| `DISP_LD`, `DISP_UPD` | 1 | `dl` is cyclic-8 partitioned for 8 reads per cycle |

Pipeline depth adds a fill of about 12 cycles per row, and that is included in the cycle model. Only a missed II would change the latency figure. The command loop in the top is sequential by design.

`hls/scripts/check_ii.py <solution dir>` parses the csynth reports after synthesis. It lists every pipelined loop with its achieved II, the clock estimate, the utilisation and the instance count per module, and it flags misses. I tested the parser on your old `hls_full_preupsampler_5ns` report: it finds the 8 II misses (`concat8`, `gru_gate`, `gate_pre`, `interp8`, `pool3`), the 10.198 ns clock and the 4 copies of `lg_pw_layer`.

### 4.4 Schedule checked against the PyTorch reference
`tools/schedule_check.py` compares two independent float64 computations.

* **A, the reference.** A numpy translation of `GRAFTStereoSimple.forward`: BasicEncoder, MultiBasicEncoder, z/r/q_convs, CorrBlock1D (border, align_corners), BasicMultiUpdateBlock with the 32 → 16 → 08 order, `pool2x`, `interp`, Hardsigmoid, Hardtanh, eval BatchNorm, and `delta[:, :1]`.
* **B, the schedule.** The emitted command list, executed by decoding each 32-word command (opcode, sizes, K, stride, source and destination addresses, aux, flags, GRU mode). Tensors are bound only through their arena addresses. The weights come from the PyTorch `state_dict` names attached to each command.

What the check found:
* Both encoders, all 3 GRU scales, the corr lookup and the disparity agree **to 0 relative error** at 64×192 and at 224×784, over 3 iterations (`results/schedule_check_*.log`).
* Iteration count, layer order, shapes, strides, kernel sizes, concatenation order, residual and ReLU placement, context folding and the GRU blend all match the reference.
* The check is sensitive. Seven deliberate schedule bugs are each detected, for example a stale h32 fed into gru16, pool2x taken after the update, swapped gru16 inputs, a dropped ReLU, or z/h swapped in the blend.

Assumptions:
* The mask head and the upsampler are not computed, because only `coords` feeds the next iteration.
* The initial disparity is the late hint at 1/4 resolution with y = 0.
* `corr_normalize` is False.

This checks the schedule, not quantisation. Bit-exactness of the INT8 engine against its integer contract is covered separately by `tb_ops` and `tb_full`.

## 5. v3.1: fixes after the first real csynth (Vitis HLS 2020.2, 5 ns)

### What the v3 csynth showed
| | v3 csynth | Note |
|---|---:|---|
| DSP | 1,218 (48 %) | Matches the estimate |
| LUT | 699,287 (255 %) | The estimate was 90–130 K |
| FF | 201,963 (37 %) | |
| BRAM18K | 780 (43 %) | |
| Clock | 21.55 ns | Path in `resize_op` |
| Instances | 1 per engine | `check_ii.py` found no duplicates |
| II | 1 everywhere except `CORR_LD`, `CORR_LDL`, `CORR_PIX` (II = 2) | |

The LUT blow-up came almost entirely from one coding pattern: a **bit-select whose position is a runtime value**. Examples are `cur.range((p*32 + half*16 + l)*32 ...)` and `byte_at(a, (x0&1)*16 + l)`. HLS turns each one into a full barrel shifter over the whole word (`lshr` + `and` + a 2047-bit `select`):

| Where | Pattern | LUT in v3 |
|---|---|---:|
| `ep_stage` | 32 lanes, each shifting the 2048-bit PW result by `half` | ≈ 270 K |
| `resize_op` | 64 shifts of 256-bit beats by `x&1`, plus partial writes into the output beat carried from pixel 0 to pixel 1 | ≈ 210 K, and the 21.55 ns path (the partial-write chain is loop-carried, so it must close in one cycle) |
| `dw7_rows` | variable index into the 8 line-buffer slots, lowered to a 512-bit shift | ≈ 17 K |

### Changes in v3.1 (`hls/src/lg_accel.cpp`)
1. **`ep_stage`.** A 2:1 mux picks the 512-bit half for each pixel. Every lane then uses constant bit offsets.
2. **`resize_op`.**
   - A 2:1 mux picks the 128-bit half of each source beat, with constant byte offsets.
   - Each output pixel goes to its own half-row buffer (`orow0`/`orow1`), so nothing is read-modify-written across iterations.
   - A new `RS_WR` loop writes the row out as one burst.
   - Cost is about +1 row of beats per output row (resize was 3 % of frame cycles).
3. **`dw7_rows`.** An explicit 8:1 `switch` mux selects the line-buffer slot.
4. **Separable resize blend.** Taken from the user's own v3.1: `(v00·wy0 + v10·wy1)·wx0 + (v01·wy0 + v11·wy1)·wx1` with no intermediate rounding. This is algebraically identical and uses narrower multipliers.
5. **`corr_op`.** `rfa`, `rfb`, `lf` and `crow` are bound as `ram_t2p` (true dual port). The loads write 2 words per cycle and `CORR_PIX` writes 2 `crow` words per cycle. Both are now port-legal at II=1, with no `DEPENDENCE` pragmas needed.

Results are unchanged bit for bit: 25 of 25 op tests pass, the whole program at 32×96 passes with the same FNV64 as v3, and the 224×784 regression is in `results/`.

**Expected v3.1 csynth** (my estimate from the v3 report minus the removed operators; csynth must confirm):
* LUT about 190–210 K (70–77 %)
* DSP unchanged at about 1,220
* clock limited by the conv engine, at about 3.4–3.65 ns in HLS

### About the 143,199,691-cycle latency in csynth.rpt
That figure is a static worst case: `CMD_LOOP` tripcount max = 160 times the maximum latency of the longest op at full width. It is not the frame time. The per-frame number comes from the cycle model (6.4 M cycles) and has to be measured. In RTL, use cosim at 32×96 and compare against the model's 0.17 M cycles at that size. On the board, read a cycle counter.

### The user's v3.1 (`LiteGRAFT_v3_1_Epilogue_Resize_Optimization`): reviewed and not used as-is
Its own csynth meets 3.65 ns, but LUT is still **327,843 (120 %)** and DSP is 1,058.

* **Throughput.** It removes `PIPELINE II=1` from `EP_LOOP` and `RS_PIX` and pipelines a 4-lane inner loop instead. Each output group now takes 8 inner iterations, and csynth reports `EP_LOOP` iteration latency 24: `ep_stage` goes from 175,631 to 4,214,786 cycles per call, and resize goes from about 0.1 M to 2.0 M. With the cycle model that is **about 68 M cycles per frame, ≈ 3 fps**.
* **Cause not removed.** The variable bit-selects that cause the barrel shifters are still there (`o = half*16 + ch` with `ch` now a loop variable). It uses fewer lanes, so it has fewer shifters, but the 4 remaining lanes still cost about 108 K LUT.
* **`corr_op`.** Unchanged, so still II = 2.

v3.1 here keeps every loop at II=1 and full throughput, and removes the shifters themselves.

## 6. v3.2: after the first real v3.1 csynth (OSU, Vitis HLS 2020.2)

### What the v3.1 csynth showed
* LUT 203,558 (74 %), DSP 1,220 (48 %), FF 202,524 (37 %), BRAM18 796 (44 %). Every engine is a single instance.
* Clock 5.54 ns (180 MHz). The only module over the 3.65 ns budget is `resize_op`.
* II = 2 on `CORR_LD`, `CORR_LDL` and `CORR_PIX`.
* Stall-enable fanout: 34 K in `pw_stage` and 30 K in `dw3_rows`.

### Fixes in v3.2
* **`resize_op` timing.** The critical path was the Bresenham x-position update, which did two add-compare-subtract steps in one cycle and was carried from one iteration to the next. v3.2 changes it in three ways:
  * The two-step quotient and remainder are precomputed outside the loop.
  * The pixel-1 position comes straight from the pixel-0 registers (`xq0 + q + (xr0 >= xden − r)`).
  * The next beat's pixel-0 position is computed one beat ahead, with both remainder candidates added in parallel and selected by sign. The carried path is now one adder plus a mux.
  
  I checked the stepping exhaustively against the exact `floor(x·(iw−1)·256/(ow−1))` for every iw ≤ 119 and ow ≤ 259, and found 0 mismatches.
* **Correlation II.** HLS reported a store-to-store dependence between the two writes of one iteration (addresses 2bx and 2bx+1). `DEPENDENCE inter false` is now set on `rfa`/`rfb` (`CORR_LD`), `lf` (`CORR_LDL`) and `crow` (`CORR_PIX`). This is safe because inside those loops each address is written exactly once and never read. The reads happen in later loops.
* **Fanout.** `run_hls.tcl` takes `HLS_PIPE_STYLE=frp` (`config_compile -pipeline_style frp`, which Vitis HLS 2020.2 supports). That gives free-running pipelines without a global stall-enable net. The default remains `stp`, and an frp build goes into `lg_accel_5ns_frp/`, so both can be synthesised side by side. Even if it is left at stp, Vivado `phys_opt_design` replicates high-fanout nets.
* **`check_ii.py`.** It now reads each log once (the earlier version counted messages three times).

### v3.2 real csynth (OSU)
* Resources: DSP 1,220 (48 %), LUT 204,932 (75 %), FF 205,470 (37 %), BRAM18 841 (46 %).
* Timing: HLS estimate 3.65 ns, which meets the 3.65 ns budget (5 ns minus 1.35 ns uncertainty).
* II: 1 on every loop. `check_ii.py` reports RESULT: OK.
* frp vs. stp: the results were identical, so 2020.2 did not apply frp to these loops.
* Full 224×784 C-simulation is bit-exact (`results/tb_full_224x784.log`).

**Next check: Vivado place-and-route.** Run `HLS_STEP=impl` after csynth. It runs `export_design -flow impl` with `-vivado_phys_opt all`, which replicates the 20–34 K fanout pipeline-enable nets. Post-route WNS ≥ 0 at 5 ns is the real 200 MHz sign-off. The reports land in `lg_accel_5ns/solution1/impl/report/verilog/` (`lg_accel_top_export.rpt` and the timing and utilisation reports).
