# Optimisation history: from the failing baseline to v3.3.4

All synthesis numbers are real Vitis HLS 2020.2 csynth results on the OSU server, ZCU102,
5 ns target clock (3.65 ns HLS budget after 1.35 ns uncertainty). Full write-ups live in each
version's `docs/DIAGNOSIS_AND_ARCHITECTURE.md`.

## Summary table

| Version | DSP | LUT | Clock (HLS est.) | II | Main change |
|---|---:|---:|---:|---|---|
| Baseline (pre-upsampler top) | 3,080 (122 %) | 361,945 (132 %) | 10.20 ns (98 MHz) | 8 misses | Separate engines per call site |
| v3 | 1,218 (48 %) | 699,287 (255 %) | 21.55 ns | II = 2 in corr | One shared fused DW/PW engine |
| v3.1 | 1,220 (48 %) | 203,558 (74 %) | 5.54 ns | II = 2 in corr | Removed runtime-variable bit selects |
| v3.2 | 1,220 (48 %) | 204,932 (75 %) | 3.65 ns | 1 everywhere | Resize timing, corr II, fanout |
| v3.3 | 1,256 (50 %) | 231,965 (85 %) | 42.7 ns | | Added convex upsampler (UPS) |
| v3.3.1 | 1,238 (49 %) | 235,078 (86 %) | 3.65 ns | 1 | UPS split into 4 dataflow stages |
| v3.3.2 | 1,238 (49 %) | 226,157 (83 %) | 3.65 ns | UPS_ASM II = 2 | UPS LUT trims |
| v3.3.3 | 1,246 | 189,904 (69 %) | 3.65 ns | UPS_ASM II = 2 | dw7 weight unpack unrolled |
| **v3.3.4** | **1,252 (50 %)** | **187,583 (68 %)** | **3.65 ns** | **1 everywhere** | UPS single write, DSP divider |

## Baseline: why it failed
- **Duplicated engines.** HLS builds one instance per call site it cannot merge: `lg_pw_layer` existed 4 times (268 DSP each), `lg_dw_layer` 4 times, plus a 1,312-DSP encoder-only engine. Five conv datapaths where one was intended.
- **Clock.** AXI read, add and write on the same bundle chained in one cycle (`bus read w32 -> add -> bus write w32`).
- **Throughput (about 0.1 fps).** Weight and activation tiles reloaded from DDR one byte per cycle (333-cycle iterations for 4 cycles of MACs); BN, ReLU and residual done as separate DDR passes; a 13 MB INT32 cost volume written once and read 3 times.
- A suggested "R1" fix (8x8 recurrent PW + ALLOCATION pragma) was checked: numerically identical but it fixes none of the above.

## v3: one shared engine (the architecture change)
- One command-driven DW -> PW -> epilogue DATAFLOW engine runs every conv layer. One call site per function, so one instance each (confirmed by `check_ii.py`).
- 2 px x 16 ch INT8 beats, PW 16x32 array, INT8 DSP packing (2 MACs per DSP).
- BN folded into requant; requant shifts limited to {8, 16, 24} (3:1 mux instead of a 48-bit barrel shifter per lane).
- `EXPRESSION_BALANCE off` in MAC loops so sums map onto the DSP48 post-adder cascade, not LUT adder trees.
- GRU context projections folded into the gate convs (exact for separable convs, removes 9 layers).
- GRU blend `(127h + z(q - h)) / 127`: one DSP per lane instead of two.
- Correlation computed on the fly; no cost volume.
- 5 AXI bundles instead of 15, reads and writes never on the same bundle.
- Result: DSP fixed (1,218), but LUT exploded to 699K.

## v3.1: LUT fix
Root cause: **a bit select whose position is a runtime value** (`word.range(var*32 ...)`) turns into a
full-width barrel shifter (`lshr` + 2047-bit `select`).
- `ep_stage`: 32 lanes each shifting a 2048-bit word (about 270K LUT). Fix: 2:1 mux to pick the 512-bit half, then constant offsets.
- `resize_op`: 64 shifts of 256-bit beats plus a loop-carried partial write (about 210K LUT and the 21.55 ns path). Fix: 2:1 half mux, per-pixel half-row buffers, separate burst write loop, separable bilinear blend.
- `dw7_rows`: variable slot index (about 17K LUT). Fix: explicit 8:1 `switch` mux.
- `corr_op` buffers bound as true dual-port RAM.

## v3.2: timing closure
- `resize_op` x-stepper: precomputed quotient and remainder, pixel-1 from pixel-0 registers, next position computed a beat ahead with both candidates in parallel. Carried path = one adder + mux. Checked exhaustively against the exact formula.
- Correlation II = 2 -> 1: `DEPENDENCE inter false` on buffers written once and read only in later loops.
- Optional `HLS_PIPE_STYLE=frp` for the 20-34K stall-enable fanout nets.
- Result: 3.65 ns, II = 1 on every loop, LUT 75 %. Cosim at 112x392 passed, 6.7 % above the cycle model.

## v3.3 to v3.3.4: convex upsampler under the LUT budget
- **v3.3** adds `LG_OP_UPS = 5` and the mask head (3 commands). EPE unchanged (0.4041 with integer UPS vs float host upsample). But an unrolled divide and MAC chain sat in one cycle: 42.7 ns.
- **v3.3.1** splits UPS into 4 dataflow stages (front, lanes, divider, assembly), a systolic divider with explicit stage registers, 2 lanes. 3.65 ns, II = 1, but LUT 86 %.
- **v3.3.2** trims UPS: LUTRAM triple-buffered tap beats, 22-bit divider remainder, shift-in output assembly.
- **v3.3.3** found a 30K-LUT problem present since v3.2: the `dw7_rows` 49-tap weight-unpack loop was not unrolled, so HLS built 1568-bit variable shifters. Unrolled it (dw7 54K -> 21K LUT), dropped redundant dw7 edge masks, and replaced `delta << shift` in `disp_op` with a DSP multiply. LUT 69 %.
- **v3.3.4** gives `ups_asm` a single stream-write site (two writes per iteration caused II = 2) and replaces the long divider with an exact reciprocal-ROM divider on DSPs (checked for every denominator by `tools/check_ups_recip.py`). **LUT 68 %, DSP 50 %, 3.65 ns, II = 1 everywhere, cosim PASS.**

## Lessons that apply to any further change
1. Never index a wide `ap_uint` with a runtime value. Use small muxes and constant offsets.
2. Check that every loop under a pipeline is meant to be unrolled; a rolled loop inside can become huge shifters.
3. HLS may not split long unrolled compare/subtract chains in an II = 1 loop: add explicit stage registers.
4. One stream write site per loop iteration.
5. Keep every engine to one call site so HLS cannot duplicate it.
6. Run `check_ii.py` after every csynth: it flags II misses, duplicates and the clock.

## Options considered and rejected
- 16-output-lane PW array: saves 256 DSP but drops to about 23.5 fps, too close to 20 fps after DDR stalls.
- Weight prefetch across commands: under 0.6 % gain.
- The alternative `LiteGRAFT_v3_1_Epilogue_Resize_Optimization` package (4-lane epilogue inner loop): met timing but LUT 120 % and epilogue latency 24x worse.
