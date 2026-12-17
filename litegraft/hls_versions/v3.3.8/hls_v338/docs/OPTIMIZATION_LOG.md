# LiteGRAFT v2 accelerator: optimization log (v3 → v3.3.5)

Target: ZCU102 (xczu9eg-ffvb1156-2-e), Vitis HLS 2020.2, input 224×784,
3 GRU iterations, ≥200 MHz, ≥20 fps, total LUT < 80 %.
All the numbers marked *csynth* come from real runs on the OSU server.
The cycle numbers come from `tools/lg_program.py`; cosim measured about
7 % above the model at 112×392.

| version | change | LUT | DSP | clock est. | cycles/frame (224×784) | fps @200 MHz |
|---|---|---|---|---|---|---|
| baseline (Dec report) | per-layer engines | 362K (132 %) | 3080 (122 %) | ~98 MHz | n/a | n/a |
| v3 | one shared DW→PW→epilogue engine, command driven | 699K (255 %) | 1218 | 46 MHz | n/a | n/a |
| v3.1 | epilogue/resize rewritten without variable shifters | 204K | 1218 | 5.54 ns | n/a | n/a |
| v3.2 | resize re-pipelined, every loop II=1 | 205K (75 %) | 1220 (48 %) | 3.65 ns | 6.58M (cosim-calibrated) | ~30 |
| v3.3.1 | + UPS convex upsampler opcode (4 stages) | 235K (86 %) | n/a | 3.65 ns | 6.86M | ~29 |
| v3.3.3 | dw7 unpack unrolled, disp shift on DSP | 190K (69 %) | 1246 | 3.65 ns | 6.72M | ~29.8 |
| v3.3.4 | UPS single write, DSP reciprocal divider | ~68 % | ~50 % | 3.65 ns | 6.72M (cosim PASS) | ~28–30 |
| **v3.3.5** | PW 16×48 + 4-pixel packing + 250 MHz option | *pending* | ~1,500 (est.) | *pending* | **4.91M** | **40.7** (50.9 @250 MHz) |

## v3 – shared engine (architecture)
- One command-driven conv engine (`LG_OP_CONV`) runs every conv in the
  network: the feature/context encoders, the GRU convs, the motion encoder,
  the flow head and the mask head. Correlation, resize, disparity update
  and upsampling are separate opcodes.
- DATAFLOW pipeline: rd_input → DW (3×3/1×1 or 7×7) → PW array →
  epilogue (BN-folded requant, residual, activation, GRU blend) → write.
- INT8 DSP packing: two pixels share each weight, `pack2(x1,x0) = x1·2^19 + x0`,
  so one DSP does 2 MACs.
- Correlation is computed on the fly (no cost volume in DDR).
- GRU gates: the 127h + z(q−h) blend takes one DSP per lane.

## v3.1 / v3.2 – LUT and timing
- No runtime-variable `.range()` on wide `ap_uint` anywhere; v3 had built
  2048-bit barrel shifters (699K LUT). The fix is 2:1 half muxes plus
  constant offsets.
- resize_op re-pipelined (5.54 ns → 3.65 ns); every loop reaches II=1.

## v3.3.x – upsampler (UPS opcode) and LUT recovery
- UPS (`LG_OP_UPS`) reads the engine-native mask beats (group = tap) and
  runs as 4 dataflow stages, so no stage has a long combinational chain.
- The exp LUT is 16-bit with 17-bit entries; EPE is unchanged (0.4041 on 100
  held-out pairs).
- v3.3.2: tap beats moved to LUTRAM triple buffers; the output assembly
  became a shift register.
- v3.3.3: the dw7 49-tap weight unpack is fully unrolled. Rolled, it had
  built 1568-bit shifters, about 30K LUT, present since v3.2.
- v3.3.3: the disparity `delta << shift` became a DSP multiply.
- v3.3.4: a single stream write site in ups_asm (it had been II=2).
- v3.3.4: the exact divide runs on DSPs, via a reciprocal ROM, one multiply
  and a ±1 correction, instead of a 4.4K-LUT long divider.

## v3.3.5 – speed (this version)
### 1. PW array 16×32 → 16×48 (`LG_OL`, lg_accel.h)
- The GRU, motion and head convs were PW-bound: 40/96/94-channel outputs
  padded to 32-wide passes. With 48 outputs per pass, 40, 48, 94 and 96
  output channels take 1, 1, 2 and 2 passes instead of 2, 2, 3 and 3.
- Cost: +256 DSP (512 → 768 in the array). The LUT estimate is about +11K
  (weight word 4096 → 6144 bits, epilogue 3:1 group mux).
- The parameter blob layout changed: a PW word is now `LG_OL/2` = 24 beats.
  `ref_model`, `tb_ops`, `lg_program.py` and the QAT export must agree.
- The model goes from 6.72M to 5.44M cycles (36.8 fps).

### 2. 4-pixel packing ("P4") for ≤8-channel encoder layers
- In P4 a beat holds 4 px × 8 ch, byte `p*8 + c`, with W/4 beats per row.
  The matching encoder's 8-channel layers ran at full resolution with half
  of every beat empty.
- Flags `LG_F_P4I` and `LG_F_P4O` select the mode:
  - stem: normal in, output repacked to P4 in wr_output (two beats → one,
    II=2 at half the beats).
  - layer1 (4 convs): P4 in and out. DW computes 4 px/beat; PW splits each
    16-term sum into two 8-term halves (pixels 0/2 and 1/3), so it reuses
    the same DSPs.
  - layer2.0 downsample and conv1: P4 in, stride 2, normal out. One output
    beat per input beat.
- The host duplicates the per-channel parameters of channels 0..7 into
  lanes 8..15. Nothing else changes in the datapath.
- The added logic is a 3:1 column mux in dw3 (about 2K LUT est.), a
  32-byte output mux, and the PW half-sum split.
- Fnet goes from 0.82M to 0.55M cycles per image, and the frame from 5.44M
  to 4.91M (40.7 fps). DDR drops from 259 to 223 MB per frame.
- Packing the stem input (the image) would save another 89K cycles, but it
  needs a 4-pixel 7×7 path (about 2× the dw7 DSPs). Not done.

### 3. 250 MHz build option
- Run `HLS_CLK=4 HLS_STEP=csynth vitis_hls -f scripts/run_hls.tcl`. It
  builds into the project dir `lg_accel_4ns`, with the uncertainty kept at
  27 % of the period. Then run `check_ii.py <sol> 4`.
- The 5 ns build estimates 3.65 ns, so 4 ns should close with deeper
  pipelines, at some FF/LUT cost. That has to be confirmed by csynth and
  then by place and route.
- 4.91M cycles at 250 MHz → 50.9 fps (model; cosim ran about 7 % over).

### Verification (C-sim, all bit-exact)
- tb_ops: 41/41, including 9 new P4 cases (stride 1/2, k1/k3, aux,
  co5, k7 stem repack, 2-group repack). Mutation tests on the P4 PW
  mapping, output byte map, column routing and repack are all caught.
- tb_full 32×96: the HLS top matches the reference model on all
  1,159,680 arena bytes.
- The packed and unpacked programs (`--no-pack4`) give identical fmaps,
  hidden states and Q8/full-resolution disparity.
- UPS golden (7×23, 56×196): 0 mismatches. schedule_check 64×192: PASS,
  and all 7 deliberate schedule bugs are detected.

## v3.3.6 – LUT trims (v3.3.5 csynth: 216.6K LUT = 79.0 % at 5 ns, 80.2 % at 4 ns)
The v3.3.5 operator report showed where the growth over v3.3.4 came from:
PW +15.5K (P4 split chains: 64 broken cascades, 96 39-bit re-join adds),
DW3 +11K (1,284 byte selects of the P4 column routing), epilogue +1.2K
(3:1 group select).
- pack2 without an adder: low 19 bits = lo, top 8 bits = hi - (lo<0).
  Removes one 27-bit fabric add per DSP-packed pair (dw3 144, dw7 ~196,
  pw 16, corr).
- PW: unbroken 16-term cascade per output, tap after 8 terms for outputs
  0..7 only, one subtract for the other P4 half.
- DW3: shared P4 routing for stride 1/2; one validity mask after the mux.
- Expected about -12 to -16K LUT (estimate; csynth on OSU pending).

## v3.3.6 result (OSU csynth)
5 ns: LUT 201,906 (73.7 %), 4 ns: 206,862 (75.5 %), DSP 1,508, all II=1.
dw3 38.2K -> 31.5K, pw 38.1K -> 32.1K (cascades unbroken: 48 heads + 720 MACs).

## v3.3.7 – epilogue / correlation / stem trims
- Epilogue: 24-bit accumulator input -> acc*M+B on one DSP; divide-by-127
  for the GRU blend as an exact reciprocal multiply on a DSP (+32 DSP).
- Correlation: round-half-away divide by 2/4 as one add with sign carry-in.
- 7x7 stem: packing decrement once per column in a parallel window.
- PW: 24-bit accumulators.
- Estimate about -6 to -9K LUT (csynth pending).

## v3.3.7 result (OSU csynth)
5 ns: LUT 185,936 (67.8 %), 4 ns: 189,964 (69.3 %), DSP 1,540 (61 %), all II=1.
ep 36.9K -> 25.8K, pw 32.1K -> 30.6K, dw7 21.4K -> 20.0K, corr 33.9K -> 31.9K.

## v3.3.8 – correlation trims
- Unsigned shift amounts (removes HLS's left-shift branch of `>> int`).
- Shift-register dot buffer; 22/36-bit datapath widths.
- Expected about -3 to -5K LUT (csynth pending).

## Why PW utilisation stays around 40 %, and what is left
- With a 16×48 array, the GRU convs are no longer PW-bound. They are
  load-bound: the DW stage takes one 256-bit beat per cycle. gru08 reads 16
  channel groups × 56×98 beats, about 88K cycles, while the PW needs only
  about 59K. A bigger array raises absolute throughput but not the
  percentage.
- Remaining big items at 224×784, out of 4.91M cycles:
  - cnet: 1.15M. Stem and layer1 run at full resolution with 24 channels;
    the stem is epilogue-bound with cgo=2.
  - GRU: 1.04M, DW/load-bound.
  - fnet: 1.1M.
  - corr: 0.46M.
- Next levers, not done:
  - A 2-beat/cycle DW input path (wider line buffers, about +10K LUT).
  - A second epilogue lane for the 24-channel cnet stem.
  - Two iterations instead of three; this changes accuracy and needs an
    EPE check.

## How the papers stay below 60 % LUT
- ERAFT is about 46 % LUT-equivalent on a ZCU102, and RAFT-Lite 47 %. Both
  are fixed-function RTL: each layer's shape is hard-wired, so there are no
  runtime-configurable muxes, address generators or command decode.
- They put adds and accumulators in DSP cascades and all buffers in BRAM.
- They have no HLS control overhead (FSMs, stream handshakes).
- Our engine pays LUTs for being one runtime-configurable engine for every
  layer. In return it needs fewer DSPs and the same bitstream serves any
  resolution.
