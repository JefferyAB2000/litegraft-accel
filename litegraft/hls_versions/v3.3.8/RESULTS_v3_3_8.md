# LiteGRAFT v3.3.8 accelerator: results and what changed

Target: ZCU102 (xczu9eg-ffvb1156-2-e), Vitis HLS 2020.2. Input 224×784,
features 56×196, 3 GRU iterations, convex 4× upsampler. All numbers come
from real csynth and cosim runs on the OSU server unless marked *model*.

## Headline

| | v3.3.4 (start) | v3.3.8 @ 5 ns (200 MHz) | v3.3.8 @ 4 ns (250 MHz) |
|---|---|---|---|
| LUT | 187,583 (68.4 %) | **176,134 (64.3 %)** | 179,044 (65.3 %) |
| FF | 210,127 (38.3 %) | 227,693 (41.5 %) | 245,991 (44.9 %) |
| DSP48E2 | 1,252 (49.7 %) | 1,558 (61.8 %) | 1,558 (61.8 %) |
| BRAM18K | 995 (54.6 %) | 1,109 (60.8 %) | 1,109 (60.8 %) |
| HLS clock estimate | 3.650 ns | 3.650 ns | 3.057 ns |
| Loops at II=1 | all | all (stem repack II=2 by design) | all |
| Cycles / frame, 224×784 (*model*) | 6.72 M | 4.91 M | 4.91 M |
| fps (*model*) | 29.8 | **40.7** | **50.9** |
| 32×96 cosim | PASS, 213,012 cycles | PASS, 186,108 cycles (−12.6 %) | n/a |

The v3.3.4 full-size 224×784 cosim (OSC) measured 6,996,444 cycles, which
is 28.6 fps at 200 MHz and 4 % above the model. If v3.3.8 sits the same
4 % above its model, it projects to about 5.1 M cycles, **~39 fps at
200 MHz and ~49 fps at 250 MHz**. The v3.3.8 full-size cosim will confirm this.

Every version is bit-exact against the C++ reference model and the Python
golden model, so outputs and EPE are unchanged from v3.3.4 (EPE 0.4041 on 100
held-out pairs).

## Per-module utilization (csynth)

### 5 ns (200 MHz)
| module | LUT | FF | DSP | BRAM18K |
|---|---|---|---|---|
| **Conv engine (DW/PW/epilogue)** | 114,570 | 147,463 | 1,309 | 442 |
| &nbsp;&nbsp;↳ DW stage (3x3 + 7x7 rows) | 51,765 | 64,812 | 380 | 196 |
| &nbsp;&nbsp;↳ PW stage (16x48 MAC array) | 30,600 | 54,611 | 769 | 0 |
| &nbsp;&nbsp;↳ Epilogue stage | 25,845 | 18,962 | 160 | 0 |
| &nbsp;&nbsp;↳ Stream readers/writer + FIFOs | 6,360 | 9,078 | 0 | 246 |
| **Correlation** | 22,116 | 31,958 | 146 | 142 |
| **Upsampler** | 17,749 | 17,565 | 24 | 154 |
| &nbsp;&nbsp;↳ Front end | 6,002 | 6,083 | 0 | 12 |
| &nbsp;&nbsp;↳ Subpixel lanes | 1,785 | 1,883 | 18 | 0 |
| &nbsp;&nbsp;↳ Divider | 1,911 | 2,089 | 6 | 4 |
| &nbsp;&nbsp;↳ Output assembly | 2,541 | 1,538 | 0 | 0 |
| &nbsp;&nbsp;↳ DDR readers/writer, buffers, FIFOs | 5,510 | 5,972 | 0 | 138 |
| **Resize** | 5,880 | 3,535 | 68 | 46 |
| **Disparity update** | 3,587 | 3,724 | 8 | 0 |
| **Param loader + glue** | 12,232 | 23,448 | 3 | 325 |
| &nbsp;&nbsp;↳ Conv param loader | 2,083 | 11,788 | 1 | 0 |
| &nbsp;&nbsp;↳ AXI masters + control | 6,108 | 4,897 | 0 | 108 |
| &nbsp;&nbsp;↳ Weight buffers (DW/PW/epilogue) | 288 | 2,304 | 0 | 217 |
| &nbsp;&nbsp;↳ Top-level FSM + misc | 3,753 | 4,459 | 2 | 0 |
| **Total** | 176,134 | 227,693 | 1,558 | 1,109 |

### 4 ns (250 MHz)
| module | LUT | FF | DSP | BRAM18K |
|---|---|---|---|---|
| **Conv engine (DW/PW/epilogue)** | 116,331 | 160,909 | 1,309 | 442 |
| &nbsp;&nbsp;↳ DW stage (3x3 + 7x7 rows) | 51,763 | 70,468 | 380 | 196 |
| &nbsp;&nbsp;↳ PW stage (16x48 MAC array) | 32,210 | 61,097 | 769 | 0 |
| &nbsp;&nbsp;↳ Epilogue stage | 25,879 | 19,768 | 160 | 0 |
| &nbsp;&nbsp;↳ Stream readers/writer + FIFOs | 6,479 | 9,576 | 0 | 246 |
| **Correlation** | 22,302 | 32,374 | 146 | 142 |
| **Upsampler** | 18,065 | 19,188 | 24 | 154 |
| &nbsp;&nbsp;↳ Front end | 6,016 | 6,430 | 0 | 12 |
| &nbsp;&nbsp;↳ Subpixel lanes | 1,913 | 2,238 | 18 | 0 |
| &nbsp;&nbsp;↳ Divider | 1,911 | 2,202 | 6 | 4 |
| &nbsp;&nbsp;↳ Output assembly | 2,616 | 1,848 | 0 | 0 |
| &nbsp;&nbsp;↳ DDR readers/writer, buffers, FIFOs | 5,609 | 6,470 | 0 | 138 |
| **Resize** | 5,786 | 3,690 | 66 | 46 |
| **Disparity update** | 3,555 | 3,896 | 8 | 0 |
| **Param loader + glue** | 13,005 | 25,934 | 5 | 325 |
| &nbsp;&nbsp;↳ Conv param loader | 2,066 | 11,789 | 0 | 0 |
| &nbsp;&nbsp;↳ AXI masters + control | 6,108 | 4,897 | 0 | 108 |
| &nbsp;&nbsp;↳ Weight buffers (DW/PW/epilogue) | 288 | 2,304 | 0 | 217 |
| &nbsp;&nbsp;↳ Top-level FSM + misc | 4,543 | 6,944 | 5 | 0 |
| **Total** | 179,044 | 245,991 | 1,558 | 1,109 |

In the 5 ns build, DW splits as dw3_rows ≈ 31.5K LUT (180 BRAM, 176 DSP) and
dw7_rows ≈ 20.0K LUT (16 BRAM, 204 DSP). Grouping follows the v3.3.4
slide: weight buffers, AXI masters, the parameter loader and the top FSM go
to "Param loader + glue".

## Per-version path (5 ns csynth)

| version | LUT | DSP | what changed |
|---|---|---|---|
| v3.3.4 | 187.6K (68.4 %) | 1,252 | starting point: UPS upsampler, dw7 fix |
| v3.3.5 | 216.6K (79.0 %) | 1,508 | speed: PW 16×48, 4-pixel packing, 250 MHz option |
| v3.3.6 | 201.9K (73.7 %) | 1,508 | PW unbroken DSP chains, shared P4 routing, adder-free packing |
| v3.3.7 | 185.9K (67.8 %) | 1,540 | epilogue on DSP, divide-by-127 on DSP, stem and PW trims |
| v3.3.8 | 176.1K (64.3 %) | 1,558 | correlation: unsigned shifts, shift-register buffer, narrow widths |

## What was done

### Speed (v3.3.5)
1. **PW array 16×32 → 16×48** (`LG_OL=48`). The 40- and 48-channel GRU and
   motion convs now take one pass instead of two, and 94/96 channels take two
   instead of three. +256 DSP. Each PW weight word is stored as three
   2048-bit slices, because Vitis 2020.2 rejects any `ap_uint` wider than
   4096 bits.
2. **4 pixels per data word for the ≤8-channel encoder layers** (`LG_F_P4I`,
   `LG_F_P4O`).
   - The stem output is repacked when it is written.
   - layer1 runs at 4 px/beat, and layer2.0 reads packed input at stride 2.
   - The host duplicates the per-channel parameters for lanes 8..15.
   - The fnet cost drops from 0.82M to 0.55M cycles per image, and DDR traffic
     from 259 to 223 MB per frame.
3. **250 MHz build option**: `HLS_CLK=4`.

### LUT recovery (v3.3.6 – v3.3.8), all bit-exact
4. **DSP packing without an adder.** `hi·2¹⁹ + lo` is now a bit concat plus
   an 8-bit decrement, replacing a 27-bit adder in front of about 360 DSPs.
   The 7×7 stem computes the decrement once per window column.
5. **One unbroken DSP cascade per PW output.** The 4-pixel mode taps the
   chain after 8 terms, instead of splitting the chain and re-joining it in
   LUTs.
6. **Shared 4-pixel column routing** in DW 3×3 for stride 1 and stride 2,
   with one validity mask.
7. **Epilogue.** The accumulator is 24 bits, so `acc·M + B` fits one
   DSP48E2. Round(n/127) for the GRU blend is an exact reciprocal multiply on
   a DSP, replacing a compare chain.
8. **Correlation.**
   - The shift amounts are unsigned. A signed `int` shift made HLS build an
     extra left-shift path for each of the 20 shifters.
   - The dot-product buffer is a shift register.
   - The datapath is 22/36 bits wide instead of 32/48.
   - Rounding is a single add with a sign carry-in.
9. **24-bit PW accumulators.**

### Verification
- tb_ops: 43 randomized per-op tests, including 4-pixel packing and
  full-range correlation.
- tb_full 32×96: matches the reference on every arena byte
  (FNV64 3eeaef0c23a9c300).
- UPS golden: matches.
- schedule_check against the PyTorch-structured reference: PASS, and every
  mutation is detected.
- RTL cosim 32×96: PASS.

## Notes
- The LUT figures are HLS estimates. Post-route numbers will come from the
  Vivado run on the lab PC (LiteGRAFT_v3_3_8_vivado.zip).
- Figures: `figures/` (utilization plot and table for both clocks, plus the LUT/fps history).
  Script: `fig_v338_utilization.py [out_dir] [5ns|4ns]`, which is self-contained and needs only matplotlib.
