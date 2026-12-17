# Measured results

## Synthesis and co-simulation (OSU server, Vitis HLS 2020.2, ZCU102, 5 ns target)
| Run folder (`litegraft/results/OSU_server_runs/`) | What it is |
|---|---|
| `v3.1_and_v3.2_runs/` | Before timestamped naming: v3.1 csynth (`csynth.log`, `check_ii.txt`, `syn_report.zip`), v3.2 csynth with both pipeline styles (`*_frp`, `*_stp`), v3.2 cosim (`cosim.log`, `lg_accel_top_*.rpt`) |
| `run_20261215T172535_v3.2_cosim_112x392` | v3.2 cosim at 112x392: PASS, 1.78M cycles |
| `run_20261215T192503_v3.2_cosim_trained_32x96` | v3.2 cosim with the trained QAT weights at 32x96: PASS |
| `run_20261215T200002_v3.3_csynth` | v3.3 (first upsampler): 42.7 ns, LUT 85 % |
| `run_20261215T202229_v3.3.1_csynth` | v3.3.1: 3.65 ns, LUT 86 % |
| `run_20261215T204415_v3.3.2_csynth` | v3.3.2: 3.65 ns, LUT 83 % |
| `run_20261215T214825_v3.3.4` | **v3.3.4**: csynth (`syn_report`), `check_ii`, cosim PASS |

v3.3.4 csynth: DSP 1,252 (50 %), LUT 187,583 (68 %), FF 210,127 (38 %), BRAM18K 995 (55 %),
3.65 ns estimate, II = 1 on every pipelined loop.
v3.3.4 cosim 32x96 with trained weights: `PASS: HLS top == reference on all 1405440 arena bytes`
and `C/RTL co-simulation finished: PASS`, about 213K cycles (upsampler 2,255).

v3.2 cosim at 112x392: PASS, 1.78M cycles (6.7 % above the cycle model). Projected 224x784:
6.76M cycles, about 29.6 fps at 200 MHz; realistic board range 22-30 fps depending on DDR.
Chart: `litegraft/results/v3.2_summary/LiteGRAFT_v3_2_cosim_latency.png`.

## Accuracy (OSC, 100 held-out pairs, 4.05M valid pixels, EPE in px)
| Model | Iter 1 | Iter 2 | Iter 3 (final) |
|---|---:|---:|---:|
| FP32 checkpoint (11302026_v2) | 0.498 | 0.394 | **0.372** |
| INT8, calibration only (PTQ) | 0.553 | 0.468 | 0.475 |
| INT8 after QAT (2,000 steps, integer-forward STE) | 0.535 | 0.427 | **0.404** |
| INT8 after QAT + hardware integer upsampler | | | **0.404** (max 0.063 px difference vs float upsample) |

Files: `litegraft/results/QAT_and_EPE/` (`LiteGRAFT_v2_INT8_summary_20261215.zip` = PTQ,
`LiteGRAFT_v2_QAT_results_20261215.zip` = QAT checkpoints and eval, `LiteGRAFT_v3_3_UPS_eval_20261215.zip`
= upsampler EPE, `LiteGRAFT_v2_QAT_Cosim_32x96.zip` = trained-weight cosim).

Bit-exactness: the PyTorch integer model (`lgq/intmodel.py`) matches the C++ reference and the HLS
C-sim at 32x96, 64x208 and 224x784 with the real checkpoint
(`litegraft/qat/LiteGRAFT_QAT_Recalibration/verification/`).

## v3.3.5 to v3.3.8 (OSU csynth, 5 ns and 4 ns targets)
| Version | LUT | DSP | Clock est. | Notes |
|---|---:|---:|---:|---|
| v3.3.5 | 216.6K (79.0 %) | 1,508 | 3.65 ns | PW 16x48, 4-pixel packing |
| v3.3.6 | 201.9K (73.7 %) | 1,508 | 3.65 ns | PW DSP chains, adder-free packing |
| v3.3.7 | 185.9K (67.8 %) | 1,540 | 3.65 ns | epilogue and /127 on DSP |
| **v3.3.8 @ 5 ns** | **176,134 (64.3 %)** | 1,558 (61.8 %) | 3.65 ns | FF 227,693 (41.5 %), BRAM18K 1,109 (60.8 %) |
| v3.3.8 @ 4 ns | 179,044 (65.3 %) | 1,558 (61.8 %) | 3.06 ns | FF 245,991 (44.9 %) |

Cosim 32x96: v3.3.4 213,012 cycles, v3.3.8 186,108 cycles (PASS, -12.6 %).
Full-size cosim 224x784 (v3.3.4, OSC): **6,996,444 cycles = 28.6 fps @ 200 MHz**, 4 % above the model.
v3.3.8 model: 4.91M cycles = 40.7 fps @ 200 MHz / 50.9 @ 250 MHz; projected with the measured
offset ~39 / ~49 fps (`litegraft/tools/model_estimates_v338.py`).
Per-module tables: `litegraft/hls_versions/v3.3.8/RESULTS_v3_3_8.md`; reports:
`litegraft/results/v3.3.8_csynth/{5ns,4ns}/`.
