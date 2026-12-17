# LiteGRAFT project archive

Everything produced while taking LiteGRAFT v2 (a 167K-parameter GRAFT-Stereo variant) from a
PyTorch model to an INT8 Vitis HLS accelerator for the ZCU102.

| Folder | Contents |
|---|---|
| `model/` | LiteGRAFT v2 reference PyTorch model (`graft_stereo_dw_pw_v2.py`, encoders, update block, correlation) |
| `hls_versions/` | Every HLS package, unpacked: v3.0, v3.1, v3.2, v3.2.1, v3.3.2, v3.3.3, v3.3.4, v3.3.5, v3.3.6, v3.3.7, **v3.3.8** (latest: 64.3 % LUT, cosim PASS) |
| `qat/` | INT8 calibration and QAT: integer PyTorch model (`lgq/intmodel.py`), range calibration, trainer, HLS weight exporter, verification JSONs, FP32 checkpoint, earlier QAT packages |
| `results/` | Real Vitis HLS 2020.2 csynth / cosim / check_ii runs from the OSU server (labelled by version), QAT and EPE results from OSC |
| `tools/` | `model_estimates_v338.py`: cycles and fps for any resolution, calibrated on three RTL cosims |
| `figures/` | Architecture diagrams, utilization and EPE charts (PNG + SVG) and the scripts that draw them |

Design notes: [`../docs/litegraft/ARCHITECTURE.md`](../docs/litegraft/ARCHITECTURE.md),
[`OPTIMIZATIONS.md`](../docs/litegraft/OPTIMIZATIONS.md), [`RESULTS.md`](../docs/litegraft/RESULTS.md).

The generator inside each HLS package (`tools/lg_program.py`) is now the `lgaccel` library at the
repository root; `tests/test_regression.py` checks the library reproduces the v3.3.8 generator byte
for byte.
