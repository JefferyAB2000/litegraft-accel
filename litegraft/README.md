# LiteGRAFT project archive

Everything produced while taking LiteGRAFT v2 (a 167K-parameter GRAFT-Stereo variant) from a
PyTorch model to an INT8 Vitis HLS accelerator for the ZCU102.

| Folder | Contents |
|---|---|
| `model/` | LiteGRAFT v2 reference PyTorch model (`graft_stereo_dw_pw_v2.py`, encoders, update block, correlation) |
| `hls_versions/` | Every HLS package, unpacked: v3.0, v3.1, v3.2, v3.2.1, v3.3.2, v3.3.3, **v3.3.4** (last synthesized + cosim PASS), **v3.3.5** (latest, PW 16x48) |
| `qat/` | INT8 calibration and QAT: integer PyTorch model (`lgq/intmodel.py`), range calibration, trainer, HLS weight exporter, verification JSONs, FP32 checkpoint, earlier QAT packages |
| `results/` | Real Vitis HLS 2020.2 csynth / cosim / check_ii runs from the OSU server (labelled by version), QAT and EPE results from OSC |
| `figures/` | Architecture diagrams, utilization and EPE charts (PNG + SVG) and the scripts that draw them |

Design notes: [`../docs/litegraft/ARCHITECTURE.md`](../docs/litegraft/ARCHITECTURE.md),
[`OPTIMIZATIONS.md`](../docs/litegraft/OPTIMIZATIONS.md), [`RESULTS.md`](../docs/litegraft/RESULTS.md).

The generator inside each HLS package (`tools/lg_program.py`) is now the `lgaccel` library at the
repository root; `tests/test_regression.py` checks the library reproduces the v3.3.5 generator byte
for byte.
