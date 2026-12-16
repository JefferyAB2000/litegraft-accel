# Results and reports

Summary of every number: `../docs/RESULTS.md`.

| Folder | Contents |
|---|---|
| `OSU_server_runs/` | Raw Vitis HLS 2020.2 outputs from the OSU server, one folder per run, named by UTC timestamp and version: `csynth*.log`, `syn_report*.zip` (the full `syn/report` folder), `check_ii*.txt`, `cosim*.log`, `cosim_report*.zip`. `v3.1_and_v3.2_runs/` also holds `output.log` and `image.png` from those runs. |
| `QAT_and_EPE/` | OSC accuracy runs: INT8 PTQ summary, QAT checkpoints and evaluation, upsampler EPE, trained-weight 32x96 cosim package |
| `v3.2_summary/` | v3.2 full csynth report, utilisation chart and cosim latency chart |

How to read a `check_ii` file: it lists every pipelined loop with its achieved II, the estimated
clock, utilisation, and the instance count per engine, and flags anything that misses.
