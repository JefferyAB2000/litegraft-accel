# HLS versions

**Latest: `v3.3.8/`** (64.3 % LUT, 3.65 ns, cosim PASS; results in `v3.3.8/RESULTS_v3_3_8.md`). **Last synthesized and co-simulated: `v3.3.4/`.** Older versions are kept for the history and for comparison.
What changed in each version and why: `../../docs/litegraft/OPTIMIZATIONS.md`.

| Folder | Contents | Status |
|---|---|---|
| `v3.3.8/` | `hls_v338/` HLS source, tools, docs (`docs/OPTIMIZATION_LOG.md`); `RESULTS_v3_3_8.md` | LUT 64.3 %, DSP 61.8 %, 3.65 ns (3.06 ns @ 4 ns), II = 1, cosim 32x96 PASS |
| `v3.3.6/`, `v3.3.7/` | LUT-recovery steps after v3.3.5 (PW DSP chains, epilogue on DSP) | 73.7 % / 67.8 % LUT |
| `v3.3.5/` | `hls_v335/` HLS source, tools, docs; `OPTIMIZATION_LOG_v3_3_5.md` | 40.7 fps modelled @ 200 MHz, C-sim bit-exact |
| `v3.3.4/` | `hls_v33/` HLS source, testbenches, scripts, tools, docs; `lgq_ups/ups_int.py` golden upsampler model; `evaluate_epe_ups.py` | LUT 68 %, DSP 50 %, 3.65 ns, II = 1, cosim PASS |
| `v3.3.2/`, `v3.3.3/` | intermediate upsampler / LUT-recovery packages; `v3_3_1_lut_breakdown.txt` and `v3_3_2_ups_lut_breakdown.txt` led to the dw7 and UPS fixes | Superseded |
| `v3.2/`, `v3.2.1/` | v3.2 package, and v3.2.1 (adds `HLS_STEP=impl` for place-and-route) | Last version without the upsampler; 75 % LUT, 3.65 ns |
| `v3.1/` | v3.1 package, unpacked, with C-sim logs in `results/` | 5.54 ns (resize path) |
| `v3.0/` | First shared-engine package, unpacked, with C-sim logs | 255 % LUT |

## Inside a package
```
hls/src/lg_accel.h, lg_accel.cpp   synthesizable top: lg_accel_top
hls/src/ups_recip_rom.h            (v3.3.4) reciprocal ROM for the exact divider
hls/tb/ref_model.*                 independent C++ reference of every command
hls/tb/tb_ops.cpp                  randomised per-command tests (csim)
hls/tb/tb_full.cpp                 whole-program HLS vs reference (csimfull / cosim)
hls/tb/tb_ups_golden.cpp           (v3.3+) HLS upsampler vs the Python golden model
hls/scripts/run_hls.tcl            Vitis HLS 2020.2 flow: HLS_STEP=csim|csimfull|csynth|cosim|impl
hls/scripts/check_ii.py            parses csynth: loop II, clock, utilisation, duplicate engines
hls/scripts/run_csim_host.sh       g++ C-sim without Vitis
tools/lg_program.py                command list + memory map + parameter blob + cycle model
tools/schedule_check.py            float check of the command schedule vs the PyTorch model
tools/check_ups_*.py               (v3.3.4) exactness checks for the upsampler divider and golden output
docs/DIAGNOSIS_AND_ARCHITECTURE.md full design notes and per-version changes
README_START_HERE.md               build procedure and what to send back
```

## Host interface
`lg_accel_top(prm, act_in, act_a, act_b, act_out, n_cmd, &status)`. Pass the same DDR arena to
`act_in`, `act_a`, `act_b` and `act_out` and `prm.bin` to `prm`. Per frame: write the left/right
images (INT8 = pixel - 128) and the initial disparity (INT32 Q8 LiDAR hint) to the addresses in
`manifest.json`, then start. Output: full-resolution disparity, INT16 Q4.
