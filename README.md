<div align="center">

# LiteGRAFT-Accel

**PyTorch &rarr; FPGA command compiler for a shared depthwise/pointwise INT8 engine,<br>
and the complete LiteGRAFT (GRAFT-Stereo) accelerator it was built for.**

![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-torch.fx-EE4C2C?logo=pytorch&logoColor=white)
![Vitis HLS](https://img.shields.io/badge/Vitis%20HLS-2020.2-E01F27)
![Board](https://img.shields.io/badge/board-ZCU102%20(xczu9eg)-0071C5)
![Precision](https://img.shields.io/badge/precision-INT8-6E40C9)
![Tests](https://img.shields.io/badge/tests-18%20passed-2EA44F)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

<img src="litegraft/figures/1_diagrams_clean_style/litegraft_v334_arch_clean.png" width="88%" alt="LiteGRAFT accelerator architecture">

</div>

---

## Contents

1. [What this is](#what-this-is)
2. [Results at a glance](#results-at-a-glance)
3. [Compile your own PyTorch model](#compile-your-own-pytorch-model)
4. [What maps onto the engine](#what-maps-onto-the-engine)
5. [How the compiler works](#how-the-compiler-works)
6. [Repository layout](#repository-layout)
7. [LiteGRAFT version history](#litegraft-version-history)
8. [Verification](#verification)
9. [Roadmap: ResNet-18 / ResNet-50](#roadmap-resnet-18--resnet-50)

## What this is

The LiteGRAFT FPGA accelerator runs **every convolution of a network on one shared, command-driven
engine** (`DW kxk -> PW 1x1 -> epilogue`, INT8, II = 1), with small side units for correlation,
bilinear resize, disparity update and convex upsampling. Until now, the command list for that engine
was written by hand, one layer at a time.

`lgaccel` turns this into a reusable library:

| Module | What it does |
|---|---|
| `lgaccel.compiler` | **torch.fx front end**: traces an `nn.Module`, folds BatchNorm, fuses `DW -> BN -> PW -> BN -> ReLU -> +residual -> ReLU` into single engine commands, calibrates INT8 scales, tiles wide layers, and emits a program |
| `lgaccel.program` | Back end: DDR arena allocation, command encoding, parameter packing, cycle and DDR-traffic model |
| `lgaccel.sim` | **Bit-exact NumPy model** of the engine (all 5 opcodes), checked byte for byte against the C++ reference and the HLS C-sim |
| `lgaccel.hw` | `HwConfig`: every engine limit in one place, parsed from `lg_accel.h` |
| `lgaccel.models.litegraft` | Reusable LiteGRAFT PyTorch blocks: `SeparableConv2d`, `ResidualBlock`, `BasicEncoder`, `MultiBasicEncoder` |
| `lgaccel.models.litegraft_schedule` | The hand-written full stereo schedule (encoders, ConvGRU x3, motion encoder, flow head, CORR, UPS) |
| `hls/` | The current engine (v3.3.8) HLS source, C++ reference model and testbenches |
| `litegraft/` | The whole project history: every HLS version v3.0 to v3.3.8, QAT/INT8 calibration, OSU synthesis/cosim reports, paper figures |

## Results at a glance

**LiteGRAFT v2 stereo, 224x784, 3 GRU iterations, ZCU102, Vitis HLS 2020.2**

| Version | LUT | DSP | Clock (HLS est.) | Cycles / frame | fps @ 200 MHz | Verification |
|---|---:|---:|---:|---:|---:|---|
| Baseline (per-layer engines) | 362K (132 %) | 3,080 (122 %) | ~98 MHz | n/a | n/a | did not fit |
| v3.2 shared engine | 205K (75 %) | 1,220 (48 %) | 3.65 ns | 6.58M | ~30 | cosim PASS (112x392) |
| **v3.3.4** (+ convex upsampler) | **187,583 (68 %)** | **1,252 (50 %)** | **3.65 ns** | 6.72M | ~29 | **cosim PASS, trained weights** |
| v3.3.5 (PW 16x48, 4-px packing) | 216.6K (79.0 %) | 1,508 | 3.65 ns | 4.91M | 40.7 | C-sim bit-exact |
| v3.3.6 (unbroken PW DSP chains, adder-free packing) | 201.9K (73.7 %) | 1,508 | 3.65 ns | 4.91M | 40.7 | C-sim bit-exact |
| v3.3.7 (epilogue + /127 on DSP) | 185.9K (67.8 %) | 1,540 | 3.65 ns | 4.91M | 40.7 | C-sim bit-exact |
| **v3.3.8 @ 5 ns** (correlation trims) | **176,134 (64.3 %)** | **1,558 (61.8 %)** | **3.65 ns** | **4.91M** | **40.7** (~39 projected) | **cosim PASS 32x96** (186,108 cycles, −12.6 % vs v3.3.4) |
| **v3.3.8 @ 4 ns** | 179,044 (65.3 %) | 1,558 (61.8 %) | **3.06 ns** | 4.91M | **50.9 @ 250 MHz** (~49 projected) | csynth |

Full-size check: the **v3.3.4 224x784 RTL cosim measured 6,996,444 cycles** (28.6 fps @ 200 MHz,
4 % above the model). Cycles and fps for v3.3.5+ are from the cycle model; "projected" adds that
measured 4 % ([`litegraft/tools/model_estimates_v338.py`](litegraft/tools/model_estimates_v338.py)).

**Accuracy** (100 held-out pairs, EPE in px): FP32 **0.372** &middot; INT8 PTQ 0.475 &middot;
**INT8 after QAT 0.404** &middot; + hardware integer upsampler 0.404.

<p align="center">
<img src="litegraft/figures/6_v3.3.8/litegraft_v338_5ns_utilization_plot.png" width="48%" alt="v3.3.8 utilization">
<img src="litegraft/figures/6_v3.3.8/litegraft_v338_lut_history.png" width="48%" alt="LUT and fps by version">
</p>
<p align="center">
<img src="litegraft/figures/3_charts_utilization_EPE/litegraft_v334_epe_plot.png" width="60%" alt="EPE per iteration">
</p>

Full numbers: [`docs/litegraft/RESULTS.md`](docs/litegraft/RESULTS.md) &middot; every optimization and why:
[`docs/litegraft/OPTIMIZATIONS.md`](docs/litegraft/OPTIMIZATIONS.md) and
[`OPTIMIZATION_LOG_v3_3_5.md`](litegraft/hls_versions/v3.3.5/OPTIMIZATION_LOG_v3_3_5.md) &middot; **v3.3.8 results and
per-module utilization: [`RESULTS_v3_3_8.md`](litegraft/hls_versions/v3.3.8/RESULTS_v3_3_8.md)** &middot; csynth reports:
[`litegraft/results/v3.3.8_csynth/`](litegraft/results/v3.3.8_csynth).

## Compile your own PyTorch model

```bash
pip install -e .            # numpy + torch (torchvision optional, for coverage reports)
```

```python
import torch, lgaccel
from lgaccel.models.litegraft import BasicEncoder

net = BasicEncoder(norm_fn="batch", downsample=2).eval()      # or any nn.Module
x = torch.randn(1, 3, 224, 784)
calib = [(img,) for img in my_calibration_images]               # real data for INT8 ranges

cm = lgaccel.compile_module(net, (x,), calib_inputs=calib)      # hw=lgaccel.V3_3_5 by default
print(cm.summary())        # command list, cycles, bound (DW/load, PW, epilogue), fps estimate
y = cm.run(x)              # run on the bit-exact engine model, dequantised float output
cm.write("build/encoder", x)   # prm.bin + arena_init.bin + manifest.json for the HLS testbench / board
```

```text
  # command                            op      k  s           in  out    cycles    bound
  0 conv1                              CONV    7  1     16x32x96    8      2411  dw/load
  1 layer1.0.conv1                     CONV    3  1     16x32x96    8      1409  dw/load
  ...
  5 layer2.0.downsample.0              CONV    1  2     16x32x96   16      1329  dw/load
 15 conv2                              CONV    1  1      32x8x24   64       642       pw
```

Run a compiled program through the **real HLS C++** without Vitis:

```bash
git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types /opt/apint
g++ -O2 -std=c++11 -w -I/opt/apint/include -Ihls/tb/host_shim \
    hls/tb/tb_full.cpp hls/tb/ref_model.cpp hls/src/lg_accel.cpp -o tb_full
./tb_full build/encoder        # PASS: HLS top == reference on all ... arena bytes
```

Other entry points:

```bash
python -m lgaccel litegraft --height 224 --width 784     # full stereo program + 40.7 fps estimate
python -m lgaccel coverage resnet18                      # what maps, what is missing
python examples/mobile_unet.py                           # a non-LiteGRAFT network, end to end
```

## What maps onto the engine

| PyTorch | Engine | Notes |
|---|---|---|
| `Conv2d` depthwise 3x3 / 7x7 (pad k//2, stride 1/2) | DW stage | 7x7: stride 1, up to 4 channels (stems) |
| `Conv2d` 1x1 (stride 1/2) | PW stage | fused with the preceding DW when possible |
| `BatchNorm2d` (eval) | folded | into DW or epilogue multiplier/bias |
| `ReLU`, `ReLU6`, `F.relu` | epilogue | ReLU6 exact via the output scale 6/127 |
| `x + conv(...)` (residual), `a - b` | epilogue aux add | ReLU before and after the add both supported |
| `torch.cat(dim=1)` -> conv | multi-source command | up to 5 sources |
| `F.interpolate(bilinear, align_corners=True)` | RESIZE | |
| > 128 output channels | output tiling | split across commands automatically |
| ConvGRU, correlation, disparity update, convex upsampling | GRU epilogue modes, CORR, DISP, UPS | used by the hand-written LiteGRAFT schedule |
| dense kxk conv, max/avg pool, `Linear`, > 256 input channels, GroupNorm/LayerNorm | **not yet** | reported by `coverage()` with the hardware feature each needs |

Coverage today (`python -m lgaccel coverage <model>`):

| Model | Engine commands | MACs that map today | Missing |
|---|---:|---:|---|
| LiteGRAFT encoders | all | **100 %** | nothing |
| `examples/mobile_unet.py` | 15 | **100 %** | nothing (HLS C-sim PASS, 1.8 % INT8 error) |
| MobileNetV2 | 51 | 61 % | 3x3 dense stem, > 256-channel inputs, avg pool + FC |
| ResNet-50 | 36 | 25 % | dense 3x3, > 256-channel inputs, pools, FC |
| ResNet-18 | 3 | 1 % | dense 3x3 / 7x7 convolutions, pools, FC |

## How the compiler works

```mermaid
flowchart LR
    A[nn.Module] -->|torch.fx trace<br>+ ShapeProp| B[FX graph]
    B -->|calibration run| C[per-tensor ranges]
    B -->|pattern fusion<br>BN fold| D[engine ops<br>CONV / RESIZE]
    D -->|P4 layout pass| E[layouts]
    E -->|DFS schedule<br>arena alloc, tiling| F[Program]
    C --> G[INT8 quantiser<br>M, B, shift]
    G --> F
    F --> H[prm.bin<br>arena_init.bin]
    H --> I[lgaccel.sim<br>bit-exact]
    H --> J[HLS C-sim / cosim]
    H --> K[ZCU102]
```

Details, fusion rules and the integer contract: [`docs/COMPILER.md`](docs/COMPILER.md). ISA:
[`docs/ISA.md`](docs/ISA.md).

## Repository layout

```text
lgaccel/                  the Python library
  compiler.py             torch.fx front end, fusion, quantiser, scheduler, coverage
  program.py              back end: arena, commands, parameter packing, cycle model
  sim.py                  bit-exact NumPy engine model
  hw.py  isa.py  layout.py
  models/litegraft.py            reusable LiteGRAFT PyTorch blocks
  models/litegraft_schedule.py   hand-written full stereo schedule
hls/                      current engine (v3.3.8): src/, tb/, scripts/
examples/                 mobile_unet.py (non-LiteGRAFT network, end to end)
tests/                    pytest: regression, simulator vs C++, compiler vs hand schedule, HLS C-sim
docs/                     COMPILER.md, ISA.md, ROADMAP.md, litegraft/{ARCHITECTURE,OPTIMIZATIONS,RESULTS}.md
litegraft/
  model/                  LiteGRAFT v2 reference PyTorch model (core/*.py)
  hls_versions/           v3.0 ... v3.3.8 (full sources of every version)
  tools/                  model_estimates_v338.py (cycles / fps for any resolution, cosim-calibrated)
  qat/                    integer model, calibration, QAT trainer, HLS exporter, FP32 checkpoint
  results/                OSU csynth / cosim / check_ii reports, QAT and EPE results
  figures/                architecture diagrams, utilization and EPE charts (PNG + SVG + scripts)
```

## LiteGRAFT version history

| Version | Key change | Outcome |
|---|---|---|
| Baseline | one engine per layer type | 132 % LUT, 122 % DSP, ~98 MHz: did not fit |
| v3.0 | **one shared command-driven DW -> PW -> epilogue engine**, on-the-fly correlation | DSP fits (1,218), but 255 % LUT from wide variable shifters |
| v3.1 | epilogue and resize rewritten with 2:1 half muxes and constant offsets | 204K LUT, 5.54 ns |
| v3.2 | resize re-pipelined, correlation II 2 -> 1 | **75 % LUT, 3.65 ns, II = 1 everywhere**, cosim PASS |
| v3.3 / v3.3.1 | convex 4x upsampler opcode (UPS), 4-stage dataflow | EPE unchanged; 86 % LUT |
| v3.3.2 / v3.3.3 | UPS trims; dw7 weight unpack unrolled (was 1568-bit shifters since v3.2) | 69 % LUT |
| **v3.3.4** | single UPS write site, DSP reciprocal divider | **68 % LUT, 50 % DSP, 3.65 ns, cosim PASS with trained weights** |
| v3.3.5 | PW 16x32 -> 16x48, 4-pixel x 8-channel beats for thin layers, 250 MHz option | 40.7 fps @ 200 MHz modelled, but 79 % LUT |
| v3.3.6 | one unbroken DSP cascade per PW output, shared 4-px routing, adder-free DSP packing | 73.7 % LUT |
| v3.3.7 | 24-bit epilogue on one DSP48E2, exact /127 reciprocal on DSP, stem and PW trims | 67.8 % LUT |
| **v3.3.8** | correlation: unsigned shifts, shift-register buffer, 22/36-bit datapath | **64.3 % LUT, 3.65 ns (3.06 ns @ 4 ns), cosim PASS, ~39-49 fps projected** |
| **lgaccel 0.1** | generator becomes a library; **PyTorch compiler**, bit-exact simulator | byte-identical to the v3.3.5 generator |

Each version folder under [`litegraft/hls_versions/`](litegraft/hls_versions) is the complete
package as it was built and run.

## Verification

`pytest tests` (18 tests; the C++ ones need `AP_INCLUDE` pointing at the ap_int headers):

- **Regression**: the library back end regenerates the original v3.3.8 `lg_program.py` output
  **byte for byte** (32x96, 64x208, 224x784; with and without 4-pixel packing and the upsampler).
- **Simulator**: `lgaccel.sim` equals the C++ reference model on every arena byte of the full
  LiteGRAFT program (CONV with GRU modes, CORR, RESIZE, DISP, UPS).
- **Compiler**: `BasicEncoder` compiled from PyTorch gives **exactly the same command list** as the
  hand-written schedule; the context encoder matches layer for layer.
- **HLS**: compiled programs run through `lg_accel_top` (the synthesizable C++) and match the
  reference on every byte.
- **Accuracy**: INT8 engine output vs float PyTorch: 2.9 % relative L2 (encoder), 1.8 % (MobileUNet).

## Roadmap: ResNet-18 / ResNet-50

Dense convolutions are the main missing piece. The line buffer already holds the kxk window, so a
**dense-conv mode** can feed the k&times;k taps to the PW array as extra input groups. Estimates with
the same cycle model (224x224):

| Network | GMAC | PW 16x48 | PW 16x64 | Also needs |
|---|---:|---:|---:|---|
| ResNet-18 | 1.81 | ~85 fps | ~130 fps | dense mode, max pool, global avg pool + FC, 512-ch inputs |
| ResNet-50 | 4.09 | ~46 fps | ~66 fps | the above + INT32 partial-sum accumulation (up to 2048 channels) |

Plan and cost per feature: [`docs/ROADMAP.md`](docs/ROADMAP.md).

---

<sub>Built with Vitis HLS 2020.2 for the Xilinx ZCU102. LiteGRAFT is a
lightweight variant of GRAFT-Stereo (RAFT-Stereo family). No license file is included yet: all rights
reserved until one is chosen.</sub>
