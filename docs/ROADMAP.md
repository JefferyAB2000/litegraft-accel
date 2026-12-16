# Roadmap: from LiteGRAFT to general CNNs (ResNet-18 / ResNet-50)

## Where we are (lgaccel 0.1)

- Separable networks (LiteGRAFT encoders, MobileNet-style blocks, U-Net-style skips) compile from
  PyTorch with no hand work, run bit-exact on the HLS C++, and need no hardware change.
- `python -m lgaccel coverage <torchvision model>` lists what each network is missing.

## Features, in order of value

| # | Feature | Kind | Unlocks | Rough cost |
|---:|---|---|---|---|
| 1 | **Dense kxk conv mode**: the DW line buffer already holds the kxk window; stream its k&times;k taps into the PW array as k&times;k extra input groups (CGI_eff = CGI * k * k) | HW + compiler | ResNet, VGG, dense stems of MobileNet | small LUT (tap mux); PW weight buffer depth grows (9x per command, or tile CO) |
| 2 | **POOL mode in the DW stage**: max instead of MAC, constant taps for average | HW + compiler | max pool 3x3/s2, average pool | small |
| 3 | **Global average pool + FC** | compiler (host fallback first), then a reduction mode | classifier heads | small |
| 4 | **INT32 partial-sum accumulation** across commands (input-channel tiling): keep the accumulator in DDR or a URAM-less BRAM buffer and add in the epilogue | HW + compiler | > 256 input channels (ResNet-50 up to 2048, MobileNetV2 960) | medium (BRAM, one extra AXI read path) |
| 5 | Raise `LG_MAX_CGI` 16 -> 32 | HW parameter | 512-channel inputs (ResNet-18 layer4) without feature 4 | BRAM only |
| 6 | PW array width to match the network: 16x64 for power-of-two channel counts | HW parameter | +50 % on ResNet (64/128/256/512 channels waste 33 % lanes on 48) | +256 DSP |
| 7 | Accuracy-aware QAT export from the compiler (reuse `litegraft/qat/lgq` straight-through integer forward) | compiler | trained networks at INT8 without manual export code | compiler only |
| 8 | Weight prefetch / double-buffered parameter loads | HW | ResNet weight streaming (11.7 MB/frame for ResNet-18) | medium |

## Throughput estimates (same cycle model, 224x224, 200 MHz, features 1-5 in place)

| Network | GMAC | PW 16x48 | PW 16x64 |
|---|---:|---:|---:|
| ResNet-18 | 1.81 | 2.36M cycles, ~85 fps, 50 % PW use | 1.52M cycles, ~130 fps, 58 % |
| ResNet-50 | 4.09 | 4.39M cycles, ~46 fps, 61 % | 3.04M cycles, ~66 fps, 66 % |

These estimates assume the parameter loads are serialised (as the current engine does), and they
do not model DDR bandwidth. Treat them as upper bounds until a board run.

## Suggested next steps

1. Dense-conv mode + POOL mode in the engine (features 1-2), verified with `tb_ops` and `tb_full` on
   ResNet-18 programs from the compiler.
2. Global pool + FC on the host first, then ResNet-18 end to end in C-sim, then csynth on the server.
3. Partial sums (feature 4) for ResNet-50.
