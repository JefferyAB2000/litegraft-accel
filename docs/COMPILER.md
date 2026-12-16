# The lgaccel compiler

`lgaccel.compile_module(model, example_inputs, calib_inputs=None, hw=V3_3_5, pack4=True,
reuse_memory=False, strict=True, input_scales=None)` turns an `nn.Module` (eval mode, batch 1,
NCHW) into a `CompiledModel`:

| Member | Use |
|---|---|
| `.program` | `lgaccel.Program`: commands, parameter blob, tensor map, cycle estimate |
| `.summary()` | command table with cycles and the bound of each command (DW/load, PW or epilogue) |
| `.run(*xs)` | quantise inputs, run the bit-exact engine model, return dequantised outputs |
| `.write(dir, *xs)` | `prm.bin`, `arena_init.bin`, `manifest.json` (HLS `tb_full` and the board read these) |
| `.issues` | layers that could not be mapped (with `strict=False`) |

## 1. Tracing

`torch.fx` traces the module. `Conv2d`, `BatchNorm2d`, activations, pooling, `Linear` and norms are
kept as leaf calls. Forward arguments past the example inputs are frozen to their defaults (for
example LiteGRAFT's `dual_inp=False`). `ShapeProp` records every tensor shape.

## 2. Fusion rules

Nodes are visited in graph order. An engine op stays *open* (it can absorb the next node) while its
current output has exactly one user.

| Pattern | Result |
|---|---|
| depthwise `Conv2d` (k 3/7, pad k//2, stride 1/2) | new CONV, DW stage |
| `BatchNorm2d` after the DW stage | folded into the DW weights and bias |
| `ReLU`/`ReLU6` after the DW stage (MobileNet) | identity PW + activation in the same command |
| 1x1 `Conv2d` after an open DW stage | becomes its PW stage |
| 1x1 `Conv2d` otherwise | new CONV with k = 1 (stride 1/2) |
| `BatchNorm2d` after the PW stage | folded into the PW weights and bias |
| `ReLU` / `ReLU6` | epilogue activation |
| `a + conv(...)`, `conv(...) + a`, `a - conv(...)` | epilogue auxiliary add (`aux_mult` carries scale and sign); an earlier ReLU becomes `RELU_PRE` |
| `ReLU` after the add | epilogue activation |
| `torch.cat(dim=1)` | no command; consumers read the parts as separate sources |
| `F.interpolate` / `nn.Upsample` bilinear, `align_corners=True` | RESIZE |
| stand-alone `ReLU` or `add` | identity 1x1 CONV |

## 3. Scheduling and memory

Commands are emitted depth first from the outputs. A command's residual input is visited before its
main input, the same order as the hand-written LiteGRAFT schedule. Each produced tensor gets a place
in one DDR arena; `reuse_memory=True` reuses the space of tensors whose last reader has run.

Output tiling: a command writes at most `max_cgo x 16` channels (128), and its PW weights must fit
`pww_depth` words (`ceil(CO/pw_ol) x CGI <= 64`). Wider layers are split into several commands
(`name.p0`, `name.p1`, ...). Their parts are separate tensors, and consumers read them as extra
sources.

P4 layout (`pack4=True`): tensors with 8 channels or fewer, and a width that is a multiple of 4, are
stored as 4 pixels x 8 channels per beat when every producer and consumer allows it (the rules in
`lg_accel.h`). This halves the beats on thin encoder layers.

## 4. Quantisation (the engine's integer contract)

Activations: INT8, symmetric, one scale per tensor, `s = absmax / 127` from the calibration run
(ReLU6 outputs use `6 / 127`, so the INT8 saturation is the clamp).

DW stage, per channel c, with BN folded:

```
w_q   = round(w / sw_c),   sw_c = max|w_c| / 127
y_q   = sat8((sum x_q * w_q) * M_c + B_c) >> sh)
M_c   = round(s_in_c * sw_c / s_dw * 2^sh),   B_c = round(b_c / s_dw * 2^sh) + 2^(sh-1)
```

PW stage and epilogue, per output channel o. The input scales are folded into the weights first,
so concatenated inputs with different scales work:

```
W'[o,i] = W[o,i] * s_in_i,    sw_o = max_i |W'[o,i]| / 127,    w_q = round(W' / sw_o)
v       = sat16((sum d_q * w_q) * M_o + B_o) >> sh)
M_o     = round(sw_o / s_out * 2^sh),    B_o = round(b_o / s_out * 2^sh) + 2^(sh-1)
v      += (aux_q * aux_mult + 128) >> 8,   aux_mult = round(256 * sign * s_aux / s_out)
y_q     = sat8(act(v))
```

`sh` is the largest of 24, 16 and 8 that keeps every `M` within INT16 (the engine has a hard-wired
3-way shift mux). The bias adds half an LSB, so the arithmetic shift rounds to nearest.

For trained networks, use the QAT flow in `litegraft/qat` (integer forward with straight-through
estimators). The calibrate-only path here corresponds to the PTQ numbers in the results.

## 5. Coverage

`lgaccel.compiler.coverage(model, example_inputs)` runs the same lowering without stopping and
lists every node it cannot map, with the hardware feature it needs. It also counts the MACs in
mapped and unmapped layers, including layers over the 256-input-channel limit.

## 6. Retargeting

Every limit comes from `HwConfig` (`lgaccel/hw.py`). For a new engine build, pass
`hw=HwConfig.from_header('hls/src/lg_accel.h')` or `lgaccel.V3_3_5.with_(pw_ol=64)`. The cycle
model, packing and simulator all follow it.
