# How a PyTorch model becomes engine commands

This page follows one real example end to end: a LiteGRAFT `ResidualBlock` (16 -> 32 channels,
stride 2, with the 1x1 downsample shortcut). All output below is produced by
[`examples/show_commands.py`](../examples/show_commands.py), so you can rerun it yourself:

```bash
python examples/show_commands.py
```

The pipeline has six steps:

```mermaid
flowchart LR
    A[nn.Module] --> B[1. torch.fx graph]
    B --> C[2. fuse into engine ops]
    C --> D[3. schedule + allocate DDR]
    D --> E[4. encode 32-word commands]
    C --> F[5. quantise + pack weights]
    E --> G[prm.bin]
    F --> G
    G --> H[6. run: sim / HLS / board]
```

## 1. Trace the module

`torch.fx` records every layer call with its output shape
([`compiler.py` `trace`](../lgaccel/compiler.py#L545)). The PyTorch block has 12 operations:

```text
=== 1. FX graph (what torch.fx sees) ===
  conv1_depthwise              conv1.depthwise              (1, 16, 8, 24)
  conv1_pointwise              conv1.pointwise              (1, 32, 8, 24)
  norm1                        norm1                        (1, 32, 8, 24)
  relu                         relu                         (1, 32, 8, 24)
  conv2_depthwise              conv2.depthwise              (1, 32, 8, 24)
  conv2_pointwise              conv2.pointwise              (1, 32, 8, 24)
  norm2                        norm2                        (1, 32, 8, 24)
  relu_1                       relu                         (1, 32, 8, 24)
  downsample_0                 downsample.0                 (1, 32, 8, 24)
  norm3                        norm3                        (1, 32, 8, 24)
  add                          <built-in function add>      (1, 32, 8, 24)
  relu_2                       relu                         (1, 32, 8, 24)
```

## 2. Fuse layers into engine operations

The engine runs **one fused command**: `DW kxk -> PW 1x1 -> epilogue (BN-folded requant, ReLU,
residual add, ReLU)`. The lowering pass walks the graph and keeps extending the current command
while each value has exactly one user ([`_Lowering`](../lgaccel/compiler.py#L120)). BatchNorm is
folded into the weights, the ReLU becomes the epilogue activation, and the `+` becomes the
epilogue's auxiliary add. For example, this is the rule for the residual add
([`compiler.py#L373`](../lgaccel/compiler.py#L373)):

```python
def add(self, node, a, b, sign):
    for main, other, s_main in ((b, a, sign), (a, b, 1)):
        op = self.open_op(main)                     # the conv that produced one operand
        if op is not None and op.pw_w is not None and op.aux is None ...:
            op.aux, op.aux_sign = self.v(other), ...  # other operand -> AUXA
            if op.act == 'relu':                    # ReLU before the add
                op.relu_pre, op.act = True, 'none'  #   becomes the RELU_PRE flag
            self.extend(op, node)                   # the add is now part of the command
            return
    self.identity(node, a, aux=b, sign=sign)        # fallback: identity 1x1 CONV
```

The 12 PyTorch operations become **3 engine commands**:

```text
=== 2. Fused engine ops (lowering) ===
  conv1                  k=3 s=2 reads=['x'] act=relu relu_pre=False aux=None
                         fused modules: ['conv1.depthwise', 'conv1.pointwise', 'norm1']
  conv2                  k=3 s=1 reads=['conv1'] act=relu relu_pre=True aux=downsample.0
                         fused modules: ['conv2.depthwise', 'conv2.pointwise', 'norm2']
  downsample.0           k=1 s=2 reads=['x'] act=none relu_pre=False aux=None
                         fused modules: ['downsample.0', 'norm3']
```

## 3. Schedule and place tensors in DDR

Commands are emitted depth first, with the residual branch first, so the shortcut (`downsample.0`)
is computed before `conv2` needs it ([`compiler.py#L644`](../lgaccel/compiler.py#L644)). Each
output gets a `base` address in the DDR arena, in 32-byte beats. One beat holds 2 pixels x 16
channels. The INT8 scale of each tensor comes from the calibration run (`absmax / 127`).

## 4. Encode the commands

Every command is 32 int32 words. The word positions are fixed in
[`isa.py#L24`](../lgaccel/isa.py#L24) and must match `hls/src/lg_accel.h`:

```python
C = dict(OP=0, H=1, W=2, K=3, STRIDE=4, CGI=5, NSRC=6, SRC0=7, SRCCG0=12, CO=17,
         DST=18, AUXA=19, AUXB=20, FLAGS=21, DWSHIFT=22, EPSHIFT=23, AUXMULT=24,
         PRM=25, X0=26, X1=27, X2=28, X3=29, X4=30, X5=31)
```

`Program.conv` fills them in ([`program.py#L235`](../lgaccel/program.py#L235)):

```python
flags = (F_RELU_PRE if relu_pre else 0) | (F_AUX_ADD if aux is not None ... else 0)
flags |= (act << 2) | (gru << 4) | (F_P4I if p4i else 0) | (F_P4O if p4o else 0)
words = dict(OP=OP_CONV, H=H, W=W, K=k, STRIDE=stride, CGI=cgi, NSRC=len(srcs),
             SRC0=[s.base for s in srcs], SRCCG0=[s.cg for s in srcs], CO=co,
             DST=dst.base, AUXA=aux.base if aux is not None else 0,
             AUXB=auxb.base if auxb is not None else 0, FLAGS=flags,
             DWSHIFT=dws, EPSHIFT=eps, AUXMULT=aux_mult, PRM=prm)
```

The result for the example, with the cycle model of each command:

```text
=== 3. Compiled program ===
  tensor x                         16x16x48  base=    0 beats=  384 scale=0.03420
  tensor downsample.0              32x8x24  base=  384 beats=  192 scale=0.02069
  tensor conv1                     32x8x24  base=  576 beats=  192 scale=0.01320
  tensor conv2                     32x8x24  base=  768 beats=  192 scale=0.01830

  cmd 0: downsample.0
    OP=CONV H=16 W=48 K=1 STRIDE=2 CGI=1 NSRC=1 SRC=[0] SRCCG=[1] CO=32 DST=384
    AUXA=0 FLAGS=0 (act=none) DWSHIFT=16 EPSHIFT=16 AUXMULT=256 PRM=0 (+header)
    cycle model: dw/load=576 pw=96 epilogue=192 params=30 -> 756 cycles (dw/load-bound), DDR 18432 B
  cmd 1: conv1
    OP=CONV H=16 W=48 K=3 STRIDE=2 CGI=1 NSRC=1 SRC=[0] SRCCG=[1] CO=32 DST=576
    AUXA=0 FLAGS=4 (act=relu) DWSHIFT=16 EPSHIFT=16 AUXMULT=256 PRM=30 (+header)
    cycle model: dw/load=600 pw=96 epilogue=192 params=38 -> 788 cycles (dw/load-bound), DDR 18432 B
  cmd 2: conv2
    OP=CONV H=8 W=24 K=3 STRIDE=1 CGI=2 NSRC=1 SRC=[576] SRCCG=[2] CO=32 DST=768
    AUXA=384 FLAGS=7 (RELU_PRE, AUX_ADD, act=relu) DWSHIFT=16 EPSHIFT=24 AUXMULT=289 PRM=68 (+header)
    cycle model: dw/load=360 pw=192 epilogue=192 params=70 -> 580 cycles (dw/load-bound), DDR 18432 B
```

How to read `conv2`:

| Field | Value | Meaning |
|---|---|---|
| `K=3 STRIDE=1` | | 3x3 depthwise at stride 1 |
| `CGI=2` | | 32 input channels = 2 groups of 16 |
| `SRC=[576]` | | reads `conv1`'s output tensor |
| `AUXA=384` | | the residual input: `downsample.0`'s output |
| `FLAGS=7` | `1 + 2 + (1 << 2)` | `RELU_PRE` (ReLU before the add), `AUX_ADD`, activation = ReLU |
| `AUXMULT=289` | `round(256 * 0.02069 / 0.01830)` | rescales the shortcut (scale 0.02069) to the output scale (0.01830) |
| `EPSHIFT=24` | | the requant multipliers fit int16 with a 24-bit shift |
| `PRM=68` | | where its weights start in the parameter blob |

On disk, in `prm.bin`, the same command is 4 beats of 8 words. `PRM` is offset by the command
header (4 commands x 4 beats = 16), so `68 + 16 = 84`
([`program.py#L316`](../lgaccel/program.py#L316)):

```text
=== 4. prm.bin: command 2 as raw bytes (32 x int32, little endian) ===
  beat 0:      1      8     24      3      1      2      1    576
  beat 1:      0      0      0      0      2      0      0      0
  beat 2:      0     32    768    384      0      7     16     24
  beat 3:    289     84      0      0      0      0      0      0
```

## 5. Quantise and pack the weights

For each command, `quantize_conv` ([`compiler.py#L426`](../lgaccel/compiler.py#L426)) turns the
float weights, with BN already folded, into the engine's integer contract:

```text
DW  : y = sat8(((sum x*w) * M_c + B_c) >> DWSHIFT)        M_c = s_in * sw_c / s_dw * 2^shift
PW  : acc = sum y*w                                       w   = round(W * s_dw / sw_o)
EPI : v = sat16((acc * M_o + B_o) >> EPSHIFT)             M_o = sw_o / s_out * 2^shift
      v = relu(v) if RELU_PRE;  v += (aux * AUXMULT + 128) >> 8;  out = sat8(relu(v))
```

The shift is the largest of 24, 16 and 8 that keeps every `M` within int16. The bias includes
`+2^(shift-1)`, so the shift rounds to nearest. `pack_conv_params`
([`program.py#L64`](../lgaccel/program.py#L64)) lays out the blob the way the engine reads it:

```text
=== 5. Parameter blob of command 2 (k=3, CGI=2, CO=32) ===
  beats    84..   93  DW weights 9 taps x 16 lanes
  beats    94..   95  DW multiplier int16 x16
  beats    96..   99  DW bias int32 x16
  beats   100..  147  PW weights 1x2 words of 48x16
  beats   148..  149  EPI multiplier int16 x16 per group
  beats   150..  153  EPI bias int32 x16 per group
```

## 6. Run it

```text
=== 6. Run it ===
  INT8 engine model vs float PyTorch: rel. L2 error 0.0178
  total 2124 cycles
```

The same `prm.bin` + `arena_init.bin` (`cm.write(dir, x)`) runs on:
- `lgaccel.sim`, the bit-exact NumPy model ([`sim.py`](../lgaccel/sim.py));
- the HLS C++ `lg_accel_top` through `hls/tb/tb_full.cpp` (C-sim, or RTL co-simulation in Vitis);
- the ZCU102: the host writes both files to DDR and starts the core with `n_cmd`.

## How the cycle model works

Each command is a DATAFLOW pipeline: read + depthwise, then the PW array, then the epilogue.
These stages overlap, so the slowest one sets the time. Loading the weights happens first and is
added on top ([`program.py#L242`](../lgaccel/program.py#L242)):

```python
dw  = sum over input rows of max(beats loaded, beats computed) + 12   # line-buffer stage
pw  = Ho * BWo * ceil(CO / 48) * CGI          # one 2-px x 16-in x 48-out MAC block per cycle
ep  = Ho * BWo * CGO                          # one output beat per cycle
est = max(dw, pw, ep) + param_beats + 150     # + weight load + pipeline fill/drain
```

For `conv2`, the DW/load stage takes 360 cycles, PW 192 and the epilogue 192. The weights take 70
cycles and fill/drain 150, so the total is **580 cycles**, bound by DW/load. This model was
checked against RTL co-simulation: at 112x392 the real run was 6.7 % slower than the model.

## The hand-written alternative

For the full stereo network (with the GRU gates, correlation and upsampler) the schedule is written
directly with the same `Program` calls ([`litegraft_schedule.py`](../lgaccel/models/litegraft_schedule.py)):

```python
def resblock(prefix, x, cout, stride, mod=None):
    if stride != 1 or x.ch != cout:
        sc = P.conv(prefix + '.downsample', [x], prefix + '.sc', cout, k=1, stride=stride)
    else:
        sc = x
    t = P.conv(prefix + '.conv1', [x], prefix + '.t', cout, k=3, stride=stride, act=ACT_RELU)
    return P.conv(prefix + '.conv2', [t], prefix + '.out', cout, k=3, relu_pre=True, aux=sc,
                  act=ACT_RELU)
```

The compiler generates exactly these three commands from the PyTorch block, and
`tests/test_compiler.py` checks this for the whole matching encoder.
