# lg_accel instruction set (v3.3.5)

The authoritative definition is `hls/src/lg_accel.h`; `lgaccel/isa.py` mirrors it.

A program in `prm.bin` is a list of commands, 32 little-endian int32 words (4 beats) each, ending
with an `END` command (all zeros). The parameter blob follows. `PRM` offsets in commands are
absolute beat indices into `prm.bin`. Activations live in one arena (`act_in`/`act_out`), addressed
in 32-byte beats.

| Opcode | Name | What it does |
|---:|---|---|
| 0 | END | stop |
| 1 | CONV | fused DW (k 1/3/7, stride 1/2) -> PW (16 x `LG_OL`) -> epilogue (requant, ReLU-pre, aux add, activation, GRU blend) |
| 2 | CORR | 1-D correlation lookup, 2 levels x 9 taps, plus the flow tensor |
| 3 | RESIZE | bilinear, align_corners=True, exact `floor(o*(in-1)*256/(out-1))` positions |
| 4 | DISP | INT32 Q8 disparity += delta << shift |
| 5 | UPS | convex 4x upsampling of the disparity (RAFT mask) |

## Command words

| Word | Name | Meaning |
|---:|---|---|
| 0 | OP | opcode |
| 1, 2 | H, W | input height, width |
| 3 | K | DW kernel: 1 (bypass), 3, 7 |
| 4 | STRIDE | 1 or 2 |
| 5 | CGI | total input channel groups (16 channels each) |
| 6 | NSRC | 1..5 concatenated sources |
| 7..11 | SRC0..4 | source base (beats) |
| 12..16 | SRCCG0..4 | channel groups of each source |
| 17 | CO | output channels |
| 18 | DST | output base |
| 19, 20 | AUXA, AUXB | auxiliary tensors (residual; GRU z/h) |
| 21 | FLAGS | bit 0 RELU_PRE, bit 1 AUX_ADD, bits 2-3 activation (none/relu/hsig/htanh), bits 4-5 GRU mode (none/R/Q), bit 6 P4 input, bit 7 P4 output |
| 22, 23 | DWSHIFT, EPSHIFT | 8, 16 or 24 |
| 24 | AUXMULT | aux add multiplier (Q8) |
| 25 | PRM | parameter blob base |
| 26..31 | X0..X5 | opcode-specific (see `lg_accel.h`) |

## Layouts

Normal: `beat = base + (y * ceil(W/2) + x/2) * CG + c/16`, byte `(x%2)*16 + c%16`.
P4 (8 channels or fewer): `beat = base + y * W/4 + x/4`, byte `(x%4)*8 + c`.

## CONV parameter blob (beats, from PRM)

| Part | Size |
|---|---|
| DW weights | k=3: `CGI*5` (bytes `tap*16 + lane`); k=7: 7 (bytes `tap*4 + lane`, group 0) |
| DW multiplier (int16 x 16) | `CGI` (k != 1) |
| DW bias (int32 x 16) | `CGI*2` (k != 1) |
| PW weights | `ceil(CO/LG_OL) * CGI * LG_OL/2`, word (og, ig) bytes `o*16 + i` |
| Epilogue multiplier | `CGO` |
| Epilogue bias | `CGO*2` |
