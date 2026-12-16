"""LiteGRAFT v3.3.4 depthwise / pointwise engine figure with real channel widths.

Usage: python3 fig_engine_v334.py <out_dir>
Facts from hls_v33/hls/src/lg_accel.{h,cpp} (v3.3.4) and the layer list that
tools/lg_program.py builds for 224x784, 3 iterations. DSP counts: v3.3.4 csynth.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svgkit import SVG, PAL  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
W, H = 1600, 1400
s = SVG(W, H)
G, B, O = PAL['green'], PAL['blue'], PAL['orange']
INK, SUB = '#111827', '#374151'


def lane(x, y, ins, ws, col, dark, gap=24):
    """inputs x weights -> DSP48E2 cascade (adds stay in the PCIN chain)."""
    for i, (a, w) in enumerate(zip(ins, ws)):
        yy = y + i * gap
        s.text(x - 8, yy, a, 13, 600, INK, anchor='end')
        s.line(x - 4, yy, x + 34, yy, col, 1.8)
        s.text(x + 18, yy - 9, w, 11, 600, '#c2410c')
        s.op(x + 46, yy, 'x', col, 10)
        s.line(x + 56, yy, x + 84, yy, col, 1.8)
        s.op(x + 96, yy, '+', col, 10)
        if i:
            s.line(x + 96, yy - gap + 10, x + 96, yy - 10, col, 1.8)
    return y + (len(ins) - 1) * gap


# =================================================================== DW
s.banner(20, 20, 720, 'Depthwise engine (dw3_rows / dw7_rows)', 'green', 27)
s.rect(20, 84, 1560, 400, '#ffffff', G[2], r=16, sw=2)

s.box(40, 150, 160, 130, ['Input beat'], 'green',
      sub=['256 bit = 2 px x 16 ch', 'INT8, 1 beat / cycle', 'up to 5 sources', 'concatenated'], size=18)
s.arrow([(200, 215), (228, 215)], G[2])

s.rect(232, 118, 200, 200, '#ffffff', G[2], r=12, sw=2, dash='7 5')
s.text(332, 138, 'Line buffer (BRAM)', 15, 700, G[0])
for i in range(4):
    for b in range(3):
        s.box(248 + b * 58, 156 + i * 34, 52, 26, [f'R{i} b{b}'], 'green', size=11, weight=600,
              r=6, sw=1.5, fill='#ffffff', shadow=False)
s.text(332, 304, '4 rows x 3 banks x 576 beats', 12, 500, SUB)
s.arrow([(432, 215), (460, 215)], G[2])

s.text(536, 132, '3x3 window', 15, 700, G[0])
for r in range(3):
    for c in range(3):
        s.box(470 + c * 46, 150 + r * 46, 40, 40, [str(8 - (r * 3 + c))], 'green', size=16,
              weight=700, r=7, sw=1.5, shadow=False)
s.text(536, 300, 'stride 1 / 2, pad 1', 12, 500, SUB)
s.arrow([(612, 215), (640, 215)], G[2])

# lanes (stacked = 16 lanes)
for d in (12, 6, 0):
    s.rect(650 + d, 100 + d, 400, 290, '#ffffff', G[2], r=12, sw=2 if d == 0 else 1.2)
s.text(850, 122, '16 channel lanes x 2 pixels (x16)', 16, 700, G[0])
s.text(720, 146, 'Tap / weight', 12, 600, SUB)
s.text(900, 146, 'DSP cascade', 12, 600, SUB)
yl = lane(712, 172, [f't{i}' for i in range(9)], [f'w{i}' for i in range(9)], G[2], G[0], gap=23)
s.box(874, 158, 162, 120, ['2 px per DSP'], 'green',
      sub=['(x1 * 2^19 + x0) * w', 'both pixels share', 'the weight, split', 'after the 9 taps'],
      size=14, subsize=12, fill='#ffffff', shadow=False)
s.box(874, 290, 162, 66, ['9 taps x 16 lanes'], 'green', sub=['= 144 DSP'], size=13, subsize=12,
      fill='#ffffff', shadow=False)
s.text(850, 376, 'channel c only sees channel c (Cout = Cin)', 12, 500, SUB, italic=True)
s.arrow([(1062, 215), (1094, 215)], G[2])

s.rect(1098, 110, 300, 210, G[1], G[2], r=12, sw=2, shadow=True)
s.text(1248, 130, 'Requantization (per lane)', 15, 700, G[0])
s.text(1146, 160, 'Scale M[c]', 12, 700, '#c2410c')
s.text(1222, 160, 'Bias B[c]', 12, 700, '#c2410c')
s.arrow([(1146, 170), (1146, 196)], '#c2410c', 2)
s.arrow([(1222, 170), (1222, 196)], '#c2410c', 2)
s.op(1146, 210, 'x', G[2], 11)
s.op(1222, 210, '+', G[2], 11)
s.line(1104, 210, 1135, 210, G[2], 2)
s.line(1157, 210, 1211, 210, G[2], 2)
s.box(1250, 188, 66, 44, ['>> s'], 'green', size=14, fill='#ffffff', shadow=False)
s.line(1233, 210, 1250, 210, G[2], 2)
s.box(1326, 188, 60, 44, ['SAT'], 'green', size=14, fill='#ffffff', shadow=False)
s.line(1316, 210, 1326, 210, G[2], 2)
s.text(1248, 262, 'INT24 acc, M int16, B int32', 12, 500, SUB)
s.text(1248, 280, 's in {8, 16, 24}, clip to +-127', 12, 500, SUB)
s.text(1248, 300, '2 x 16 = 32 DSP', 12, 600, G[0])
s.arrow([(1398, 215), (1426, 215)], G[2])
s.box(1430, 160, 136, 110, ['DW FIFO'], 'green', sub=['2 px x 16 ch', 'INT8 beat', 'to PW'], size=17)

s.box(232, 340, 380, 82, ['7x7 path (dw7_rows): Cin <= 4'], 'green',
      sub=['lanes 0-3 of group 0, stride 1, pad 3', '8 rows x 64 bit buffer, 7 x 5 beat window',
           '4 lanes x 49 taps = 196 DSP + 8 requant'],
      size=14, subsize=12, dash='6 4')
s.box(1098, 340, 300, 40, ['k = 1: depthwise bypass'], 'green', size=14, dash='6 4', shadow=False)
s.text(1248, 402, 'II = 1, the next row loads while', 13, 600, G[0])
s.text(1248, 420, 'the current row computes', 13, 600, G[0])
s.text(800, 458, 'One beat carries one 16-channel group of 2 pixels, so a layer with Cin channels takes '
       'ceil(Cin/16) cycles per pixel pair (Cin <= 256, 16 groups).', 13, 500, SUB, italic=True)

# =================================================================== PW
s.banner(20, 502, 720, 'Pointwise engine (pw_stage) + epilogue (ep_stage)', 'blue', 27)
s.rect(20, 566, 1560, 440, '#ffffff', B[2], r=16, sw=2)
s.box(40, 640, 160, 130, ['Input hold /', 'replay'], 'blue',
      sub=['2 px x 16 in-ch', 'LUTRAM, 16 beats', '(Cin <= 256),', 'reused per block'],
      size=17)
for k in range(5):
    yy = 640 + 15 + k * 25
    s.arrow([(200, 705), (220, 705), (220, yy), (246, yy)], B[2], 2)
for d in (12, 6, 0):
    s.rect(256 + d, 582 + d, 430, 276, '#ffffff', B[2], r=12, sw=2 if d == 0 else 1.2)
s.text(470, 604, 'PW MAC lanes: 32 output channels (x32)', 16, 700, B[0])
s.text(350, 628, '16 input channels (broadcast)', 12, 600, SUB)
s.text(560, 628, 'DSP cascade', 12, 600, SUB)
ins = ['a0', 'a1', 'a2', 'a3', '...', 'a13', 'a14', 'a15']
ws = ['w0', 'w1', 'w2', 'w3', '', 'w13', 'w14', 'w15']
yl = lane(318, 654, ins, ws, B[2], B[0], gap=25)
s.box(510, 640, 160, 128, ['16 in x 32 out', 'x 2 px'], 'blue',
      sub=['512 DSP', '1,024 MAC / cycle', '2 px packed', 'per DSP'],
      size=14, subsize=12, fill='#ffffff', shadow=False)
s.box(510, 776, 160, 54, ['Weight RAM'], 'blue', sub=['<= 64 x 4,096 bit'], size=13, subsize=12,
      fill='#ffffff', shadow=False)
s.text(470, 848, 'one 4,096-bit word = 32 x 16 INT8 weights', 12, 500, SUB, italic=True)
s.arrow([(686, 705), (716, 705)], B[2])

s.rect(720, 630, 230, 150, B[1], B[2], r=12, sw=2, shadow=True)
s.text(835, 650, 'Partial-sum state', 16, 700, B[0])
s.box(736, 676, 70, 44, ['MUX'], 'blue', size=14, fill='#ffffff', shadow=False)
s.arrow([(806, 698), (832, 698)], B[2], 2)
s.box(836, 676, 100, 44, ['Accum.', '32-bit'], 'blue', size=13, fill='#ffffff', shadow=False)
s.arrow([(886, 676), (886, 664), (771, 664), (771, 674)], B[2], 2)
s.text(835, 740, 'over ceil(Cin/16) input', 12, 500, SUB)
s.text(835, 756, 'groups, reset on the first', 12, 500, SUB)
s.arrow([(950, 705), (980, 705)], B[2])
s.box(984, 650, 180, 110, ['PW result'], 'blue', sub=['2 px x 32 out-ch', 'INT32', '(one 32-ch block)'],
      size=17)
s.text(1074, 790, 'cycles = pixel pairs x', 13, 600, B[0])
s.text(1074, 808, 'ceil(Cout/32) x ceil(Cin/16)', 13, 600, B[0])
s.arrow([(1164, 705), (1194, 705)], B[2])
s.box(1198, 640, 160, 130, ['Split to', '16-ch groups'], 'blue',
      sub=['2:1 half mux', '32 ch -> 2 x 16 ch', 'one group / cycle'], size=16)
s.box(1392, 640, 172, 130, ['Cout limits'], 'blue',
      sub=['<= 128 out-ch', '(8 groups) per', 'command; wider', 'layers split'], size=16, dash='6 4')

# epilogue chain
s.rect(40, 900, 1524, 94, O[1], O[2], r=12, sw=2)
s.text(150, 922, 'Epilogue, per lane', 14, 700, O[0])
s.text(150, 940, '(16 ch x 2 px / cycle,', 12, 500, SUB)
s.text(150, 956, '128 DSP)', 12, 500, SUB)
chain = [('Requant', '(acc * M + B) >> s, sat16'), ('ReLU (opt.)', 'before residual'),
         ('Residual add', '+ aux A * scale'), ('Activation', 'ReLU / h-sigmoid / h-tanh'),
         ('GRU blend', 'r * h  or  h + z(q - h)'), ('SAT', 'INT8 +-127'),
         ('Output beat', '2 px x 16 out-ch')]
cw = [170, 140, 160, 200, 200, 110, 160]
x = 262
for i, ((t, sub), w) in enumerate(zip(chain, cw)):
    s.box(x, 916, w, 62, [t], 'orange', sub=[sub], size=15, subsize=11.5, fill='#ffffff', shadow=False)
    if i < len(chain) - 1:
        s.arrow([(x + w, 947), (x + w + 18, 947)], O[2], 2.5)
    x += w + 22
s.arrow([(1278, 770), (1278, 882), (150, 882), (150, 908)], '#9aa3ae', 2.5, dash='6 5')

# =================================================================== layer table
s.banner(20, 1026, 720, 'Channels each block sends through the engine', 'orange', 27)
s.rect(20, 1090, 1560, 300, '#ffffff', O[2], r=16, sw=2)
cols = [(40, 'Block'), (330, 'DW kernel'), (470, 'Layers: Cin -> Cout'), (1360, 'Max groups in / out')]
for xx, t in cols:
    s.text(xx, 1112, t, 14, 700, INK, anchor='start')
s.line(36, 1126, 1564, 1126, INK, 1.4)
rows = [
    ('Feature encoder (L and R)', '7x7, 3x3, 1x1',
     '3 -> 8 (7x7 stem),  8 -> 8,  8 -> 16,  16 -> 32,  32 -> 64 (1x1 out)', '2 / 4'),
    ('Context encoder', '7x7, 3x3, 1x1',
     '3 -> 24 (7x7 stem),  24 -> 24,  24 -> 32,  32 -> 40,  40 -> 48,  48 -> 48;  heads 40/48 -> 40', '3 / 3'),
    ('ConvGRU z / r / q', '3x3',
     '1/32: 120 -> 40,   1/16: 160 -> 40,   1/8: 216 -> 40  (h + inputs + context concatenated)', '16 / 3'),
    ('GRU pooling (DW only)', '3x3, stride 2', '40 -> 40  (PW is identity)', '3 / 3'),
    ('Motion encoder', '1x1, 3x3, 7x7',
     'corr 18 -> 48 (1x1),  48 -> 48,  flow 2 -> 48 (7x7),  48 -> 48,  96 -> 94', '6 / 6'),
    ('Flow head', '3x3', '40 -> 96,  96 -> 2', '6 / 6'),
    ('Mask head (upsampler)', '3x3, 1x1', '40 -> 96,  96 -> 128 (1x1),  96 -> 16 (1x1)', '6 / 8'),
]
y = 1146
for i, (a, k, l, g) in enumerate(rows):
    if i % 2 == 0:
        s.rect(32, y - 15, 1536, 30, '#fbf6ef', '#fbf6ef', r=4, sw=0)
    s.text(40, y, a, 13.5, 700, INK, anchor='start')
    s.text(330, y, k, 13, 500, SUB, anchor='start')
    s.text(470, y, l, 13, 500, INK, anchor='start')
    s.text(1360, y, g, 13, 600, INK, anchor='start')
    y += 32
s.text(800, 1374, 'Channels are padded to 16 per source tensor (e.g. 216 GRU inputs = 16 groups). '
       'Engine limits: Cin <= 256, Cout <= 128 per command, 7x7 only for Cin <= 4.',
       12.5, 500, SUB, italic=True)
s.text(W / 2, 1393, '', 1)

s.save(os.path.join(OUT, 'litegraft_v334_dw_pw_engine'))
print('ok')
