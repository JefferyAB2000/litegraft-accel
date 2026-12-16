import sys
sys.path.insert(0, '/tmp/work/fig')
from svgkit import SVG, PAL

W, H = 1600, 1130
s = SVG(W, H)
G, B, O, P = PAL['green'], PAL['blue'], PAL['orange'], PAL['purple']


def lane_graphic(x, y, n_mul, labels_in, wlabel, col, dark, note):
    """multipliers -> cascaded adders (DSP chain)"""
    gap = 26
    for i in range(n_mul):
        yy = y + i * gap
        s.text(x - 8, yy, labels_in[i], 13, 600, '#111827', anchor='end')
        s.line(x - 4, yy, x + 34, yy, col, 1.8)
        s.text(x + 18, yy - 9, wlabel[i], 11, 600, '#c2410c')
        s.op(x + 46, yy, 'x', col, 10)
        s.line(x + 56, yy, x + 84, yy, col, 1.8)
        s.op(x + 96, yy, '+', col, 10)
        if i:
            s.line(x + 96, yy - gap + 10, x + 96, yy - 10, col, 1.8)
    s.text(x + 150, y + (n_mul - 1) * gap / 2 - 10, 'DSP48E2', 12, 700, dark)
    s.text(x + 150, y + (n_mul - 1) * gap / 2 + 6, 'cascade', 12, 700, dark)
    s.text(x + 150, y + (n_mul - 1) * gap / 2 + 22, '(PCIN)', 12, 500, dark)
    s.text(x + 60, y + n_mul * gap + 4, note, 12, 500, '#374151', italic=True)


# ================================================================ DW
s.banner(20, 20, 660, 'Depthwise stage (dw3_rows / dw7_rows)', 'green', 27)
s.rect(20, 84, 1560, 330, '#ffffff', G[2], r=16, sw=2)
s.box(40, 150, 150, 110, ['Read'], 'green',
      sub=['AXI burst / row', 'up to 5 sources', '(free concat)'], size=18)
s.arrow([(190, 205), (222, 205)], G[2])
s.rect(226, 120, 190, 190, '#ffffff', G[2], r=12, sw=2, dash='7 5', shadow=False)
s.text(321, 140, 'Line buffer (BRAM)', 15, 700, G[0])
for i in range(4):
    yy = 160 + i * 34
    for b in range(3):
        s.box(240 + b * 56, yy, 50, 26, [f'R{i} b{b}'], 'green', size=11, weight=600, r=6, sw=1.5,
              fill='#ffffff', shadow=False)
s.text(321, 296, '4 rows x 3 banks (beat mod 3)', 12, 500, '#374151')
s.arrow([(416, 205), (446, 205)], G[2])
# window
s.text(520, 130, '3x3 window', 15, 700, G[0])
for r in range(3):
    for c in range(3):
        s.box(468 + c * 46, 146 + r * 46, 40, 40, [str(8 - (r * 3 + c))], 'green', size=16,
              weight=700, r=7, sw=1.5, shadow=False)
s.text(536, 296, 'stride 1 / 2, zero pad', 12, 500, '#374151')
s.arrow([(610, 205), (642, 205)], G[2])
# lanes
s.rect(652, 100, 470, 250, '#ffffff', G[2], r=12, sw=2, shadow=False)
s.rect(658, 106, 470, 250, 'none', G[2], r=12, sw=1.2, shadow=False)
s.text(887, 124, '16 channel lanes x 2 pixels (144 DSP)', 16, 700, G[0])
lane_graphic(730, 150, 7, ['t0', 't1', 't2', '...', 't6', 't7', 't8'],
             ['w0', 'w1', 'w2', '', 'w6', 'w7', 'w8'], G[2], G[0],
             '')
s.box(915, 150, 195, 150, ['INT8 packing'], 'green',
      sub=['two pixels share a weight:', '(x1 * 2^19 + x0) * w', '= 2 MACs per DSP', 'unpack after 16 terms'],
      size=15, subsize=12, fill='#ffffff', shadow=False)
s.text(887, 336, 'EXPRESSION_BALANCE off keeps adds in the DSP cascade', 12, 500, '#374151', italic=True)
s.arrow([(1122, 205), (1152, 205)], G[2])
s.box(1156, 140, 200, 130, ['Requant'], 'green',
      sub=['(acc * M + B) >> s', 's in {8, 16, 24}', 'BN folded into M, B', 'saturate to +-127'],
      size=17)
s.arrow([(1356, 205), (1386, 205)], G[2])
s.box(1390, 160, 170, 90, ['DW FIFO'], 'green', sub=['2 px x 16 ch', 'INT8 beat / cycle'], size=17)
# alt paths
s.box(226, 330, 400, 66, ['7x7 path: 8-row buffer, 4 lanes x 49 taps'], 'green',
      sub=['stems (3 ch) and flow branch (2 ch), 204 DSP'], size=14, subsize=12, dash='6 4')
s.box(652, 368, 300, 36, ['1x1: depthwise bypass'], 'green', size=14, dash='6 4', shadow=False)
s.text(1265, 360, 'II = 1, next row loads while', 13, 600, G[0])
s.text(1265, 378, 'the current row computes', 13, 600, G[0])

# ================================================================ PW
s.banner(20, 432, 560, 'Pointwise stage (pw_stage)', 'blue', 27)
s.rect(20, 496, 1560, 280, '#ffffff', B[2], r=16, sw=2)
s.arrow([(1475, 250), (1475, 300), (1590, 300), (1590, 489), (105, 489), (105, 556)],
        '#9aa3ae', 2.5, dash='6 5')
s.box(40, 560, 150, 110, ['Input beat'], 'blue', sub=['2 px x 16 ch', 'from DW FIFO'], size=18)
s.arrow([(190, 615), (222, 615)], B[2])
s.box(226, 560, 170, 110, ['Replay RAM'], 'blue',
      sub=['LUTRAM, 16 beats', 'reused for every', '32-output block'], size=18)
s.arrow([(396, 615), (430, 615)], B[2])
s.rect(434, 516, 520, 240, '#ffffff', B[2], r=12, sw=2, shadow=False)
s.rect(440, 522, 520, 240, 'none', B[2], r=12, sw=1.2, shadow=False)
s.rect(446, 528, 520, 240, 'none', B[2], r=12, sw=1.0, shadow=False)
s.text(690, 538, '32 output lanes (512 DSP, 1,024 MAC / cycle)', 16, 700, B[0])
lane_graphic(520, 570, 6, ['a0', 'a1', 'a2', '...', 'a14', 'a15'],
             ['w0', 'w1', 'w2', '', 'w14', 'w15'], B[2], B[0], '')
s.box(720, 566, 220, 120, ['16 in x 32 out x 2 px'], 'blue',
      sub=['each lane: 16 packed DSPs', 'both pixels per multiply', 'weights stay on chip', 'for the whole layer'],
      size=15, subsize=12, fill='#ffffff', shadow=False)
s.box(720, 700, 220, 44, ['Weight RAM: <=64 x 4,096 bit'], 'blue', size=13, fill='#ffffff', shadow=False)
s.arrow([(954, 615), (990, 615)], B[2])
s.rect(994, 556, 230, 120, B[1], B[2], r=12, sw=2, shadow=True)
s.text(1109, 576, 'Partial sums', 16, 700, B[0])
s.box(1010, 600, 70, 44, ['MUX'], 'blue', size=14, fill='#ffffff', shadow=False)
s.arrow([(1080, 622), (1106, 622)], B[2], 2)
s.box(1110, 600, 100, 44, ['Accum.', '32-bit'], 'blue', size=13, fill='#ffffff', shadow=False)
s.arrow([(1160, 600), (1160, 588), (1045, 588), (1045, 598)], B[2], 2)
s.text(1109, 660, 'reset on first input group', 12, 500, '#374151')
s.arrow([(1224, 615), (1256, 615)], B[2])
s.box(1260, 570, 300, 90, ['PW FIFO'], 'blue', sub=['2 px x 32 ch x INT32', 'after the last input group'],
      size=17)
s.text(1410, 700, 'II = 1, cycles = pixels x', 13, 600, B[0])
s.text(1410, 718, 'ceil(Cout/32) x ceil(Cin/16)', 13, 600, B[0])

# ================================================================ EP
s.banner(20, 794, 840, 'Epilogue (ep_stage): one 16-channel group per cycle', 'orange', 27)
s.rect(20, 858, 1560, 230, '#ffffff', O[2], r=16, sw=2)
s.arrow([(1410, 660), (1410, 676), (1590, 676), (1590, 851), (100, 851), (100, 918)],
        '#9aa3ae', 2.5, dash='6 5')
bx = [(40, 'PW result', ['32-bit acc']),
      (210, 'Requant', ['(acc * M + B) >> s', 'sat 16-bit']),
      (395, 'ReLU', ['before the', 'residual add']),
      (545, 'Residual add', ['+ aux A * scale']),
      (735, 'Activation', ['ReLU / hard-sigmoid', '/ hard-tanh']),
      (950, 'GRU unit', ['R: r * h / 127', 'Q: (127h + z(q - h)) / 127', '1 DSP per lane']),
      (1210, 'Saturate', ['INT8 +-127']),
      (1375, 'Write', ['AXI burst / row'])]
wid = [150, 165, 130, 170, 195, 240, 145, 185]
for i, ((x, t, sub), w) in enumerate(zip(bx, wid)):
    s.box(x, 922, w, 110, [t], 'orange', sub=sub, size=17, subsize=12)
    if i < len(bx) - 1:
        s.arrow([(x + w, 977), (bx[i + 1][0] - 4, 977)], O[2])
s.box(560, 872, 140, 36, ['aux A stream'], 'orange', size=13, fill='#ffffff', shadow=False)
s.arrow([(630, 908), (630, 918)], O[2], 2)
s.box(955, 872, 112, 36, ['aux A: z'], 'orange', size=13, fill='#ffffff', shadow=False)
s.box(1073, 872, 112, 36, ['aux B: h'], 'orange', size=13, fill='#ffffff', shadow=False)
s.arrow([(1011, 908), (1011, 918)], O[2], 2)
s.arrow([(1129, 908), (1129, 918)], O[2], 2)
s.text(800, 1060, 'Mode bits per command choose the path; z, r and q are three commands, '
       'and the context projections enter as an extra input source.', 13, 500, '#374151', italic=True)
s.text(W / 2, 1110, 'Real v3.2 csynth per block: depthwise 380 DSP (3x3: 176, 7x7: 204), '
       'pointwise 513 DSP, epilogue 128 DSP; whole conv engine 1,021 DSP, 145.8 K LUT.',
       14, 600, '#111827')
s.save('/tmp/work/fig/litegraft_v32_engine')
