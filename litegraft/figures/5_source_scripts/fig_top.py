import sys
sys.path.insert(0, '/tmp/work/fig')
from svgkit import SVG, PAL

W, H = 1600, 1080
s = SVG(W, H)
s.text(W / 2, 42, 'LiteGRAFT V3.2: one command-driven shared engine on the ZCU102', 34, 800)

G, B, O, P, Y = PAL['green'], PAL['blue'], PAL['orange'], PAL['purple'], PAL['gray']

# ------------------------------------------------------------- off-chip
s.panel(20, 80, 300, 600, 'Off-chip (PS + DDR4)', 'gray', 21)
s.box(40, 150, 260, 110, ['ARM host (PS)'], 'gray',
      sub=['writes images and the', 'disparity hint, then', 'starts the core'], size=18)
s.box(40, 300, 260, 120, ['DDR4: program'], 'gray',
      sub=['119 commands / frame', '(32 words each) +', 'INT8 weights, 0.68 MB'], size=18)
s.box(40, 460, 260, 190, ['DDR4: activation', 'arena (77 MB)'], 'gray',
      sub=['every tensor, pixel-major', '256-bit beat =', '2 pixels x 16 channels', 'INT8'], size=18)

# ------------------------------------------------------------- PL top
px, py, pw, ph = 350, 80, 900, 600
s.panel(px, py, pw, ph, 'lg_accel_top: programmable logic, 200 MHz target', 'blue', 22)

# AXI ports column
ax = 370
ports = [('gprm', 'program + weights', 210), ('gin', 'activation read', 330),
         ('ga', 'aux A read', 410), ('gb', 'aux B read', 490), ('gout', 'activation write', 570)]
for name, desc, yy in ports:
    s.box(ax, yy - 26, 110, 52, [name], 'teal', sub=[desc], size=16, subsize=11, shadow=False)
# AXI / DDR bus
s.add('<rect x="328" y="190" width="14" height="460" rx="7" fill="#9aa3ae"/>')
s.text(335, 172, 'AXI', 13, 700, '#4a5563')
for yy in (205, 360, 555):
    s.line(300, yy, 328, yy, '#7b8594', 4)
for name, desc, yy in ports[:4]:
    s.arrow([(342, yy), (366, yy)], '#7b8594', 3)
s.arrow([(370, 570), (346, 570)], '#7b8594', 3)
# command fetch / decode / dispatch
s.box(520, 140, 330, 70, ['Command fetch & decode'], 'blue',
      sub=['opcode, sizes, addresses, flags'], size=18)
s.arrow([(484, 210), (500, 210), (500, 175), (516, 175)], '#3b74d1', 2.5)
s.box(890, 140, 330, 70, ['Parameter loader'], 'blue',
      sub=['weights + BN scale/bias -> on-chip RAM'], size=18)
s.arrow([(850, 175), (886, 175)], '#3b74d1', 2.5)
s.box(600, 250, 170, 44, ['Opcode dispatch'], 'blue', size=16)
s.arrow([(685, 210), (685, 246)], '#3b74d1', 2.5)

# CONV engine
cx, cy, cw, chh = 500, 316, 430, 350
s.rect(cx, cy, cw, chh, G[1], G[2], r=14, sw=2.5, shadow=True)
s.text(cx + cw / 2, cy + 24, 'CONV: shared separable-conv engine', 19, 800, G[0])
s.text(cx + cw / 2, cy + 46, 'one instance, DATAFLOW, II = 1', 14, 600, '#374151')
steps = [('Read', '<=5 sources, concat'), ('Depthwise', '3x3 / 7x7 / 1x1, stride 1-2'),
         ('Pointwise', '16 in x 32 out x 2 px'), ('Epilogue', 'BN requant, residual, act, GRU'),
         ('Write', 'burst per row')]
yy = cy + 66
for i, (t, sub) in enumerate(steps):
    s.box(cx + 70, yy, cw - 140, 40, [t], 'green', sub=[sub], size=15, subsize=12, fill='#ffffff',
          shadow=False)
    if i < len(steps) - 1:
        s.arrow([(cx + cw / 2, yy + 40), (cx + cw / 2, yy + 53)], G[2], 2.5)
    yy += 56
s.arrow([(640, 294), (640, 312)], '#3b74d1', 2.5)
s.arrow([(1000, 210), (1000, 232), (945, 232), (945, 400), (934, 400)], '#3b74d1', 2.5,
        dash='6 4')
s.text(890, 300, 'weights', 13, 600, '#3b74d1')
# aux and data into engine
s.arrow([(480, 330), (496, 330)], '#1993b0', 2.5)
s.arrow([(480, 410), (496, 410)], '#1993b0', 2.5)
s.arrow([(480, 490), (496, 490)], '#1993b0', 2.5)
s.arrow([(500, 570), (484, 570)], '#1993b0', 2.5)

# other ops
s.box(960, 330, 270, 100, ['CORR'], 'purple',
      sub=['on-the-fly 1-D correlation', '2 levels x 9 taps, 4 dots / cycle', 'no cost volume in DDR'], size=18)
s.box(960, 450, 270, 90, ['RESIZE'], 'purple',
      sub=['bilinear, align_corners', 'exact Q8 positions'], size=18)
s.box(960, 560, 270, 90, ['DISP'], 'purple',
      sub=['disparity += delta (Q8)', 'feeds the next lookup'], size=18)
s.arrow([(770, 272), (1095, 272), (1095, 326)], '#7a5fcc', 2.5)
s.arrow([(1095, 272), (1245, 272), (1245, 495), (1234, 495)], '#7a5fcc', 2.5)
s.arrow([(1245, 495), (1245, 605), (1234, 605)], '#7a5fcc', 2.5)

# ------------------------------------------------------------- right: schedule
s.panel(1280, 80, 300, 600, 'Every layer, one engine', 'orange', 21)
rows = [('Feature encoder L + R', '32'), ('Context encoder', '21'),
        ('ConvGRU 32/16/08 (z, r, q)', '27'), ('Motion encoder', '15'),
        ('Flow head', '6'), ('2x pooling', '6')]
s.text(1300, 150, 'CONV commands per frame', 15, 700, O[0], anchor='start')
yy = 180
for k, v in rows:
    s.text(1300, yy, k, 15, 500, '#111827', anchor='start')
    s.text(1560, yy, v, 15, 700, '#111827', anchor='end')
    s.line(1300, yy + 14, 1560, yy + 14, '#f3d3b0', 1)
    yy += 32
s.text(1300, yy + 4, 'context projections cz/cr/cq are folded', 13, 500, '#4a5563', anchor='start')
s.text(1300, yy + 22, 'into the gate convs as an extra input', 13, 500, '#4a5563', anchor='start')
s.text(1430, 430, 'Each of 3 iterations', 15, 700, O[0])
seq = ['CORR lookup', 'pool -> GRU32', 'pool, interp -> GRU16', 'motion encoder',
       'interp -> GRU08', 'flow head -> DISP']
yy = 462
for i, t in enumerate(seq):
    s.box(1320, yy, 220, 28, [t], 'orange', size=13, weight=600, r=8, sw=1.5, shadow=False)
    if i < len(seq) - 1:
        s.arrow([(1430, yy + 28), (1430, yy + 35)], O[2], 2)
    yy += 36

# ------------------------------------------------------------- bottom: results
s.rect(20, 710, 1560, 300, '#ffffff', '#d1d5db', r=16, sw=2)
s.text(60, 745, 'Real Vitis HLS 2020.2 synthesis, full 224 x 784 input, ZCU102 (xczu9eg-2)', 18, 700,
       '#111827', anchor='start')
checks = ['one instance of each engine for the whole network',
          'II = 1 on every pipelined loop (incl. correlation)',
          'bit-exact: full 224x784 C-sim and 32x96 RTL cosim',
          'context projections folded into GRU gate convs',
          'GRU blend (127h + z(q - h)) / 127 on 1 DSP per lane']
yy = 790
for c in checks:
    s.check(60, yy, c, G[0], 17)
    yy += 42
s.line(560, 770, 560, 990, '#d1d5db', 2)
s.table(600, 770, [('DSP48E2', '1,220  (48 %)'), ('LUT', '204,932  (75 %)'),
                   ('FF', '205,470  (37 %)'), ('BRAM18K', '841  (46 %)')], 150, 200, 54, 'blue')
s.table(990, 770, [('HLS clock est.', '3.65 ns  (5 ns target)'),
                   ('Frame latency', '~6.6 M cycles'),
                   ('Throughput', '~30 fps @ 200 MHz'),
                   ('Weights', '0.68 MB, on chip per layer')], 190, 360, 54, 'orange')
s.text(W / 2, 1038, 'All ops share the 5 AXI bundles (separate read and write ports). Latency: cycle model calibrated against per-command RTL cosim; '
       'DDR contention and post-route timing not yet measured.', 13, 500, '#4a5563',
       italic=True)
s.save('/tmp/work/fig/litegraft_v32_top')
