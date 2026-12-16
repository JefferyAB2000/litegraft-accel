"""Paper figure: hardware for correlation pyramid sampling (corr_op, v3.3.4).

Usage: python3 fig_paper_corr_sampling.py <out_dir>
Per left pixel x: centre = x*256 + d (Q8). Level 0 uses 2*centre as Q9
(base0 = c2 >> 9, frac0 = c2 & 511); level 1 uses centre as Q9 of the half-width
grid. 10 level-0 positions and 10 level-1 pairs (20 level-0 pixels) are clamped
to the border, dotted with the left feature (64 ch), 4 dots per cycle, 8 cycles
per pixel. Linear interpolation a*512 + (b-a)*f, rounded >>1 (L0) / >>2 (L1),
>> corr_shift, sat8 -> 9 + 9 = 18 correlation channels.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperkit import Paper, C  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
p = Paper(1500, 790)

# ------------------------------------------------------------ position path
p.text(135, 18, 'disparity row from DDR (ga)', 14, italic=True)
p.arrow([(135, 28), (135, 50)])
p.box(30, 50, 210, 76, ['Disparity Row', 'dr[x] (Q8)'], 'bram', size=21)
p.box(30, 160, 80, 46, ['x'], 'lgreen', size=21)
p.op(180, 183, '+', 17)
p.arrow([(110, 183), (163, 183)])
p.arrow([(180, 126), (180, 166)])
p.text(110, 228, 'x*256 + d', 15, italic=True)
p.box(30, 250, 210, 60, ['Centre (Q8)'], 'comp', size=20)
p.arrow([(180, 200), (180, 250)])

# level split
p.line(240, 280, 268, 280)
p.line(268, 280, 268, 100)
p.dot(268, 280)
p.op(300, 100, 'x2', 17)
p.arrow([(268, 100), (283, 100)])
p.line(317, 100, 322, 100)
p.line(322, 76, 322, 128)
regs = [('base0 = c2 >> 9', 56), ('frac0 = c2 & 511', 108), ('base1 = c >> 9', 216), ('frac1 = c & 511', 268)]
for t, y in regs:
    p.box(340, y, 175, 40, [t], 'lgreen', size=17)
p.arrow([(322, 76), (340, 76)])
p.arrow([(322, 128), (340, 128)])
p.arrow([(268, 236), (340, 236)])
p.dot(268, 236)
p.arrow([(268, 280), (268, 288), (340, 288)])
p.text(428, 40, 'Level 0 (full width)', 15, italic=True)
p.text(428, 200, 'Level 1 (half width)', 15, italic=True)

# tap index + clamp
p.box(570, 50, 200, 104, ['Tap Index', 'Generator'], 'comp', size=20,
      sub=['base - 4 ... base + 5', '10 L0 px, 10 L1 pairs'], subsize=14)
p.box(570, 190, 200, 120, ['Border Clamp'], 'comp', size=20,
      sub=['L0: [0, W - 1]', 'L1: [0, W/2 - 1]', 'L1 pair j -> px 2j, 2j + 1'], subsize=14)
p.arrow([(515, 76), (570, 76)])
p.arrow([(515, 236), (545, 236), (545, 136), (570, 136)])
p.arrow([(670, 154), (670, 190)])

# feature rows
p.box(830, 40, 200, 70, ['Right Row rfa', '(BRAM, 2 ports)'], 'bram', size=18)
p.box(830, 130, 200, 70, ['Right Row rfb', '(BRAM, 2 ports)'], 'bram', size=18)
p.box(830, 220, 200, 70, ['Left Row lf', '(BRAM)'], 'bram', size=18)
p.arrow([(770, 250), (800, 250), (800, 75), (830, 75)])
p.arrow([(800, 165), (830, 165)])
p.dot(800, 165)
p.text(800, 330, '4 right indices / cycle', 14, italic=True)

# dot-product unit
p.box(1085, 40, 180, 250, ['Dot-Product', 'Unit'], 'comp', size=21,
      sub=['4 dots of 64 ch', 'per cycle', '', '2 right px packed', 'per DSP (128 DSP)', '',
           '8 cycles / pixel'], subsize=14)
for y in (75, 165, 255):
    p.arrow([(1030, y), (1085, y)])

# dot buffer
p.text(1384, 34, 'Dot Buffer D[32]', 18)
cx0, cy0, cw, ch = 1300, 52, 42, 36
for i, t in enumerate(['D0', 'D1', '...', 'D9', 'D10', 'D11', '...', 'D29']):
    r, c = divmod(i, 4)
    p.box(cx0 + c * cw, cy0 + r * ch, cw, ch, [t], 'fifo', size=14)
p.text(1384, 140, 'L0: D0-D9,  L1: D10-D29', 14, italic=True)
p.arrow([(1265, 106), (1300, 106)])

# level-1 pair sum
p.arrow([(1340, 150), (1340, 214)])
p.op(1340, 230, '+', 16)
p.text(1362, 222, 'L1 pair sum', 13, italic=True, anchor='start')
p.arrow([(1340, 246), (1340, 250), (1320, 250), (1320, 380)])
p.arrow([(1450, 150), (1450, 380)])
p.text(1462, 262, 'L0', 14, italic=True, anchor='start')

# interpolation chain
p.box(1270, 380, 210, 120, ['Linear', 'Interpolation'], 'comp', size=21,
      sub=['a*512 + (b - a)*f', 'f = 0 at the border', 'round >> 1 (L0), >> 2 (L1)'], subsize=14)
p.box(1270, 530, 210, 56, ['>> corr_shift, SAT8'], 'comp', size=19)
p.arrow([(1375, 500), (1375, 530)])

# fraction bus (dashed)
p.line(515, 128, 530, 128, dash='6 4')
p.line(515, 288, 530, 288, dash='6 4')
p.arrow([(530, 128), (530, 440), (1270, 440)], dash='6 4')
p.text(900, 426, 'frac0, frac1 (Q9 weights)', 15, italic=True)

# load side: beat assembly
p.text(930, 552, 'Beat Assembly (row load)', 17)
for i in range(4):
    p.box(840 + i * 44, 570, 44, 38, [f'g{i}'], 'fifo', size=15)
p.box(840 + 4 * 44, 570, 44, 38, ['...'], 'fifo', size=15)
p.text(832, 589, '4 x 16 ch -> 64-ch word', 14, italic=True, anchor='end')
p.arrow([(930, 570), (930, 290)])
p.text(942, 330, ['fl -> lf,', 'fr -> rfa, rfb'], 14, italic=True, anchor='start')

# outputs
p.box(30, 520, 240, 76, ['Flow FIFO'], 'fifo', size=21, sub=['sat8(d >> flow_shift)'], subsize=14)
p.arrow([(30, 88), (14, 88), (14, 558), (30, 558)])
p.box(1110, 620, 370, 56, ['Output FIFO crow: 18 ch (9 L0 + 9 L1)'], 'fifo', size=18)
p.arrow([(1375, 586), (1375, 620)])

# DDR bar
p.box(30, 712, 1450, 56, ['DDR'], 'bram', size=24)
p.arrow([(150, 596), (150, 712)])
p.text(160, 654, 'gout', 14, italic=True, anchor='start')
p.arrow([(930, 712), (930, 650), (930, 608)])
p.text(940, 680, 'gin: fl, fr rows', 14, italic=True, anchor='start')
p.arrow([(1295, 676), (1295, 712)])
p.text(1305, 694, 'gout', 14, italic=True, anchor='start')

p.save(os.path.join(OUT, 'litegraft_v334_paper_corr_sampling_detailed'))
print('ok')
