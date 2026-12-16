"""Paper figure: how the 2-level correlation pyramid is built in hardware (v3.3.4).

Usage: python3 fig_paper_corr_build.py <out_dir>
The software model builds C0 = <fmapL(x), fmapR(j)> for every j on a row
(H x W x W) and C1 = avg_pool1d(C0, 2). corr_op never stores that volume: it
loads one feature row of each image into BRAM and computes only the dot products
the lookup needs (10 level-0 + 20 level-0 pairs = 30 per pixel, 4 per cycle).
C1 is the pair sum D[2m] + D[2m+1]; the /2 of the average pool is folded into the
interpolation rounding shift (>> 2 instead of >> 1).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperkit import Paper, C  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
p = Paper(1500, 800)

# ================================================================ row 1: features
p.rect(20, 20, 600, 300, C['outer'])
p.text(320, 42, 'Feature Extraction (shared conv engine)', 20)
p.box(40, 80, 130, 56, ['Left Image'], 'io', size=18)
p.box(40, 180, 130, 56, ['Right Image'], 'io', size=18)
p.box(220, 100, 170, 116, ['Feature', 'Encoder'], 'comp', size=20, sub=['7x7 stem + 6 res', 'blocks + 1x1', '(per image)'],
      subsize=14)
p.arrow([(170, 108), (220, 130)])
p.arrow([(170, 208), (220, 186)])
p.box(440, 80, 160, 70, ['fmap_L'], 'bram', size=20, sub=['64 ch, 56 x 196'], subsize=14)
p.box(440, 180, 160, 70, ['fmap_R'], 'bram', size=20, sub=['64 ch, 56 x 196'], subsize=14)
p.arrow([(390, 140), (440, 115)])
p.arrow([(390, 176), (440, 215)])
p.text(520, 280, ['DDR, INT8, pixel-major:', '4 beats (2 px x 16 ch) per px pair'], 14, italic=True)

# ================================================================ row 1: row load
p.rect(660, 20, 820, 300, C['outer'])
p.text(1070, 42, 'Row Load (once per row y)', 20)
p.text(770, 80, 'AXI beats g0-g3', 15, italic=True)
for i in range(4):
    p.box(680 + i * 46, 96, 46, 40, [f'g{i}'], 'fifo', size=15)
p.text(772, 156, '16 ch each', 14, italic=True)
p.fat(620, 166, 680, 166, t=14, head=20, both=False)
p.box(900, 86, 190, 120, ['Shift-Register', 'Assembly'], 'comp', size=19,
      sub=['4 x 128 bit ->', '512-bit pixel word', '(64 ch)'], subsize=14)
p.arrow([(864, 116), (900, 116)])
p.box(1150, 66, 300, 60, ['lf[W]: left row (BRAM)'], 'bram', size=18)
p.box(1150, 146, 300, 60, ['rfa[W]: right row (BRAM)'], 'bram', size=18)
p.box(1150, 226, 300, 60, ['rfb[W]: right row copy (BRAM)'], 'bram', size=18)
p.arrow([(1090, 146), (1120, 146), (1120, 96), (1150, 96)])
p.arrow([(1120, 146), (1150, 176)])
p.arrow([(1120, 146), (1120, 256), (1150, 256)])
p.dot(1120, 146)
p.text(980, 262, ['true dual-port: 2 writes / cycle on load,', 'rfa + rfb give 4 right reads / cycle'],
       14, italic=True)

# ================================================================ row 2: dot unit
p.rect(20, 350, 1460, 270, C['inner'])
p.text(750, 372, 'On-the-Fly Pyramid Construction (Dot-Product Unit, 128 DSP)', 20)
p.box(40, 410, 150, 56, ['L(x)'], 'bram', size=19)
p.box(40, 490, 150, 56, ['R(a), R(b)'], 'bram', size=19)
p.text(115, 570, ['clamped indices', 'from sampler'], 14, italic=True)
p.box(240, 480, 190, 76, ['Pack'], 'lgreen', size=19, sub=['R(a) * 2^19 + R(b)'], subsize=14)
p.arrow([(190, 518), (240, 518)])
p.box(480, 400, 250, 156, ['DSP48E2 Cascade'], 'comp', size=20,
      sub=['16 channels / chain', 'x 4 quarters = 64 ch', '', 'both right pixels share', 'the left operand'],
      subsize=14)
p.arrow([(190, 438), (480, 438)])
p.arrow([(430, 518), (480, 518)])
p.box(780, 430, 130, 96, ['Split', 'hi / lo'], 'comp', size=19)
p.arrow([(730, 478), (780, 478)])
p.text(605, 585, 'x 2 packed pairs = 4 dots / cycle, 8 cycles / pixel', 15, italic=True)
p.box(960, 400, 170, 160, ['Dot Buffer'], 'buf', size=20,
      sub=['D[0..9]: level-0', 'positions', '', 'D[10..29]: level-0', 'pairs for level 1'], subsize=14)
p.arrow([(910, 478), (960, 478)])
p.box(1180, 400, 280, 64, ['Level 0:  C0(j) = D[j]'], 'comp', size=18)
p.op(1215, 530, '+', 16)
p.box(1250, 500, 210, 64, ['Level 1:  C1(m)'], 'comp', size=18, sub=['= D[2m] + D[2m+1]'], subsize=14)
p.arrow([(1130, 432), (1180, 432)])
p.arrow([(1130, 530), (1199, 530)])
p.arrow([(1231, 530), (1250, 530)])
p.text(1320, 592, ['avg-pool /2 folded into', 'the >> 2 rounding'], 13, italic=True)

# ================================================================ row 3: equivalence
p.rect(20, 650, 1460, 130, '#ffffff', dash='7 5', sw=1.4)
p.text(160, 676, 'Software reference', 17, italic=True)
p.box(40, 694, 260, 66, ['C0 = fmap_L(x) . fmap_R(j)'], 'io', size=17, sub=['all j: H x W x W'], subsize=14)
p.arrow([(300, 727), (350, 727)])
p.box(350, 694, 230, 66, ['AvgPool1d(2)'], 'io', size=17, sub=['C1: H x W x W/2'], subsize=14)
p.arrow([(580, 727), (630, 727)])
p.box(630, 694, 200, 66, ['stored volume'], 'io', size=17, sub=['3.2 MB INT8 / frame'], subsize=14)
p.text(880, 727, '=', 34)
p.box(930, 694, 530, 66, ['Hardware: same C0 / C1 values at the 10 + 10 positions a lookup reads,'], 'comp', size=17,
      sub=['30 dot products per pixel, no cost volume in DDR'], subsize=14)

p.save(os.path.join(OUT, 'litegraft_v334_paper_corr_build'))
print('ok')
