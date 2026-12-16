"""Paper figure: correlation pyramid sampling (corr_op, v3.3.4), simplified.

Usage: python3 fig_paper_corr_sampling.py <out_dir>
Per left pixel x, with disparity d (Q8): centre = x*256 + d.
Level 0 reads right pixels base0-4 .. base0+5 (base0 = floor(x + d), frac0 in Q9).
Level 1 (half width) reads pairs base1-4 .. base1+5 (base1 = floor((x + d) / 2)),
each pair = right pixels 2j and 2j+1 (sum of their dot products = avg pool x 2).
Indices are clamped to the row; 30 dot products of 64 ch per pixel, 4 per cycle
(8 cycles / pixel, 128 DSP). 9 taps per level are linearly interpolated with the
fraction, rounded, shifted by corr_shift and saturated to INT8 -> 18 channels.
The detailed register-level version is fig_paper_corr_sampling_detailed.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperkit import Paper, C  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
Wd, Hd = 1600, 880
p = Paper(Wd, Hd)

p.text(Wd / 2, 30, 'Correlation Pyramid Sampling Unit (on the fly, one left pixel at a time)', 26,
       weight=700)

# ---------------------------------------------------------------- six stages
stages = [
    ('Load Rows', 'bram',
     ['once per image row:', 'left features (64 ch)', 'right features (64 ch,', '  2 BRAM copies)',
      'disparity d (Q8)']),
    ('Find Centre', 'ctrl',
     ['centre = x + d', 'Level 0: base0, frac0', 'Level 1: centre / 2', '  -> base1, frac1',
      'frac = 9-bit weight']),
    ('Pick Neighbours', 'ctrl',
     ['10 positions / level:', 'base - 4 ... base + 5', 'Level 1 uses pixel', '  pairs (2j, 2j + 1)',
      'clamped to the row']),
    ('Dot Products', 'comp',
     ['left(x) . right(j)', 'over 64 channels', '4 per cycle, 128 DSP', '30 per pixel', '= 8 cycles / pixel']),
    ('Interpolate', 'comp',
     ['9 taps / level:', '(1 - f) C[k] + f C[k+1]', 'Level 1: sum the pair', '  (= 2x avg pool)',
      'shift + clip to INT8']),
    ('Write Out', 'fifo',
     ['18-ch correlation', '  (9 L0 + 9 L1)', '+ flow feature', '  (d scaled to INT8)',
      '-> motion encoder']),
]
x0, cw, gap = 30, 232, 25
ytop = 70
for i, (title, kind, lines) in enumerate(stages):
    x = x0 + i * (cw + gap)
    p.rect(x, ytop, cw, 320, C[kind], r=12, sw=1.8)
    p.add(f'<circle cx="{x + 30}" cy="{ytop + 32}" r="17" fill="#ffffff" stroke="#333a45" '
          f'stroke-width="1.6"/>')
    p.text(x + 30, ytop + 31, str(i + 1), 20, weight=700)
    p.text(x + 54, ytop + 32, title, 22, weight=700, anchor='start')
    p.line(x + 14, ytop + 62, x + cw - 14, ytop + 62, '#333a45', 1)
    for k, ln in enumerate(lines):
        p.text(x + 18, ytop + 92 + k * 44, ln, 18, anchor='start')
    if i < len(stages) - 1:
        p.arrow([(x + cw + 2, ytop + 160), (x + cw + gap - 2, ytop + 160)], sw=2.4)

# ---------------------------------------------------------------- picture of the lookup
py = 420
p.rect(30, py, 1540, 350, '#ffffff', r=12, sw=1.4)
p.text(800, py + 28, 'What one lookup reads on the right-image row (example: x + d = 12.4)', 20, weight=700)

ncell, cx0, cwid = 26, 250, 46
y0 = py + 96
y1 = py + 220
centre = 12.4            # x + d, in level-0 pixels
b0 = int(centre)
b1 = int(centre / 2)
p.text(232, y0 + 22, ['Level 0', '(pixels)'], 17, anchor='end')
p.text(232, y1 + 22, ['Level 1', '(pixel pairs)'], 17, anchor='end')
for c in range(ncell):
    read = b0 - 4 <= c <= b0 + 5
    p.rect(cx0 + c * cwid, y0, cwid, 44, C['comp'] if read else '#f5f6f9', r=4, sw=1.1)
    p.text(cx0 + c * cwid + cwid / 2, y0 + 22, str(c), 14, color='#222' if read else '#999')
for c in range(ncell // 2):
    read = b1 - 4 <= c <= b1 + 5
    p.rect(cx0 + c * 2 * cwid, y1, 2 * cwid, 44, C['buf'] if read else '#f5f6f9', r=4, sw=1.1)
    p.text(cx0 + c * 2 * cwid + cwid, y1 + 22, f'{2 * c} + {2 * c + 1}', 14,
           color='#222' if read else '#999')

# centre markers
xc0 = cx0 + centre * cwid
xc1 = cx0 + (centre / 2) * 2 * cwid
for xc, yy, lab in ((xc0, y0, 'x + d = 12.4'), (xc1, y1, '(x + d) / 2 = 6.2')):
    p.add(f'<path d="M{xc - 9},{yy - 18} L{xc + 9},{yy - 18} L{xc},{yy - 3} z" fill="{C["accent"]}"/>')
    p.line(xc, yy - 2, xc, yy + 46, C['accent'], 2.4)
    p.text(xc, yy - 32, lab, 16, color=C['accent'], weight=700)

p.text(cx0 + (b0 + 1) * cwid, y0 + 66, '10 pixels read (8 ... 17)  ->  9 interpolated taps',
       16, italic=True)
p.text(cx0 + (b1 + 1) * 2 * cwid, y1 + 66,
       '10 pairs read (pixels 4 ... 23): the two dot products of each pair are added', 16, italic=True)
p.text(800, py + 334, 'Positions past either end of the row are clamped to the border pixel, '
       'as in grid_sample(padding = border).', 15, italic=True, color='#444')

# ---------------------------------------------------------------- footer
p.text(800, 806, 'No cost volume is stored: each pixel computes only the 30 dot products it needs, '
       'from three on-chip feature rows.', 17)
p.text(800, 836, 'One CORR command per GRU iteration, fully pipelined (II = 1), bit-exact with the '
       'integer reference model.', 17)

p.save(os.path.join(OUT, 'litegraft_v334_paper_corr_sampling'))
print('ok')
