"""Clean panel: correlation pyramid sampling (retrieval), v3.3.4 corr_op, in the user's style.

Usage: python3 fig_sampling_clean.py <out_dir>
Per left pixel x with disparity d (Q8): centre = x*256 + d.
L0: c2 = 2*centre, base0 = c2>>9, alpha0 = c2 & 511; reads base0-4..base0+5, clamped [0, W-1].
L1: base1 = centre>>9, alpha1 = centre & 511; reads pairs j = base1-4..base1+5 (cols 2j, 2j+1),
    clamped [0, W/2-1]. alpha = 0 when the read is out of range.
Interp: a*512 + (b-a)*alpha, rounded >>1 (L0) or >>2 (L1, pair sum), then >> corr_shift, sat8.
Output: 18 ch (0-8 L0, 9-17 L1).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleankit import Clean, NAVY, BLUE, LAV, MINT, GREEN, CREAM, PANEL  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
c = Clean(1200, 860)
c.banner('Correlation Pyramid Sampling (Retrieval) – v3.3.4')

# inputs (left)
c.box(30, 120, 230, 100, ['Disparity d', '(Q8, per pixel x)'], CREAM, 21)
c.box(30, 300, 230, 120, ['Left + right', 'feature rows', '(BRAM, 64 ch)'], BLUE, 21)

# retrieval panel
c.rect(290, 105, 880, 445, MINT, r=16)
c.text(730, 132, 'Retrieval per pixel x (corr_op)', 22)

c.rect(320, 160, 410, 175, LAV)
c.text(525, 185, 'Address + α Generation', 21)
c.text(525, 250, ['centre = x + d   (integer part → address,',
                  '9-bit fraction → α)',
                  'L0: i = int(x+d) + Δ,   clamp [0, W−1]',
                  'L1: j = int((x+d)/2) + Δ, pair (2j, 2j+1)',
                  'α = 0 at the border'], 16, weight=400)

c.box(320, 405, 195, 120, ['Level 0 dots', 'D0 – D9', '(10 values)'], GREEN, 19)
c.box(535, 405, 195, 120, ['Level 1 pair sums', 'D(2j) + D(2j+1)', '(10 values)'], GREEN, 18)

c.rect(770, 160, 375, 230, BLUE)
c.text(957, 185, '1D Linear Interpolation', 21)
c.text(957, 240, 'inputs: C(i), C(i+1), α', 17, weight=400)
c.text(957, 285, 'C̃ = (1 − α)·C(i) + α·C(i+1)', 19)
c.text(957, 345, ['in hardware: a·512 + (b − a)·α,',
                  'rounded >>1 (L0) or >>2 (L1)'], 16, weight=400)

c.box(770, 420, 375, 90, ['>> corr_shift, clip to INT8'], CREAM, 20)

# arrows
c.path([(260, 170), (320, 170)])
c.text(290, 152, 'd', 16)
c.path([(260, 380), (290, 380), (290, 465), (320, 465)])
c.path([(417, 335), (417, 405)])
c.path([(632, 335), (632, 405)])
c.text(525, 370, 'addresses', 16, italic=True, weight=400)
c.path([(730, 215), (770, 215)])
c.text(750, 200, 'α', 18)
c.path([(730, 465), (750, 465), (750, 340), (770, 340)])
c.text(705, 385, '')
c.path([(957, 390), (957, 420)])

# outputs (below panel)
c.path([(880, 510), (880, 560), (420, 560), (420, 590)])
c.path([(1035, 510), (1035, 575), (660, 575), (660, 590)])
c.rect(330, 590, 180, 90, GREEN)
c.csup(395, 620, '0', 26)
c.text(420, 655, 'L0 · 9 ch', 18)
c.rect(570, 590, 180, 90, GREEN)
c.csup(635, 620, '1', 26)
c.text(660, 655, 'L1 · 9 ch', 18)
c.path([(510, 635), (528, 635), (528, 720), (560, 720)])
c.path([(660, 680), (660, 700)], arrow=False)
c.box(560, 690, 200, 60, 'Concat', LAV, 21)
c.path([(760, 720), (810, 720)])
c.rect(810, 655, 330, 130, BLUE)
c.text(975, 685, 'Retrieved correlation', 20)
c.text(975, 720, '18 ch, INT8', 20)
c.text(975, 755, ['ch 0–8 = L0, ch 9–17 = L1'], 16, weight=400)

# offset strip (bottom-left)
c.text(170, 600, ['Window per level'], 18)
x0, y0, s = 40, 640, 25
for k, dl in enumerate(range(-4, 6)):
    pal = PANEL if dl == 5 else BLUE
    c.rect(x0 + k * s, y0, s - 3, 30, pal, r=4, sw=1.5)
    c.text(x0 + k * s + 11, y0 + 15, str(dl) if dl >= 0 else f'−{-dl}', 11)
for k in range(9):  # interpolated taps at alpha = 0.4
    cx = x0 + k * s + 11 + 0.4 * s
    c.add(f'<circle cx="{cx:.1f}" cy="{y0 + 50}" r="6" fill="#3c8c5a"/>')
c.text(165, 730, ['reads Δ = −4 … +5 (10)', '→ 9 taps Δ = −4 … +4'], 15, weight=400)
c.text(165, 778, ['9 taps × 2 levels = 18 ch'], 15)

c.text(600, 830, 'No cost volume is stored: dot products are computed on the fly, 4 per cycle '
       '(30 per pixel, 8 cycles).', 15, weight=400, italic=True)
c.save(os.path.join(OUT, 'litegraft_v334_sampling_clean'))
print('ok')
