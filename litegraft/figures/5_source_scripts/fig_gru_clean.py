"""Clean figure: ConvGRU arithmetic in the v3.3.4 hardware (shared engine + epilogue).

Usage: python3 fig_gru_clean.py <out_dir>
From lg_accel.cpp ep_stage / hsig_q4 / round_div127 and lg_program.py gru():
  Z cmd: conv([h, x, c]) -> requant -> HSIG -> z (Q7 0..127)           -> DDR z
  R cmd: conv([h, x, c]) -> requant -> HSIG -> r ; round(r*h/127)       -> DDR rh   (auxA = h)
  Q cmd: conv([rh, x, c]) -> requant -> HTANH +-16 -> q ;
         round((127h + z(q-h))/127), sat8 -> h (written in place)        (auxA = z, auxB = h)
Per lane DSPs (csynth ep_stage: 128 DSP = 32 lanes x 4): requant a*M, residual aux*mult,
hard-sigmoid multiply-shift (x10923 >> 20), GRU multiply m1*m2. The rest is LUT logic.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleankit import Clean, NAVY, BLUE, LAV, MINT, GREEN, CREAM, PANEL, GREY  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
DSP = ('#fde7d9', '#c4632d')
c = Clean(1400, 1120)
c.banner('LiteGRAFT V3.3.4 – ConvGRU Arithmetic Hardware')

# ---------------- (a) three commands per GRU scale
c.rect(20, 100, 1360, 395, PANEL, r=16)
c.text(700, 126, '(a) One ConvGRU update = 3 commands on the shared engine (per scale)', 21)
cols = [(130, 300, 'Shared engine', 'concat → DW 3×3 → PW 1×1'),
        (450, 180, 'Requant', '(acc·M + B) >> s'),
        (650, 220, 'Activation', ''),
        (890, 300, 'GRU op (epilogue)', ''),
        (1210, 150, 'Writes to DDR', '')]
for x, w, t, _ in cols:
    c.text(x + w / 2, 160, t, 17)
rows = [('z', 'in: h, x, c', 'hard-sigmoid', 'z  (Q7, 0…127)', ['none (pass z)', 'no aux input'], 'z', CREAM),
        ('r', 'in: h, x, c', 'hard-sigmoid', 'r  (Q7, 0…127)', ['round(r·h / 127)', 'aux A = h'], 'r·h', CREAM),
        ('q', 'in: r·h, x, c', 'hard-tanh', 'q  (clamp ±16)', ['round((127·h + z·(q − h)) / 127)', 'aux A = z,  aux B = h,  then sat8'], 'h  (in place)', GREEN)]
for i, (g, inp, act, av, op, out, opal) in enumerate(rows):
    y = 185 + i * 100
    c.add(f'<circle cx="75" cy="{y + 37}" r="27" fill="{NAVY}"/>')
    c.text(75, y + 37, g.upper(), 24, '#ffffff')
    c.box(130, y, 300, 75, ['Conv → 40 ch', inp], BLUE, 17)
    c.box(450, y, 180, 75, ['×M + B, >> s', 'sat16'], BLUE, 17)
    c.box(650, y, 220, 75, [act, av], LAV, 17)
    c.rect(890, y, 300, 75, GREEN if i else GREY)
    c.text(1040, y + 28, op[0], 16)
    c.text(1040, y + 54, op[1], 14, weight=400, italic=True)
    c.box(1210, y, 150, 75, out, opal, 18)
    for x0, x1 in ((430, 450), (630, 650), (870, 890), (1190, 1210)):
        c.path([(x0, y + 37), (x1, y + 37)])
c.text(700, 478, 'h, z, r·h are INT8 tensors in DDR (40 ch).  Hidden states: h08 56×196, h16 28×98, h32 14×49.  '
       'Order per iteration: GRU32 → GRU16 → GRU08.', 15, weight=400, italic=True)

# ---------------- (b) epilogue lane datapath
c.rect(20, 515, 1360, 555, MINT, r=16)
c.text(700, 541, '(b) Epilogue datapath: one of 32 lanes (16 ch × 2 px per cycle, II = 1)', 21)


def tag(x, y, t):
    p = DSP if t == 'DSP' else LAV
    w = 52 if len(t) == 3 else 96
    c.add(f'<rect x="{x - w / 2}" y="{y - 11}" width="{w}" height="22" rx="11" fill="{p[1]}"/>')
    c.text(x, y, t, 13, '#ffffff')


def block(x, y, w, h, title, lines, pal, t):
    c.rect(x, y, w, h, pal)
    c.text(x + w / 2, y + 24, title, 16)
    c.text(x + w / 2, y + h / 2 + 14, lines, 13.5, weight=400)
    if t:
        tag(x + w / 2, y + h, t)


def curve(x, y, w, h, pts, ylab):
    """mini plot: pts in unit coords (0..1)."""
    c.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#ffffff" stroke="#b8c4d6" stroke-width="1"/>')
    c.add(f'<line x1="{x + w / 2}" y1="{y}" x2="{x + w / 2}" y2="{y + h}" stroke="#b8c4d6" stroke-width="1"/>')
    c.add(f'<line x1="{x}" y1="{y + h / 2}" x2="{x + w}" y2="{y + h / 2}" stroke="#b8c4d6" stroke-width="1"/>')
    d = ' '.join(f'{x + px * w:.1f},{y + (1 - py) * h:.1f}' for px, py in pts)
    c.add(f'<polyline points="{d}" fill="none" stroke="#c4632d" stroke-width="3"/>')
    for (tx, ty, s) in ylab:
        c.text(tx, ty, s, 11, weight=400)


Y, Hh = 665, 160
block(35, Y, 110, Hh, 'PW acc', ['INT32', 'from PW', 'stage'], BLUE, None)
block(165, Y, 170, Hh, 'Requant', ['(acc·M + B) >> s', 'sat16', '→ v (Q4)'], DSP, 'DSP')

# activation unit
c.rect(360, 570, 420, 410, ('#ffffff', '#7a5fb0'), r=14, sw=2.5)
c.text(570, 594, 'Activation unit (per command: none / ReLU / HSIG / HTANH)', 14)
# hard-sigmoid
c.rect(375, 612, 330, 175, DSP)
c.text(540, 634, 'Hard-sigmoid  (Z, R gates)', 16)
curve(388, 656, 110, 90, [(0, 0.04), (0.25, 0.04), (0.75, 0.96), (1, 0.96)],
      [(443, 758, '−48   0   +48')])
c.text(604, 700, ['k = clamp(v, −48, 48) + 48', '(127k + 48) × 10923 >> 20', '= HS96[k]  →  0…127 (Q7)'],
       12.5, weight=400)
tag(540, 787, 'DSP + LUT')
# hard-tanh
c.rect(375, 815, 330, 150, LAV)
c.text(540, 837, 'Hard-tanh  (Q candidate)', 16)
curve(388, 856, 110, 90, [(0, 0.15), (0.35, 0.15), (0.65, 0.85), (1, 0.85)],
      [(443, 958, '−16   0   +16')])
c.text(604, 900, ['q = clamp(v, −16, +16)', 'Q4: ±16 = ±1.0', 'two compares + mux'], 12.5, weight=400)
tag(540, 965, 'LUT')
# mux
c.add(f'<path d="M725,700 L755,720 L755,860 L725,880 Z" fill="{LAV[0]}" stroke="{LAV[1]}" stroke-width="2"/>')
c.text(740, 790, 'act', 12, rotate=-90)
c.path([(335, 745), (350, 745), (350, 700), (375, 700)])
c.path([(350, 745), (350, 890), (375, 890)])
c.path([(705, 720), (725, 720)])
c.path([(705, 860), (725, 860)])
c.text(775, 730, 'y', 15)
c.path([(755, 745), (795, 745)])

xs = [(795, 120, 'Operand select', ['R: m1 = r, m2 = h', 'Q: m1 = z,', 'm2 = q − h'], LAV, 'LUT'),
      (930, 100, 'Multiply', ['m1 × m2', '9b × 10b'], DSP, 'DSP'),
      (1045, 100, 'Add 127·h', ['(Q only)', 'R: + 0'], LAV, 'LUT'),
      (1160, 105, 'Round ÷127', ['half away', 'from zero'], LAV, 'LUT'),
      (1280, 85, 'sat8', ['→ out', 'INT8'], LAV, 'LUT')]
for x, w, t, ln, pal, tg in xs:
    block(x, Y, w, Hh, t, ln, pal, tg)
for (x, w, *_), (nx, *_) in zip(xs[:-1], xs[1:]):
    c.path([(x + w, Y + 80), (nx, Y + 80)])

# aux streams
c.box(820, 1000, 380, 50, 'aux streams from DDR:  A = h (R) or z (Q),  B = h (Q)', GREY, 14)
c.path([(855, 1000), (855, Y + Hh + 12)])
c.path([(1095, 1000), (1095, Y + Hh + 12)])
c.text(1300, 920, ['32 lanes × 4 DSP', '= 128 DSP', '(4th: residual', 'scale, unused', 'by GRU)'], 13, weight=400)

c.text(700, 1095, 'DSP = multiply on DSP48E2;  LUT = compare / add / mux logic.  '
       'Hard-sigmoid is bit-exact with the 97-entry HS96 table but uses a multiply, so 32 lanes need no ROM.',
       14, weight=400, italic=True)
c.save(os.path.join(OUT, 'litegraft_v334_gru_clean'))
print('ok')
