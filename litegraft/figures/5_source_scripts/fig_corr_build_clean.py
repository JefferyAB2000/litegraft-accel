"""Clean panel (b): correlation pyramid build, v3.3.4 corr_op, in the user's style.

Usage: python3 fig_corr_build_clean.py <out_dir>
Per left pixel: 30 candidate dot products (64 x INT8 each), 4 per cycle.
D0-D9 are the 10 level-0 positions. D10-D29 are 10 level-1 pairs; each level-1
value is D[2j] + D[2j+1] (pair sum = 2x horizontal pooling, the /2 is folded
into the rounding shift). Feature rows live in BRAM (left row + two right-row
copies); no correlation volume is stored in DDR.
"""
import os
import sys
from xml.sax.saxutils import escape

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
W, H = 1000, 860
NAVY = '#18365a'
FONT = "'Liberation Sans', Arial, Helvetica, sans-serif"
BLUE = ('#e3f1fc', '#2a6fa8')
LAV = ('#efebfb', '#7a5fb0')
MINT = ('#e2f4f1', '#1e7f74')
CREAM = ('#fdf3d8', '#c08a2c')
items = []


def sup(ln, size):
    """'C^0' -> C with a raised small 0 (fonts lack the superscript digits)."""
    out = escape(ln)
    for d in '01':
        out = out.replace('^' + d, f'<tspan dy="-{size * 0.4:.1f}" font-size="{size * 0.65:.1f}">{d}</tspan>'
                          f'<tspan dy="{size * 0.4:.1f}"> </tspan>')
    return out


def add(s):
    items.append(s)


def text(x, y, lines, size=22, color=NAVY, weight=700, anchor='middle', italic=False):
    if isinstance(lines, str):
        lines = [lines]
    lh = size * 1.25
    y0 = y - (len(lines) - 1) * lh / 2 + size * 0.35
    st = ' font-style="italic"' if italic else ''
    for i, ln in enumerate(lines):
        add(f'<text x="{x}" y="{y0 + i * lh:.1f}" font-family="{FONT}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{st}>{sup(ln, size)}</text>')


def rect(x, y, w, h, pal, r=12, sw=2):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{pal[0]}" '
        f'stroke="{pal[1]}" stroke-width="{sw}"/>')


def box(x, y, w, h, lines, pal, size=22):
    rect(x, y, w, h, pal)
    text(x + w / 2, y + h / 2, lines, size)


add(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="16" '
    f'markerHeight="16" markerUnits="userSpaceOnUse" orient="auto">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{NAVY}"/></marker></defs>')


def arrow(pts, sw=2.4):
    d = 'M' + ' L'.join(f'{x},{y}' for x, y in pts)
    add(f'<path d="{d}" fill="none" stroke="{NAVY}" stroke-width="{sw}" '
        f'stroke-linejoin="round" marker-end="url(#ah)"/>')


def line(pts, sw=2.4):
    d = 'M' + ' L'.join(f'{x},{y}' for x, y in pts)
    add(f'<path d="{d}" fill="none" stroke="{NAVY}" stroke-width="{sw}" stroke-linejoin="round"/>')


def op(x, y, sym, r=20):
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#ffffff" stroke="{NAVY}" stroke-width="2.4"/>')
    text(x, y - 1, sym, 24)


def csup(x, y, d):
    text(x - 6, y, 'C', 26)
    text(x + 10, y - 9, d, 16)


# title banner + panel
add(f'<rect x="18" y="16" width="{W - 36}" height="66" rx="14" fill="{NAVY}"/>')
text(W / 2, 49, 'Correlation Pyramid Build (On-the-fly)', 30, '#ffffff')
rect(18, 106, W - 36, 736, ('#f5f8fd', '#7f9bb8'), r=14)

# feature rows
box(40, 176, 196, 120, ['Left feature row', '(BRAM)', '64 ch, INT8'], BLUE, 19)
box(40, 410, 196, 120, ['Right feature row', '(BRAM, 2 copies)', '64 ch, INT8'], BLUE, 19)
text(138, 560, 'loaded once per image row', 15, weight=400, italic=True)
arrow([(236, 236), (280, 236)])
arrow([(236, 470), (280, 470)])

# dot-product array (stacked = 4 candidates)
for d in (16, 8):
    add(f'<rect x="{280 + d}" y="{132 + d}" width="480" height="440" rx="12" fill="{BLUE[0]}" '
        f'stroke="{BLUE[1]}" stroke-width="1.4"/>')
rect(280, 132, 480, 440, BLUE)
text(520, 170, ['Dot-Product Array', '4 candidates per cycle'], 22)
ys = [262, 330, 398, 466]
for y in ys:
    op(334, y, '×')
    text(392, y - 6, '···', 24)
    op(450, y, '×')
op(555, 296, '+'); op(555, 432, '+'); op(660, 364, '+')
for y, t in ((262, 296), (330, 296), (398, 432), (466, 432)):
    arrow([(470, y), (500, y), (536, t + (-8 if y < t else 8))])
arrow([(575, 296), (605, 296), (643, 350)])
arrow([(575, 432), (605, 432), (643, 378)])
text(520, 516, ['each row: 16 channels, so one candidate', '= 64 × INT8 products'], 16, weight=700)

# level-0 output
box(808, 296, 158, 140, ['', 'Level 0', '10 dots (D0–D9)'], LAV, 19)
csup(887, 320, '0')
arrow([(680, 364), (808, 364)])
text(887, 470, ['to sampler', '(9 taps)'], 15, weight=400, italic=True)

# level-1 generation (bottom panel)
rect(40, 612, W - 80, 210, MINT)
text(W / 2, 642, 'Horizontal Pyramid Generation (no stored volume)', 22)
box(712, 682, 232, 112, ['Level-1 dots', '20 dots = 10 pairs', '(D10–D29)'], LAV, 19)
line([(720, 572), (720, 600), (828, 600), (828, 640)])
arrow([(828, 640), (828, 682)])
box(330, 682, 330, 112, ['Pair Sum', 'D[2j] + D[2j+1]', '(= 2× pooling, stride 2)'], CREAM, 20)
arrow([(712, 738), (660, 738)])
box(64, 682, 210, 112, ['', 'Level 1', '10 values'], LAV, 20)
csup(169, 702, '1')
arrow([(330, 738), (274, 738)])

text(W / 2, 866, '30 candidates per pixel · 8 cycles / pixel · 128 DSP · '
     'nothing written to DDR', 15, weight=400, italic=True)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H + 30}" '
       f'viewBox="0 0 {W} {H + 30}"><rect width="100%" height="100%" fill="#ffffff"/>'
       + ''.join(items) + '</svg>')
path = os.path.join(OUT, 'litegraft_v334_corr_build_clean')
open(path + '.svg', 'w').write(svg)
import cairosvg  # noqa: E402
cairosvg.svg2png(bytestring=svg.encode(), write_to=path + '.png', scale=2.7)
print('ok')
