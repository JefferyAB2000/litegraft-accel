"""Clean slide style (navy banner, pastel rounded boxes, bold sans) used by the *_clean figures."""
from xml.sax.saxutils import escape

NAVY = '#18365a'
FONT = "'Liberation Sans', Arial, Helvetica, sans-serif"
BLUE = ('#e3f1fc', '#2a6fa8')
LAV = ('#efebfb', '#7a5fb0')
MINT = ('#e2f4f1', '#1e7f74')
GREEN = ('#e3f4e6', '#3c8c5a')
CREAM = ('#fdf3d8', '#c08a2c')
PANEL = ('#f5f8fd', '#7f9bb8')
GREY = ('#e8edf5', '#7f9bb8')


class Clean:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []
        self.add(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="15" '
                 f'markerHeight="15" markerUnits="userSpaceOnUse" orient="auto-start-reverse">'
                 f'<path d="M0,0 L10,5 L0,10 z" fill="{NAVY}"/></marker></defs>')

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, lines, size=22, color=NAVY, weight=700, anchor='middle', italic=False,
             rotate=None):
        if isinstance(lines, str):
            lines = [lines]
        lh = size * 1.25
        y0 = y - (len(lines) - 1) * lh / 2 + size * 0.35
        st = ' font-style="italic"' if italic else ''
        for i, ln in enumerate(lines):
            yy = y0 + i * lh
            rt = f' transform="rotate({rotate} {x} {y})"' if rotate else ''
            self.add(f'<text x="{x}" y="{yy:.1f}" font-family="{FONT}" font-size="{size}" '
                     f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{st}{rt}>'
                     f'{escape(ln)}</text>')

    def rect(self, x, y, w, h, pal, r=12, sw=2):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{pal[0]}" '
                 f'stroke="{pal[1]}" stroke-width="{sw}"/>')

    def box(self, x, y, w, h, lines, pal, size=20, weight=700, rotate=None):
        self.rect(x, y, w, h, pal)
        self.text(x + w / 2, y + h / 2, lines, size, weight=weight, rotate=rotate)

    def csup(self, x, y, d, size=26):
        self.text(x - 6, y, 'C', size)
        self.text(x + size * 0.38, y - size * 0.35, d, size * 0.62)

    def banner(self, title):
        self.add(f'<rect x="18" y="16" width="{self.w - 36}" height="66" rx="14" fill="{NAVY}"/>')
        self.text(self.w / 2, 49, title, 30, '#ffffff')

    def path(self, pts, arrow=True, both=False, sw=2.4, dash=None):
        d = 'M' + ' L'.join(f'{x},{y}' for x, y in pts)
        me = ' marker-end="url(#ah)"' if arrow else ''
        ms = ' marker-start="url(#ah)"' if both else ''
        ds = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<path d="{d}" fill="none" stroke="{NAVY}" stroke-width="{sw}" '
                 f'stroke-linejoin="round"{me}{ms}{ds}/>')

    def save(self, path, scale=2.7):
        import cairosvg
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}"><rect width="100%" height="100%" fill="#ffffff"/>'
               + ''.join(self.items) + '</svg>')
        open(path + '.svg', 'w').write(svg)
        cairosvg.svg2png(bytestring=svg.encode(), write_to=path + '.png', scale=scale)
