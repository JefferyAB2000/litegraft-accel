"""Tiny SVG drawing kit for the LiteGRAFT paper figures."""
from xml.sax.saxutils import escape

FONT = "Inter, 'DejaVu Sans', Arial, sans-serif"

PAL = dict(
    green=('#0f7a5a', '#e9f6f0', '#2e9b78'),
    blue=('#1d56b5', '#eaf1fd', '#3b74d1'),
    orange=('#d4700f', '#fdf1e4', '#e58a2e'),
    purple=('#5b3fae', '#f1edfb', '#7a5fcc'),
    gray=('#4a5563', '#f3f5f7', '#7b8594'),
    teal=('#0e7490', '#e6f6fa', '#1993b0'),
)


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, lines, size=16, weight=500, color='#111827', anchor='middle',
             italic=False, lh=1.25):
        if isinstance(lines, str):
            lines = [lines]
        n = len(lines)
        y0 = y - (n - 1) * size * lh / 2 + size * 0.35
        st = ' font-style="italic"' if italic else ''
        for i, ln in enumerate(lines):
            self.add(f'<text x="{x}" y="{y0 + i * size * lh:.1f}" font-family="{FONT}" '
                     f'font-size="{size}" font-weight="{weight}" fill="{color}" '
                     f'text-anchor="{anchor}"{st}>{escape(ln)}</text>')

    def rect(self, x, y, w, h, fill, stroke, r=10, sw=2, dash=None, shadow=False):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        if shadow:
            self.add(f'<rect x="{x + 3}" y="{y + 4}" width="{w}" height="{h}" rx="{r}" '
                     f'fill="#000" opacity="0.07"/>')
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def box(self, x, y, w, h, lines, pal='green', size=16, weight=600, fill=None,
            sub=None, subsize=13, r=10, sw=2, dash=None, color=None, shadow=True):
        dark, light, mid = PAL[pal]
        self.rect(x, y, w, h, fill or light, mid, r=r, sw=sw, dash=dash, shadow=shadow)
        if sub:
            if isinstance(lines, str):
                lines = [lines]
            if isinstance(sub, str):
                sub = [sub]
            th = len(lines) * size * 1.25 + len(sub) * subsize * 1.3 + 4
            ty = y + h / 2 - th / 2 + len(lines) * size * 1.25 / 2
            self.text(x + w / 2, ty, lines, size, weight, color or '#111827')
            self.text(x + w / 2, ty + len(lines) * size * 1.25 / 2 + 4 + len(sub) * subsize * 1.3 / 2,
                      sub, subsize, 400, '#374151', lh=1.3)
        else:
            self.text(x + w / 2, y + h / 2, lines, size, weight, color or '#111827')
        return (x, y, w, h)

    def panel(self, x, y, w, h, title, pal='green', size=24, hh=46):
        dark, light, mid = PAL[pal]
        self.add(f'<rect x="{x + 3}" y="{y + 4}" width="{w}" height="{h}" rx="16" fill="#000" opacity="0.06"/>')
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="#ffffff" '
                 f'stroke="{dark}" stroke-width="3"/>')
        self.add(f'<path d="M{x},{y + 16} a16,16 0 0 1 16,-16 h{w - 32} a16,16 0 0 1 16,16 '
                 f'v{hh - 16} h{-w} z" fill="{dark}"/>')
        self.text(x + w / 2, y + hh / 2, title, size, 700, '#ffffff')

    def banner(self, x, y, w, title, pal='green', size=28, hh=50):
        dark, light, mid = PAL[pal]
        self.add(f'<path d="M{x},{y + 14} a14,14 0 0 1 14,-14 h{w - 14} l-24,{hh} h{-(w - 24)} z" '
                 f'fill="{dark}"/>')
        self.add(f'<path d="M{x + w + 4},{y} h18 l-24,{hh} h-18 z" fill="{mid}" opacity="0.55"/>')
        self.text(x + 24, y + hh / 2, title, size, 700, '#ffffff', anchor='start')

    def arrow(self, pts, color='#2e9b78', sw=3, head=True, dash=None, label=None,
              lpos=None, lsize=14, lcolor=None):
        mid = 'arr_' + color.strip('#')
        if head and mid not in getattr(self, '_markers', set()):
            self._markers = getattr(self, '_markers', set()) | {mid}
            self.add(f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                     f'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
                     f'<path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker></defs>')
        d = 'M' + ' L'.join(f'{px},{py}' for px, py in pts)
        ds = f' stroke-dasharray="{dash}"' if dash else ''
        mk = f' marker-end="url(#{mid})"' if head else ''
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
                 f'stroke-linejoin="round"{ds}{mk}/>')
        if label:
            lx, ly = lpos
            self.text(lx, ly, label, lsize, 600, lcolor or color)

    def op(self, x, y, sym, color='#2e9b78', r=11, fill='#ffffff'):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="2"/>')
        self.text(x, y - 1, sym, r * 1.45, 700, color)

    def line(self, x1, y1, x2, y2, color, sw=2):
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"/>')

    def check(self, x, y, text, color='#0f7a5a', size=17):
        self.add(f'<rect x="{x}" y="{y - 13}" width="26" height="26" rx="5" fill="#fff" '
                 f'stroke="{color}" stroke-width="2.5"/>')
        self.add(f'<path d="M{x + 6},{y} l5,6 l10,-12" fill="none" stroke="{color}" '
                 f'stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>')
        self.text(x + 38, y, text, size, 500, '#111827', anchor='start')

    def table(self, x, y, rows, w1, w2, rh, pal='green', size=17):
        dark, light, mid = PAL[pal]
        h = rh * len(rows)
        self.add(f'<rect x="{x}" y="{y}" width="{w1 + w2}" height="{h}" rx="8" fill="#fff" '
                 f'stroke="{mid}" stroke-width="2"/>')
        self.add(f'<rect x="{x}" y="{y}" width="{w1}" height="{h}" rx="8" fill="{light}"/>')
        for i, (k, v) in enumerate(rows):
            yy = y + i * rh
            if i:
                self.line(x, yy, x + w1 + w2, yy, mid, 1.5)
            self.text(x + 14, yy + rh / 2, k, size, 700, '#111827', anchor='start')
            self.text(x + w1 + 14, yy + rh / 2, v, size, 500, '#111827', anchor='start')
        self.line(x + w1, y, x + w1, y + h, mid, 1.5)

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}"><rect width="100%" height="100%" fill="#ffffff"/>'
                + ''.join(self.items) + '</svg>')

    def save(self, path, scale=2.5):
        import cairosvg
        s = self.svg()
        open(path + '.svg', 'w').write(s)
        cairosvg.svg2png(bytestring=s.encode(), write_to=path + '.png', scale=scale)
