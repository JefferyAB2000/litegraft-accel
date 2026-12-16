"""Flat, IEEE-paper style SVG kit (serif text, flat fills, thin black arrows)."""
from xml.sax.saxutils import escape

FONT = "'Times New Roman', 'Liberation Serif', Times, serif"
C = dict(
    bram='#d3ecc8',     # soft green: memories / DDR
    fifo='#d4eaf7',     # pale sky: FIFOs, stream buffers
    comp='#e1d6f5',     # lavender: compute
    buf='#fbe6ad',      # cream yellow: on-chip buffers
    io='#e3e8f1',       # light slate: I/O, AXI
    ctrl='#d3dffa',     # soft blue: control
    lgreen='#edf6e6',   # very pale green: small registers
    outer='#eaf6f3',    # mint panel
    inner='#f2f4fc',    # very pale blue panel
    white='#ffffff',
    accent='#c0504d',   # markers
)


class Paper:
    def __init__(self, w, h):
        self.w, self.h, self.items, self.markers = w, h, [], set()

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, lines, size=20, color='#000', anchor='middle', weight=400,
             italic=False, lh=1.18, rotate=None):
        if isinstance(lines, str):
            lines = [lines]
        y0 = y - (len(lines) - 1) * size * lh / 2 + size * 0.34
        st = ' font-style="italic"' if italic else ''
        for i, ln in enumerate(lines):
            yy = y0 + i * size * lh
            rt = f' transform="rotate({rotate} {x} {yy - size * 0.34})"' if rotate else ''
            self.add(f'<text x="{x}" y="{yy:.1f}" font-family="{FONT}" font-size="{size}" '
                     f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{st}{rt}>'
                     f'{escape(ln)}</text>')

    def rect(self, x, y, w, h, fill, stroke='#333a45', sw=1.6, dash=None, r=8):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def box(self, x, y, w, h, lines, kind='comp', size=20, color=None, sub=None, subsize=15,
            dash=None, sw=1.6, rotate=None):
        self.rect(x, y, w, h, C.get(kind, kind), dash=dash, sw=sw)
        tc = color or '#1b1b1b'
        if isinstance(lines, str):
            lines = [lines]
        if sub:
            if isinstance(sub, str):
                sub = [sub]
            th = len(lines) * size * 1.18 + len(sub) * subsize * 1.2 + 4
            ty = y + h / 2 - th / 2 + len(lines) * size * 1.18 / 2
            self.text(x + w / 2, ty, lines, size, tc)
            self.text(x + w / 2, ty + len(lines) * size * 1.18 / 2 + 4 + len(sub) * subsize * 1.2 / 2,
                      sub, subsize, tc, lh=1.2)
        else:
            self.text(x + w / 2, y + h / 2, lines, size, tc, rotate=rotate)
        return x, y, w, h

    def _marker(self, color, kind='tri'):
        mid = f'm_{kind}_{color.strip("#")}'
        if mid not in self.markers:
            self.markers.add(mid)
            self.add(f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" '
                     f'markerWidth="7" markerHeight="7" orient="auto-start-reverse" '
                     f'markerUnits="userSpaceOnUse">'
                     f'<path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker></defs>')
        return mid

    def arrow(self, pts, color='#000', sw=1.6, both=False, dash=None, head=True):
        mid = self._marker(color)
        d = 'M' + ' L'.join(f'{x},{y}' for x, y in pts)
        ds = f' stroke-dasharray="{dash}"' if dash else ''
        me = f' marker-end="url(#{mid})"' if head else ''
        ms = f' marker-start="url(#{mid})"' if both else ''
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
                 f'stroke-linejoin="miter"{ds}{me}{ms}/>')

    def fat(self, x1, y1, x2, y2, t=16, head=26, both=True):
        """hollow block arrow (horizontal or vertical) like the reference figure."""
        import math
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -uy, ux
        h = t / 2
        hw = t
        pts = []
        def P(a, b):
            return (x1 + ux * a + nx * b, y1 + uy * a + ny * b)
        if both:
            seq = [(0, 0), (head, hw), (head, h), (L - head, h), (L - head, hw), (L, 0),
                   (L - head, -hw), (L - head, -h), (head, -h), (head, -hw)]
        else:
            seq = [(0, h), (L - head, h), (L - head, hw), (L, 0), (L - head, -hw), (L - head, -h),
                   (0, -h)]
        pts = [P(a, b) for a, b in seq]
        d = 'M' + ' L'.join(f'{x:.1f},{y:.1f}' for x, y in pts) + ' Z'
        self.add(f'<path d="{d}" fill="#ffffff" stroke="#000" stroke-width="1.6"/>')

    def op(self, x, y, sym, r=15, fill=None):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill or C["comp"]}" stroke="#000" '
                 f'stroke-width="1.6"/>')
        self.text(x, y - 1, sym, r * 1.35)

    def line(self, x1, y1, x2, y2, color='#000', sw=1.6, dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                 f'stroke-width="{sw}"{ds}/>')

    def dot(self, x, y, r=3.2):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#000"/>')

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}"><rect width="100%" height="100%" fill="#fff"/>'
                + ''.join(self.items) + '</svg>')

    def save(self, path, scale=2.5):
        import cairosvg
        s = self.svg()
        open(path + '.svg', 'w').write(s)
        cairosvg.svg2png(bytestring=s.encode(), write_to=path + '.png', scale=scale)
