"""Paper figure: overall architecture of the LiteGRAFT v3.3.4 accelerator.

Usage: python3 fig_paper_arch.py <out_dir>
From hls_v33/hls/src/lg_accel.cpp (lg_accel_top). 123 commands per 224x784 frame
(110 CONV, 3 CORR, 6 RESIZE, 3 DISP, 1 UPS) from tools/lg_program.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paperkit import Paper, C  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
p = Paper(1500, 860)

# ---------------------------------------------------------------- panels
p.rect(20, 20, 1150, 820, C['outer'])
p.text(595, 44, 'LiteGRAFT Stereo Accelerator (lg_accel_top, PL)', 24)
p.rect(38, 66, 1010, 756, C['inner'])
p.rect(1250, 20, 230, 820, C['outer'])
p.text(1365, 44, 'External (PS side)', 24)

# ---------------------------------------------------------------- control row
p.box(58, 86, 220, 70, ['Command Fetch', '& Decode'], 'ctrl')
p.box(318, 86, 190, 70, ['Opcode Dispatch'], 'ctrl', sub=['CONV | CORR | RESIZE', 'DISP | UPS'], size=20,
      subsize=14)
p.box(560, 86, 200, 70, ['Parameter', 'Loader'], 'io')
p.box(800, 86, 230, 70, ['Weight Buffers', '(DW / PW / Epilogue)'], 'buf', size=19)
p.arrow([(278, 121), (318, 121)])
p.arrow([(508, 121), (560, 121)])
p.arrow([(760, 121), (800, 121)])

# ---------------------------------------------------------------- conv engine
p.rect(58, 196, 470, 614, '#ffffff', dash='7 5', sw=1.4)
p.text(285, 216, 'Shared Separable-Conv Engine (DATAFLOW, II = 1)', 18)
chain = [('Input Read (<= 5 sources)', 'io'), ('Depthwise Conv 3x3 / 7x7 / 1x1', 'comp'),
         ('Buffer (DW FIFO)', 'buf'), ('Pointwise Conv 16 in x 32 out', 'comp'),
         ('Buffer (PW FIFO)', 'buf'),
         (['Output Quantisation + Residual', '+ Activation + GRU Blend'], 'comp'),
         ('Write (burst per row)', 'io')]
y = 236
ys = []
for t, k in chain:
    h = 74 if isinstance(t, list) else 56
    p.box(78, y, 300, h, t, k, size=19)
    ys.append((y, h))
    if len(ys) > 1:
        py, ph = ys[-2]
        p.arrow([(228, py + ph), (228, y)])
    y += h + 24
cy = [yy + hh / 2 for yy, hh in ys]
# weights / scale / bias from the on-chip buffers
p.arrow([(915, 156), (915, 172), (512, 172), (512, cy[1]), (378, cy[1])], dash='6 4')
p.arrow([(512, cy[1]), (512, cy[3]), (378, cy[3])], dash='6 4')
p.arrow([(512, cy[3]), (512, cy[5] - 14), (378, cy[5] - 14)], dash='6 4')
p.text(452, cy[2] - 10, ['weights,', 'scale, bias'], 15, italic=True)
p.box(400, 742, 100, 56, ['Aux A/B', 'Read'], 'io', size=16)
p.arrow([(450, 742), (450, cy[5] + 14), (378, cy[5] + 14)])
p.text(452, 724, '(residual, h, z)', 13, italic=True)
# dispatch to conv engine
p.arrow([(360, 156), (360, 196)])

# ---------------------------------------------------------------- aux units
p.line(470, 156, 470, 182)
p.line(470, 182, 548, 182)
p.line(548, 182, 548, 695)
units = [
    (226, ['Feature Row', 'Buffers (BRAM)'], ['Correlation Pyramid', 'Sampling (CORR)']),
    (374, ['Row Buffers', '(BRAM)'], ['Bilinear Resize', '(align_corners)']),
    (522, None, ['Disparity Update', 'd += delta << s']),
    (650, ['exp ROM +', 'Tap Buffers'], ['Convex 4x Upsampler', '(UPS)']),
]
for y, buf, comp in units:
    if buf:
        p.arrow([(548, y + 45), (580, y + 45)])
        p.box(580, y, 170, 90, buf, 'buf', size=19)
        p.arrow([(750, y + 45), (790, y + 45)])
        p.box(790, y, 240, 90, comp, 'comp', size=20)
    else:
        p.box(790, y, 240, 90, comp, 'comp', size=20)
        p.arrow([(548, y + 45), (790, y + 45)])

# ---------------------------------------------------------------- AXI ports
p.text(1109, 92, 'm_axi', 17, italic=True)
ports = [('gprm', 'program,', 'weights'), ('gin', 'activation', 'read'), ('ga', 'aux A /', 'disparity'),
         ('gb', 'aux B', 'read'), ('gout', 'activation', 'write')]
py = 112
pcy = []
for name, a, b in ports:
    p.box(1066, py, 88, 92, [name], 'io', sub=[a, b], size=19, subsize=13)
    pcy.append(py + 46)
    py += 112
p.box(1066, py + 8, 88, 82, ['s_axilite'], 'ctrl', sub=['n_cmd,', 'status'], size=17, subsize=13)
ctrl_y = py + 49
# engines to ports (shared bus)
p.line(1048, 140, 1048, 610, '#000', 1.2)
for yy in pcy:
    p.arrow([(1048, yy), (1066, yy)], both=True, sw=1.2)
p.text(1110, 792, ['all engines share', 'the 5 m_axi ports'], 13, italic=True)

# ---------------------------------------------------------------- external
p.box(1290, 112, 150, 520, ['DDR4'], 'bram', size=24,
      sub=['', 'program:', '123 cmds / frame', '+ INT8 weights', '', 'activations:',
           'pixel-major', '2 px x 16 ch', '256-bit beats', '', 'disparity Q8,', 'full-res out Q4'],
      subsize=14)
p.box(1290, 680, 150, 130, ['Processing', 'System', '(ARM A53)'], 'ctrl', size=20)
for yy in pcy:
    p.arrow([(1154, yy), (1290, yy)], both=True)
p.text(1218, pcy[0] - 14, 'AXI4', 16)
p.text(1218, pcy[2] - 14, 'AXI4 HP', 16)
p.text(1218, pcy[4] - 14, '256-bit', 16)
p.arrow([(1290, 745), (1222, 745), (1222, ctrl_y), (1154, ctrl_y)])
p.text(1218, ctrl_y + 50, 'AXI-Lite', 16)
p.arrow([(1365, 680), (1365, 632)], both=True)
p.text(1405, 656, 'DP', 15)

p.save(os.path.join(OUT, 'litegraft_v334_paper_architecture'))
print('ok')
