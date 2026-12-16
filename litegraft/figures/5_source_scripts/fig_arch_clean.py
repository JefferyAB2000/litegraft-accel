"""Clean panel (a): LiteGRAFT v3.3.4 overall hardware architecture.

Usage: python3 fig_arch_clean.py <out_dir>
lg_accel_top: command loop reads 4 beats per command over gprm, dispatches
CONV / CORR / RESIZE / DISP / UPS; load_conv_params fills the on-chip weight
buffers; conv_engine is a DATAFLOW of rd_input -> dw_stage -> pw_stage ->
ep_stage -> wr_output with stream FIFOs and line buffers; activations stay in
DDR. Ports: m_axi gprm, gin, ga, gb, gout + s_axilite control.
123 commands per 224x784 frame (110 CONV, 3 CORR, 6 RESIZE, 3 DISP, 1 UPS).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cleankit import Clean, BLUE, LAV, MINT, GREEN, CREAM, PANEL, NAVY  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
c = Clean(1100, 716)
c.banner('LiteGRAFT V3.3.4 – Overall Hardware Architecture')

# host column
c.rect(16, 92, 150, 590, PANEL)
c.text(91, 132, ['Host CPU', '(ARM, PS)'], 19)
c.box(28, 182, 126, 140, ['Builds', 'command', 'program', '(123 cmds)'], CREAM, 16)
c.box(28, 344, 126, 140, ['Writes', 'INT8 weights', '+ L / R', 'images', 'to DDR'], BLUE, 15)
c.box(28, 506, 126, 140, ['Starts core,', 'reads status', '(n_cmd,', 'done)'], BLUE, 15)

# accelerator
c.rect(214, 92, 668, 590, MINT)
c.text(548, 118, 'LiteGRAFT Accelerator (lg_accel_top, PL)', 20)
c.box(232, 146, 180, 78, ['Command Fetch', '& Decode'], LAV, 17)
c.box(432, 146, 210, 78, ['Opcode Dispatch'], LAV, 17)
c.text(537, 204, 'CONV | CORR | RESIZE | DISP | UPS', 11, weight=700)
c.box(662, 146, 200, 78, ['Param Loader', '→ Weight Buffers', '(BRAM)'], CREAM, 15)
c.path([(412, 185), (432, 185)])
c.path([(642, 185), (662, 185)])

# shared conv engine
c.rect(232, 250, 630, 210, ('#d9efe9', '#1e7f74'))
c.text(547, 274, 'Shared Convolution Engine (HLS DATAFLOW, II = 1)', 18)
eng = [('Read', ['≤ 5 inputs', '(concat)']), ('Depthwise', ['3×3 / 7×7', '/ 1×1']),
       ('Pointwise', ['1×1', '16 in × 32 out']), ('Epilogue', ['requant, add,', 'act., GRU']),
       ('Write', ['burst', 'per row'])]
x = 244
ws = [96, 118, 130, 118, 96]
for i, ((t, sub), w) in enumerate(zip(eng, ws)):
    kind = GREEN if t in ('Depthwise', 'Pointwise', 'Epilogue') else BLUE
    c.rect(x, 296, w, 104, kind)
    c.text(x + w / 2, 322, t, 16)
    c.text(x + w / 2, 366, sub, 13)
    if i < len(eng) - 1:
        c.path([(x + w, 348), (x + w + 12, 348)], sw=2)
    x += w + 12
c.text(547, 432, 'line buffers + stream FIFOs on chip; weights from the weight buffers', 13,
       weight=400, italic=True)
c.path([(547, 224), (547, 250)])
c.path([(762, 224), (762, 250)], dash='6 4')

# auxiliary units
c.path([(452, 224), (452, 238), (224, 238), (224, 500), (777, 500)], arrow=False)
c.text(300, 490, 'dispatch', 13, weight=400, italic=True)
units = [('Correlation', ['(CORR)', 'dot products,', 'pyramid +', 'interpolation']),
         ('Resize', ['bilinear', '(align_corners)']),
         ('Disparity', ['Update', 'd += Δ (Q8)']),
         ('Convex', ['Upsampler', '4×, learned', '(UPS)'])]
for i, (t, sub) in enumerate(units):
    ux = 236 + i * 157
    c.path([(ux + 70, 500), (ux + 70, 524)])
    c.rect(ux, 524, 140, 142, BLUE)
    c.text(ux + 70, 550, t, 17)
    c.text(ux + 70, 608, sub, 13)

# DDR column
c.rect(930, 92, 154, 590, PANEL)
c.text(1007, 132, ['External', 'Memory (DDR)'], 18)
c.box(942, 182, 130, 140, ['Command', 'program +', 'INT8 weights'], BLUE, 15)
c.box(942, 344, 130, 140, ['Activations,', 'features,', 'GRU states'], BLUE, 15)
c.box(942, 506, 130, 140, ['Disparity', '(Q8) +', 'full-res', 'output (Q4)'], BLUE, 15)

# links
c.path([(166, 385), (214, 385)], both=True)
c.text(190, 346, 'AXI-', 12)
c.text(190, 360, 'Lite', 12)
c.path([(882, 385), (930, 385)], both=True)
c.text(906, 346, 'AXI4', 12)
c.text(906, 360, '× 5', 12)
c.text(550, 700, 'AXI4 ports: gprm (program, weights), gin, ga, gb (reads), gout (writes); '
       'all units share them.', 12, weight=400, italic=True)

c.save(os.path.join(OUT, 'litegraft_v334_arch_clean'))
print('ok')
