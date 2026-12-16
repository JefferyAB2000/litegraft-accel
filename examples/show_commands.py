"""Show, step by step, how a PyTorch block becomes lg_accel commands.

    python examples/show_commands.py

Compiles one LiteGRAFT ResidualBlock (16 -> 32 channels, stride 2, with the
1x1 downsample shortcut) and prints the FX graph, the fused engine ops, every
command word, the raw 128-byte command, the parameter blob layout and the
cycle model of each command.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lgaccel import isa  # noqa: E402
from lgaccel.compiler import _Lowering, compile_module, trace  # noqa: E402
from lgaccel.models.litegraft import ResidualBlock  # noqa: E402

torch.manual_seed(0)
block = ResidualBlock(16, 32, norm_fn='batch', stride=2).eval()
x = torch.randn(1, 16, 16, 48)

print('=== 1. FX graph (what torch.fx sees) ===')
gm = trace(block, (x,))
for n in gm.graph.nodes:
    if n.op in ('call_module', 'call_function', 'call_method'):
        shape = tuple(n.meta['tensor_meta'].shape) if 'tensor_meta' in n.meta else ''
        print(f'  {n.name:28s} {str(n.target):28s} {shape}')

print('\n=== 2. Fused engine ops (lowering) ===')
lw = _Lowering(gm, cm_hw := __import__('lgaccel').DEFAULT, True).run()
for op in lw.ops:
    print(f'  {op.name:22s} k={op.k} s={op.stride} reads={[lw.prod[s].name if s in lw.prod else s.name for s in op.srcs]} '
          f'act={op.act} relu_pre={op.relu_pre} aux={lw.prod[op.aux].name if op.aux is not None else None}'
          f'\n  {"":22s} fused modules: {op.modules}')

print('\n=== 3. Compiled program ===')
cm = compile_module(block, (x,))
P = cm.program
for t in P.tensors.values():
    print(f'  tensor {t.name:24s} {t.ch:3d}x{t.h}x{t.w:<3d} base={t.base:5d} beats={t.beats:5d} scale={t.scale:.5f}')
print()
for i, (name, w, e) in enumerate(zip(P.names, P.cmds, P.est)):
    d = isa.decode(w)
    fl = d['FLAGS']
    flags = [f for f, b in (('RELU_PRE', isa.F_RELU_PRE), ('AUX_ADD', isa.F_AUX_ADD),
                            ('P4I', isa.F_P4I), ('P4O', isa.F_P4O)) if fl & b]
    flags.append('act=' + isa.ACT_NAMES[(fl >> isa.F_ACT_SHIFT) & 3])
    print(f'  cmd {i}: {name}')
    print(f'    OP={d["OP"]} H={d["H"]} W={d["W"]} K={d["K"]} STRIDE={d["STRIDE"]} CGI={d["CGI"]} '
          f'NSRC={d["NSRC"]} SRC={d["SRC"]} SRCCG={d["SRCCG"]} CO={d["CO"]} DST={d["DST"]}')
    print(f'    AUXA={d["AUXA"]} FLAGS={fl} ({", ".join(flags)}) DWSHIFT={d["DWSHIFT"]} '
          f'EPSHIFT={d["EPSHIFT"]} AUXMULT={d["AUXMULT"]} PRM={d["PRM"]} (+header)')
    print(f'    cycle model: dw/load={e["dw"]} pw={e["pw"]} epilogue={e["ep"]} params={e["param_beats"]} '
          f'-> {e["cycles"]} cycles ({e["bound"]}-bound), DDR {e["ddr_bytes"]} B')

blob = P.blob()
print('\n=== 4. prm.bin: command 2 as raw bytes (32 x int32, little endian) ===')
raw = blob[2 * 128:3 * 128]
for r in range(4):
    print('  beat %d: ' % r + ' '.join(f'{v:6d}' for v in raw[r * 32:(r + 1) * 32].view('<i4')))

d2 = isa.decode(P.cmds[2])
cgi, co = d2['CGI'], d2['CO']
print(f'\n=== 5. Parameter blob of command 2 (k={d2["K"]}, CGI={cgi}, CO={co}) ===')
hw = P.hw
cop = -(-co // hw.pw_ol)
parts = [('DW weights 9 taps x 16 lanes', cgi * 5), ('DW multiplier int16 x16', cgi),
         ('DW bias int32 x16', 2 * cgi), (f'PW weights {cop}x{cgi} words of {hw.pw_ol}x16', cop * cgi * hw.pw_wb),
         ('EPI multiplier int16 x16 per group', -(-co // 16)), ('EPI bias int32 x16 per group', 2 * -(-co // 16))]
off = int(raw.view('<i4')[isa.C['PRM']])
for nm, nb in parts:
    print(f'  beats {off:5d}..{off + nb - 1:5d}  {nm}')
    off += nb

print('\n=== 6. Run it ===')
y = cm.run(x)
with torch.no_grad():
    ref = block(x)
print(f'  INT8 engine model vs float PyTorch: rel. L2 error {float((y - ref).norm() / ref.norm()):.4f}')
print(f'  total {P.estimate()["cycles"]} cycles')
