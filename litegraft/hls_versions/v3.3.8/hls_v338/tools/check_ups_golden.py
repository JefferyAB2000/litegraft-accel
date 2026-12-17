import os
import sys, subprocess, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from lgq_ups.ups_int import ups_int, exp_table
import os; d = 'ups_golden_tmp'; os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(5)
tot = 0
for H, W, sc in ((56, 196, 0.25 * 9.3 / 127), (7, 23, 0.05), (56, 196, 0.0)):
    dq = rng.integers(-3000, 196 * 256, (H, W)).astype(np.int32)
    dq[0, 0] = 2**31 - 5; dq[1, 1] = -(2**31 - 5)
    mk = rng.integers(-128, 128, (144, H, W)).astype(np.int8)
    if sc == 0.0: mk[:] = 0
    ex = exp_table(sc, 16).astype(np.int32)
    dq.tofile(d + '/d_q8.bin'); mk.tofile(d + '/mask.bin'); ex.tofile(d + '/exp.bin')
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hls', 'build', 'tb_ups_golden')
    subprocess.run([exe, d, str(H), str(W)], check=True)
    g = ups_int(dq[None], mk[None], sc, 16)[0, 0]
    h = np.fromfile(d + '/hls_out.bin', np.int16).reshape(4 * H, 4 * W)
    r = np.fromfile(d + '/ref_out.bin', np.int16).reshape(4 * H, 4 * W)
    print(H, W, 'hls==golden', np.array_equal(h, g), 'ref==golden', np.array_equal(r, g),
          'mismatch', int((h != g).sum()), 'range', int(g.min()), int(g.max()))
    tot += int((h != g).sum()) + int((r != g).sum())
print('UPS golden:', 'PASS' if tot == 0 else 'FAIL (%d mismatches)' % tot)
sys.exit(1 if tot else 0)
