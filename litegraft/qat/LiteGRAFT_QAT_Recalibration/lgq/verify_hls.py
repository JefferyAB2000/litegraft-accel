#!/usr/bin/env python3
"""Check the PyTorch integer model against the v3.2 C++ reference AND the HLS
engine C-simulation, with trained weights, on one stereo pair.

1. builds the integer model from checkpoint + ranges at --height x --width
2. writes prm.bin / arena_init.bin with the trained INT8 parameters
3. compiles hls_v32/tb/tb_full.cpp (ref_model.cpp + lg_accel.cpp) with g++
   and runs it: tb_full itself requires HLS engine == ref model on every byte
4. compares every final arena tensor and the Q8 disparity with PyTorch

Needs the open-source ap_int headers (--ap-include), e.g.
  git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types
or $XILINX_HLS/include on a Vitis machine.
"""
import argparse
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lgq.common import load_model, load_pair  # noqa: E402
from lgq.intmodel import IntegerLiteGRAFT  # noqa: E402
from lgq import export_hls  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--ranges', required=True)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--samples', help='archive from export_pairs.py; first pair is used (else synthetic)')
    ap.add_argument('--height', type=int, default=32)
    ap.add_argument('--width', type=int, default=96)
    ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--ap-include', required=True)
    ap.add_argument('--out', default='lgq_verify_hls')
    ap.add_argument('--ref-only', action='store_true',
                    help='skip the (slow) HLS engine C-sim; use for 224x784')
    ap.add_argument('--model-module', default='core.graft_stereo_dw_pw_v2')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    model = load_model(a.checkpoint, a.cfg, a.model_module)
    ranges = json.loads(Path(a.ranges).read_text())
    q = IntegerLiteGRAFT(model, ranges, iters=a.iters, height=a.height, width=a.width)
    img1, img2, hint = load_pair(a.samples, a.height, a.width)
    with torch.no_grad():
        params = q.all_params()
        res = q.forward(img1, img2, hint, params=params, keep=True)
    P = export_hls.write(q, str(out), img1, img2, hint, params)

    src = HERE / 'hls_v32'
    exe = out / ('ref_only' if a.ref_only else 'tb_full')
    files = [src / 'tb/ref_only.cpp', src / 'tb/ref_model.cpp'] if a.ref_only else \
        [src / 'tb/tb_full.cpp', src / 'tb/ref_model.cpp', src / 'src/lg_accel.cpp']
    cmd = ['g++', '-O2', '-std=c++11', '-w', f'-I{a.ap_include}', f'-I{src}/tb/host_shim',
           *map(str, files), '-o', str(exe)]
    print('compiling:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    r = subprocess.run([str(exe), str(out)], capture_output=True, text=True)
    print(r.stdout.strip())
    hls_ok = r.returncode == 0 and 'PASS' in r.stdout
    if a.ref_only:
        hls_ok = 'not run (--ref-only)' if hls_ok else False

    arena = np.fromfile(out / 'arena_out.bin', np.uint8)
    bad = []
    for name, tens in res['tensors'].items():
        t = P.tensors[name]
        if name in ('left', 'right'):
            continue
        ref = export_hls.read_tensor(arena, t)
        mine = tens[0].detach().cpu().numpy().astype(np.int64)
        n = int((ref != mine).sum())
        if n:
            bad.append((name, n, ref.size))
    dref = export_hls.read_disp(arena, P.tensors['disparity_q8'])
    dmine = res['disp'][-1][0].cpu().numpy().astype(np.int64)
    nd = int((dref != dmine).sum())
    report = dict(size=[a.height, a.width], iters=a.iters, hls_engine_equals_ref=hls_ok,
                  tensors_checked=len(res['tensors']) - 2, tensor_mismatches=bad,
                  disparity_mismatches=nd, disparity_pixels=int(dref.size), **q.summary())
    (out / 'verify_report.json').write_text(json.dumps(report, indent=2))
    for b in bad:
        print('MISMATCH', *b)
    ok = bool(hls_ok) and not bad and nd == 0
    print(('PASS' if ok else 'FAIL') + f': PyTorch integer model vs C++ reference, {report["tensors_checked"]} tensors '
          f'+ Q8 disparity ({nd} disparity mismatches); HLS engine == reference: {hls_ok}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
