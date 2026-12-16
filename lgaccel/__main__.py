"""Command line: python -m lgaccel <command> ...

  litegraft   generate the hand-written LiteGRAFT program (prm.bin, arena_init.bin,
              manifest.json) and print the cycle estimate (was tools/lg_program.py)
  coverage    show which layers of a torchvision model map onto the engine
"""
import argparse
import sys


def _litegraft(a):
    from .hw import HwConfig, V3_3_4, V3_3_5
    from .program import Program
    from .models import litegraft_schedule as S
    hw = (V3_3_4 if a.pw32 else V3_3_5).with_(clock_mhz=a.clock_mhz)
    P = Program(hw, seed=a.seed)
    S.build(a.height, a.width, a.iters, P, upsample=not a.no_upsample, pack4=not a.no_pack4)
    P.write(a.out, S.init_inputs(a.seed))
    P.write_manifest(a.out)
    print(P.summary(top=a.top))


def _coverage(a):
    import torch
    import torchvision
    from .compiler import coverage, format_coverage
    m = getattr(torchvision.models, a.model)()
    print(format_coverage(coverage(m, (torch.randn(1, 3, a.size, a.size),))))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m lgaccel')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('litegraft', help='LiteGRAFT stereo program + estimate')
    p.add_argument('--height', type=int, default=224)
    p.add_argument('--width', type=int, default=784)
    p.add_argument('--iters', type=int, default=3)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--clock-mhz', type=float, default=200.0)
    p.add_argument('--out', default='generated')
    p.add_argument('--no-upsample', action='store_true', help='v3.2 program (no mask head / UPS)')
    p.add_argument('--no-pack4', action='store_true', help='v3.3.4 layout (no 4-pixel packing)')
    p.add_argument('--pw32', action='store_true', help='v3.3.4 engine (PW 16x32)')
    p.add_argument('--top', type=int, default=30, help='commands to list')
    p.set_defaults(fn=_litegraft)
    p = sub.add_parser('coverage', help='engine coverage of a torchvision model')
    p.add_argument('model', help='e.g. resnet18, mobilenet_v2')
    p.add_argument('--size', type=int, default=224)
    p.set_defaults(fn=_coverage)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
