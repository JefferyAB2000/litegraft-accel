"""PyTorch -> engine compiler."""
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from conftest import ROOT  # noqa: E402
from lgaccel import Program, isa, sim  # noqa: E402
from lgaccel.compiler import UnsupportedError, compile_module, coverage  # noqa: E402
from lgaccel.models import litegraft_schedule as S  # noqa: E402
from lgaccel.models.litegraft import BasicEncoder, MultiBasicEncoder  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, 'examples'))
from mobile_unet import MobileUNet, randomize_bn  # noqa: E402


def _structure(P, keep=lambda n: True, rename=lambda n: n):
    """Commands as (name, geometry, flags, producers of the inputs): addresses
    and weights removed, so two programs can be compared."""
    prod, rows = {}, []
    for n, w in zip(P.names, P.cmds):
        if not keep(n):
            continue
        d = isa.decode(w)
        srcs = tuple(prod.get(b, 'IN') for b in d['SRC'])
        aux = prod.get(d['AUXA'], 'IN') if d['FLAGS'] & isa.F_AUX_ADD else None
        r = rename(n)
        prod[d['DST']] = r
        rows.append((r, d['K'], d['STRIDE'], d['H'], d['W'], d['CGI'], tuple(d['SRCCG']), d['CO'],
                     d['FLAGS'], srcs, aux))
    return rows


@pytest.mark.parametrize('pack4', [False, True])
def test_matching_encoder_equals_hand_schedule(pack4):
    """BasicEncoder compiled from PyTorch == the hand-written fnet commands."""
    P = Program(seed=1)
    S.build(32, 96, 3, P, pack4=pack4)
    hand = _structure(P, lambda n: n.startswith('fnet_L'),
                      lambda n: n.replace('fnet_L.', '').replace('.downsample', '.downsample.0'))
    cm = compile_module(BasicEncoder(norm_fn='batch', downsample=2), (torch.randn(1, 3, 32, 96),),
                        pack4=pack4)
    assert _structure(cm.program) == hand


def test_context_encoder_geometry_equals_hand_schedule():
    P = Program(seed=1)
    S.build(32, 96, 3, P, pack4=False)
    hand = {r[0]: r[1:8] for r in _structure(P, lambda n: n.startswith('cnet'),
                                              lambda n: n.replace('cnet.', '').replace('.downsample', '.downsample.0'))}
    net = MultiBasicEncoder([[40, 40, 40], [40, 40, 40]], norm_fn='batch', downsample=2)
    cm = compile_module(net, (torch.randn(1, 3, 32, 96),), pack4=False)
    comp = {r[0]: r[1:8] for r in _structure(cm.program)}
    assert comp == hand      # flags differ only by the tanh/relu the full model adds outside


def _accuracy(net, x, calib, **kw):
    cm = compile_module(net, (x,), calib_inputs=calib, **kw)
    with torch.no_grad():
        ref = net(x)
    y = cm.run(x)
    return cm, float((y - ref).norm() / ref.norm())


def test_encoder_int8_accuracy():
    torch.manual_seed(0)
    net = randomize_bn(BasicEncoder(norm_fn='batch', downsample=2)).eval()
    x = torch.randn(1, 3, 32, 96)
    _, err = _accuracy(net, x, [(torch.randn(1, 3, 32, 96),) for _ in range(4)] + [(x,)])
    assert err < 0.05


def test_mobile_unet_compiles_and_is_accurate():
    torch.manual_seed(0)
    net = randomize_bn(MobileUNet()).eval()
    x = torch.randn(1, 3, 64, 192)
    cm, err = _accuracy(net, x, [(torch.randn(1, 3, 64, 192),) for _ in range(8)])
    assert err < 0.04
    names = cm.program.names
    assert 'wide.0.p0' in names and 'wide.0.p1' in names        # 192 ch tiled in 2 commands
    assert any(isa.decode(w)['OP'] == 'RESIZE' for w in cm.program.cmds)


def test_compiled_programs_pass_hls_csim(cpp_tools, tmp_path):
    """The real HLS C++ (lg_accel_top) runs compiled programs bit-exact."""
    torch.manual_seed(0)
    for i, (net, shape) in enumerate([(BasicEncoder(norm_fn='batch', downsample=2), (1, 3, 32, 96)),
                                      (randomize_bn(MobileUNet()), (1, 3, 32, 64))]):
        x = torch.randn(*shape)
        cm = compile_module(net.eval(), (x,))
        d = tmp_path / str(i)
        cm.write(str(d), x)
        out = subprocess.run([cpp_tools['tb_full'], str(d)], capture_output=True, text=True).stdout
        assert 'PASS' in out, out
        ar = cm.arena(x)
        sim.run(cm.program.blob(), ar)
        subprocess.run([cpp_tools['ref_only'], str(d)], check=True, capture_output=True)
        assert np.array_equal(ar, np.fromfile(d / 'arena_out.bin', np.uint8))


def test_dense_conv_is_reported():
    net = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
    with pytest.raises(UnsupportedError, match='dense 3x3'):
        compile_module(net, (torch.randn(1, 16, 8, 8),))
    cov = coverage(net, (torch.randn(1, 16, 8, 8),))
    assert cov['macs']['mapped'] == 0 and len(cov['issues']) == 1


def test_resnet18_coverage():
    tv = pytest.importorskip('torchvision')
    cov = coverage(tv.models.resnet18(), (torch.randn(1, 3, 224, 224),))
    reasons = {i.reason.split(' (')[0] for i in cov['issues']}
    assert 'dense 3x3 convolution' in reasons and 'max pooling' in reasons
