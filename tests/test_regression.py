"""The library back end reproduces the original v3.3.5 generator byte for byte."""
import filecmp
import importlib.util
import os

import pytest

from conftest import ROOT
from lgaccel import Program
from lgaccel.models import litegraft_schedule as S

ORIG = os.path.join(ROOT, 'litegraft', 'hls_versions', 'v3.3.5', 'hls_v335', 'tools', 'lg_program.py')


def _orig():
    spec = importlib.util.spec_from_file_location('lg_program_v335', ORIG)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize('h,w,pack4,ups', [(32, 96, True, True), (32, 96, False, True),
                                           (64, 208, True, False), (224, 784, True, True)])
def test_litegraft_program_identical(tmp_path, h, w, pack4, ups):
    O = _orig()
    a = O.Program(1)
    O.build(h, w, 3, a, upsample=ups, pack4=pack4)
    a.write(str(tmp_path / 'a'), O.init_inputs(1))
    b = Program(seed=1)
    S.build(h, w, 3, b, upsample=ups, pack4=pack4)
    b.write(str(tmp_path / 'b'), S.init_inputs(1))
    for f in ('prm.bin', 'arena_init.bin'):
        assert filecmp.cmp(tmp_path / 'a' / f, tmp_path / 'b' / f, shallow=False), f
    assert sum(e['cycles'] for e in a.est) == b.estimate()['cycles']
