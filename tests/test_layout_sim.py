import subprocess

import numpy as np
import pytest

from lgaccel import Program, layout, sim
from lgaccel.models import litegraft_schedule as S


@pytest.mark.parametrize('C,H,W,p4', [(3, 5, 7, False), (40, 4, 12, False), (8, 3, 16, True), (5, 2, 8, True)])
def test_pack_unpack_roundtrip(C, H, W, p4):
    x = np.random.default_rng(0).integers(-127, 128, size=(C, H, W)).astype(np.int8)
    b = layout.pack(x, p4)
    assert b.size == layout.beats(H, W, C, p4) * 32
    assert np.array_equal(layout.unpack(b, C, H, W, p4), x)


@pytest.mark.parametrize('pack4', [True, False])
def test_numpy_sim_matches_cpp_reference(cpp_tools, tmp_path, pack4):
    """Whole LiteGRAFT program (CONV, CORR, RESIZE, DISP, UPS): NumPy == C++."""
    P = Program(seed=1)
    S.build(32, 96, 3, P, pack4=pack4)
    P.write(str(tmp_path), S.init_inputs(1))
    subprocess.run([cpp_tools['ref_only'], str(tmp_path)], check=True, capture_output=True)
    ar = np.fromfile(tmp_path / 'arena_init.bin', np.uint8)
    sim.run(np.fromfile(tmp_path / 'prm.bin', np.uint8), ar)
    assert np.array_equal(ar, np.fromfile(tmp_path / 'arena_out.bin', np.uint8))
