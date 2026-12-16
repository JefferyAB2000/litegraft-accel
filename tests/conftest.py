import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope='session')
def cpp_tools(tmp_path_factory):
    """Build the C++ reference runner and the HLS C-sim testbench with g++.
    Needs AP_INCLUDE = directory with ap_int.h
    (git clone https://github.com/Xilinx/HLS_arbitrary_Precision_Types)."""
    inc = os.environ.get('AP_INCLUDE')
    if not inc or not shutil.which('g++'):
        pytest.skip('set AP_INCLUDE (ap_int.h) and install g++ to run the C++ checks')
    d = tmp_path_factory.mktemp('cpp')
    hls = os.path.join(ROOT, 'hls')
    cxx = ['g++', '-O2', '-std=c++11', '-w', f'-I{inc}', f'-I{hls}/tb/host_shim']
    tools = {}
    for name, srcs in (('ref_only', ['tb/ref_only.cpp', 'tb/ref_model.cpp']),
                       ('tb_full', ['tb/tb_full.cpp', 'tb/ref_model.cpp', 'src/lg_accel.cpp'])):
        out = str(d / name)
        subprocess.run(cxx + [os.path.join(hls, s) for s in srcs] + ['-o', out], check=True)
        tools[name] = out
    return tools
