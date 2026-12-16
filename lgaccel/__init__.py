"""lgaccel: compile PyTorch modules to command programs for the lg_accel
shared DW/PW engine (LiteGRAFT FPGA accelerator)."""
from .hw import HwConfig, V3_3_4, V3_3_5, DEFAULT
from .program import ConvParams, Program, Tensor

__version__ = '0.1.0'


def compile_module(*args, **kw):
    """See :func:`lgaccel.compiler.compile_module` (imports torch lazily)."""
    from .compiler import compile_module as _c
    return _c(*args, **kw)
