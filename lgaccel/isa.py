"""Instruction set of lg_accel (must match hls/src/lg_accel.h).

A program is a list of 32-word (128-byte, 4-beat) commands, END-terminated,
followed by the parameter blob. See docs/ISA.md for the full description.
"""
OP_END, OP_CONV, OP_CORR, OP_RESIZE, OP_DISP, OP_UPS = 0, 1, 2, 3, 4, 5
OP_NAMES = {OP_END: 'END', OP_CONV: 'CONV', OP_CORR: 'CORR', OP_RESIZE: 'RESIZE',
            OP_DISP: 'DISP', OP_UPS: 'UPS'}

ACT_NONE, ACT_RELU, ACT_HSIG, ACT_HTANH = 0, 1, 2, 3
ACT_NAMES = {ACT_NONE: 'none', ACT_RELU: 'relu', ACT_HSIG: 'hsig', ACT_HTANH: 'htanh'}
GRU_NONE, GRU_R, GRU_Q = 0, 1, 2

F_RELU_PRE = 1 << 0
F_AUX_ADD = 1 << 1
F_ACT_SHIFT = 2
F_GRU_SHIFT = 4
F_P4I = 1 << 6
F_P4O = 1 << 7

SHIFTS = (24, 16, 8)   # DW / epilogue shifts are a hard-wired 3-way mux

# command word index
C = dict(OP=0, H=1, W=2, K=3, STRIDE=4, CGI=5, NSRC=6, SRC0=7, SRCCG0=12, CO=17,
         DST=18, AUXA=19, AUXB=20, FLAGS=21, DWSHIFT=22, EPSHIFT=23, AUXMULT=24,
         PRM=25, X0=26, X1=27, X2=28, X3=29, X4=30, X5=31)


def encode(words: dict, n_words: int = 32) -> list:
    """dict(name -> int or list) -> list of n_words int32."""
    w = [0] * n_words
    for k, v in words.items():
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                w[C[k] + i] = int(x)
        else:
            w[C[k]] = int(v)
    return w


def decode(w) -> dict:
    """list of 32 ints -> readable dict (for manifests and debugging)."""
    d = {k: int(w[i]) for k, i in C.items() if k not in ('SRC0', 'SRCCG0')}
    n = max(1, int(w[C['NSRC']]))
    d['SRC'] = [int(w[C['SRC0'] + i]) for i in range(n)]
    d['SRCCG'] = [int(w[C['SRCCG0'] + i]) for i in range(n)]
    d['OP'] = OP_NAMES.get(d['OP'], d['OP'])
    return d
