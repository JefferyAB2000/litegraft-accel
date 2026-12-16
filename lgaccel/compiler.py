"""PyTorch module -> lg_accel program compiler.

Pipeline
--------
1. **Trace** the module with ``torch.fx`` (Conv2d, BatchNorm2d, ReLU, ... are
   kept as leaf calls).
2. **Calibrate**: run the float module on calibration inputs and record the
   absolute maximum of every intermediate value (per-tensor INT8 scales).
3. **Lower / fuse** the graph into engine operations. One CONV command takes
   ``[DW kxk -> BN] -> PW 1x1 -> BN -> (ReLU) -> (+ residual) -> (ReLU)``;
   ``torch.cat`` feeding a convolution becomes a multi-source command, a
   bilinear ``F.interpolate(align_corners=True)`` becomes RESIZE, and a lone
   ``a + b`` becomes an identity CONV with an auxiliary add.
4. **Layout**: optionally choose the 4-pixel (P4) layout for thin tensors.
5. **Schedule and allocate**: commands are emitted depth-first (residual
   branch first, like the hand-written LiteGRAFT schedule) and every tensor
   gets a place in the DDR arena (optionally reusing dead tensors).
6. **Quantise and pack**: per-channel INT8 weights, INT16 multipliers, INT32
   biases and power-of-two shifts, exactly in the engine's integer contract.

Anything the engine cannot run is reported with the hardware feature it
would need (see :func:`coverage`).
"""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from . import isa, layout, sim
from .hw import DEFAULT, HwConfig
from .program import ConvParams, Program, Tensor, cdiv

LEAF_TYPES = (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.ReLU6, nn.Identity, nn.Dropout, nn.Dropout2d,
              nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.Linear, nn.GroupNorm,
              nn.InstanceNorm2d, nn.LayerNorm, nn.Sigmoid, nn.Tanh, nn.Hardtanh, nn.Hardsigmoid,
              nn.Upsample, nn.Flatten, nn.SiLU, nn.GELU)


class UnsupportedError(RuntimeError):
    pass


class _Tracer(fx.Tracer):
    def is_leaf_module(self, m, qualname):
        return isinstance(m, LEAF_TYPES) or super().is_leaf_module(m, qualname)


# ----------------------------------------------------------------- IR
@dataclass
class ConvOp:
    name: str
    srcs: list                       # fx nodes (values) concatenated along channels
    k: int = 1
    stride: int = 1
    dw_w: Optional[np.ndarray] = None   # (C, k*k) float
    dw_b: Optional[np.ndarray] = None   # (C,) float
    dw_node: Optional[fx.Node] = None   # node holding the DW-stage output (calibration)
    pw_w: Optional[np.ndarray] = None   # (CO, CI) float
    pw_b: Optional[np.ndarray] = None
    act: str = 'none'                # none | relu | relu6
    relu_pre: bool = False
    aux: Optional[fx.Node] = None
    aux_sign: int = 1
    out: Optional[fx.Node] = None    # identity of the produced value (first node)
    modules: list = field(default_factory=list)
    ident: bool = False
    last: Optional[fx.Node] = None   # last fused node: shape and range of the result

    @property
    def deps(self):
        return ([self.aux] if self.aux is not None else []) + list(self.srcs)


@dataclass
class ResizeOp:
    name: str
    src: fx.Node
    size: tuple
    out: fx.Node = None
    modules: list = field(default_factory=list)
    last: Optional[fx.Node] = None

    @property
    def deps(self):
        return [self.src]


@dataclass
class Issue:
    node: str
    target: str
    reason: str
    needs: str


def _np(t):
    return t.detach().cpu().double().numpy()


def _bn_affine(bn: nn.BatchNorm2d):
    s = _np(bn.weight) / np.sqrt(_np(bn.running_var) + bn.eps) if bn.affine else \
        1.0 / np.sqrt(_np(bn.running_var) + bn.eps)
    b = (_np(bn.bias) if bn.affine else 0.0) - _np(bn.running_mean) * s
    return s, b


def _nchan(meta):
    return int(meta.shape[1])


# ------------------------------------------------------------ lowering
class _Lowering:
    def __init__(self, gm: fx.GraphModule, hw: HwConfig, strict: bool):
        self.gm, self.hw, self.strict = gm, hw, strict
        self.mods = dict(gm.named_modules())
        self.alias: Dict[fx.Node, fx.Node] = {}
        self.prod: Dict[fx.Node, object] = {}   # value node -> op producing it
        self.cats: Dict[fx.Node, list] = {}
        self.ops: list = []
        self.issues: List[Issue] = []
        self.inputs: List[fx.Node] = []
        self.outputs: List[fx.Node] = []
        self.handled: Dict[str, str] = {}
        self.bad = set()                          # nodes that could not be mapped

    def v(self, n):
        while n in self.alias:
            n = self.alias[n]
        return n

    def tainted(self, *ns):
        return any(isinstance(n, fx.Node) and self.v(n) in self.bad for n in ns)

    def issue(self, node, reason, needs):
        self.bad.add(node)
        tgt = str(node.target) if node.op != 'call_module' else type(self.mods[node.target]).__name__
        self.issues.append(Issue(node.name, tgt, reason, needs))
        if self.strict:
            raise UnsupportedError(f'{node.name} ({tgt}): {reason}. Needs: {needs}')

    def open_op(self, n):
        """The ConvOp producing value n if it can still absorb n's sole user."""
        n = self.v(n)
        op = self.prod.get(n)
        if isinstance(op, ConvOp) and op.out is n and len(n.users) == 1:
            return op
        return None

    def srcs_of(self, n):
        n = self.v(n)
        if n in self.cats:
            out = []
            for s in self.cats[n]:
                out += self.srcs_of(s)
            return out
        return [n]

    def new_conv(self, node, src, **kw):
        op = ConvOp(name=node.target if node.op == 'call_module' else node.name,
                    srcs=self.srcs_of(src), out=node, last=node, **kw)
        self.ops.append(op)
        self.prod[node] = op
        return op

    def extend(self, op, node, module=None):
        self.alias[node] = op.out
        op.last = node
        if module:
            op.modules.append(module)

    # ---------------------------------------------------------------- run
    def run(self):
        for node in self.gm.graph.nodes:
            if node.op == 'placeholder':
                if isinstance(node.meta.get('tensor_meta'), object) and 'tensor_meta' in node.meta:
                    self.inputs.append(node)
            elif node.op == 'output':
                outs = node.args[0]
                outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
                flat = []
                for o in outs:
                    flat += list(o) if isinstance(o, (tuple, list)) else [o]
                self.outputs = [self.v(o) for o in flat if isinstance(o, fx.Node)]
            elif node.op == 'call_module':
                self.module(node, self.mods[node.target])
            elif node.op in ('call_function', 'call_method'):
                self.function(node)
            elif node.op == 'get_attr':
                self.issue(node, 'parameter used outside a layer', 'rewrite the model')
        for o in self.outputs:
            if o in self.cats:
                self.issue(o, 'concatenated tensor is a graph output', 'concatenate on the host')
        return self

    def module(self, node, m):
        x = node.args[0] if node.args else None
        if self.tainted(x) and isinstance(m, (nn.BatchNorm2d, nn.ReLU, nn.ReLU6, nn.Identity,
                                              nn.Dropout, nn.Dropout2d)):
            self.bad.add(node)        # downstream of an unmapped layer: not reported again
            self.alias[node] = self.v(x)
            return
        if isinstance(m, (nn.Identity, nn.Dropout, nn.Dropout2d)):
            self.alias[node] = self.v(x)
        elif isinstance(m, nn.Conv2d):
            self.conv(node, m, x)
        elif isinstance(m, nn.BatchNorm2d):
            op = self.open_op(x)
            s, b = _bn_affine(m)
            if op is not None and op.pw_w is None and op.dw_w is not None:
                op.dw_w = op.dw_w * s[:, None]
                op.dw_b = op.dw_b * s + b
                op.dw_node = node
                self.extend(op, node, node.target)
            elif op is not None and op.pw_w is not None and op.act == 'none' and op.aux is None:
                op.pw_w = op.pw_w * s[:, None]
                op.pw_b = op.pw_b * s + b
                self.extend(op, node, node.target)
            else:
                self.issue(node, 'BatchNorm not directly after a convolution', 'insert a conv or fold manually')
                self.alias[node] = self.v(x)
        elif isinstance(m, (nn.ReLU, nn.ReLU6)):
            self.relu(node, x, 'relu6' if isinstance(m, nn.ReLU6) else 'relu')
        elif isinstance(m, nn.Upsample):
            if m.mode == 'bilinear' and m.align_corners:
                self.resize(node, x, node.meta['tensor_meta'].shape[2:])
            else:
                self.issue(node, f'Upsample mode={m.mode} align_corners={m.align_corners}',
                           'RESIZE supports bilinear align_corners=True only')
        elif isinstance(m, nn.MaxPool2d):
            self.issue(node, 'max pooling', 'POOL mode in the DW stage (max instead of MAC); planned')
        elif isinstance(m, (nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
            self.issue(node, 'average pooling', 'global/avg pool: DW with constant taps (k<=3) or a POOL opcode; planned')
        elif isinstance(m, nn.Linear):
            self.issue(node, 'fully connected layer', 'maps to a 1x1 CONV on a 1x1 map once pooling exists; planned')
        elif isinstance(m, nn.Flatten):
            self.alias[node] = self.v(x)
            self.issue(node, 'flatten', 'host-side reshape (only valid before an FC layer)')
        elif isinstance(m, (nn.GroupNorm, nn.InstanceNorm2d, nn.LayerNorm)):
            self.issue(node, f'{type(m).__name__} depends on run-time statistics',
                       'replace with BatchNorm (foldable) or none, then fine-tune')
            self.alias[node] = self.v(x)
        else:
            self.issue(node, f'{type(m).__name__} activation', 'only ReLU/ReLU6 (and hard-sigmoid/tanh at fixed Q4 scale) exist in the epilogue')
            self.alias[node] = self.v(x)

    def function(self, node):
        t = node.target
        a = node.args
        def _is_tensor(n):
            tm = n.meta.get('tensor_meta') if isinstance(n, fx.Node) else None
            return tm is not None and hasattr(tm, 'shape') or isinstance(tm, (tuple, list))
        flat = list(a) + [x for v in a if isinstance(v, (tuple, list)) for x in v]
        if not any(_is_tensor(x) for x in flat) or 'tensor_meta' not in node.meta:
            return          # shape queries (x.shape, x.size()), guards / python-level assertions from tracing
        if self.tainted(*flat) and t in (F.relu, torch.relu, 'relu', 'relu_', F.relu6, operator.add,
                                         torch.add, 'add', operator.sub, torch.sub, 'sub'):
            self.bad.add(node)
            ins = [x for x in flat if isinstance(x, fx.Node)]
            self.alias[node] = self.v(ins[0])
            return
        if t in (F.relu, torch.relu, 'relu', 'relu_'):
            self.relu(node, a[0], 'relu')
        elif t in (F.relu6,):
            self.relu(node, a[0], 'relu6')
        elif t in (operator.add, torch.add, 'add', operator.sub, torch.sub, 'sub'):
            self.add(node, a[0], a[1], -1 if t in (operator.sub, torch.sub, 'sub') else 1)
        elif t in (torch.cat, torch.concat):
            dim = node.kwargs.get('dim', a[1] if len(a) > 1 else 0)
            if dim in (1, -3):
                self.cats[node] = [self.v(s) for s in a[0]]
            else:
                self.issue(node, f'cat on dim {dim}', 'only channel concatenation is free')
        elif t is F.interpolate:
            mode = node.kwargs.get('mode', 'nearest')
            ac = node.kwargs.get('align_corners', None)
            if mode == 'bilinear' and ac:
                self.resize(node, a[0], node.meta['tensor_meta'].shape[2:])
            else:
                self.issue(node, f'interpolate mode={mode} align_corners={ac}',
                           'RESIZE supports bilinear align_corners=True only')
        elif t in (operator.getitem,) or t in ('contiguous', 'clone'):
            if t == operator.getitem and isinstance(a[0], fx.Node) and isinstance(a[0].meta.get('tensor_meta'), (tuple, list)):
                self.issue(node, 'tuple/list indexing', 'flatten the model outputs')
            elif t == operator.getitem:
                self.issue(node, 'tensor slicing', 'channel slicing = split the producing conv; spatial slicing on host')
            else:
                self.alias[node] = self.v(a[0])
        elif t in (torch.flatten, 'flatten', 'view', 'reshape'):
            self.alias[node] = self.v(a[0])
            self.issue(node, 'reshape', 'host-side reshape')
        elif t in (torch.sigmoid, torch.tanh, F.gelu, F.silu, 'sigmoid', 'tanh'):
            self.issue(node, f'{t} activation', 'hard-sigmoid/hard-tanh LUT at fixed Q4 scale only')
            self.alias[node] = self.v(a[0])
        elif t in (F.adaptive_avg_pool2d, F.avg_pool2d, torch.mean, 'mean'):
            self.issue(node, 'average pooling', 'POOL opcode; planned')
        elif t in (F.max_pool2d,):
            self.issue(node, 'max pooling', 'POOL mode in the DW stage; planned')
        else:
            self.issue(node, f'function {getattr(t, "__name__", t)}', 'no engine mapping')

    # ------------------------------------------------------------- layers
    def conv(self, node, m: nn.Conv2d, x):
        cin, cout = m.in_channels, m.out_channels
        k, st, pad = m.kernel_size[0], m.stride[0], m.padding[0] if isinstance(m.padding, tuple) else m.padding
        okgeom = m.kernel_size[0] == m.kernel_size[1] and m.stride[0] == m.stride[1] and \
            m.dilation == (1, 1) and m.padding_mode == 'zeros'
        if isinstance(m.padding, tuple):
            okgeom = okgeom and m.padding[0] == m.padding[1]
        W = _np(m.weight)
        b = _np(m.bias) if m.bias is not None else np.zeros(cout)
        if not okgeom:
            self.issue(node, 'non-square kernel/stride, dilation or non-zero padding mode', 'not planned')
            return
        if m.groups == cin == cout and k in (3, 7) and pad == k // 2 and st in (1, 2):
            if k == 7 and st != 1:
                self.issue(node, '7x7 depthwise with stride 2', '7x7 path is stride 1 only')
                return
            op = self.new_conv(node, x, k=k, stride=st, dw_w=W.reshape(cin, k * k), dw_b=b, dw_node=node)
            op.modules.append(node.target)
            return
        if k == 1 and m.groups == 1 and pad == 0:
            dwop = self.open_op(x)
            if dwop is not None and dwop.pw_w is None and st == 1:
                dwop.pw_w, dwop.pw_b = W.reshape(cout, cin), b
                dwop.name = node.target.rsplit('.', 1)[0] if '.' in node.target else node.target
                self.extend(dwop, node, node.target)
                return
            if st not in (1, 2):
                self.issue(node, f'1x1 conv stride {st}', 'stride 1 or 2 only')
                return
            op = self.new_conv(node, x, k=1, stride=st, pw_w=W.reshape(cout, cin), pw_b=b)
            op.modules.append(node.target)
            return
        if m.groups == 1:
            self.issue(node, f'dense {k}x{k} convolution ({cin}->{cout})',
                       f'dense-conv mode: feed the {k * k} line-buffer taps to the PW array as extra input groups (planned)')
        else:
            self.issue(node, f'grouped convolution (groups={m.groups}, k={k}, pad={pad})',
                       'depthwise k3/k7 (pad k//2) or 1x1 only')

    def relu(self, node, x, kind):
        op = self.open_op(x)
        if op is not None and op.pw_w is None and op.dw_w is not None:
            C = op.dw_w.shape[0]          # DW -> act (MobileNet): identity PW in the same command
            op.pw_w, op.pw_b, op.act = np.eye(C), np.zeros(C), kind
            self.extend(op, node)
            return
        if op is not None and op.pw_w is not None and op.act == 'none':
            op.act = kind
            self.extend(op, node)
            return
        if op is not None and op.pw_w is not None and kind == 'relu' and op.act in ('relu', 'relu6'):
            self.extend(op, node)       # relu(relu(x)) == relu(x)
            return
        # stand-alone ReLU: identity 1x1 CONV
        self.identity(node, x, act=kind)

    def identity(self, node, x, act='none', aux=None, sign=1):
        C = _nchan(node.meta['tensor_meta'])
        op = self.new_conv(node, x, k=1, stride=1, pw_w=np.eye(C), pw_b=np.zeros(C), act=act, ident=True)
        if aux is not None:
            op.aux, op.aux_sign = self.v(aux), sign
        return op

    def add(self, node, a, b, sign):
        if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
            self.issue(node, 'add/sub with a constant', 'fold the constant into the previous bias')
            return
        for main, other, s_main in ((b, a, sign), (a, b, 1)):
            if main is b and sign == -1:
                continue          # a - conv(x): cannot negate the main branch
            op = self.open_op(main)
            if op is not None and op.pw_w is not None and op.aux is None and self.v(other) is not self.v(main):
                op.aux, op.aux_sign = self.v(other), (sign if main is a else 1)
                if op.act == 'relu':
                    op.relu_pre, op.act = True, 'none'
                elif op.act == 'relu6':
                    break
                self.extend(op, node)
                return
        self.identity(node, a, aux=b, sign=sign)

    def resize(self, node, x, size):
        op = ResizeOp(name=node.name, src=self.v(x), size=tuple(int(s) for s in size), out=node, last=node)
        self.ops.append(op)
        self.prod[node] = op


# ------------------------------------------------------------ calibration
class _Recorder(fx.Interpreter):
    def __init__(self, gm, amax):
        super().__init__(gm)
        self.amax = amax

    def run_node(self, n):
        r = super().run_node(n)
        if isinstance(r, torch.Tensor) and r.is_floating_point():
            v = float(r.detach().abs().max()) if r.numel() else 0.0
            self.amax[n.name] = max(self.amax.get(n.name, 0.0), v)
        return r


# ------------------------------------------------------------ quantisation
def _pick_shift(mags, lim=32767):
    """Largest shift in {24,16,8} that keeps every multiplier within int16."""
    mx = float(np.max(np.abs(mags))) if np.size(mags) else 0.0
    for sh in isa.SHIFTS:
        if mx * (1 << sh) <= lim:
            return sh
    raise UnsupportedError(f'requantisation multiplier {mx:.3g} too large even with shift 8 '
                           '(output scale much finer than input x weight scale)')


def _round_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_conv(op: ConvOp, lanes: np.ndarray, cin_pad: int, s_in: np.ndarray, s_dw: float,
                  s_out: float, s_aux: Optional[float], hw: HwConfig, p4: bool = False):
    """Float ConvOp -> (ConvParams, aux_mult).

    lanes: padded lane index of every real input channel; s_in: real scale of
    every real input channel; s_dw: DW-stage output scale; s_out: output scale.
    """
    co = op.pw_w.shape[0]
    cgo, cop = cdiv(co, 16), cdiv(co, hw.pw_ol) * hw.pw_ol
    p = ConvParams(pw_w=None, ep_m=None, ep_b=None)
    k = op.k
    if k != 1:
        C = len(lanes)
        sw = np.maximum(np.abs(op.dw_w).max(1), 1e-12) / 127.0
        wq = np.clip(_round_away(op.dw_w / sw[:, None]), -127, 127)
        mult = s_in * sw / s_dw
        sh = _pick_shift(mult)
        M = np.round(mult * (1 << sh))
        B = np.round(op.dw_b / s_dw * (1 << sh)) + (1 << (sh - 1))
        if k == 3:
            dw_w = np.zeros((cin_pad, 9), np.int64)
            dw_m = np.zeros(cin_pad, np.int64)
            dw_b = np.zeros(cin_pad, np.int64)
            dw_w[lanes], dw_m[lanes], dw_b[lanes] = wq, M, B
        else:
            if lanes.max() >= hw.k7_lanes:
                raise UnsupportedError(f'{op.name}: 7x7 depthwise on {C} channels (engine has {hw.k7_lanes} lanes)')
            dw_w = np.zeros((4, 49), np.int64)
            dw_m = np.zeros(cin_pad, np.int64)
            dw_b = np.zeros(cin_pad, np.int64)
            dw_w[lanes], dw_m[lanes], dw_b[lanes] = wq, M, B
        if p4:
            dw_w[8:16], dw_m[8:16], dw_b[8:16] = dw_w[0:8], dw_m[0:8], dw_b[0:8]
        p.dw_w, p.dw_m, p.dw_b, p.dw_shift = dw_w, dw_m, dw_b, sh
        s_pw_in = np.full(len(lanes), s_dw)
    else:
        s_pw_in = s_in
    Wf = op.pw_w * s_pw_in[None, :]                   # real weight per input code
    sw = np.maximum(np.abs(Wf).max(1), 1e-30) / 127.0
    if op.ident:
        sw = np.full(co, 1.0)
        Wf = op.pw_w.astype(np.float64)               # identity: codes passed through
        s_pw_in_eff = s_pw_in
        mult = s_pw_in_eff / s_out
    else:
        mult = sw / s_out
    wq = np.clip(_round_away(Wf / sw[:, None]), -127, 127)
    pw = np.zeros((cop, cin_pad), np.int64)
    pw[:co, lanes] = wq
    if p4:
        pw[:, 8:16] = pw[:, 0:8]
    sh = _pick_shift(mult)
    em = np.zeros(cgo * 16, np.int64)
    eb = np.zeros(cgo * 16, np.int64)
    em[:co] = np.round(mult * (1 << sh))
    eb[:co] = np.round(op.pw_b / s_out * (1 << sh)) + (1 << (sh - 1))
    if p4:
        em[8:16], eb[8:16] = em[0:8], eb[0:8]
    if np.abs(eb).max(initial=0) >= 2 ** 31:
        raise UnsupportedError(f'{op.name}: epilogue bias overflows int32')
    p.pw_w, p.ep_m, p.ep_b, p.ep_shift = pw.astype(np.int8), em, eb, sh
    aux_mult = 256
    if op.aux is not None:
        aux_mult = int(round(256 * op.aux_sign * s_aux / s_out))
    return p, aux_mult


# ------------------------------------------------------------ compiled model
@dataclass
class CompiledModel:
    program: Program
    inputs: List[Tensor]
    outputs: List[List[Tensor]]      # each output may be tiled into channel parts
    issues: List[Issue]
    ops: list
    hw: HwConfig

    def arena(self, *xs) -> np.ndarray:
        """Quantise the float inputs (N=1, C, H, W) into a fresh arena."""
        ar = np.zeros(self.program.arena_beats * 32, np.uint8)
        for t, x in zip(self.inputs, xs):
            x = x.detach().cpu().double().numpy()[0] if isinstance(x, torch.Tensor) else np.asarray(x)[0]
            q = np.clip(_round_away(x / t.scale), -127, 127).astype(np.int8)
            n = layout.beats(t.h, t.w, t.ch, t.p4)
            ar[t.base * 32:(t.base + n) * 32] = layout.pack(q, t.p4)
        return ar

    def read(self, ar, parts, dequant=True):
        """Read one (possibly channel-tiled) tensor back from the arena."""
        parts = parts if isinstance(parts, (list, tuple)) else [parts]
        qs, fs = [], []
        for t in parts:
            n = layout.beats(t.h, t.w, t.ch, t.p4)
            q = layout.unpack(ar[t.base * 32:(t.base + n) * 32], t.ch, t.h, t.w, t.p4)
            qs.append(q)
            fs.append(q.astype(np.float32) * t.scale)
        if not dequant:
            return np.concatenate(qs, 0)
        return torch.from_numpy(np.concatenate(fs, 0))[None]

    def run(self, *xs, dequant=True):
        """Execute on the bit-exact engine model; returns the outputs (float
        tensors (1, C, H, W) if dequant, else INT8 codes)."""
        ar = self.arena(*xs)
        sim.run(self.program.blob(), ar, self.hw)
        outs = [self.read(ar, t, dequant) for t in self.outputs]
        return outs[0] if len(outs) == 1 else outs

    def write(self, out_dir, *xs):
        """prm.bin + arena_init.bin (+ manifest.json) for the HLS testbench / board."""
        ar = self.arena(*xs) if xs else None
        self.program.write(out_dir, arena=ar)
        self.program.write_manifest(out_dir)

    def summary(self):
        return self.program.summary()


# ------------------------------------------------------------ driver
def trace(model: nn.Module, example_inputs):
    """fx-trace ``model``; arguments past the example inputs are frozen to
    their defaults (e.g. LiteGRAFT's ``dual_inp=False``)."""
    import inspect
    params = list(inspect.signature(model.forward).parameters.values())
    concrete = {p.name: p.default for p in params[len(example_inputs):]
                if p.default is not inspect.Parameter.empty}
    gm = fx.GraphModule(model, _Tracer().trace(model, concrete_args=concrete or None))
    from torch.fx.passes.shape_prop import ShapeProp
    ShapeProp(gm).propagate(*example_inputs)
    return gm


def _p4_layout(lw, ops, tensors_of, hw):
    """Choose the 4-pixel layout for thin tensors where every user accepts it."""
    cand = set()
    for op in ops:
        if isinstance(op, ConvOp):
            o = op.out
            C, H, W = [int(s) for s in op.last.meta['tensor_meta'].shape[1:]]
            if C <= 8 and W % 4 == 0:
                cand.add(o)
    for o in lw.outputs + lw.inputs:
        cand.discard(o)
    changed = True
    while changed:
        changed = False
        for op in ops:
            if isinstance(op, ResizeOp):
                for n in (op.src, op.out):
                    if n in cand:
                        cand.discard(n); changed = True
                continue
            srcs = op.srcs
            o = op.out
            anyp4 = any(s in cand for s in srcs)
            if anyp4 and (len(srcs) != 1 or op.k == 7):
                for s in srcs:
                    if s in cand:
                        cand.discard(s); changed = True
                continue
            if anyp4 and (o in cand) != (op.stride == 1):
                if op.stride == 1:
                    cand.discard(srcs[0])
                else:
                    cand.discard(o)
                changed = True
                continue
            if o in cand:
                if not anyp4 and op.aux is not None:
                    cand.discard(o); changed = True; continue
            if op.aux is not None and ((op.aux in cand) != (o in cand)):
                cand.discard(op.aux); cand.discard(o); changed = True
    return cand


def compile_module(model: nn.Module, example_inputs, calib_inputs=None, hw: HwConfig = DEFAULT,
                   pack4: bool = True, reuse_memory: bool = False, strict: bool = True,
                   input_scales=None) -> CompiledModel:
    """Compile ``model`` (eval mode, batch 1, NCHW) for the lg_accel engine.

    example_inputs : tuple of tensors fixing the input shapes.
    calib_inputs   : iterable of input tuples for activation ranges
                     (default: the example inputs). Use real data.
    pack4          : use the 4-pixel layout for thin (<= 8 channel) tensors.
    reuse_memory   : reuse arena space of dead tensors.
    strict         : raise on the first unsupported layer (False: skip it and
                     record it in ``.issues``; the program is then incomplete).
    input_scales   : optional fixed real scale per input (else absmax/127).
    """
    model = model.eval()
    example_inputs = tuple(example_inputs)
    for x in example_inputs:
        assert x.dim() == 4 and x.shape[0] == 1, 'inputs must be (1, C, H, W)'
    with torch.no_grad():
        gm = trace(model, example_inputs)
        lw = _Lowering(gm, hw, strict).run()
        amax = {}
        rec = _Recorder(gm, amax)
        for xs in (calib_inputs or [example_inputs]):
            rec.run(*(xs if isinstance(xs, (tuple, list)) else (xs,)))
    ops = [op for op in lw.ops if (isinstance(op, ResizeOp) or op.pw_w is not None)]
    for op in lw.ops:
        if isinstance(op, ConvOp) and op.pw_w is None:     # DW without PW: identity PW
            C = op.dw_w.shape[0]
            op.pw_w, op.pw_b, op.ident = np.eye(C), np.zeros(C), False
            ops.append(op) if op not in ops else None
    by_out = {op.out: op for op in ops}

    def scale_of(n):
        op = by_out.get(n)
        a = amax.get((op.last if op is not None else n).name, 0.0)
        if isinstance(op, ConvOp) and op.act == 'relu6':
            a = 6.0
        if isinstance(op, ResizeOp):
            return scale_of(op.src)
        return max(a, 1e-8) / 127.0

    # ---- schedule (depth first, residual branch first)
    order, seen = [], set()

    def visit(n):
        op = by_out.get(n)
        if op is None or id(op) in seen:
            return
        seen.add(id(op))
        for d in op.deps:
            visit(d)
        order.append(op)

    for o in lw.outputs:
        visit(o)
    p4set = _p4_layout(lw, order, None, hw) if pack4 else set()

    P = Program(hw)
    tmap: Dict[fx.Node, Tensor] = {}
    for i, n in enumerate(lw.inputs):
        C, H, W = [int(s) for s in n.meta['tensor_meta'].shape[1:]]
        t = P.tensor(n.name, H, W, C)
        t.scale = float(input_scales[i]) if input_scales else scale_of(n)
        tmap[n] = [t]
    last_use = {}
    for i, op in enumerate(order):
        for d in op.deps:
            last_use[d] = i
    free = []                       # (base, beats)

    def alloc(name, H, W, C, p4):
        t = Tensor(name, H, W, C, 0, p4)
        if reuse_memory:
            for j, (b, nb) in enumerate(free):
                if nb >= t.beats:
                    t.base = b
                    free[j] = (b + t.beats, nb - t.beats)
                    P.tensors[name] = t
                    return t
        t.base = P.arena_beats
        P.arena_beats += t.beats
        P.tensors[name] = t
        return t

    names = set()
    for i, op in enumerate(order):
        n = op.out
        C, H, W = [int(s) for s in op.last.meta['tensor_meta'].shape[1:]]
        nm = op.name if op.name not in names else f'{op.name}#{i}'
        names.add(nm)
        if isinstance(op, ResizeOp):
            parts = []
            for j, src in enumerate(tmap[op.src]):
                dst = alloc(nm if j == 0 else f'{nm}.p{j}', H, W, src.ch, False)
                dst.scale = src.scale
                P.resize(dst.name, src, dst)
                parts.append(dst)
            tmap[n] = parts
        else:
            srcs = [t for s in op.srcs for t in tmap[s]]
            if len(srcs) > hw.max_src:
                raise UnsupportedError(f'{nm}: {len(srcs)} input tensors (engine takes {hw.max_src})')
            cgi = sum(s.cg for s in srcs)
            if cgi > hw.max_cgi:
                raise UnsupportedError(f'{nm}: {cgi * 16} input channels > {hw.max_cgi * 16}; '
                                       'needs INT32 partial-sum accumulation across commands')
            lanes, s_in, g = [], [], 0
            for s in srcs:
                lanes += [g * 16 + c for c in range(s.ch)]
                s_in += [s.scale] * s.ch
                g += s.cg
            lanes, s_in = np.array(lanes), np.array(s_in)
            cin_pad = g * 16
            s_dw = max(amax.get(op.dw_node.name, 0.0), 1e-8) / 127.0 if op.k != 1 else None
            s_out = scale_of(n)
            # output-channel tiling: CGO and PW weight-buffer limits
            co = int(op.pw_w.shape[0])
            max_co = min(hw.max_cgo * 16, (hw.pww_depth // cgi) * hw.pw_ol) // 16 * 16
            chunks = [(a_, min(a_ + max_co, co)) for a_ in range(0, co, max_co)]
            auxp = tmap[op.aux] if op.aux is not None else None
            if auxp is not None:
                offs = np.cumsum([0] + [t.ch for t in auxp])
                if [(int(offs[j]), int(offs[j + 1])) for j in range(len(auxp))] != chunks:
                    raise UnsupportedError(f'{nm}: residual input is tiled differently from the output')
            parts = []
            for j, (c0, c1) in enumerate(chunks):
                sub = op if len(chunks) == 1 else ConvOp(
                    name=op.name, srcs=op.srcs, k=op.k, stride=op.stride, dw_w=op.dw_w, dw_b=op.dw_b,
                    pw_w=op.pw_w[c0:c1], pw_b=op.pw_b[c0:c1], act=op.act, relu_pre=op.relu_pre,
                    aux=op.aux, aux_sign=op.aux_sign, ident=False)
                if op.ident and len(chunks) > 1:
                    raise UnsupportedError(f'{nm}: tiled identity op')
                pnm = nm if len(chunks) == 1 else f'{nm}.p{j}'
                dst = alloc(pnm, H, W, c1 - c0, n in p4set and len(chunks) == 1)
                dst.scale = s_out
                aux = auxp[j] if auxp is not None else None
                p4full = srcs[0].p4 and dst.p4
                prm, aux_mult = quantize_conv(sub, lanes, cin_pad, s_in, s_dw, s_out,
                                              aux.scale if aux is not None else None, hw, p4full)
                act = isa.ACT_RELU if op.act in ('relu', 'relu6') else isa.ACT_NONE
                P.conv(pnm, srcs, None, c1 - c0, k=op.k, stride=op.stride, act=act,
                       relu_pre=op.relu_pre, aux=aux, aux_mult=aux_mult, dst=dst, params=prm,
                       fspec=dict(modules=op.modules))
                parts.append(dst)
            tmap[n] = parts
        if reuse_memory:
            for d in op.deps:
                if last_use.get(d) == i and d not in lw.outputs and d not in lw.inputs:
                    for t in tmap[d]:
                        free.append((t.base, t.beats))
    outs = [tmap[o] for o in lw.outputs if o in tmap]
    return CompiledModel(P, [tmap[n][0] for n in lw.inputs], outs, lw.issues, order, hw)


# ------------------------------------------------------------ coverage
def coverage(model: nn.Module, example_inputs, hw: HwConfig = DEFAULT):
    """Which layers of ``model`` map onto the engine, and what is missing.

    Returns dict(mapped=[...], issues=[Issue], macs=dict(mapped=, unmapped=)).
    """
    model = model.eval()
    with torch.no_grad():
        gm = trace(model, tuple(example_inputs))
        lw = _Lowering(gm, hw, strict=False).run()
    mapped = [op for op in lw.ops if not (isinstance(op, ConvOp) and op.pw_w is None and op.dw_w is None)]
    limited = set()
    for op in mapped:
        if isinstance(op, ConvOp):
            cgi = sum(cdiv(_nchan(s.meta['tensor_meta']), 16) for s in op.srcs
                      if 'tensor_meta' in s.meta and hasattr(s.meta['tensor_meta'], 'shape'))
            if cgi > hw.max_cgi:
                limited.update(op.modules)
                lw.issues.append(Issue(op.name, 'Conv2d', f'{cgi * 16} input channels > {hw.max_cgi * 16}',
                                       'INT32 partial-sum accumulation across commands (HW change, planned)'))
    mods = dict(gm.named_modules())
    macs_total, macs_bad = 0, 0
    bad = {i.node for i in lw.issues}
    for n in gm.graph.nodes:
        if n.op == 'call_module' and isinstance(mods[n.target], nn.Conv2d):
            m = mods[n.target]
            o = n.meta['tensor_meta'].shape
            mac = int(o[1] * o[2] * o[3]) * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
            macs_total += mac
            if n.name in bad or n.target in limited:
                macs_bad += mac
        if n.op == 'call_module' and isinstance(mods[n.target], nn.Linear):
            m = mods[n.target]
            macs_total += m.in_features * m.out_features
            macs_bad += m.in_features * m.out_features if n.name in bad else 0
    return dict(ops=mapped, issues=lw.issues,
                macs=dict(total=macs_total, mapped=macs_total - macs_bad, unmapped=macs_bad))


def format_coverage(cov) -> str:
    from collections import Counter
    m = cov['macs']
    lines = [f'engine commands that map: {len(cov["ops"])}',
             f'MACs mapped: {m["mapped"] / 1e6:.1f} M of {m["total"] / 1e6:.1f} M '
             f'({100 * m["mapped"] / max(1, m["total"]):.1f}%)',
             f'unsupported nodes: {len(cov["issues"])}']
    cnt = Counter((i.reason.split(' (')[0], i.needs) for i in cov['issues'])
    for (r, needs), c in cnt.most_common():
        lines.append(f'  {c:3d} x {r}\n        -> {needs}')
    return '\n'.join(lines)
