"""Hardware configuration of the lg_accel engine.

Every limit the compiler checks comes from here, so a new engine build
(wider PW array, more input channel groups, ...) is one ``HwConfig`` away.
``HwConfig.from_header`` reads the values straight out of ``lg_accel.h`` so
the Python side can never drift from the HLS source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class HwConfig:
    px: int = 2               # LG_PX       pixels per beat
    cl: int = 16              # LG_CL       channels per beat (one channel group)
    pw_ol: int = 48           # LG_OL       PW output lanes per cycle
    max_w: int = 784          # LG_MAX_W    widest feature row
    max_cgi: int = 16         # LG_MAX_CGI  input channel groups per command (256 ch)
    max_cgo: int = 8          # LG_MAX_CGO  output channel groups per command (128 ch)
    lb_depth: int = 576       # LG_LB_DEPTH line-buffer bank depth
    pww_depth: int = 64       # LG_PWW_DEPTH PW weight words per command
    k7_lanes: int = 4         # LG_K7_LANES channels of the 7x7 depthwise path
    corr_maxw: int = 256      # LG_CORR_MAXW
    rs_maxbeats: int = 1024   # LG_RS_MAXBEATS
    cmd_words: int = 32       # LG_CMD_WORDS
    ups_lanes: int = 2        # LG_UPS_LANES
    max_src: int = 5          # concatenated sources per CONV command
    clock_mhz: float = 200.0  # used only by the performance estimate

    @property
    def pw_wb(self) -> int:
        """Beats per PW weight word (pw_ol x 16 INT8)."""
        return self.pw_ol // 2

    @property
    def pw_peak(self) -> int:
        """PW MACs per cycle: px pixels x 16 inputs x pw_ol outputs."""
        return self.px * self.cl * self.pw_ol

    def with_(self, **kw) -> "HwConfig":
        return replace(self, **kw)

    @classmethod
    def from_header(cls, path: str, **overrides) -> "HwConfig":
        """Parse ``#define LG_*`` values from an ``lg_accel.h``."""
        names = dict(px='LG_PX', cl='LG_CL', pw_ol='LG_OL', max_w='LG_MAX_W',
                     max_cgi='LG_MAX_CGI', max_cgo='LG_MAX_CGO', lb_depth='LG_LB_DEPTH',
                     pww_depth='LG_PWW_DEPTH', k7_lanes='LG_K7_LANES', corr_maxw='LG_CORR_MAXW',
                     rs_maxbeats='LG_RS_MAXBEATS', cmd_words='LG_CMD_WORDS', ups_lanes='LG_UPS_LANES')
        text = open(path).read()
        kw = {}
        for f, macro in names.items():
            m = re.search(r'#define\s+%s\s+(\d+)\b' % macro, text)
            if m:
                kw[f] = int(m.group(1))
        kw.update(overrides)
        return cls(**kw)


#: The engine as built in LiteGRAFT v3.3.5 (PW 16x48, 4-pixel packing).
V3_3_5 = HwConfig()
#: v3.3.4 / v3.2 engine (PW 16x32).
V3_3_4 = HwConfig(pw_ol=32)
DEFAULT = V3_3_5

__all__ = ['HwConfig', 'V3_3_5', 'V3_3_4', 'DEFAULT']
