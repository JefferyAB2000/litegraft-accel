"""LiteGRAFT v3.3.8 resource figures (3 plots), self-contained.

Usage:  python fig_v338_utilization.py [out_dir] [5ns|4ns]      (default: . 5ns)
Needs:  matplotlib

Writes, for the chosen build:
  1. litegraft_v338_<clk>_utilization_plot.{png,svg}   stacked % of device per resource
  2. litegraft_v338_<clk>_utilization_table.{png,svg,csv}  per-module breakdown
  3. litegraft_v338_lut_history.{png,svg}               LUT % and fps, v3.3.4 -> v3.3.8

Numbers: Vitis HLS 2020.2 csynth of v3.3.8 on xczu9eg-ffvb1156-2-e
(lg_accel_top_csynth.rpt, conv_engine_csynth.rpt, ups_op_csynth.rpt; OSU server,
hls_work/V3_3_8). Grouping as on the v3.3.4 slide: top-level weight buffers, AXI
masters, control, param loader and top FSM go to "Param loader + glue"; the
upsx exp-table buffers (18 BRAM) and ups_load_ex go to Upsampler.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
BUILD = sys.argv[2] if len(sys.argv) > 2 else "5ns"
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["svg.fonttype"] = "none"

INK, MUTED, GRID = "#14273A", "#5F6E7D", "#E6E9EC"
RES = ["DSP48", "LUT", "FF", "BRAM18K"]
CAP = {"DSP48": 2520, "LUT": 274080, "FF": 548160, "BRAM18K": 1824}
LUT_GOAL_PCT = 80


def R(bram, dsp, ff, lut):
    return {"BRAM18K": bram, "DSP48": dsp, "FF": ff, "LUT": lut}


def add(*vs):
    return {k: sum(v[k] for v in vs) for k in vs[0]}


# ------------------------------------------------------------------ raw csynth data
# Every number below is copied from the v3.3.8 csynth reports (Instance tables).
DATA = {
    "5ns": dict(
        clock="5 ns (200 MHz), est. 3.650 ns",
        TOT=R(1109, 1558, 227693, 176134),
        conv=R(442, 1309, 147463, 114570),
        dw=R(196, 380, 64812, 51765),          # dw_stage = dw3_rows + dw7_rows
        pw=R(0, 769, 54611, 30600),
        ep=R(0, 160, 18962, 25845),
        corr=R(142, 146, 31958, 22116),
        ups_op=R(136, 24, 16982, 17494), ups_load_ex=R(0, 0, 583, 255),
        uf=R(12, 0, 6083, 6002), ul=R(0, 18, 1883, 1785),
        ud=R(4, 6, 2089, 1911), ua=R(0, 0, 1538, 2541),
        resize=R(46, 68, 3535, 5880), disp=R(0, 8, 3724, 3587),
        ldp=R(0, 1, 11788, 2083),
        axi=add(*[R(23, 0, 881, 1052)] * 4, R(16, 0, 881, 1052),
                R(0, 0, 380, 680), R(0, 0, 112, 168)),
    ),
    "4ns": dict(
        clock="4 ns (250 MHz), est. 3.057 ns",
        TOT=R(1109, 1558, 245991, 179044),
        conv=R(442, 1309, 160909, 116331),
        dw=R(196, 380, 70468, 51763),
        pw=R(0, 769, 61097, 32210),
        ep=R(0, 160, 19768, 25879),
        corr=R(142, 146, 32374, 22302),
        ups_op=R(136, 24, 18605, 17810), ups_load_ex=R(0, 0, 583, 255),
        uf=R(12, 0, 6430, 6016), ul=R(0, 18, 2238, 1913),
        ud=R(4, 6, 2202, 1911), ua=R(0, 0, 1848, 2616),
        resize=R(46, 66, 3690, 5786), disp=R(0, 8, 3896, 3555),
        ldp=R(0, 0, 11789, 2066),
        axi=add(*[R(23, 0, 881, 1052)] * 4, R(16, 0, 881, 1052),
                R(0, 0, 380, 680), R(0, 0, 112, 168)),
    ),
}
# Memories at the top level (identical in both builds)
WBUF = R(171 + 15 + 8 + 15 + 8, 0, 2304, 288)   # pww x3, dwb, dwm, epb, epm, dww (LUTRAM)
UPSX = R(18, 0, 0, 0)                          # 18 x 17-bit exp tables

D = DATA[BUILD]
TOT = D["TOT"]

ups = add(D["ups_op"], D["ups_load_ex"], UPSX)
named = [D["conv"], D["corr"], ups, D["resize"], D["disp"]]
glue = {k: TOT[k] - sum(v[k] for v in named) for k in TOT}

# (label, level, values, colour). level: "part" | "sub" | "rest"
BREAKDOWN = [
    ("Conv engine (DW/PW/epilogue)",  "part", D["conv"], "#128C82"),
    ("DW stage (3x3 + 7x7 rows)",     "sub",  D["dw"], None),
    ("PW stage (16x48 MAC array)",    "sub",  D["pw"], None),
    ("Epilogue stage",                "sub",  D["ep"], None),
    ("Stream readers/writer + FIFOs", "rest", None, None),

    ("Correlation",                   "part", D["corr"], "#2563A8"),

    ("Upsampler",                     "part", ups, "#D4517A"),
    ("Front end",                     "sub",  D["uf"], None),
    ("Subpixel lanes",                "sub",  D["ul"], None),
    ("Divider",                       "sub",  D["ud"], None),
    ("Output assembly",               "sub",  D["ua"], None),
    ("DDR readers/writer, buffers, FIFOs", "rest", None, None),

    ("Resize",                        "part", D["resize"], "#EE9A40"),
    ("Disparity update",              "part", D["disp"], "#7B5EA7"),

    ("Param loader + glue",           "part", glue, "#A9B4BE"),
    ("Conv param loader",             "sub",  D["ldp"], None),
    ("AXI masters + control",         "sub",  D["axi"], None),
    ("Weight buffers (DW/PW/epilogue)", "sub", WBUF, None),
    ("Top-level FSM + misc",          "rest", None, None),
]

# fill in "rest" rows = parent part minus its sub-rows
rows, parent, subs = [], None, []
for lab, lvl, v, col in BREAKDOWN:
    if lvl == "part":
        parent, subs = v, []
    elif lvl == "sub":
        subs.append(v)
    else:
        v = {k: parent[k] - sum(s[k] for s in subs) for k in parent}
        lvl = "sub"
    rows.append((lab, lvl, v, col))
ROWS = rows
PARTS = [(lab, v, col) for lab, lvl, v, col in ROWS if lvl == "part"]

for k in RES:
    s = sum(v[k] for _, v, _ in PARTS)
    if s != TOT[k]:
        print(f"note: parts sum {s:,} != total {TOT[k]:,} for {k}")
for lab, lvl, v, col in ROWS:
    if min(v.values()) < 0:
        print(f"note: negative value in row {lab}: {v}")


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight",
                    pad_inches=0.15, dpi=150 if ext == "png" else 100)
    print("wrote", os.path.join(OUT, name + ".png"))


# ------------------------------------------------------------------ 1. utilization plot
fig = plt.figure(figsize=(16, 6.2), dpi=100)
ax = fig.add_axes([0.13, 0.08, 0.62, 0.72])
ys = list(range(len(RES)))[::-1]
for y, r in zip(ys, RES):
    left = 0.0
    for name, v, col in PARTS:
        w = 100.0 * v[r] / CAP[r]
        if w > 0:
            ax.barh(y, w, left=left, height=0.44, color=col, edgecolor="white", lw=0.8)
        left += w
    ax.text(101.5, y, f"{TOT[r]:,} / {CAP[r]:,}  ({100*TOT[r]/CAP[r]:.1f}%)",
            va="center", ha="left", fontsize=15, fontweight="bold", color=INK)
    ax.text(-0.5, y, r, va="center", ha="right", fontsize=17, fontweight="bold", color=INK)

top = len(RES) - 0.42
ax.axvline(100, color="#E5484D", lw=1.2, clip_on=False, zorder=5)
ax.text(100, top, "device capacity", color="#E5484D", ha="right", va="bottom", fontsize=11)
if LUT_GOAL_PCT:
    ax.axvline(LUT_GOAL_PCT, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(LUT_GOAL_PCT - 0.7, top, f"LUT goal {LUT_GOAL_PCT}%", color=MUTED,
            ha="right", va="bottom", fontsize=11)

ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(RES) - 0.3)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=MUTED, fontsize=11)
ax.set_yticks([])
ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#C9D0D6")
ax.tick_params(axis="x", length=3, color="#C9D0D6")

fig.legend([Rectangle((0, 0), 1, 1, color=c) for _, _, c in PARTS],
           [n for n, _, _ in PARTS], loc="center left", bbox_to_anchor=(0.06, 0.93),
           ncol=len(PARTS), frameon=False, fontsize=13.5, handlelength=1.6,
           handleheight=1.6, columnspacing=1.6, labelcolor=INK)
save(fig, f"litegraft_v338_{BUILD}_utilization_plot")
plt.close(fig)

# ------------------------------------------------------------------ 2. breakdown table
fig = plt.figure(figsize=(14, 9.0), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 14); ax.set_ylim(0, 9.0)
COLX = [("DSP48", 7.0), ("LUT", 9.2), ("FF", 11.4), ("BRAM18K", 13.4)]
y = 8.65; rh = 0.36
ax.text(0.3, y, "Module", fontsize=14, fontweight="bold", color=INK, va="center")
for k, x in COLX:
    ax.text(x, y, k, fontsize=14, fontweight="bold", color=INK, va="center", ha="right")
ax.plot([0.25, 13.75], [y - 0.24, y - 0.24], color=INK, lw=1.4)
y -= 0.55


def cell(v, k):
    return f"{v:,}  ({100 * v / CAP[k]:.1f}%)" if v else "–"


for lab, lvl, v, col in ROWS:
    topr = lvl == "part"
    if topr and y < 8.0:
        ax.plot([0.25, 13.75], [y + rh / 2 + 0.05] * 2, color="#D5DADF", lw=0.8)
    if topr:
        ax.add_patch(Rectangle((0.3, y - 0.11), 0.22, 0.22, color=col))
        ax.text(0.65, y, lab, fontsize=13, fontweight="bold", color=INK, va="center")
    else:
        ax.text(0.95, y, lab, fontsize=12, color=MUTED, va="center")
    for k, x in COLX:
        ax.text(x, y, cell(v[k], k), fontsize=13 if topr else 12,
                fontweight="bold" if topr else "normal",
                color=INK if topr else MUTED, va="center", ha="right")
    y -= rh + (0.04 if topr else 0)
y -= 0.02
ax.plot([0.25, 13.75], [y + rh / 2 + 0.02] * 2, color=INK, lw=1.4)
ax.text(0.3, y - 0.05, "Total (lg_accel_top)", fontsize=13.5, fontweight="bold",
        color=INK, va="center")
for k, x in COLX:
    ax.text(x, y - 0.05, cell(TOT[k], k), fontsize=13.5, fontweight="bold",
            color=INK, va="center", ha="right")
y -= rh + 0.05
ax.text(0.3, y - 0.05, "Device (xczu9eg-2)", fontsize=12.5, color=MUTED, va="center")
for k, x in COLX:
    ax.text(x, y - 0.05, f"{CAP[k]:,}", fontsize=12.5, color=MUTED, va="center", ha="right")
save(fig, f"litegraft_v338_{BUILD}_utilization_table")
plt.close(fig)
with open(os.path.join(OUT, f"litegraft_v338_{BUILD}_utilization_table.csv"), "w") as fh:
    fh.write("module,level,DSP48,LUT,FF,BRAM18K\n")
    for lab, lvl, v, col in ROWS:
        fh.write(f"\"{lab}\",{lvl},{v['DSP48']},{v['LUT']},{v['FF']},{v['BRAM18K']}\n")
    fh.write(f"Total,total,{TOT['DSP48']},{TOT['LUT']},{TOT['FF']},{TOT['BRAM18K']}\n")

# ------------------------------------------------------------------ 3. LUT history
VER = ["v3.3.4", "v3.3.5", "v3.3.6", "v3.3.7", "v3.3.8"]
LUT5 = [187583, 216592, 201906, 185936, 176134]          # 5 ns csynth
LUT4 = [None, 219752, 206862, 189964, 179044]            # 4 ns csynth
DSP5 = [1252, 1508, 1508, 1540, 1558]
FPS200 = [29.8, 40.7, 40.7, 40.7, 40.7]                  # cycle model, 224x784
NOTE = ["start", "PW 16x48 +\n4-px packing", "PW chains,\nadder-free packing",
        "epilogue\non DSP", "correlation\ntrims"]
fig = plt.figure(figsize=(16, 6.6), dpi=100)
ax = fig.add_axes([0.07, 0.17, 0.60, 0.72])
x = list(range(len(VER)))
p5 = [100 * v / CAP["LUT"] for v in LUT5]
ax.plot(x, p5, color="#128C82", lw=2.6, marker="o", ms=10, label="LUT @ 200 MHz (5 ns)")
x4 = [i for i, v in enumerate(LUT4) if v]
ax.plot(x4, [100 * LUT4[i] / CAP["LUT"] for i in x4], color="#2563A8", lw=2.2,
        ls=(0, (5, 2.5)), marker="s", ms=8, label="LUT @ 250 MHz (4 ns)")
ax.plot(x, [100 * v / CAP["DSP48"] for v in DSP5], color="#D4517A", lw=2.0,
        ls=(0, (1, 1.6)), marker="D", ms=7, label="DSP (both clocks)")
for i, v in enumerate(p5):
    ax.annotate(f"{v:.1f}%", (i, v), xytext=(0, -24) if i < len(p5) - 1 else (12, -16),
                textcoords="offset points", ha="center" if i < len(p5) - 1 else "left", fontsize=13, fontweight="bold", color="#128C82")
ax.axhline(LUT_GOAL_PCT, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(len(VER) - 0.55, LUT_GOAL_PCT + 0.6, f"LUT goal {LUT_GOAL_PCT}%", color=MUTED,
        ha="right", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels([f"{v}\n{n}" for v, n in zip(VER, NOTE)], fontsize=11.5, color=INK)
ax.set_ylim(40, 90); ax.set_ylabel("% of xczu9eg-2", fontsize=14, color=INK)
ax.tick_params(axis="y", labelsize=12, colors=MUTED)
ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower left", frameon=False, fontsize=12.5)
bx = fig.add_axes([0.74, 0.17, 0.23, 0.72])
bx.bar(["v3.3.4", "v3.3.8\n200 MHz", "v3.3.8\n250 MHz"], [29.8, 40.7, 50.9],
       color=["#A9B4BE", "#128C82", "#2563A8"], width=0.6)
for i, v in enumerate([29.8, 40.7, 50.9]):
    bx.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=14, fontweight="bold", color=INK)
bx.set_ylim(0, 60); bx.set_ylabel("fps at 224x784 (cycle model)", fontsize=13, color=INK)
bx.tick_params(labelsize=11.5, colors=INK)
bx.yaxis.grid(True, color=GRID, lw=1); bx.set_axisbelow(True)
for s in ("top", "right"):
    bx.spines[s].set_visible(False)
save(fig, "litegraft_v338_lut_history")
plt.close(fig)
print("done:", BUILD, D["clock"])
