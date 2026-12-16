"""Slide figures for LiteGRAFT v3.3.4: resource utilization + EPE per iteration.

Usage: python3 fig_v334_slides.py <out_dir>
Numbers: v3.3.4 csynth (syn_report-20261215T214825-ff2e, lg_accel_top_csynth.rpt)
and the Dec 15 OSC EPE run (100 held-out pairs).
"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["svg.fonttype"] = "none"

INK, MUTED, GRID, TEAL_BAR = "#14273A", "#5F6E7D", "#E6E9EC", "#128C82"

# ---------------------------------------------------------------- utilization
CAP = {"DSP48": 2520, "LUT": 274080, "FF": 548160, "BRAM18K": 1824}
# Instance rows of lg_accel_top_csynth.rpt (v3.3.4).  Top-level weight buffers,
# AXI masters, control, param loader and top FSM go to "Param loader + glue",
# as on the v3.2 slide.  upsx_V_* buffers (18 BRAM) and ups_load_ex go to Upsampler.
CATS = [  # name, colour, (DSP, LUT, FF, BRAM18K)
    ("Conv engine (DW/PW/epilogue)", "#128C82", (1021, 112364, 122121, 385)),
    ("Correlation",                  "#2563A8", (128, 36298, 35855, 142)),
    ("Upsampler",                    "#D4517A", (24, 17749, 17565, 154)),
    ("Resize",                       "#EE9A40", (68, 5880, 3535, 46)),
    ("Disparity update",             "#7B5EA7", (8, 3587, 3724, 0)),
    ("Param loader + glue",          "#A9B4BE", (3, 11705, 27327, 268)),
]
TOT = {"DSP48": 1252, "LUT": 187583, "FF": 210127, "BRAM18K": 995}
RES = ["DSP48", "LUT", "FF", "BRAM18K"]
for i, r in enumerate(RES):
    assert sum(c[2][i] for c in CATS) == TOT[r], r

fig = plt.figure(figsize=(16, 9), dpi=100)
fig.add_artist(Rectangle((0, 0.978), 1, 0.022, transform=fig.transFigure,
                         color=TEAL_BAR, lw=0))
fig.text(0.04, 0.885, "Resource Utilization: LiteGRAFT v3.3.4 (ZCU102)",
         fontsize=30, color="black", va="center")
fig.text(0.04, 0.825, "Vitis HLS 2020.2 csynth, pre-implementation. Single synthesis "
         "of lg_accel_top on xczu9eg-2 at 5 ns; place-and-route results may differ.",
         fontsize=12.5, color=MUTED, va="center")

ax = fig.add_axes([0.13, 0.20, 0.62, 0.50])
ys = list(range(len(RES)))[::-1]
for y, r in zip(ys, RES):
    left = 0.0
    for name, col, v in CATS:
        w = 100.0 * v[RES.index(r)] / CAP[r]
        if w > 0:
            ax.barh(y, w, left=left, height=0.44, color=col, edgecolor="white", lw=0.8)
        left += w
    used = TOT[r]
    ax.text(101.5, y, f"{used:,} / {CAP[r]:,}  ({100*used/CAP[r]:.1f}%)",
            va="center", ha="left", fontsize=15, fontweight="bold", color=INK)
    ax.text(-0.5, y, r, va="center", ha="right", fontsize=17,
            fontweight="bold", color=INK, transform=ax.transData)
ax.axvline(100, color="#E5484D", lw=1.2, clip_on=False, zorder=5)
ax.text(100, len(RES) - 0.42, "device capacity", color="#E5484D",
        ha="right", va="bottom", fontsize=11)
ax.axvline(80, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(79.3, len(RES) - 0.42, "LUT goal 80%", color=MUTED, ha="right",
        va="bottom", fontsize=11)
ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(RES) - 0.3)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=MUTED, fontsize=11)
ax.set_yticks([])
ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#C9D0D6")
ax.tick_params(axis="x", length=3, color="#C9D0D6")

handles = [Rectangle((0, 0), 1, 1, color=c) for _, c, _ in CATS]
fig.legend(handles, [n for n, _, _ in CATS], loc="center left",
           bbox_to_anchor=(0.06, 0.77), ncol=6, frameon=False, fontsize=13.5,
           handlelength=1.6, handleheight=1.6, columnspacing=1.6, labelcolor=INK)
fig.text(0.5, 0.115, "csynth totals: 1,252 DSP  |  187,583 LUT  |  210,127 FF  |  "
         "995 BRAM18K.   Est. clock 3.65 ns, all loops II=1.",
         ha="center", fontsize=17, fontweight="bold", color=INK)
fig.text(0.5, 0.065, "Upsampler (UPS opcode) included.  32x96 RTL co-simulation PASS "
         "(bit-exact vs. C reference).", ha="center", fontsize=13, color=MUTED)
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"litegraft_v334_utilization.{ext}"))
# plot only: drop slide title, subtitle, footer and top bar
for t in list(fig.texts):
    t.remove()
for a in list(fig.artists):
    a.remove()
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"litegraft_v334_utilization_plot.{ext}"),
                bbox_inches="tight", pad_inches=0.15, dpi=150 if ext == "png" else 100)
plt.close(fig)

# ---------------------------------------------------------------- EPE
it = [1, 2, 3]
SER = [  # label, values, colour, linestyle
    ("FP32",                          [0.498, 0.394, 0.372], "#5B4694", (0, (1, 1.6))),
    ("Calibrated INT8 (hardware-exact)", [0.553, 0.468, 0.475], "#B04A1C", (0, (5, 2.5))),
    ("QAT INT8 (hardware-exact)",     [0.535, 0.427, 0.404], "#006E80", "-"),
]
fig = plt.figure(figsize=(16, 9), dpi=100)
fig.text(0.077, 0.925, "EPE Measurement", fontsize=40, va="center", color="black")
ax = fig.add_axes([0.175, 0.19, 0.61, 0.6])
ax.set_title("Disparity refinement · 100 held-out stereo pairs · FP32 vs INT8",
             fontsize=19, pad=14)
for lab, v, c, ls in SER:
    ax.plot(it, v, color=c, ls=ls, lw=2.4, marker="o", ms=11, label=lab)
    ax.annotate(f"{v[-1]:.3f}", (3, v[-1]), xytext=(14, 0), textcoords="offset points",
                va="center", fontsize=14, color=c, fontweight="bold")
ax.set_xticks(it); ax.set_xlim(0.85, 3.15)
ax.set_ylim(0.34, 0.58)
ax.set_yticks([0.35, 0.40, 0.45, 0.50, 0.55])
ax.tick_params(labelsize=15)
ax.set_xlabel("Recurrent iteration", fontsize=16)
ax.set_ylabel("Pixel-weighted EPE (px)", fontsize=16)
ax.yaxis.grid(True, color="#EEEEEE", lw=1.2); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=False, fontsize=16, handlelength=2.4)
fig.text(0.175, 0.07, "QAT closes 0.071 px of the 0.103 px INT8 gap at iteration 3 "
         "(0.475 → 0.404 vs FP32 0.372).", fontsize=14, color=MUTED)
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"litegraft_v334_epe.{ext}"))
for t in list(fig.texts):
    t.remove()
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"litegraft_v334_epe_plot.{ext}"),
                bbox_inches="tight", pad_inches=0.15, dpi=150 if ext == "png" else 100)
plt.close(fig)
print("ok")

# ---------------------------------------------------------------- breakdown table
# (BRAM18K, DSP, FF, LUT) straight from the per-module csynth reports.
R = lambda b, d, f, l: {"BRAM18K": b, "DSP48": d, "FF": f, "LUT": l}
def sub(a, *bs):
    return {k: a[k] - sum(b[k] for b in bs) for k in a}
conv, dw3, dw7 = R(385, 1021, 122121, 112364), R(180, 176, 30833, 27181), R(16, 204, 19324, 21039)
pw, ep = R(0, 513, 40443, 22602), R(0, 128, 23243, 35786)
ups = R(154, 24, 17565, 17749)       # ups_op + ups_load_ex + upsx_V buffers
uf, ul, ud, ua = R(12, 0, 6083, 6002), R(0, 18, 1883, 1785), R(4, 6, 2089, 1911), R(0, 0, 1538, 2541)
glue = R(268, 3, 27327, 11705)
ldp = R(0, 1, 15837, 1861)
axi = R(108, 0, 4405 + 380 + 112, 5260 + 680 + 168)  # 5 m_axi + 2 s_axi
wbuf = R(160, 0, 2304, 288)                          # dwb/dwm/dww/epb/epm/pww
ROWS = [  # label, values, colour (None = sub-row)
    ("Conv engine (DW/PW/epilogue)", conv, "#128C82"),
    ("DW 3x3 rows", dw3, None), ("DW 7x7 rows", dw7, None),
    ("PW stage (16x32 MAC array)", pw, None), ("Epilogue stage", ep, None),
    ("Stream readers/writer + FIFOs", sub(conv, dw3, dw7, pw, ep), None),
    ("Correlation", R(142, 128, 35855, 36298), "#2563A8"),
    ("Upsampler", ups, "#D4517A"),
    ("Front end", uf, None), ("Subpixel lanes", ul, None),
    ("Divider", ud, None), ("Output assembly", ua, None),
    ("DDR readers/writer, buffers, FIFOs", sub(ups, uf, ul, ud, ua), None),
    ("Resize", R(46, 68, 3535, 5880), "#EE9A40"),
    ("Disparity update", R(0, 8, 3724, 3587), "#7B5EA7"),
    ("Param loader + glue", glue, "#A9B4BE"),
    ("Conv param loader", ldp, None), ("AXI masters + control", axi, None),
    ("Weight buffers (DW/PW/epilogue)", wbuf, None),
    ("Top-level FSM + misc", sub(glue, ldp, axi, wbuf), None),
]
for r in ROWS:
    assert min(r[1].values()) >= 0, r
assert all(sum(r[1][k] for r in ROWS if r[2]) == TOT[k] for k in TOT)

fig = plt.figure(figsize=(14, 9.6), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 14); ax.set_ylim(0, 9.6)
COLX = [("DSP48", 7.0), ("LUT", 9.2), ("FF", 11.4), ("BRAM18K", 13.4)]
y = 9.25; rh = 0.36
ax.text(0.3, y, "Module", fontsize=14, fontweight="bold", color=INK, va="center")
for k, x in COLX:
    ax.text(x, y, k, fontsize=14, fontweight="bold", color=INK, va="center", ha="right")
ax.plot([0.25, 13.75], [y - 0.24, y - 0.24], color=INK, lw=1.4)
y -= 0.55
def cell(v, k, bold):
    return f"{v:,}  ({100 * v / CAP[k]:.1f}%)" if v else "–"
for lab, v, col in ROWS:
    top = col is not None
    if top and y < 8.6:
        ax.plot([0.25, 13.75], [y + rh / 2 + 0.05] * 2, color="#D5DADF", lw=0.8)
    if top:
        ax.add_patch(Rectangle((0.3, y - 0.11), 0.22, 0.22, color=col))
        ax.text(0.65, y, lab, fontsize=13, fontweight="bold", color=INK, va="center")
    else:
        ax.text(0.95, y, lab, fontsize=12, color=MUTED, va="center")
    for k, x in COLX:
        ax.text(x, y, cell(v[k], k, top), fontsize=13 if top else 12,
                fontweight="bold" if top else "normal",
                color=INK if top else MUTED, va="center", ha="right")
    y -= rh + (0.04 if top else 0)
y -= 0.02
ax.plot([0.25, 13.75], [y + rh / 2 + 0.02] * 2, color=INK, lw=1.4)
ax.text(0.3, y - 0.05, "Total (lg_accel_top)", fontsize=13.5, fontweight="bold",
        color=INK, va="center")
for k, x in COLX:
    ax.text(x, y - 0.05, cell(TOT[k], k, True), fontsize=13.5, fontweight="bold",
            color=INK, va="center", ha="right")
y -= rh + 0.05
ax.text(0.3, y - 0.05, "Device (xczu9eg-2)", fontsize=12.5, color=MUTED, va="center")
for k, x in COLX:
    ax.text(x, y - 0.05, f"{CAP[k]:,}", fontsize=12.5, color=MUTED, va="center", ha="right")
fig.savefig(os.path.join(OUT, "litegraft_v334_utilization_table.png"),
            bbox_inches="tight", pad_inches=0.15, dpi=150)
fig.savefig(os.path.join(OUT, "litegraft_v334_utilization_table.svg"),
            bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
with open(os.path.join(OUT, "litegraft_v334_utilization_table.csv"), "w") as fh:
    fh.write("module,level,DSP48,LUT,FF,BRAM18K\n")
    for lab, v, col in ROWS:
        fh.write(f"\"{lab}\",{'part' if col else 'sub'},{v['DSP48']},{v['LUT']},{v['FF']},{v['BRAM18K']}\n")
    fh.write(f"Total,total,{TOT['DSP48']},{TOT['LUT']},{TOT['FF']},{TOT['BRAM18K']}\n")
print("table ok")
