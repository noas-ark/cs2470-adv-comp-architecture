"""Explainer figure: which inputs fit in which L2, and how often each input byte gets reused.

Teaches the mechanism behind the sweep before any result is shown. Numbers are
from the handout's workload descriptions and the L2 config files, not from runs.

Usage: python plot_explainer.py   (run from lab6-accelsim/code/)
Writes ../images/l2_footprint_explained.png
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from style import AMBER, CYAN, GRID, INK, MINT, MUTED, PANEL, PINK, VIOLET, footer, header, rounded_bars

IMG = Path(__file__).resolve().parent.parent / "images"
IMG.mkdir(exist_ok=True)

SIZES = [0.78125, 1.5625, 3.125, 6.25, 12.5, 25, 50, 100]

# (label, input footprint MiB, output MiB, color)
WL = [
    ("GEMV", 8 + 4 / 1024, 8 / 1024, CYAN),      # 2048x2048 BF16 matrix + 2048 vector; FP32 out 8 KiB
    ("GEMM", 4, 2, PINK),                        # two 1024x1024 BF16 inputs, BF16 output
    ("Stencil", 4, 4, VIOLET),                   # 1024x1024 FP32 in, same out
    ("COPY", 16, 16, AMBER),                     # 4M FP32 in, same out (DRAM sweep only)
]

fig = plt.figure(figsize=(11.5, 5.0))
axL = fig.add_axes([0.07, 0.16, 0.55, 0.62])
axR = fig.add_axes([0.70, 0.16, 0.27, 0.62])

# ---- left: capacity ladder vs input footprint ----
axL.set_xscale("log", base=2)
axL.set_xlim(0.55, 140)
axL.set_ylim(-0.6, len(WL) - 0.4)
for s in SIZES:
    axL.axvline(s, color=GRID, lw=0.9, zorder=0)
for i, (name, inp, out, c) in enumerate(WL[::-1]):
    y = i
    axL.barh(y, inp, left=0.55, height=0.42, color=c, alpha=0.85, zorder=3)
    axL.plot([inp + out], [y], marker="|", ms=16, mew=2, color=c, zorder=4)
    axL.text(inp * 1.07, y + 0.28, f"inputs {inp:.3g} MiB", color=INK, fontsize=8.5, va="center")
    axL.text((inp + out) * 1.07, y - 0.27, f"+ output = {inp + out:.3g} MiB", color=MUTED, fontsize=7.5,
             va="center")
    # first capacity that holds the whole input set
    fit = next((s for s in SIZES if s >= inp), None)
    axL.text(0.6, y, name, color="#0b1220", fontsize=10, fontweight="bold", va="center", ha="left", zorder=5)
    if fit:
        axL.plot([fit], [y], marker="o", ms=7, color=MINT, mec=PANEL, mew=1.2, zorder=6)
axL.set_yticks([])
axL.set_xticks(SIZES)
axL.set_xticklabels([f"{s:g}" for s in SIZES])
axL.set_xlabel("L2 capacity (MiB, log2 scale). Grey lines = the 8 configs in the sweep", fontsize=9)
for s in ("top", "right", "left"):
    axL.spines[s].set_visible(False)
axL.tick_params(length=0, labelsize=8)
axL.set_title("Bar = input data the run preloads into L2. Green dot = smallest L2 that holds it",
              fontsize=10, loc="left", color=INK, fontweight="bold", pad=8)

# ---- right: reuse per input byte ----
names = ["GEMV\nmatrix", "GEMV\nvector", "GEMM\nA, B", "Stencil\ngrid", "COPY\nsrc"]
reuse = [1, 2048, 1024, 5, 1]
cols = [CYAN, CYAN, PINK, VIOLET, AMBER]
axR.set_yscale("log")
axR.bar(range(len(reuse)), reuse, color=cols, width=0.55, zorder=3)
for i, v in enumerate(reuse):
    axR.text(i, v * 1.25, f"{v:,}x", ha="center", va="bottom", color=INK, fontsize=9, fontweight="bold")
axR.set_ylim(0.5, 20000)
axR.set_xticks(range(len(reuse)))
axR.set_xticklabels(names, fontsize=8)
axR.grid(axis="y", color=GRID, lw=0.8, zorder=0)
axR.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
for s in ("top", "right", "left"):
    axR.spines[s].set_visible(False)
axR.tick_params(length=0, labelsize=8)
axR.set_title("Times each input element is used", fontsize=10, loc="left", color=INK,
              fontweight="bold", pad=8)

fig.text(0.02, 0.965, "A bigger L2 only helps data that is both reused and able to stay",
         fontsize=15, fontweight="bold", color=INK, va="top")
fig.text(0.02, 0.905, "GEMM's 4 MiB of inputs is used 1,024x and fits from 6.25 MiB. GEMV's 8 MiB matrix is read once, "
       "so capacity can only save the preloaded copy.",
         fontsize=10, color=MUTED, va="top")
footer(fig, "Footprints from the lab 6 handout (BF16 GEMV/GEMM, FP32 stencil/COPY). L2 sizes from configs/l2-*.config: "
            "80 slices x {4..512} sets x 128 B lines x 20 ways. Reuse counts are algorithmic, ignoring tiling.")
fig.savefig(IMG / "l2_footprint_explained.png", dpi=170)
print("wrote", IMG / "l2_footprint_explained.png")
