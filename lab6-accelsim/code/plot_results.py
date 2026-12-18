"""Results figures for Lab 6 from l2_sweep.csv and dram_sweep.csv.

Usage: python plot_results.py   (run from lab6-accelsim/code/)
Writes ../images/q2_cycles_vs_l2.png, ../images/q2_dram_reads_vs_l2.png,
       ../images/q3_reads_vs_cycles.png, ../images/q5_speedup_vs_dram.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from style import AMBER, CYAN, GRID, INK, MUTED, PANEL, PINK, VIOLET, footer

LAB = Path(__file__).resolve().parent.parent
IMG = LAB / "images"
SIZES = [0.78125, 1.5625, 3.125, 6.25, 12.5, 25, 50, 100]
COL = {"gemv": CYAN, "gemm": PINK, "stencil": VIOLET, "copy": AMBER}
NICE = {"gemv": "GEMV", "gemm": "GEMM", "stencil": "Stencil", "copy": "COPY"}

# Provenance is filled from the command line so the footer names the real jobs.
JOBS = sys.argv[1] if len(sys.argv) > 1 else "see runs/"
PROV = (f"HUIT academic cluster, node general-dy-general-cr-1, {JOBS}. "
        f"Accel-Sim 7ba54de / GPGPU-Sim 4195dd4 (course install). Raw logs: lab6-accelsim/runs/")

l2 = list(csv.DictReader((LAB / "l2_sweep.csv").open()))
bw = list(csv.DictReader((LAB / "dram_sweep.csv").open()))


def series(rows, wl, x, y):
    pts = sorted((float(r[x]), float(r[y])) for r in rows if r["workload"] == wl)
    return [p[0] for p in pts], [p[1] for p in pts]


def style_ax(ax):
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=8)


def head(fig, title, sub):
    fig.text(0.02, 0.965, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.905, sub, fontsize=9.5, color=MUTED, va="top")


def l2_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels([f"{s:g}" for s in SIZES])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("L2 capacity (MiB, log2 scale)", fontsize=9)


def fmt_k(v):
    return f"{v / 1e3:.0f}k" if v >= 1e3 else f"{v:.0f}"


def full(v):
    return f"{v:,.0f}"


# label offsets (points) per workload so the 3 series' value labels don't collide
OFF = {"gemv": (0, 8), "gemm": (0, -13), "stencil": (0, 8), "copy": (0, 8)}


# ---------- Q2a: cycles vs L2 capacity, one panel per workload so each scale is readable ----------
def per_workload_panels(metric, ylabel, fname, title, sub, annotate_speedup):
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, wl in zip(axs, ["gemv", "gemm", "stencil"]):
        xs, ys = series(l2, wl, "l2_mib", metric)
        ax.plot(xs, ys, marker="o", ms=5, lw=2, color=COL[wl], mec=PANEL, mew=1.2, zorder=3)
        for i, (x, y) in enumerate(zip(xs, ys)):
            ax.annotate(full(y), (x, y), textcoords="offset points",
                        xytext=(0, 8 if i % 2 == 0 else -14), ha="center", fontsize=6.8, color=INK)
        lo, hi = min(ys), max(ys)
        pad = (hi - lo) * 0.18 or hi * 0.05
        ax.set_ylim(max(0, lo - pad), hi + pad)
        l2_axis(ax)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: full(v)))
        style_ax(ax)
        t = NICE[wl]
        if annotate_speedup:
            t += f"   {ys[0] / ys[-1]:.2f}x from 0.78 to 100 MiB"
        else:
            t += f"   {ys[0] / max(ys[-1], 1):.1f}x fewer reads" if ys[-1] < ys[0] else ""
        ax.set_title(t, fontsize=10, loc="left", color=INK, fontweight="bold", pad=8)
    head(fig, title, sub)
    footer(fig, PROV)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86), w_pad=2)
    fig.savefig(IMG / fname, dpi=170)
    print("wrote", fname)


# The combined plot the handout asks for (all 3 on one axis), plus the per-workload view.
def combined(metric, ylabel, fname, title, sub, logy):
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    allv = {wl: series(l2, wl, "l2_mib", metric) for wl in ["gemv", "gemm", "stencil"]}
    span = max(max(v[1]) for v in allv.values()) - min(min(v[1]) for v in allv.values())
    for wl in ["gemv", "gemm", "stencil"]:
        xs, ys = allv[wl]
        ax.plot(xs, ys, marker="o", ms=5, lw=2, color=COL[wl], mec=PANEL, mew=1.2, zorder=3, label=NICE[wl])
        for i, (x, y) in enumerate(zip(xs, ys)):
            # label above unless a neighbouring series sits just above this point: then below
            near_above = any(0 < allv[o][1][i] - y < 0.12 * span for o in allv if o != wl)
            ax.annotate(full(y), (x, y), textcoords="offset points", xytext=(0, -13 if near_above else 7),
                        ha="center", fontsize=6.6, color=COL[wl])
    l2_axis(ax)
    if logy:
        ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_k(v)))
    ax.set_ylabel(ylabel, fontsize=9)
    style_ax(ax)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="best")
    head(fig, title, sub)
    footer(fig, PROV)
    fig.tight_layout(rect=(0, 0.04, 1, 0.87))
    fig.savefig(IMG / fname, dpi=170)
    print("wrote", fname)


if __name__ == "__main__":
    import json
    T = json.loads((Path(__file__).resolve().parent / "titles.json").read_text())
    combined("cycles", "Simulated cycles (core clock)", "q2_cycles_vs_l2.png", *T["cycles"], logy=False)
    per_workload_panels("cycles", "Simulated cycles", "q2_cycles_vs_l2_panels.png", *T["cycles_panels"], True)
    combined("dram_reads", "DRAM read requests (32 B sectors)", "q2_dram_reads_vs_l2.png", *T["reads"], logy=False)

    # ---------- Q3: normalized cycles vs normalized DRAM reads ----------
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.plot([0, 1.05], [0, 1.05], ls="--", lw=1, color=MUTED, zorder=2)
    ax.text(0.42, 0.33, "proportional line: half the reads, half the cycles", color=MUTED, fontsize=8, rotation=0)
    for wl in ["gemv", "gemm", "stencil"]:
        rows = sorted((r for r in l2 if r["workload"] == wl), key=lambda r: float(r["l2_mib"]))
        r0 = rows[0]
        xs = [float(r["dram_reads"]) / float(r0["dram_reads"]) for r in rows]
        ys = [float(r["cycles"]) / float(r0["cycles"]) for r in rows]
        ax.plot(xs, ys, marker="o", ms=5, lw=1.6, color=COL[wl], mec=PANEL, mew=1.2, zorder=3, label=NICE[wl])
        x, y = xs[-1], ys[-1]
        ax.annotate(f"{NICE[wl]} at 100 MiB: reads x{x:.2f}, cycles x{y:.2f}", (x, y),
                    textcoords="offset points", xytext=(8, -16 if wl == "stencil" else 6), fontsize=7.5, color=COL[wl])
    ax.annotate("all 3 start here (0.78 MiB)", (1, 1), textcoords="offset points", xytext=(-150, 14),
                fontsize=7.5, color=MUTED)
    ax.set_xlim(-0.02, 1.12)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("DRAM reads, relative to the 0.78 MiB run", fontsize=9)
    ax.set_ylabel("Cycles, relative to the 0.78 MiB run", fontsize=9)
    style_ax(ax)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower right")
    head(fig, *T["q3"])
    footer(fig, PROV)
    fig.tight_layout(rect=(0, 0.04, 1, 0.87))
    fig.savefig(IMG / "q3_reads_vs_cycles.png", dpi=170)
    print("wrote q3_reads_vs_cycles.png")

    # ---------- Q5: speedup vs DRAM clock multiplier ----------
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    mults = [0.25, 0.5, 1, 1.5, 2]
    ax.plot(mults, mults, ls="--", lw=1, color=MUTED, zorder=2)
    ax.text(1.55, 1.62, "ideal: speedup = multiplier", color=MUTED, fontsize=8, rotation=0)
    for wl in ["gemv", "gemm", "stencil", "copy"]:
        xs, cyc = series(bw, wl, "dram_mult", "cycles")
        base = cyc[xs.index(1.0)]
        sp = [base / c for c in cyc]
        ax.plot(xs, sp, marker="o", ms=5, lw=2, color=COL[wl], mec=PANEL, mew=1.2, zorder=3, label=NICE[wl])
        dy_hi = {"gemv": 6, "gemm": -15, "stencil": 3, "copy": 6}[wl]
        dy_lo = {"gemv": -4, "gemm": 4, "stencil": -4, "copy": -4}[wl]
        for x, s in zip(xs, sp):
            if x > 1.0:
                ax.annotate(f"{s:.2f}x", (x, s), textcoords="offset points", xytext=(9, dy_hi),
                            fontsize=7.2, color=COL[wl])
            elif x < 1.0:
                ax.annotate(f"{s:.2f}x", (x, s), textcoords="offset points", xytext=(-9, dy_lo),
                            ha="right", fontsize=7.2, color=COL[wl])
    ax.set_xlim(0.05, 2.15)
    ax.set_xticks(mults)
    ax.set_xticklabels([f"{m:g}x" for m in mults])
    ax.set_xlabel("DRAM clock multiplier (baseline 3106 MHz; core, interconnect, L2 clocks fixed)", fontsize=9)
    ax.set_ylabel("Speedup vs 1x (cycles at 1x / cycles)", fontsize=9)
    style_ax(ax)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
    head(fig, *T["q5"])
    footer(fig, PROV)
    fig.tight_layout(rect=(0, 0.04, 1, 0.87))
    fig.savefig(IMG / "q5_speedup_vs_dram.png", dpi=170)
    print("wrote q5_speedup_vs_dram.png")
