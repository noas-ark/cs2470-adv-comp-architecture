"""Parse every Accel-Sim run under runs/ into two tidy CSVs.

The course's summarize.py gives cycles and DRAM reads; this adds the other counters
the report leans on (L2 hit rate, DRAM writes, IPC, average memory latency).
Cycle and DRAM-read values are cross-checked against summarize.py's CSVs.

Usage: python parse_runs.py   (run from lab6-accelsim/code/)
Reads  ../runs/results/*/simulation.log and ../runs/results-bandwidth/*/simulation.log
Writes ../l2_sweep.csv and ../dram_sweep.csv
"""
import csv
import re
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
RUNS = LAB / "runs"


def last(name, text):
    """Final cumulative value of a 'name = number' counter (last occurrence wins)."""
    m = re.findall(r"^\s*" + re.escape(name) + r"\s*=\s*([-\d.e+]+)", text, re.M)
    return float(m[-1]) if m else None


def parse(log):
    s = log.read_text(errors="replace")
    cfg = (log.parent / "gpgpusim.config").read_text()
    sets, line, ways = map(int, re.search(r"^-gpgpu_cache:dl2\s+S:(\d+):(\d+):(\d+)", cfg, re.M).groups())
    n_mem = int(re.search(r"^-gpgpu_n_mem\s+(\d+)", cfg, re.M)[1])
    n_sub = int(re.search(r"^-gpgpu_n_sub_partition_per_mchannel\s+(\d+)", cfg, re.M)[1])
    clocks = [float(x) for x in re.search(r"^-gpgpu_clock_domains\s+([\d.:]+)", cfg, re.M)[1].split(":")]
    simple = int(re.search(r"^-gpgpu_simple_dram_model\s+(\d+)", cfg, re.M)[1])
    hit = last("L2_cache_stats_breakdown[GLOBAL_ACC_R][HIT]", s) or 0
    miss = (last("L2_cache_stats_breakdown[GLOBAL_ACC_R][MISS]", s) or 0) + \
           (last("L2_cache_stats_breakdown[GLOBAL_ACC_R][SECTOR_MISS]", s) or 0)
    tot_r = last("L2_cache_stats_breakdown[GLOBAL_ACC_R][TOTAL_ACCESS]", s) or 0
    cycles = last("gpu_tot_sim_cycle", s)
    return {
        "run": log.parent.name,
        "l2_mib": n_mem * n_sub * sets * line * ways / 2**20,
        "core_mhz": clocks[0],
        "dram_mhz": clocks[3],
        "simple_dram_model": simple,
        "cycles": int(cycles),
        "modeled_us": cycles / clocks[0],
        "instructions": int(last("gpu_tot_sim_insn", s)),
        "ipc": last("gpu_tot_ipc", s),
        "dram_reads": int(last("total dram reads", s)),
        "dram_writes": int(last("total dram writes", s)),
        "l2_global_reads": int(tot_r),
        "l2_global_read_hits": int(hit),
        "l2_global_read_misses": int(miss),
        "l2_read_hit_rate": hit / tot_r if tot_r else None,
        "l2_miss_rate_all": last("L2_total_cache_miss_rate", s),
        "avg_mem_latency": last("averagemflatency", s),
        "host_seconds": int((log.parent / "host-seconds.txt").read_text().strip()),
    }


def dump(rows, path):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")


def check(rows, course_csv):
    """Our cycles and DRAM reads must equal summarize.py's, row for row."""
    if not course_csv.exists():
        print("no", course_csv.name, "to cross-check")
        return
    ref = {r["run"]: r for r in csv.DictReader(course_csv.open())}
    bad = [r["run"] for r in rows
           if int(ref[r["run"]]["cycles"]) != r["cycles"] or int(ref[r["run"]]["DRAM_reads"]) != r["dram_reads"]]
    print(f"cross-check vs {course_csv.name}: {len(rows) - len(bad)}/{len(rows)} match", bad or "")


WL_ORDER = {"gemv": 0, "gemm": 1, "stencil": 2, "copy": 3}

l2 = [parse(p) for p in (RUNS / "results").glob("*/simulation.log")]
for r in l2:
    r["workload"] = r["run"].split("-")[0]
l2.sort(key=lambda r: (WL_ORDER[r["workload"]], r["l2_mib"]))
l2 = [{"workload": r.pop("workload"), **r} for r in l2]
dump(l2, LAB / "l2_sweep.csv")
check(l2, RUNS / "results" / "summary.csv")

bw = [parse(p) for p in (RUNS / "results-bandwidth").glob("*/simulation.log")]
for r in bw:
    r["workload"] = r["run"].split("-")[0]
    r["dram_mult"] = float(re.search(r"dram-([\d.]+)x", r["run"])[1])
bw.sort(key=lambda r: (WL_ORDER[r["workload"]], r["dram_mult"]))
bw = [{"workload": r.pop("workload"), "dram_mult": r.pop("dram_mult"), **r} for r in bw]
dump(bw, LAB / "dram_sweep.csv")
check(bw, RUNS / "results-bandwidth" / "summary.csv")
