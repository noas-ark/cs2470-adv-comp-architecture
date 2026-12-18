# Lab 6: Simulators Part III (Accel-Sim)

CS2470 Advanced Computer Architecture, Fall 2026 · @noa · Dec 17, 2026

Lab instructions: [Simulators Part III, Accel-Sim (Google Doc)](https://docs.google.com/document/d/1K5YG7bz1z-Q4FYHQBq8Ih1ten0fhD3_g2nwpXcDaHVo/edit?usp=sharing)

Code and data: [github.com/noas-ark/cs2470-adv-comp-architecture/tree/main/lab6-accelsim](https://github.com/noas-ark/cs2470-adv-comp-architecture/tree/main/lab6-accelsim)

Raw simulator output from the cluster run: [`runs/results/`](runs/results/) (L2 sweep) and [`runs/results-bandwidth/`](runs/results-bandwidth/) (DRAM sweep), 1 `simulation.log` per run, plus the slurm job logs in [`runs/`](runs/)

We aim to address three questions regarding a GPU's memory hierarchy:

1. If a GPU is equipped with a larger L2 cache, which workloads see a performance boost, and at what size does further increasing the cache capacity yield no additional benefit?
2. Why does execution time not decrease proportionally when a larger cache reduces data traffic to the DRAM?
3. For which workloads is DRAM bandwidth truly critical, and why does doubling the bandwidth not result in halving the execution time?

These questions are significant because L2 capacity and DRAM bandwidth are two of the most expensive components in a GPU's bill of materials (L2 capacity consumes chip area, while DRAM bandwidth requires HBM stacks). This lab offers the most cost-effective way to determine the specific value provided by each of these components.

## Background (mostly for me to make sure I understood)

### What Accel-Sim is doing

Accel-Sim is **trace-based**. Each kernel is executed once on an actual NVIDIA GPU, during which all machine instructions (SASS), including every memory address accessed by the respective warps, are recorded. Accel-Sim then replays this trace through the cycle-accurate timing model of GPGPU-Sim, with the GPU configuration defined in a separate file. Consequently, the *instruction stream* (the instructions, addresses, and launch geometry) remains constant, while only the *hardware* configuration is varied. This allows us to adjust the L2 cache size without the need to recompile the code.

Two aspects should be noted here:

- The simulation runs on CPUs. All values provided here refer to **simulated cycles**, that is, the time the modeled GPU would take to execute the operations, rather than the time the simulator itself required to perform the computation. While the simulator took between 19 seconds and 8.6 minutes per run on the cluster, the execution time for the modeled kernels ranges from 7 to 60 microseconds.
- Since the procedure is deterministic for a given trace and a fixed configuration, there are no error bars. A difference of one cycle represents an actual difference within the model (whether this would manifest the same way on actual hardware is a separate question).

### The GPU being modeled

The configurations are based on an H100-class model. I have taken these from `configs/l2-3.125MiB.config`:

| Setting | Value |
| --- | --- |
| SMs | 132 |
| Memory channels | 40, with 2 L2 slices each, so **80 L2 slices** |
| L2 line | 128 B lines split into four 32 B sectors, 20-way set associative |
| Clocks (core : interconnect : L2 : DRAM) | 1980 : 3960 : 3960 : 3106 MHz |
| Fixed L2 latency | 237 cycles (`-gpgpu_l2_rop_latency`) |

The L2 cache capacity is `80 slices x sets x 128 B x 20 ways`. The sweep varies only the number of sets per slice, ranging from 4 (at 0.78125 MiB) to 512 (at 100 MiB). Consequently, the capacities are calculated as powers of two multiplied by 0.78125. This is noted in the first line of the configuration files (`# Total L2: 100 MiB = 80 subpartitions x 512 sets x 128 bytes x 20 ways`).

*Method:* The maximum DRAM bandwidth I use later is derived from the same file (rather than being looked up from an external source): 40 channels x 8-byte bus width x 2 transfers per DRAM clock cycle (`-dram_data_command_freq_ratio 2`) x 3106 MHz = **1.99 TB/s** at 1x. For the COPY operation (at 0.25x), 93% of this value is achieved (Q5), a sanity check confirming that the derivation is correct.

### What a "DRAM read" is here

The simulator counts DRAM read accesses in units of **32-byte sectors** (rather than in bytes or 128-byte cache lines). So the 8 MiB GEMV matrix is 8 x 2^20 / 32 = **262,144 sectors**, and the GEMV run with the smallest L2 cache size records 262,036 DRAM read accesses. This near-exact correspondence points to the counting unit used and also provides an important insight: at a capacity of 0.78 MiB, the entire matrix is loaded from DRAM.

### Working set, reuse, and the preload

A larger cache is only advantageous if data is (a) used multiple times and (b) still present in the cache when it is reused. The following figure compares the memory footprint of the four workloads against the eight cache capacities and also illustrates the frequency with which the respective input elements are used:

![Which inputs fit in which L2, and how often each is reused](images/l2_footprint_explained.png)

The lab includes a specific feature that significantly influences the interpretation of the results: **the input data is loaded into the L2 cache before the kernel begins execution** (as stated in the starter README: "Recorded input copies preload L2 before kernel execution, so these are not cold-cache experiments"). Consequently, even the matrix in a GEMV operation, which is read only once, can be supplied entirely from the L2 cache, provided it remains there until the moment of the read access. Without this preloading, a GEMV operation would derive no benefit whatsoever from a larger L2 cache (with the exception of the vector).

### Why a cache slightly smaller than a stream gets almost nothing

This detail is significant for the GEMV operation. If one were to read through an array sequentially with a cache capable of holding, for example, 80% of that array, one might expect an 80% hit rate. However, when using the LRU (Least Recently Used) replacement policy, the hit rate is actually close to 0%. If the array has been preloaded into the cache in the same order, then by the time the kernel accesses the first element (element 0), that element has already been evicted from the cache to make room for subsequent data. Every cache miss then results in the removal of the oldest cache line, which is precisely the line the kernel needs next. The cache only provides a genuine advantage when the entire data stream can fit within it. This is the classic "LRU cliff," and the hit rate for the GEMV operation in Part III follows this pattern almost exactly.

### Two DRAM models

The L2 sweep uses the **simple** DRAM model from GPGPU-Sim (`-gpgpu_simple_dram_model 1`), which functions as a pipeline with fixed latency and fixed bandwidth. The DRAM sweep switches to the **detailed** model (`0`), which simulates memory banks, row activations, and command timings in terms of DRAM cycles. As the handout explains, changing the DRAM clock frequency therefore changes both bandwidth and timing. This also means that the two sweeps do not yield identical results for the same hardware (see the aside in Q5).

## Setup

- **Cluster:** HUIT academic cluster, accessible via Open OnDemand. Interactive shell on node `general-dy-general-cr-1` (slurm job 34029) via `srun -p general -c 8 --mem=16G --pty bash`. Both sweeps were executed as batch jobs on the same node: **job 34030** (L2 sweep, 26 min 26 sec) and **job 34031** (DRAM sweep, 40 min 30 sec), both `COMPLETED` according to `sacct` ([`runs/sacct.txt`](runs/sacct.txt)). CPU-only execution, no GPU involvement
- **Simulator:** The shared installation provided for the course (`source ~/169291/accel-sim/activate.sh`), an Apptainer container based on Ubuntu 24.04 / CUDA 12.8. Pinned revisions (as per the installation's README): **Accel-Sim `7ba54ded60c4ba0083410c37d22d719166acd6dc`**, **GPGPU-Sim `4195dd4f229cbf03f4f38c49139ae94d01d23f03`**
- **Traces:** BF16 cuBLAS traces for GEMV and GEMM, as well as FP32 traces for stencil and COPY, taken from the shared installation. The kernels included in these traces are: GEMV `nvjet_tss_64x8_64x16_4x1_v_bz_TNT` (grid 4x8 = **32 CTAs**, 384 threads), GEMM `nvjet_tst_128x64_64x8_1x2_h_bz_TNT` (128 CTAs), stencil `stencil<0>` (512 CTAs with 256 threads each), and COPY `copy_kernel` (16,384 CTAs with 256 threads each)
- **Input data:** The original starter configurations, left unchanged. I executed the scripts provided in the handout (`./run-sweep.sh`, `./run-bandwidth-sweep.sh`) within sbatch wrappers ([`runs/*.sbatch`](runs/)) to ensure that the runs would continue even if the connection to the browser-based shell were interrupted
- **Metrics reported:** `gpu_tot_sim_cycle` (simulated core clock cycles) for performance and `total dram reads` for memory traffic, the same two counters the course's `summarize.py` reads. `code/parse_runs.py` re-parses all log files and additionally extracts the L2 cache hit rate, DRAM write accesses, and average memory latency. A comparison with the CSV files from `summarize.py` confirms that **44 out of 44 rows match** on cycles and DRAM read accesses
- **Files:** [`l2_sweep.csv`](l2_sweep.csv) and [`dram_sweep.csv`](dram_sweep.csv) contain the parsed results, `code/plot_*.py` generate all figures, and `code/starter/` contains a copy of the run scripts and configurations exactly as they were used on the cluster

## Part I: Predict the effect of L2 capacity

I wrote these predictions based on the sizes given in the handout, before I knew the results, which is precisely what is illustrated in the explanatory figure above.

- **GEMV:** The matrix is 8 MiB in size and is read exactly once. Consequently, a larger L2 cache can only help by keeping the preloaded matrix in the cache until it is read. I expected little change until the matrix fits entirely into the cache (12.5 MiB, the first size above 8 MiB). Beyond this point, I expected the number of DRAM read accesses to drop sharply and performance to increase significantly, as GEMV is a classic memory-bound operation, and then to stay flat beyond 12.5 MiB.
- **GEMM:** 4 MiB of input data, with each element being used 1,024 times. Given such a high reuse rate, the majority of the reuse should be captured via tiling in shared memory within the kernel. Therefore, I expected GEMM to be compute-bound and largely insensitive to changes in cache size, with a marginal benefit until the input data fits into the cache (6.25 MiB) and constant performance thereafter.
- **Stencil:** 4 MiB of input data, with each element being used approximately 5 times. Since the four neighbors of an output value are each located at most one row apart, the reuse occurs within a very short timeframe. I expected moderate gains, with a plateau at 6.25 MiB, potentially shifting to 12.5 MiB once the 4 MiB output also requires space in the cache.

## Part II and III: Run the sweep, collect the results

**Step 1, run.** `./run-sweep.sh` inside job 34030: 24 simulations, each lasting between 19 and 107 seconds. GEMV is the fastest to simulate, GEMM the slowest.

**Step 2, summarize.** `python3 summarize.py results/*/simulation.log > results/summary.csv`, saved as [`runs/results/summary.csv`](runs/results/summary.csv) and subsequently re-parsed into `l2_sweep.csv`.

**Q. Include your 24-row results table and 2 plots: simulated cycles versus L2 capacity, and DRAM read requests versus L2 capacity. Report the speedup from the smallest to the largest cache for each workload.**

**GEMV shows a speedup of 1.38x (from 0.78 to 100 MiB), stencil 1.17x, and GEMM 1.06x.**

| Workload | L2 (MiB) | Cycles | DRAM reads | Speedup vs 0.78 MiB | L2 read hit rate |
| --- | --- | --- | --- | --- | --- |
| GEMV | 0.78125 | 20,293 | 262,036 | 1.000 | 0.1% |
| GEMV | 1.5625 | 16,316 | 261,060 | 1.244 | 0.5% |
| GEMV | 3.125 | 16,082 | 257,196 | 1.262 | 1.9% |
| GEMV | 6.25 | 15,863 | 238,572 | 1.279 | 9.0% |
| GEMV | 12.5 | 15,112 | 148,816 | 1.343 | 43.3% |
| GEMV | 25 | 14,703 | 0 | 1.380 | 100% |
| GEMV | 50 | 14,703 | 0 | 1.380 | 100% |
| GEMV | 100 | 14,703 | 0 | 1.380 | 100% |
| GEMM | 0.78125 | 18,441 | 230,897 | 1.000 | 15.0% |
| GEMM | 1.5625 | 17,712 | 135,916 | 1.041 | 39.6% |
| GEMM | 3.125 | 17,481 | 126,220 | 1.055 | 42.6% |
| GEMM | 6.25 | 17,448 | 98,160 | 1.057 | 56.2% |
| GEMM | 12.5 | 17,331 | 49,152 | 1.064 | 75.8% |
| GEMM | 25 | 17,331 | 49,152 | 1.064 | 75.8% |
| GEMM | 50 | 17,331 | 49,152 | 1.064 | 75.8% |
| GEMM | 100 | 17,331 | 49,152 | 1.064 | 75.8% |
| Stencil | 0.78125 | 20,869 | 136,242 | 1.000 | 2.1% |
| Stencil | 1.5625 | 20,921 | 134,574 | 0.998 | 2.9% |
| Stencil | 3.125 | 20,809 | 127,851 | 1.003 | 6.9% |
| Stencil | 6.25 | 20,656 | 106,056 | 1.010 | 18.9% |
| Stencil | 12.5 | 17,918 | 47,573 | 1.165 | 49.2% |
| Stencil | 25 | 17,761 | 32,352 | 1.175 | 54.5% |
| Stencil | 50 | 17,761 | 32,352 | 1.175 | 54.5% |
| Stencil | 100 | 17,761 | 32,352 | 1.175 | 54.5% |

*Method:* speedup = cycles at 0.78125 MiB / cycles at that capacity, in accordance with the handout. Hit rate = `L2_cache_stats_breakdown[GLOBAL_ACC_R][HIT]` / `[TOTAL_ACCESS]` from the same log, which goes beyond the four columns the handout asks for.

![Simulated cycles vs L2 capacity, all 3 workloads](images/q2_cycles_vs_l2.png)

![DRAM read requests vs L2 capacity, all 3 workloads](images/q2_dram_reads_vs_l2.png)

In the combined graph, GEMM is barely visible, so the same data is presented here with each workload on its own y-axis:

![Simulated cycles vs L2 capacity, 1 panel per workload](images/q2_cycles_vs_l2_panels.png)

**Q1. Compare your predictions with the simulation results. Which workloads benefited most from each increase in L2 capacity? Explain any differences from your predictions.**

**While the ranking was correct (GEMV showing the greatest gain, GEMM the least), each plateau occurred one step later than I had predicted. And GEMV achieved its largest gain in the very first step, a result I had not expected at all.**

**Step 1, which workload gains the most with each doubling?** Cycles saved per step:

| Step (MiB) | GEMV | GEMM | Stencil | Biggest winner |
| --- | --- | --- | --- | --- |
| 0.78 -> 1.56 | -3,977 | -729 | +52 | GEMV |
| 1.56 -> 3.125 | -234 | -231 | -112 | GEMV (barely) |
| 3.125 -> 6.25 | -219 | -33 | -153 | GEMV |
| 6.25 -> 12.5 | -751 | -117 | -2,738 | **Stencil** |
| 12.5 -> 25 | -409 | 0 | -157 | GEMV |
| 25 -> 50 | 0 | 0 | 0 | none |
| 50 -> 100 | 0 | 0 | 0 | none |

Beyond 25 MiB, there are no further changes for any of the workloads, down to the single cycle.

**Step 2, GEMV, where I was wrong on two counts.**

*Wrong 1: The plateau occurs at 25 MiB, not 12.5 MiB.* At 12.5 MiB, the 8 MiB matrix should theoretically fit with a 36% buffer, yet 148,816 sectors (57% of the matrix) are still being fetched from DRAM. It is only at 25 MiB that the number of read accesses drops to exactly zero. My most plausible explanation is that the "fits" condition must be met on a per-set basis, rather than for the total capacity. The matrix is distributed via an address hash across 80 slices x 64 sets, with each set containing only 20 ways. If the hash distributes a contiguous 8 MiB block unevenly, some sets end up with more than 20 lines. These sets hit the LRU cliff (described in the Background section), while the others reach a 100% hit rate. A mix like that would produce the 43% hit rate. I could not verify this, as the log does not break down hits by slice. This would be the next step in my analysis: dumping the occupancy on a per-set basis.

*Wrong 2: The greatest performance gain occurs as early as the first step, and it does not result from a reduction in DRAM read accesses.* Increasing the size from 0.78 MiB to 1.56 MiB reduces the number of cycles for GEMV by 20% (from 20,293 to 16,316), while DRAM read accesses decrease by only **0.4%** (from 262,036 to 261,060). The speedup, therefore, is not due to better data reuse. The counter that does change significantly is `L2_total_cache_reservation_fails`: it drops from 321,416 (at 0.78 MiB) to 104,924 (at 1.56 MiB). A "reservation fail" occurs when no line (or MSHR entry) can be allocated for incoming data, which forces a retry. At 0.78 MiB each slice has 4 sets x 20 ways = 80 lines, and the GEMV data stream fills them with outstanding requests ("in-flight misses") faster than the DRAM can return the data. In other words, the smallest cache is too small to even *track* the misses, long before data reuse comes into play. For GEMM, this shows up only in the first step (49,075 fails at 0.78 MiB, and 0 from 1.56 MiB onwards). This also accounts for the majority of GEMM's gain: 729 out of its 1,110 cycles saved.

**Step 3, GEMM, a result close to the prediction, though for a different reason.** An overall speedup of 1.06x, with 66% of it attributable to the reservation-fail step above. DRAM read accesses drop by a factor of 4.7 (from 230,897 to 49,152), while the number of cycles remains virtually unchanged, a classic indicator of compute-bound execution (Q3). The curve levels off at 12.5 MiB (instead of 6.25 MiB), which is where the 2 MiB of output data also stops triggering evictions (DRAM write accesses fall from 39,552 to 0 by 6.25 MiB, and read accesses take one more step).

There is one thing I cannot explain: for GEMM, the number of **DRAM read accesses remains constant at 49,152 for all cache sizes between 12.5 and 100 MiB**. When a floor like this persists regardless of capacity, the misses are not capacity misses. Since 49,152 sectors correspond exactly to 1.5 MiB, it appears to be data that was never preloaded (which results in a miss regardless of cache size, a so-called compulsory miss). However, the log did not provide enough information to determine which buffer this is. I am therefore reporting the value exactly as it was measured.

**Step 4, stencil, the cleanest cliff.** Up to 6.25 MiB, cycles stay flat (between +52 and -153 cycles per step). Then, in a single step from 6.25 to 12.5 MiB, 95% of the total gain occurs: 2,738 cycles are saved. This is the point where the input data (4 MiB) *plus* the output data (4 MiB) first fit together. At 6.25 MiB, the input data alone would fit into the cache, but the kernel writes 4 MiB of output data into that same cache. These dirty lines evict the input data before its neighbors are used (DRAM write accesses: 44,896 at 6.25 MiB, 4,228 at 12.5 MiB, 0 at 25 MiB). My assumption that the output data would matter was correct, but I was wrong to give 6.25 MiB equal odds. The stencil also has a floor: from 25 MiB onwards, there are a constant 32,352 DRAM read accesses (1 MiB), which I also could not attribute to any specific buffer.

**Q3. Does a reduction in DRAM reads lead to a proportional reduction in cycles? Use your results to discuss what else could limit performance.**

**No, that does not apply to any of the three. GEMM reduces DRAM read accesses by 79% and saves 6% of its cycles. For GEMV, read accesses are eliminated entirely, resulting in a 28% saving in cycles.**

![Normalized cycles vs normalized DRAM reads](images/q3_reads_vs_cycles.png)

Every data point lies above the dashed proportional line. In the case of GEMV, there is even a segment that runs in the *wrong* direction (the vertical drop at normalized reads of about 1.0). This is the reservation-fail step: the number of cycles decreases while the number of read accesses remains unchanged.

| Workload | DRAM reads removed (0.78 -> 100 MiB) | Cycles removed | Cycles saved per DRAM read removed |
| --- | --- | --- | --- |
| GEMV | 262,036 (100%) | 5,590 (27.5%) | 0.021 |
| GEMM | 181,745 (79%) | 1,110 (6.0%) | 0.006 |
| Stencil | 103,890 (76%) | 3,108 (14.9%) | 0.030 |

The final column is the most telling. A DRAM read access incurs a latency of hundreds of cycles, but eliminating one saves only a tiny fraction of a cycle of total execution time. This is because thousands of read accesses are in flight simultaneously, and the kernel only pays for the accesses that lie on the critical path. What else limits each workload:

- **GEMM is compute-bound.** With 39.1 million instructions and an IPC (instructions per cycle) of 2,259 across 128 CTAs, the math performed by the tensor cores is the limiting factor. The kernel processes matrices A and B in tiles via shared memory, so most of the 1,024x reuse never even touches the L2 cache. The L2 cache only saves the first load of each tile, which overlaps with the math anyway.
- **Once DRAM access is eliminated, GEMV is limited by latency and parallelism, no longer by the DRAM.** At L2 sizes of 25 MiB and above, all 262,400 of its L2 read accesses hit. Even so, the kernel still takes 14,703 cycles (7.4 us, an effective bandwidth of 1.1 TB/s from the L2 cache). Since the trace launches only **32 CTAs on a 132-SM GPU**, 100 SMs remain idle. An L2 cache hit still costs an average of 393 cycles (`averagemflatency`) through the interconnect and the 237-cycle L2 pipeline. *Method:* Little's law as a sanity check: 262,400 sectors / 14,703 cycles = 17.8 sectors per cycle, x 393 cycles of latency = about 7,000 sectors in flight, approximately 18 per warp across 384 warps. The kernel is therefore limited by how many requests it can keep outstanding, and increasing the cache size does not change this.
- **With very small caches, a third limiting factor comes into play: miss tracking.** Reservation fails (Q1, Step 2) create a throughput limit within the L2 cache itself, separate from the hit rate.
- **Stencil falls somewhere in between.** It executes 81.6 million instructions, with an IPC ranging from 3,900 to 4,600, across 512 CTAs. It gains the most per read access removed (0.030), because it also has the most write-back traffic to lose: the number of DRAM write accesses drops from 81,744 to 0 along with the read accesses.

In summary: DRAM read accesses are only one factor influencing execution time. Once a kernel has enough parallelism to hide DRAM latency, or once it is constrained by math, by the latency of the L2 cache itself, or by how many outstanding requests it can track, eliminating read accesses saves far less time than their raw cost might suggest.

**Q4. Recommend an L2 capacity for these workloads and justify your choice. What area, energy, and access-latency tradeoffs would you consider when designing a real GPU?**

**12.5 MiB.** This capacity captures 93% of the total gain for GEMV, 100% for GEMM, and 95% for stencil. Doubling the capacity to 25 MiB yields the last 409 cycles (2.7%) for GEMV and 157 cycles (0.9%) for stencil, and beyond 25 MiB, the execution time of no workload drops by even a single cycle.

| Capacity | Share of total gain captured: GEMV | GEMM | Stencil |
| --- | --- | --- | --- |
| 3.125 MiB | 75% | 87% | 2% |
| 6.25 MiB | 79% | 90% | 7% |
| **12.5 MiB** | **93%** | **100%** | **95%** |
| 25 MiB | 100% | 100% | 100% |

I would only opt for 25 MiB if GEMV-style kernels dominated the actual workload mix, and even then only with one important caveat (see below). Here are the tradeoffs I would weigh for real silicon:

- **Area.** SRAM is the most densely packed logic on a chip, and it is still costly. In the H100, the 50 MB L2 cache occupies a significant portion of the die, space that is consequently unavailable for SMs. Going from 12.5 MiB to 25 MiB doubles the L2 area for a gain of under 3% here.
- **Energy.** This consists of two components. Leakage increases with capacity and is paid every cycle, regardless of whether the cache is being used. Dynamic energy per access also rises with the size of the array (due to longer bitlines and wires). Conversely, an L2 cache hit consumes significantly less energy than an HBM access. For memory-bound kernels, a larger L2 cache can therefore *save* energy, even where it barely saves time. The 262,036 DRAM read accesses avoided in GEMV correspond to 8 MiB of HBM traffic that is never paid for.
- **Access latency.** A larger array is, on average, physically further away, which increases hit latency. **The simulator holds the L2 latency fixed at 237 cycles for every capacity in this sweep**, which makes large caches appear free. In reality, a 100 MiB L2 cache would be slower per hit than a 12.5 MiB one, and that would eat into, or even reverse, the small gains past 12.5 MiB. This is the biggest reason I would not rely on the right half of these curves as a design argument.
- **Preloading makes large caches look better than they are.** Every run begins with its input data already residing in the L2 cache. In a real decode step, the GEMV weight matrix spans gigabytes, not 8 MiB, so it could never fit into the cache, and the 1.38x GEMV gain observed here would largely vanish. The workloads used here are also tiny: every input footprint in the L2 sweep is 8 MiB or less, so naturally nothing changes beyond 25 MiB. The right capacity for a real GPU depends on the working sets of real workloads, which are significantly larger.

**Bonus, the general rule.** Size the L2 cache to the working set that is actually reused (input data *plus* output data, rounded up to account for set conflicts), rather than to the total volume of data. In this lab, that is 8 MiB for stencil (landing at 12.5 MiB), and 8 MiB of single-use matrix for GEMV, which only shows a "benefit" because the data was preloaded into the cache.

## Part IV: Sweep DRAM bandwidth

**Step 1, run.** `./run-bandwidth-sweep.sh` inside job 34031: L2 fixed at 3.125 MiB, detailed DRAM model, and the DRAM clock at 0.25x, 0.5x, 1x, 1.5x, and 2x of 3106 MHz, while the core, interconnect, and L2 clocks remain constant. A total of 20 simulations, each lasting between 28 seconds and 8.6 minutes (COPY at 0.25x was the slowest). The script writes [`runs/results-bandwidth/summary.csv`](runs/results-bandwidth/summary.csv).

| Workload | 0.25x | 0.5x | 1x | 1.5x | 2x |
| --- | --- | --- | --- | --- | --- |
| GEMV cycles | 45,204 | 27,731 | 19,150 | 17,780 | 16,959 |
| GEMM cycles | 30,287 | 18,757 | 17,428 | 17,439 | 17,549 |
| Stencil cycles | 42,652 | 28,029 | 22,631 | 22,032 | 21,512 |
| COPY cycles | 119,515 | 61,850 | 33,763 | 25,370 | 23,459 |
| GEMV speedup | 0.42x | 0.69x | 1.00x | 1.08x | **1.13x** |
| GEMM speedup | 0.58x | 0.93x | 1.00x | 1.00x | **0.99x** |
| Stencil speedup | 0.53x | 0.81x | 1.00x | 1.03x | **1.05x** |
| COPY speedup | 0.28x | 0.55x | 1.00x | 1.33x | **1.44x** |

*Method:* speedup = cycles at 1x / cycles at that multiplier, per the handout, with this sweep's own 1x run serving as the baseline.

**Q5. Plot speedup versus DRAM clock multiplier for all 4 workloads and report each workload's speedup at 2x. Which workload is most sensitive to DRAM bandwidth? Why doesn't doubling peak bandwidth necessarily halve execution cycles?**

**COPY is by far the most sensitive: 1.44x with double the bandwidth (2x), and 0.28x with one-quarter of the bandwidth (0.25x). At 2x, GEMV reaches 1.13x, stencil 1.05x, and GEMM 0.99x, effectively no change.**

![Speedup vs DRAM clock multiplier](images/q5_speedup_vs_dram.png)

**Step 2, explaining the ranking by how much of the DRAM each one uses.** To do this, each run's DRAM traffic is converted into a fraction of the peak it could have used:

| Workload | DRAM reads (sectors) | L2 read hit rate | DRAM utilization at 0.25x | at 1x | at 2x |
| --- | --- | --- | --- | --- | --- |
| COPY | 524,288 | 0% | 93% | 82% | 59% |
| GEMV | 257,196 | 2% | 72% | 43% | 24% |
| Stencil | 127,700 | 8% | 57% | 27% | 14% |
| GEMM | 126,192 | 36% | 59% | 24% | 12% |

*Method:* utilization = (DRAM reads + DRAM writes) x 32 B / modeled time / peak, with modeled time = cycles / 1980 MHz and peak = 1.99 TB/s x multiplier (derivation in the Background section). The fact that COPY reaches 93% at 0.25x confirms that the peak derivation holds.

This directly results in the following ranking:

- **COPY** transfers the largest volume of data without performing any math: 16 MiB are read in, and approximately 10.6 MiB are written back. There is a 0% L2 hit rate, as 16 MiB cannot fit into the 3.125 MiB L2 cache, and there is no data reuse whatsoever. At 1x, COPY already runs the DRAM at 82% of peak. The DRAM is the bottleneck, which is why making it faster results in a nearly proportional increase in performance. The data point at 0.25x (0.28x) lies almost exactly on the ideal line.
- **GEMV** transfers half as much data (8 MiB) and performs 2 FLOPs per element, so it is memory-bound in principle. At 1x, however, it only uses 43% of the DRAM because (as noted in Q3) its 32 CTAs cannot keep enough requests in flight to saturate it. Faster DRAM shortens the latency of each miss, which helps a latency-bound kernel somewhat (1.13x), but the impact is not nearly as large as for COPY.
- **Stencil** reads approximately 4 MiB once (with a little reuse) and performs 5 multiply-adds per point. Its DRAM utilization is 27% at 1x, and it gets 1.05x at 2x.
- **GEMM** reads the least data per unit of work and reuses each element 1,024 times through shared memory. DRAM utilization is 24% at 1x. Since it is compute-bound, any extra bandwidth goes unused. The 0.99x at 2x is a 121-cycle *slowdown*, which I interpret as noise in how the detailed model interleaves requests (with an identical trace, the L2 hit rate shifts from 36% at 1x to 41% at 2x), not as faster DRAM hurting performance.

Note the asymmetry for every workload except COPY: reducing bandwidth hurts far more than increasing it helps. GEMM loses 42% at 0.25x but gains nothing at 2x. This suggests that 1x already sits at or past the knee for GEMV, GEMM, and stencil: below it they are starved for bandwidth, and above it they are limited by something else.

**Step 3, why doubling the bandwidth does not double the speed, even for COPY.** Part of the execution time is not DRAM transfer time:

1. **Only the DRAM clock changes.** The core, interconnect, and L2 clocks remain constant, so every request still pays the same fixed cost to cross the interconnect and pass through the 237-cycle L2 pipeline. This part of each access does not get any faster. For GEMV, the average memory latency drops from 1,706 cycles at 1x to 1,185 cycles at 2x, a reduction of 31%, not 50%.
2. **Something else saturates.** COPY's utilization drops from 82% to 59% at 2x, so at 4 TB/s the DRAM is no longer the bottleneck. Instead, the interconnect, the L2 slices, or the number of outstanding requests (MSHRs) limit throughput, and all of them run at fixed clock frequencies. This is where Little's law comes in again: halving latency only doubles throughput if twice as many requests per unit of time can be kept flowing, and the rest of the memory system caps exactly that.
3. **Parallelism.** A kernel that cannot generate enough concurrent requests (GEMV, with 32 CTAs) cannot benefit from additional bandwidth, regardless of how much there is.
4. **Compute and fixed overhead.** Time spent on math, on the kernel launch, or on the tail of the kernel (as the last CTAs finish) is unaffected by DRAM speed. This is Amdahl's law. For GEMM, almost all of the execution time falls into this category.
5. **Peak bandwidth is not achieved bandwidth.** Because of DRAM timing (row activations, bank conflicts, and read/write turnarounds), the bus is never 100% busy. Doubling the clock frequency doubles the theoretical peak, but the achieved throughput rises less.

**Aside, the two DRAM models disagree.** The L2 sweep at 3.125 MiB and the DRAM sweep at 1x describe the same nominal hardware, and only the DRAM model differs. For GEMV, the results are 16,082 versus 19,150 cycles (**a 19% difference**), for stencil 20,809 versus 22,631 (9%), and for GEMM 17,481 versus 17,428 (0.3%). The simple model is therefore optimistic for memory-bound kernels, and results from the two sweeps should never be compared directly. For this reason, every speedup above is calculated relative to a baseline from its own sweep.

## Takeaway

TLDR: A larger cache and faster DRAM only speed up a kernel to the extent that its performance is actually limited by waiting on the DRAM. In this lab, that held true for COPY, partly for GEMV, and almost never for GEMM.

The L2 sweep showed that capacity pays off in cliffs rather than slopes. Each workload sees little benefit until its entire reused working set (input *plus* output, with slack for set conflicts) fits into the cache, and nothing after that. Stencil gets 95% of its gain in a single doubling. The exception is the smallest cache size, which is too small to even track misses in flight, and that, rather than data reuse, accounted for GEMV's single largest gain. Eliminating DRAM read accesses saves far less time than those reads cost, because GEMM is compute-bound, while GEMV is limited by its own lack of parallelism and by L2 latency.

The DRAM sweep offers the same lesson from the other side. COPY, which runs the DRAM at 82% of peak, gets 1.44x when the bandwidth is doubled. GEMM, at 24%, gets nothing. Even COPY stops short of 2x, as the parts of the memory system on fixed clocks become the new bottleneck.

For design purposes, I would size the L2 cache to the reused working set of real workloads, here 12.5 MiB, rather than counting on the flat right half of these curves as free performance. The simulator holds L2 latency constant and preloads the inputs, and both make large caches look better than they would be on real silicon.
