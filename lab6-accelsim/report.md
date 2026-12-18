# Lab 6: Simulators Part III (Accel-Sim)

CS2470 Advanced Computer Architecture, Fall 2026 · @noa · Dec 17, 2026

Lab instructions: [Simulators Part III, Accel-Sim (Google Doc)](https://docs.google.com/document/d/1K5YG7bz1z-Q4FYHQBq8Ih1ten0fhD3_g2nwpXcDaHVo/edit?usp=sharing)

Code and data: [github.com/noas-ark/cs2470-adv-comp-architecture/tree/main/lab6-accelsim](https://github.com/noas-ark/cs2470-adv-comp-architecture/tree/main/lab6-accelsim)

Raw simulator output from the cluster run: [`runs/results/`](runs/results/) (L2 sweep) and [`runs/results-bandwidth/`](runs/results-bandwidth/) (DRAM sweep), 1 `simulation.log` per run, plus the slurm job logs in [`runs/`](runs/)

We're trying to figure out 3 questions about a GPU's memory hierarchy:

1. If you give a GPU a bigger L2 cache, which workloads get faster, and at what size does it stop helping?
2. When a bigger cache removes DRAM traffic, why doesn't run time fall by the same amount?
3. Which workloads actually care about DRAM bandwidth, and why doesn't doubling it halve the time?

These matter because L2 capacity and DRAM bandwidth are 2 of the most expensive lines on a GPU's bill of materials (die area for the first, HBM stacks for the second), and this lab is the cheapest way to see what each one buys.

## Background (mostly for me to make sure I understood)

### What Accel-Sim is doing

Accel-Sim is **trace-driven**. Someone ran each kernel once on a real NVIDIA GPU and recorded every machine instruction (SASS) each warp executed, including every memory address. Accel-Sim replays that recording through GPGPU-Sim's cycle-level timing model of a GPU we describe in a config file. So the *instruction stream* is fixed (same instructions, same addresses, same launch geometry) and only the *hardware* changes. That is what lets us change the L2 without recompiling anything.

Two consequences worth keeping in mind:

- It runs on CPUs. Every number here is **simulated cycles**, i.e. what the modeled GPU would take, not how long the simulator ran. The simulator took 19 seconds to 8.6 minutes per run on the cluster, while the modeled kernels take 7 to 60 microseconds.
- It is deterministic for a given trace and config, so there are no error bars to report. A difference of 1 cycle is a real difference in the model (whether it would survive on real hardware is a separate question).

### The GPU being modeled

The configs describe an H100-class part. I pulled these from `configs/l2-3.125MiB.config`:

| Setting | Value |
| --- | --- |
| SMs | 132 |
| Memory channels | 40, with 2 L2 slices each, so **80 L2 slices** |
| L2 line | 128 B lines split into four 32 B sectors, 20-way set associative |
| Clocks (core : interconnect : L2 : DRAM) | 1980 : 3960 : 3960 : 3106 MHz |
| Fixed L2 latency | 237 cycles (`-gpgpu_l2_rop_latency`) |

L2 capacity is `80 slices x sets x 128 B x 20 ways`. The sweep only changes the number of sets per slice, 4 at 0.78125 MiB up to 512 at 100 MiB, which is why the capacities are the odd powers of 2 times 0.78125. The config files say this in their first line (`# Total L2: 100 MiB = 80 subpartitions x 512 sets x 128 bytes x 20 ways`).

*Method:* the peak DRAM bandwidth I use later is derived from the same file, not looked up: 40 channels x 8 B bus x 2 transfers per DRAM clock (`-dram_data_command_freq_ratio 2`) x 3106 MHz = **1.99 TB/s** at 1x. COPY at 0.25x reaches 93% of that number (Q5), which is the sanity check that the derivation is right.

### What a "DRAM read" is here

The simulator counts DRAM reads in **32 B sectors**, not bytes and not 128 B lines. So the 8 MiB GEMV matrix is 8 x 2^20 / 32 = **262,144 sectors**, and the GEMV run at the smallest L2 reports 262,036 DRAM reads. That near-match is how I know the unit, and it already says something: at 0.78 MiB the entire matrix comes from DRAM.

### Working set, reuse, and the preload

A bigger cache helps only data that is (a) used more than once and (b) still in the cache the next time it is used. This figure puts the 4 workloads' footprints against the 8 capacities, next to how often each input element is used:

![Which inputs fit in which L2, and how often each is reused](images/l2_footprint_explained.png)

The lab adds a twist that changes how to read everything: **the inputs are preloaded into L2 before the kernel starts** (the starter README: "Recorded input copies preload L2 before kernel execution, so these are not cold-cache experiments"). So even GEMV's matrix, which is read exactly once, can be served entirely from L2 if the whole thing survives in the cache until it is read. Without the preload, GEMV would get nothing from a bigger L2 except the vector.

### Why a cache slightly smaller than a stream gets almost nothing

This turned out to matter for GEMV. If you read an array in order and the cache holds, say, 80% of it, you might expect 80% hits. Under LRU you get close to 0%. If the preload wrote the array in order, then by the time the kernel reads element 0, the preload has already pushed element 0 out to make room for the tail. Each miss then evicts the oldest line, which is exactly the next one the kernel needs. The cache only starts paying once the whole stream fits. That is the classic LRU cliff, and GEMV's hit rate in Part III follows it almost exactly.

### Two DRAM models

The L2 sweep uses GPGPU-Sim's **simple** DRAM model (`-gpgpu_simple_dram_model 1`), a fixed-latency, fixed-bandwidth pipe. The DRAM sweep switches to the **detailed** model (`0`), which simulates banks, row activations and command timing in DRAM cycles. The handout notes that this means changing the DRAM clock changes both bandwidth and timing. It also means the 2 sweeps do not give the same answer for the same hardware (see the aside in Q5).

## Setup

- **Cluster:** HUIT academic cluster through Open OnDemand. Interactive shell on node `general-dy-general-cr-1` (slurm job 34029) via `srun -p general -c 8 --mem=16G --pty bash`. The 2 sweeps ran as batch jobs on the same node: **job 34030** (L2 sweep, 26 min 26 s) and **job 34031** (DRAM sweep, 40 min 30 s), both `COMPLETED` per `sacct` ([`runs/sacct.txt`](runs/sacct.txt)). CPU only, no GPU involved
- **Simulator:** the shared course install (`source ~/169291/accel-sim/activate.sh`), an Apptainer container on Ubuntu 24.04 / CUDA 12.8. Pinned revisions from the install's README: **Accel-Sim `7ba54ded60c4ba0083410c37d22d719166acd6dc`**, **GPGPU-Sim `4195dd4f229cbf03f4f38c49139ae94d01d23f03`**
- **Traces:** BF16 cuBLAS traces for GEMV and GEMM, FP32 traces for stencil and COPY, from the shared install. The kernels the traces contain: GEMV is `nvjet_tss_64x8_64x16_4x1_v_bz_TNT` (grid 4x8 = **32 CTAs**, 384 threads), GEMM is `nvjet_tst_128x64_64x8_1x2_h_bz_TNT` (128 CTAs), stencil is `stencil<0>` (512 CTAs of 256), COPY is `copy_kernel` (16,384 CTAs of 256)
- **Inputs:** the stock starter configs, unedited. I ran the handout's scripts as given (`./run-sweep.sh`, `./run-bandwidth-sweep.sh`) inside sbatch wrappers ([`runs/*.sbatch`](runs/)) so the runs would survive the browser shell disconnecting
- **What I report:** `gpu_tot_sim_cycle` (simulated core-clock cycles) for performance and `total dram reads` for memory traffic, the same 2 counters the course's `summarize.py` reads. `code/parse_runs.py` re-parses every log and also pulls L2 hit rate, DRAM writes and average memory latency. It cross-checks itself against `summarize.py`'s CSVs: **44/44 rows match** on cycles and DRAM reads
- **Files:** [`l2_sweep.csv`](l2_sweep.csv) and [`dram_sweep.csv`](dram_sweep.csv) are the parsed results, `code/plot_*.py` draw every figure, and `code/starter/` keeps a copy of the run scripts and configs as they were on the cluster

## Part I: Predict the effect of L2 capacity

I wrote these from the handout's sizes before looking at any results, which is what the explainer figure above encodes.

- **GEMV:** the matrix is 8 MiB and read once, so the only thing a bigger L2 can do is keep the preloaded matrix around until it is read. I expected almost no change until the matrix fits (12.5 MiB, the first size above 8 MiB), then a big drop in DRAM reads and a large speedup, since GEMV is the textbook memory-bound kernel. Flat after 12.5 MiB.
- **GEMM:** 4 MiB of inputs, each element used 1,024 times. Reuse this high should mostly be captured by shared memory tiling inside the kernel, so I expected GEMM to be compute-bound and barely care. Some benefit until the inputs fit (6.25 MiB), then flat.
- **Stencil:** 4 MiB input, each element used about 5 times, and the 4 neighbours of an output sit 1 row apart, so the reuse is close in time. I expected modest gains and a plateau at 6.25 MiB, maybe 12.5 MiB once the 4 MiB output also has to share the cache.

## Part II and III: Run the sweep, collect the results

**Step 1, run.** `./run-sweep.sh` inside job 34030: 24 simulations, 19 to 107 seconds each. GEMV is fastest to simulate, GEMM slowest.

**Step 2, summarize.** `python3 summarize.py results/*/simulation.log > results/summary.csv`, saved as [`runs/results/summary.csv`](runs/results/summary.csv), then re-parsed into `l2_sweep.csv`.

**Q. Include your 24-row results table and 2 plots: simulated cycles versus L2 capacity, and DRAM read requests versus L2 capacity. Report the speedup from the smallest to the largest cache for each workload.**

**GEMV speeds up 1.38x from 0.78 to 100 MiB, stencil 1.17x, GEMM 1.06x.**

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

*Method:* speedup = cycles at 0.78125 MiB / cycles at that capacity, per the handout. Hit rate = `L2_cache_stats_breakdown[GLOBAL_ACC_R][HIT]` / `[TOTAL_ACCESS]` from the same log, which is extra beyond the handout's 4 columns.

![Simulated cycles vs L2 capacity, all 3 workloads](images/q2_cycles_vs_l2.png)

![DRAM read requests vs L2 capacity, all 3 workloads](images/q2_dram_reads_vs_l2.png)

The combined plot squashes GEMM, so here is the same data with each workload on its own y-axis:

![Simulated cycles vs L2 capacity, 1 panel per workload](images/q2_cycles_vs_l2_panels.png)

**Q1. Compare your predictions with the simulation results. Which workloads benefited most from each increase in L2 capacity? Explain any differences from your predictions.**

**The rank order matched (GEMV most, GEMM least), but every plateau landed 1 step later than I predicted, and GEMV's biggest gain came from the very first step, which I did not predict at all.**

**Step 1, who wins each doubling.** Cycles saved per step:

| Step (MiB) | GEMV | GEMM | Stencil | Biggest winner |
| --- | --- | --- | --- | --- |
| 0.78 -> 1.56 | -3,977 | -729 | +52 | GEMV |
| 1.56 -> 3.125 | -234 | -231 | -112 | GEMV (barely) |
| 3.125 -> 6.25 | -219 | -33 | -153 | GEMV |
| 6.25 -> 12.5 | -751 | -117 | -2,738 | **Stencil** |
| 12.5 -> 25 | -409 | 0 | -157 | GEMV |
| 25 -> 50 | 0 | 0 | 0 | none |
| 50 -> 100 | 0 | 0 | 0 | none |

Nothing changes past 25 MiB for any workload, to the cycle.

**Step 2, GEMV, where I was wrong twice.**

*Wrong 1: the plateau is at 25 MiB, not 12.5.* At 12.5 MiB the 8 MiB matrix should fit with 36% to spare, yet 148,816 sectors (57% of the matrix) still come from DRAM. The step to 25 MiB is what takes reads to exactly 0. My best explanation is that "fits" has to hold per set, not in total. The matrix is spread over 80 slices x 64 sets by an address hash, and every set only has 20 ways. If the hash spreads a contiguous 8 MiB unevenly, some sets get more than 20 lines, and those sets hit the LRU cliff from the Background section while the others hit 100%. 43% hit rate is what a mix like that would produce. I could not confirm this, because the log does not break hits down per slice. That is the check I would run next, with a per-set occupancy dump.

*Wrong 2: the biggest gain is the first step, and it is not from fewer DRAM reads.* 0.78 -> 1.56 MiB cuts GEMV's cycles by 20% (20,293 -> 16,316) while DRAM reads fall by **0.4%** (262,036 -> 261,060). So the speedup is not from reuse. The counter that does move is `L2_total_cache_reservation_fails`: 321,416 at 0.78 MiB, 104,924 at 1.56. A reservation fail is a miss that cannot get a line (or MSHR) allocated for the incoming data, so it has to retry. At 0.78 MiB each slice has 4 sets x 20 ways = 80 lines, and GEMV streaming 8 MiB fills them with in-flight misses faster than DRAM returns data. So the smallest cache is too small to even *track* the misses, before reuse comes into it at all. GEMM shows the same thing at the first step only (49,075 fails at 0.78 MiB, 0 from 1.56 up), and that is most of GEMM's gain too: 729 of its 1,110 cycles saved.

**Step 3, GEMM, close to the prediction, for a different reason.** 1.06x total, and 66% of it is the reservation-fail step above. DRAM reads fall 4.7x (230,897 -> 49,152) while cycles barely move, which is what compute-bound looks like (Q3). It levels off at 12.5 MiB rather than 6.25, which is when the 2 MiB output also stops forcing evictions (DRAM writes go 39,552 -> 0 by 6.25 MiB, and reads take one more step).

One thing I cannot explain: GEMM keeps **49,152 DRAM reads at every size from 12.5 to 100 MiB**. A floor that capacity does not touch is not capacity misses. 49,152 sectors is exactly 1.5 MiB, so it looks like data that was never preloaded (and so is a compulsory miss no matter the size), but I could not identify which buffer from the log. Reporting as measured.

**Step 4, stencil, the cleanest cliff.** Flat to 6.25 MiB (+52 to -153 cycles per step), then 95% of its total gain in 1 step: 6.25 -> 12.5 MiB saves 2,738 cycles. That is where input (4 MiB) *plus* output (4 MiB) first fit together. At 6.25 MiB the input fits on its own, but the kernel writes 4 MiB of output into the same cache, and those dirty lines evict input before its neighbours use it (DRAM writes 44,896 at 6.25 MiB, 4,228 at 12.5, 0 at 25). So I was right that output would matter and wrong to give it equal odds with 6.25. The stencil also has a floor: 32,352 DRAM reads (1 MiB) at every size from 25 MiB up, which I also could not trace to a buffer.

**Q3. Does a reduction in DRAM reads lead to a proportional reduction in cycles? Use your results to discuss what else could limit performance.**

**No, not for any of the 3. GEMM removes 79% of its DRAM reads and saves 6% of its cycles. GEMV removes 100% and saves 28%.**

![Normalized cycles vs normalized DRAM reads](images/q3_reads_vs_cycles.png)

Every point sits above the dashed proportional line. GEMV even has a segment that goes the *wrong* way (the vertical drop at reads ~1.0), which is the reservation-fail step: cycles fall with no change in reads.

| Workload | DRAM reads removed (0.78 -> 100 MiB) | Cycles removed | Cycles saved per DRAM read removed |
| --- | --- | --- | --- |
| GEMV | 262,036 (100%) | 5,590 (27.5%) | 0.021 |
| GEMM | 181,745 (79%) | 1,110 (6.0%) | 0.006 |
| Stencil | 103,890 (76%) | 3,108 (14.9%) | 0.030 |

The last column is the useful one. A DRAM read costs hundreds of cycles of latency, but removing one saves a small fraction of a cycle of total run time, because thousands of reads are in flight at once and the kernel only pays for the ones on the critical path. What else limits each one:

- **GEMM is compute-bound.** 39.1 million instructions at an IPC of 2,259 from 128 CTAs, i.e. the tensor-core math is the long pole. The kernel tiles A and B through shared memory, so most of the 1,024x reuse never touches L2 in the first place. The L2 only saves the first load of each tile, which overlaps with math anyway.
- **GEMV is latency- and parallelism-bound, not DRAM-bound, once DRAM is gone.** At 25 MiB and up, every one of its 262,400 L2 reads hits, and it still takes 14,703 cycles (7.4 us, an effective 1.1 TB/s from L2). The trace launches only **32 CTAs on a 132-SM GPU**, so 100 SMs sit idle, and an L2 hit still costs 393 cycles on average (`averagemflatency`) through the interconnect and the 237-cycle L2 pipeline. *Method:* Little's law as a sanity check: 262,400 sectors / 14,703 cycles = 17.8 sectors per cycle, x 393 cycles of latency = about 7,000 sectors in flight, roughly 18 per warp across 384 warps. That is a kernel limited by how many requests it can keep outstanding, which a bigger cache does not change.
- **The smallest caches add a third limit: miss tracking.** Reservation fails (Q1 Step 2) are a throughput limit on the L2 itself, separate from hit rate.
- **Stencil sits in between.** 81.6 million instructions, IPC 3,900 to 4,600, 512 CTAs. It gains the most per read removed (0.030) because it has the most write-back traffic to lose too: DRAM writes go from 81,744 to 0 alongside the reads.

The general point: DRAM reads are only one input to time. Once a kernel has enough parallelism to hide DRAM latency, or once it is limited by math, by the L2's own latency, or by how many requests it can track, taking reads away saves much less than their raw cost.

**Q4. Recommend an L2 capacity for these workloads and justify your choice. What area, energy, and access-latency tradeoffs would you consider when designing a real GPU?**

**12.5 MiB.** It captures 93% of GEMV's total gain, 100% of GEMM's and 95% of stencil's. Doubling to 25 MiB buys the last 409 cycles for GEMV (2.7%) and 157 for stencil (0.9%), and nothing past 25 MiB moves any workload by a single cycle.

| Capacity | Share of total gain captured: GEMV | GEMM | Stencil |
| --- | --- | --- | --- |
| 3.125 MiB | 75% | 87% | 2% |
| 6.25 MiB | 79% | 90% | 7% |
| **12.5 MiB** | **93%** | **100%** | **95%** |
| 25 MiB | 100% | 100% | 100% |

I would pick 25 MiB instead only if GEMV-like kernels dominated the real mix, and with a big caveat (below). The tradeoffs I would weigh on real silicon:

- **Area.** SRAM is the densest logic on the die and still expensive. H100 spends a large share of its die on its 50 MB L2, which is area not spent on SMs. Going 12.5 -> 25 MiB doubles the L2 area for under 3% here.
- **Energy.** Two parts. Leakage scales with capacity and is paid every cycle whether the cache is used or not. Dynamic energy per access also rises with array size (longer bitlines and wires). The flip side is that an L2 hit costs far less energy than an HBM access, so for a memory-bound kernel a bigger L2 can *save* energy even where it barely saves time. GEMV's 262,036 avoided DRAM reads are 8 MiB of HBM traffic not paid for.
- **Access latency.** A bigger array is physically farther away on average, so hit latency goes up. **The simulator holds L2 latency fixed at 237 cycles for every capacity in this sweep**, which makes large caches look free. A real 100 MiB L2 would be slower per hit than a 12.5 MiB one, and that would eat into, or reverse, the small gains past 12.5 MiB. This is the biggest reason I would not trust the right half of these curves as a design argument.
- **The preload flatters big caches.** Every run starts with its inputs already in L2. In a real decode step the GEMV weight matrix is gigabytes, not 8 MiB, so it never fits, and the 1.38x GEMV gain here mostly would not exist. These workloads are also tiny: every footprint in the L2 sweep is 8 MiB of input or less, so of course nothing changes past 25 MiB. The right capacity for a real GPU depends on the working sets of real workloads, which are larger.

**Bonus, the general rule.** Size the L2 to the working set that actually gets reused (input *plus* output, rounded up for set conflicts), not to total data. In this lab that is 8 MiB for stencil, landing at 12.5, and 8 MiB of single-use matrix for GEMV, which only "benefits" because of the preload.

## Part IV: Sweep DRAM bandwidth

**Step 1, run.** `./run-bandwidth-sweep.sh` inside job 34031: L2 fixed at 3.125 MiB, detailed DRAM model, DRAM clock at 0.25x, 0.5x, 1x, 1.5x and 2x of 3106 MHz, with core, interconnect and L2 clocks held fixed. 20 simulations, 28 seconds to 8.6 minutes each (COPY at 0.25x was the slowest). The script writes [`runs/results-bandwidth/summary.csv`](runs/results-bandwidth/summary.csv).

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

*Method:* speedup = cycles at 1x / cycles at that multiplier, per the handout, using this sweep's own 1x run as the baseline.

**Q5. Plot speedup versus DRAM clock multiplier for all 4 workloads and report each workload's speedup at 2x. Which workload is most sensitive to DRAM bandwidth? Why doesn't doubling peak bandwidth necessarily halve execution cycles?**

**COPY is the most sensitive by a wide margin: 1.44x at 2x bandwidth, 0.28x at 0.25x. At 2x, GEMV gets 1.13x, stencil 1.05x, and GEMM 0.99x, i.e. nothing.**

![Speedup vs DRAM clock multiplier](images/q5_speedup_vs_dram.png)

**Step 2, explain the ranking with how much of the DRAM each one uses.** Converting each run's DRAM traffic into a fraction of the peak it could have used:

| Workload | DRAM reads (sectors) | L2 read hit rate | DRAM utilization at 0.25x | at 1x | at 2x |
| --- | --- | --- | --- | --- | --- |
| COPY | 524,288 | 0% | 93% | 82% | 59% |
| GEMV | 257,196 | 2% | 72% | 43% | 24% |
| Stencil | 127,700 | 8% | 57% | 27% | 14% |
| GEMM | 126,192 | 36% | 59% | 24% | 12% |

*Method:* utilization = (DRAM reads + DRAM writes) x 32 B / modeled time / peak, with modeled time = cycles / 1980 MHz and peak = 1.99 TB/s x multiplier (derivation in Background). COPY at 0.25x landing at 93% is the check that the peak derivation holds.

The ranking falls straight out of this:

- **COPY** moves the most bytes and does no math: 16 MiB in, about 10.6 MiB of write-backs out, 0% L2 hits because 16 MiB cannot fit in 3.125 MiB, and no reuse at all. At 1x it already runs DRAM at 82% of peak, so DRAM is the bottleneck, and making DRAM faster helps almost proportionally. Its 0.25x point (0.28x) sits nearly on the ideal line.
- **GEMV** moves half as much (8 MiB) with 2 FLOPs per element, so it is memory-bound in principle. But it only uses 43% of the DRAM at 1x, because (Q3) its 32 CTAs cannot keep enough requests in flight to saturate it. Faster DRAM shortens each miss's latency, which helps a latency-bound kernel some (1.13x), but not like COPY.
- **Stencil** reads about 4 MiB once with a little reuse and does 5 multiply-adds per point. 27% utilization at 1x, 1.05x at 2x.
- **GEMM** reads the least per unit of work and reuses each element 1,024 times through shared memory. 24% utilization at 1x, compute-bound, so extra bandwidth goes unused. The 0.99x at 2x is a 121-cycle *slowdown*, which I read as noise in how the detailed model interleaves requests (its L2 hit rate shifts from 36% to 41% between 1x and 2x for an identical trace), not as faster DRAM hurting.

Note the asymmetry for everyone except COPY: cutting bandwidth hurts much more than adding it helps. GEMM loses 42% at 0.25x but gains nothing at 2x. That says 1x already sits at or past the knee for GEMV, GEMM and stencil: they are bandwidth-starved below it and limited by something else above it.

**Step 3, why 2x the bandwidth does not give 2x the speed, even for COPY.** Several things in the time are not DRAM transfer time:

1. **Only the DRAM clock changes.** Core, interconnect and L2 clocks are fixed, so every request still pays the same fixed cost to cross the interconnect and go through the 237-cycle L2 pipeline. That part of each access does not shrink. GEMV's average memory latency goes 1,706 -> 1,185 cycles from 1x to 2x, a 31% cut, not 50%.
2. **Something else saturates.** COPY's utilization drops from 82% to 59% at 2x, so at 4 TB/s the DRAM is no longer the bottleneck. The interconnect, the L2 slices or the number of outstanding requests (MSHRs) are, all of which run on the fixed clocks. Little's law again: halving latency only doubles throughput if you can keep twice as many requests per unit time flowing, and the rest of the memory system caps that.
3. **Parallelism.** A kernel that cannot generate enough concurrent requests (GEMV, 32 CTAs) cannot use extra bandwidth no matter how much there is.
4. **Compute and fixed overhead.** Any time spent on math, on launch, or on the tail of the kernel where the last CTAs finish is untouched by DRAM speed. That is Amdahl's law. GEMM is almost all of this.
5. **Peak is not achieved bandwidth.** DRAM timing (row activations, bank conflicts, read/write turnarounds) means the bus is never 100% busy. Doubling the clock doubles the peak, but the achieved number rises less.

**Aside, the 2 DRAM models disagree.** The L2 sweep at 3.125 MiB and the DRAM sweep at 1x describe the same nominal hardware, with only the DRAM model differing. They give GEMV 16,082 vs 19,150 cycles (**19% apart**), stencil 20,809 vs 22,631 (9%), and GEMM 17,481 vs 17,428 (0.3%). So the simple model is optimistic for memory-bound kernels, and numbers from the 2 sweeps should never be compared directly. Every speedup above uses a baseline from its own sweep for that reason.

## Takeaway

TLDR: a bigger cache and faster DRAM help a kernel only to the extent that waiting on DRAM is what limits it, and in this lab that was true for COPY and partly true for GEMV, and almost never for GEMM.

The L2 sweep showed that capacity pays in cliffs, not slopes. Each workload sees almost nothing until its whole reused working set fits, input *plus* output, with slack for set conflicts, and then nothing after. Stencil gets 95% of its gain in 1 doubling. The exception is the very smallest cache, which is too small to even track misses in flight, and that, not reuse, was GEMV's biggest single gain. Removing DRAM reads saves far less time than the reads cost, because GEMM is compute-bound and GEMV is bound by its own lack of parallelism and by L2 latency.

The DRAM sweep is the same lesson from the other side. COPY, which runs DRAM at 82% of peak, gets 1.44x from doubling bandwidth. GEMM, at 24%, gets nothing. Even COPY stops short of 2x because the parts of the memory system on fixed clocks become the new limit.

For design, I would size L2 to the reused working set of real workloads, here 12.5 MiB, and not trust the flat right half of these curves as free performance. The simulator holds L2 latency constant and preloads the inputs, and both of those make big caches look better than they would be on real silicon.
