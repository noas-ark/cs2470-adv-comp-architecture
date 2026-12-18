#!/usr/bin/env python3
"""Summarize completed single-kernel runs using final cumulative counters."""
import csv,re,sys
from pathlib import Path
w=csv.writer(sys.stdout);w.writerow(['run','l2_mib','cycles','modeled_us','DRAM_reads','global_read_misses','host_seconds'])
for filename in sys.argv[1:]:
 p=Path(filename);s=p.read_text();config=(p.parent/'gpgpusim.config').read_text()
 if 'GPGPU-Sim: *** simulation thread exiting ***' not in s or 'break due to reaching the maximum' in s or len(re.findall(r'^kernel_name = ',s,re.M))!=1:raise SystemExit(f'Incomplete run: {p}')
 def metric(name):return int(re.findall(r'^\s*'+re.escape(name)+r'\s*=\s*(\d+)',s,re.M)[-1])
 sets,line,ways=map(int,re.search(r'^-gpgpu_cache:dl2\s+S:(\d+):(\d+):(\d+)',config,re.M).groups())
 def cfg(name):return int(re.search(r'^\s*'+re.escape(name)+r'\s+(\d+)',config,re.M)[1])
 capacity=cfg('-gpgpu_n_mem')*cfg('-gpgpu_n_sub_partition_per_mchannel')*sets*line*ways/1048576
 mhz=float(re.search(r'^-gpgpu_clock_domains\s+([\d.]+)',config,re.M)[1]);cycles=metric('gpu_tot_sim_cycle')
 misses=sum(metric('L2_cache_stats_breakdown[GLOBAL_ACC_R]['+v+']') for v in ['MISS','SECTOR_MISS'])
 w.writerow([p.parent.name,f'{capacity:g}',cycles,f'{cycles/mhz:.6f}',metric('total dram reads'),misses,(p.parent/'host-seconds.txt').read_text().strip()])
