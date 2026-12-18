#!/bin/bash
#SBATCH -p general -c 8 --mem=16G -t 12:00:00 -J lab6-run-sweep -o runs/run-sweep.%j.out
set -x
cd ~/workspace/simulators_part_3
source ~/169291/accel-sim/activate.sh
hostname; date
time ./run-sweep.sh
date
