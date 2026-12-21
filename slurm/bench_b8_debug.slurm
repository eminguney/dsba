#!/bin/bash
#SBATCH -J dsba-bench8
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -o /arf/scratch/<kullanici>/dsba_runs/slurm-%x-%j.out
source /etc/profile.d/modules.sh
module load comp/python/miniconda3
source /arf/scratch/<kullanici>/dsba_gpu/bin/activate
cd /arf/scratch/<kullanici>/DSBA-Project
python scripts/benchmark.py --batch 8 --methods full full_naive local strided dsba reformer routing --out /arf/scratch/<kullanici>/dsba_runs/bench/bench_b8_${SLURM_JOB_ID}.jsonl
