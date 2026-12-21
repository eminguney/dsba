#!/bin/bash
#SBATCH -J dsba-wt-cache
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -o /arf/scratch/<kullanici>/dsba_runs/slurm-%x-%j.out
source /etc/profile.d/modules.sh
module load comp/python/miniconda3
source /arf/scratch/<kullanici>/dsba_gpu/bin/activate
cd /arf/scratch/<kullanici>/DSBA-Project
python -c "
import time
from src.data.lra import build_dataset
for s in ['val','test','train']:
    t=time.time(); d=build_dataset('wikitext', s, 3072)
    print(s, len(d), tuple(d.tokens.shape), f'{time.time()-t:.0f}s', flush=True)
"
