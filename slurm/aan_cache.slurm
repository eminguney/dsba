#!/bin/bash
#SBATCH -J dsba-aan-cache
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH -o /arf/scratch/<kullanici>/dsba_runs/slurm-%x-%j.out
# AAN (Retrieval) TSV'lerini bir kez tokenize edip dsba_veri/cache'e yazar.
source /etc/profile.d/modules.sh
module load comp/python/miniconda3
source /arf/scratch/<kullanici>/dsba_gpu/bin/activate
cd /arf/scratch/<kullanici>/DSBA-Project
python -c "
import time
from src.data.lra import build_dataset
for s in ['val','test','train']:
    t=time.time(); d=build_dataset('retrieval', s)
    print(s, len(d), tuple(d.tokens.shape), 'pozitif oran', round(float(d.labels.float().mean()),3), f'{time.time()-t:.0f}s', flush=True)
"
