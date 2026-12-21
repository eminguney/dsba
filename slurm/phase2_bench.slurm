#!/bin/bash
#SBATCH -J dsba-bench
#SBATCH -p barbun-cuda
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -o /arf/scratch/<kullanici>/dsba_runs/slurm-%x-%j.out
# Aşama 2: birim testleri + verimlilik ölçümü (C1, C2) + her yöntem için kısa ListOps duman testi
source /etc/profile.d/modules.sh
module load comp/python/miniconda3
source /arf/scratch/<kullanici>/dsba_gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /arf/scratch/<kullanici>/DSBA-Project
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m pytest -q -p no:cacheprovider tests/test_dsba.py
OUT=/arf/scratch/<kullanici>/dsba_runs/bench
python scripts/benchmark.py --out $OUT/bench_${SLURM_JOB_ID}.jsonl
for p in full local strided bandit random reformer routing; do
  python scripts/train.py --config configs/listops.yaml model.pattern=$p train.max_steps=300 \
    train.eval_every=300 train.eval_batches=10 train.log_every=50 train.probe_every=100 \
    run_name=smoke_listops_${p}_${SLURM_JOB_ID} 2>&1 | grep -E "Görev|step=300|\[val\]|\[test\]|Error|Traceback|error"
done
