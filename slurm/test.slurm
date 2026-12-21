#!/bin/bash
#SBATCH -J dsba-test
#SBATCH -p akya-cuda
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -o /arf/scratch/<kullanici>/dsba_runs/slurm-%x-%j.out
# Birim testleri + sentetik veriyle kısa duman testi (GPU'da)
set -e
source /etc/profile.d/modules.sh
module load comp/python/miniconda3
source /arf/scratch/<kullanici>/dsba_gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /arf/scratch/<kullanici>/DSBA-Project
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest -q -p no:cacheprovider tests/test_dsba.py
python scripts/train.py --config configs/smoke.yaml run_name=smoke_${SLURM_JOB_ID}
