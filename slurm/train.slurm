#!/bin/bash
#SBATCH -J dsba
#SBATCH -p akya-cuda
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH -t 3-00:00:00
#SBATCH --signal=B:USR1@600
#SBATCH -o /arf/scratch/<kullanici>/dsba_runs/slurm-%x-%j.out
# Kullanım: sbatch slurm/train.slurm configs/listops.yaml [anahtar=değer ...]
# Süre dolmadan 10 dk önce USR1 gelir, eğitim checkpoint alıp çıkar.
# Aynı komut tekrar gönderilince (aynı run_name) kaldığı yerden devam eder.
source /etc/profile.d/modules.sh
module load comp/python/miniconda3
source /arf/scratch/<kullanici>/dsba_gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /arf/scratch/<kullanici>/DSBA-Project
CONFIG=$1; shift
python scripts/train.py --config "$CONFIG" "$@" &
PID=$!
trap "kill -USR1 $PID" USR1
wait $PID; wait $PID
