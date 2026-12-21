#!/bin/bash
#SBATCH -J dsba-dbgw
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --gres=gpu:1
#SBATCH -t 03:55:00
#SBATCH --signal=B:USR1@300
#SBATCH -o /arf/scratch/<kullanici>/dsba_runs/workers/slurm-%x-%j.out
# Kuyruktaki çalıştırmaları sırayla yapar. Süre bitmeden 5 dk önce aktif eğitim checkpoint alıp çıkar;
# kilit bırakılır ve sonraki işçi kaldığı yerden devam eder.
# Kullanım: sbatch slurm/worker.slurm queues/lra.txt
Q=$1
source /etc/profile.d/modules.sh
module load comp/python/miniconda3
source /arf/scratch/<kullanici>/dsba_gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /arf/scratch/<kullanici>/DSBA-Project
STOP=0
trap 'STOP=1; [ -n "$PID" ] && kill -USR1 $PID' USR1
while [ $STOP -eq 0 ]; do
  LINE=$(python scripts/runqueue.py claim "$Q")
  [ -z "$LINE" ] && { echo "kuyruk boş"; break; }
  echo "$(date) BAŞLA: $LINE"
  if [[ "$LINE" == glue* ]]; then
    python ${LINE#glue } &
  else
    python scripts/train.py --config $LINE data.num_workers=0 &
  fi
  PID=$!
  wait $PID; wait $PID
  RC=$?
  PID=""
  # 143/138 = Slurm sinyaliyle kesildi (normal); diğer hatalar sayılır
  if [ $RC -ne 0 ] && [ $RC -ne 143 ] && [ $RC -ne 138 ] && [ $STOP -eq 0 ]; then python scripts/runqueue.py fail "$Q" $LINE; fi
  python scripts/runqueue.py release "$Q" $LINE
  echo "$(date) BİTTİ rc=$RC: $LINE"
done
