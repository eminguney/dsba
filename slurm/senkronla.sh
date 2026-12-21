#!/bin/bash
# Yerel proje kodunu TRUBA'ya kopyalar (veri ve çıktılar hariç). Git Bash'ten çalıştırın.
cd "$(dirname "$0")/.."
tar czf - --exclude='__pycache__' --exclude='desktop.ini' src scripts configs tests slurm queues \
  | ssh truba 'mkdir -p /arf/scratch/<kullanici>/DSBA-Project /arf/scratch/<kullanici>/dsba_runs && tar xzf - -C /arf/scratch/<kullanici>/DSBA-Project'
echo "TRUBA'ya senkronlandı: /arf/scratch/<kullanici>/DSBA-Project"
