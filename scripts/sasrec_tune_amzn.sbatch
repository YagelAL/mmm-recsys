#!/bin/bash
#SBATCH --job-name=sasrec_tune_amzn
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/sasrec_tune_%j.out
# SASRec tuning: 30 Optuna trials, fit on train, score on validation only.
# Study lives in tune/sasrec_optuna.db (sqlite), so a resubmit resumes it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"  # submit from the repo root
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
PY=${PY:-python}  # python env with torch (CUDA), pandas, pyarrow, optuna
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
mkdir -p tune
time $PY -m src.recsys.sasrec_tune --db tune/sasrec_optuna.db --out-dir tune --n-trials 30 --max-epochs 100
