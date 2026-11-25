#!/bin/bash
#SBATCH --job-name=sasrec_final_amzn
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sasrec_final_%j.out
# Final SASRec runs with the frozen tuned config (tune/sasrec_best_config.json):
# final window seeds 0..9 + tune/secondary windows (seed 0) -> final/.
# Then seed 0 again in the same job (same GPU) -> final_repeat/, for the determinism check.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"  # submit from the repo root
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
PY=${PY:-python}  # python env with torch (CUDA), pandas, pyarrow, optuna
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
sha256sum tune/sasrec_best_config.json
time $PY -m src.recsys.sasrec_run --config tune/sasrec_best_config.json --out-dir final --seeds 0 1 2 3 4 5 6 7 8 9
time $PY -m src.recsys.sasrec_run --config tune/sasrec_best_config.json --out-dir final_repeat --seeds 0 --no-aux-windows
