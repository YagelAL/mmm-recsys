#!/bin/bash
#SBATCH --job-name=sasrec_smoke_amzn
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/sasrec_smoke_%j.out
# Smoke test (debug only, outputs in smoke/, never results/): GPU preflight,
# then 2 tuning trials x 2 epochs on the full tune window to time one epoch on GPU.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"  # submit from the repo root
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
PY=${PY:-python}  # python env with torch (CUDA), pandas, pyarrow, optuna
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY -c "import torch; a=torch.randn(512,512,device='cuda'); print('cuda ok', torch.__version__, torch.version.cuda, (a@a).sum().item()!=0)"
mkdir -p smoke
rm -f smoke/smoke_optuna.db
time $PY -m src.recsys.sasrec_tune --db smoke/smoke_optuna.db --out-dir smoke --n-trials 2 --max-epochs 2
