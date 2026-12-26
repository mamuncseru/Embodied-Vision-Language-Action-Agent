#!/bin/bash
#SBATCH --job-name=evla-bench
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/bench_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
echo "[bench] node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python3 -u -m evla.cli "$@"
