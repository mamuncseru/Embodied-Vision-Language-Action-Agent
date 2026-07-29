#!/bin/bash
#SBATCH --job-name=evla-probe
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/probe_%j.log
set -euo pipefail
# Slurm copies the batch script into its spool directory, so $0 does not point
# into the repo. SLURM_SUBMIT_DIR is where sbatch was invoked from.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
echo "[probe] node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
# The gpu nodes have no route to the internet -- only the login node does.
# Without these, every from_pretrained call spends ~60s in DNS retries before
# falling back to the local cache. Download weights from the login node first.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python3 bench/probe.py "$@"
