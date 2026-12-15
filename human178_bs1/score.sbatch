#!/bin/bash
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=auto178_bs1
#SBATCH --output=auto178_%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export WORK="$PWD"
export RUN="$WORK/run_$SLURM_JOB_ID"
mkdir -p "$RUN" "$HOME/tmp"
export TMPDIR="$HOME/tmp" SINGULARITY_TMPDIR="$HOME/tmp" SINGULARITY_CACHEDIR="$HOME/tmp"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ROOT="$HOME/phygdpo"
export EVALDIR="$ROOT/Open-PhyGDPO/PhyAugPipe/videophy/VIDEOPHY2"
echo "Job $SLURM_JOB_ID at $(date) / $RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv
git -C "$ROOT/Open-PhyGDPO" rev-parse HEAD || true
singularity exec --nv --overlay "$ROOT/overlay-25GB-500K.ext3:ro" \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  bash "$WORK/inside.sh"
python3 compare.py "$RUN/slice1.csv" | tee "$RUN/report.txt"
echo "DONE $RUN"
