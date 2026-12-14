#!/usr/bin/env bash
#SBATCH --job-name=smolvla-setup
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
set -euo pipefail

cd "${1:?Pass the absolute release directory}"
printf 'job=%s node=%s commit=%s source=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$PWD"
command -v git
git --version
uv --version
bash scripts/setup.sh --prepare
