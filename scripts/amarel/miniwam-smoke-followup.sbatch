#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
umask 077
p="${1:?Pass Amarel project path}"
first_job="${2:?Pass the completed two-update job ID}"
mode="${3:?Pass resume, eval, or overfit}"
cd "$p/releases/6825cde5fffa5fc1348f5c5c39f1d03d29a113d4"
w="$p/releases/MiniWAM-15bac36"
parent="$p/checkpoints/miniwam-df15bb160e98b384440904d75422627ff2c44087/libero"
features="$p/datasets/miniwam-smoke-features-$first_job"
out="$p/runs/miniwam-control-smoke-$first_job"
export MINIWAM_ROOT="$w" MINIWAM_PYTHON="$p/envs/miniwam-15bac36/bin/python"
export HF_HUB_CACHE="$p/private-hf-hub" HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export LIBERO_CONFIG_PATH="$w/.libero" PYTHONPATH="$w:$w/LIBERO"
printf 'job=%s node=%s mode=%s output=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$mode" "$out"
args=(control --upstream "$w" --parent "$parent" --batch 8
    --features "$features/libero_object_no_noops_lerobot,$features/libero_spatial_no_noops_lerobot")
case "$mode" in
    resume)
        exec "$MINIWAM_PYTHON" -m train.finetune_miniwam "${args[@]}" \
            --output "$out" --resume "$out/step_000002" --steps 200 --save-every 100 ;;
    eval)
        cd "$p/releases/956137a1600d93064818bd2007e02934f8a4c000"
        export MINIWAM_TEXT_FEATURE_CACHE="$parent/libero_instruction_features.pt"
        export TASK_IDS='0 7' TRIALS=2 DENOISE_STEPS=20
        exec bash scripts/eval_quick.sh miniwam "$out/step_000200" "$out/eval-200" ;;
    overfit)
        exec "$MINIWAM_PYTHON" -m train.finetune_miniwam "${args[@]}" \
            --output "$p/runs/miniwam-control-overfit" --steps 300 --save-every 300 --overfit-one-batch ;;
    *) exit 2 ;;
esac
