#!/usr/bin/env bash
#SBATCH --job-name=miniwam-full-features
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
set -euo pipefail
umask 077

cd "${1:?Pass the pinned project release}"
upstream="${2:?Pass the pinned MiniWAM source}"
data="${3:?Pass the extracted LIBERO-fastwam root}"
features="${4:?Pass the full feature output root}"
export HF_HUB_CACHE="${MINIWAM_HUB_CACHE:?Pass the pinned DINOv3 cache}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export LIBERO_CONFIG_PATH="$upstream/.libero" PYTHONPATH="$upstream:$upstream/LIBERO"
export MAX_EPISODES=-1
unset TEXT_FEATURES_SOURCE_ROOT
printf 'job=%s node=%s commit=%s features=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(cat SOURCE_COMMIT)" "$features"

bash data/extract_miniwam_libero.sh "$upstream" "$data" "$features"
"$MINIWAM_PYTHON" - "$data" "$features" <<'PY'
import json
import sys
from pathlib import Path

data, features = map(Path, sys.argv[1:])
for name in ("libero_object_no_noops_lerobot", "libero_spatial_no_noops_lerobot"):
    raw = data / name / "meta/episodes.jsonl"
    suite = features / name
    episodes = [json.loads(line)["episode_index"] for line in raw.read_text().splitlines()]
    missing = [index for index in episodes if not (suite / f"episode_{index:06d}/metadata.json").is_file()]
    if missing or not (suite / "dataset_statistics.pkl").is_file():
        raise SystemExit(f"Incomplete features for {name}, missing episode indices: {missing}")
    print(f"{name}: verified {len(episodes)} extracted episodes")
PY
touch "$features/.complete"
