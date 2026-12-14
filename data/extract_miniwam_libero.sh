#!/usr/bin/env bash
# Run on a GPU with the pinned MiniWAM environment and data extra installed.
set -euo pipefail
upstream="$(realpath "${1:?Pass MiniWAM-release checkout}")"
data_root="$(realpath "${2:?Pass extracted LIBERO-fastwam dataset root}")"
features_root="$(realpath -m "${3:?Pass output feature directory}")"
cd "$upstream"

datasets=(libero_object_no_noops_lerobot libero_spatial_no_noops_lerobot)
stats_mix="$(IFS=,; echo "${datasets[*]}")"
python_bin="${MINIWAM_PYTHON:-python}"
extra=()
if [[ -n "${TEXT_FEATURES_SOURCE_ROOT:-}" ]]; then
    extra+=(--text_features_source_root "$TEXT_FEATURES_SOURCE_ROOT")
fi
for dataset in "${datasets[@]}"; do
    "$python_bin" scripts/data/extract_dataset_feature_libero.py \
        --data_root "$data_root" --data_mix "$dataset" --stats_data_mix "$stats_mix" \
        --visual_encoder dinov3 --action_normalization minmax --output_dir "$features_root/$dataset" \
        --future_rgb_horizon 16 --per_view_resolution 224 224 --num_main_slots 1 --num_wrist_slots 1 \
        --main_camera_keys image --wrist_camera_keys wrist_image --device cuda --dtype bf16 \
        --batch_size "${BATCH_SIZE:-8}" --max_episodes "${MAX_EPISODES:--1}" "${extra[@]}"
done
"$python_bin" scripts/data/build_libero_text_feature_cache.py --features_root "$features_root"
