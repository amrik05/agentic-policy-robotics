#!/usr/bin/env bash
#SBATCH --job-name=miniwam-prepare
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
set -euo pipefail
umask 077
p="${1:?Pass Amarel project path}"
w="$p/releases/MiniWAM-15bac36"
archives="$p/datasets/libero-fastwam-ee018b9"
root="$archives/extracted"
venv="$p/envs/miniwam-15bac36"
export UV_CACHE_DIR="$p/cache/uv-miniwam" UV_PYTHON_INSTALL_DIR="$p/cache/uv-python"
export PYTHONNOUSERSITE=1
export PATH="$p/bin:$p/releases/e230970b5d22d6025b2cc91f4980de5ffaf1896b/.venv/bin:$PATH"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
mkdir -p "$root" "$p/envs" "$w/.libero"
printf 'job=%s node=%s MiniWAM=%s LIBERO=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(cat "$w/SOURCE_COMMIT")" "$(cat "$w/LIBERO/SOURCE_COMMIT")"
for suite in object spatial 10 goal; do
    stem="libero_${suite}_no_noops_lerobot"
    [[ ! -f "$root/$stem/.complete" ]] || continue
    if [[ "$suite" == object || "$suite" == spatial ]]; then
        tar -xzf "$archives/$stem.tar.gz" -C "$root" "$stem"
    else
        tar -xzf "$archives/$stem.tar.gz" -C "$root" "$stem/data" "$stem/meta"
    fi
    touch "$root/$stem/.complete"
    printf 'Extracted %s\n' "$stem"
done
if [[ ! -x "$venv/bin/python" ]]; then uv venv --python 3.10 "$venv"; fi
requirements=$(mktemp)
trap 'rm -f -- "$requirements"' EXIT
awk '/^  - [[:alnum:]]/ {sub(/^  - /, ""); print}' "$w/environment.yml" > "$requirements"
uv pip install --python "$venv/bin/python" --index https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match -r "$requirements"
cat > "$w/.libero/config.yaml" <<EOF
assets: $w/LIBERO/libero/libero/assets
bddl_files: $w/LIBERO/libero/libero/bddl_files
benchmark_root: $w/LIBERO/libero/libero
datasets: $w/LIBERO/libero/datasets
init_states: $w/LIBERO/libero/libero/init_files
EOF
export LIBERO_CONFIG_PATH="$w/.libero" PYTHONPATH="$w:$w/LIBERO" MUJOCO_GL=egl
"$venv/bin/python" "$w/scripts/verify_miniwam_environment.py" --check-libero
