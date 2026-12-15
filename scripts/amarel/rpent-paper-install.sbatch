#!/usr/bin/env bash
set -euo pipefail
project=$1
source="$project/releases/RPent-cfd6a3a"
venv="$project/envs/rpent-cfd6a3a"
export UV_PYTHON_INSTALL_DIR="$project/cache/uv-python"
export UV_CACHE_DIR="$project/cache/uv-rpent"
export UV_LINK_MODE=copy
export UV_CONCURRENT_DOWNLOADS=4
export UV_CONCURRENT_BUILDS=2
export HF_HOME="$project/cache/hf-rpent"
export LIBERO_CONFIG_PATH="$project/cache/rpent-paper-libero-config"
mkdir -p "$LIBERO_CONFIG_PATH"
printf 'host=%s commit=%s\n' "$(hostname)" "$(cat "$source/SOURCE_COMMIT")"
"$project/bin/uv" venv --python 3.12 "$venv"
"$project/bin/uv" pip install --python "$venv/bin/python" "$source[full]"
"$project/bin/uv" pip freeze --python "$venv/bin/python" > "$venv/installed.txt"
liberopro_dir=$(find "$venv/lib" -type d -path '*/site-packages/liberopro/liberopro' -print -quit)
test -n "$liberopro_dir"
"$venv/bin/liberopro-download-assets" --skip-existing
test -s "$liberopro_dir/assets/serving_region.xml"
