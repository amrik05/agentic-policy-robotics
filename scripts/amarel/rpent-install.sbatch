#!/usr/bin/env bash
set -euo pipefail
project=$1
export PATH="$project/bin:$project/vendor/rpent-git/bin:$PATH"
export GIT_EXEC_PATH="$project/vendor/rpent-git/libexec/git-core"
export GIT_TEMPLATE_DIR="$project/vendor/rpent-git/templates"
export UV_CACHE_DIR="$project/cache/uv-rpent"
export UV_PYTHON_INSTALL_DIR="$project/cache/uv-python"
export UV_LINK_MODE=copy
export UV_CONCURRENT_DOWNLOADS=4
export UV_CONCURRENT_BUILDS=2
cd "$project/releases/RPent-e63e22a"
printf 'host=%s commit=%s\n' "$(hostname)" "$(cat SOURCE_COMMIT)"
git --version
bash rpent-install.sh install robot-libero --venv "$project/envs/rpent-e63e22a"
"$project/envs/rpent-e63e22a/bin/rpent" --help >/dev/null
"$project/envs/rpent-e63e22a/bin/liberopro-download-assets" --skip-existing
