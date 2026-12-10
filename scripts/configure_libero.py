"""Configure hf-libero without an interactive first-run prompt."""

import json
import os
import sys
import sysconfig
from pathlib import Path


root = Path(sysconfig.get_path("purelib")) / "libero" / "libero"
assets = Path(sys.argv[1]).resolve()
bundled_assets = root / "assets"
if not assets.is_dir():
    raise SystemExit(f"Missing LIBERO assets at {assets}. Run scripts/setup.sh.")
if not bundled_assets.exists():
    bundled_assets.symlink_to(assets, target_is_directory=True)

config = Path(os.environ["LIBERO_CONFIG_PATH"])
config.mkdir(parents=True, exist_ok=True)
paths = {
    "benchmark_root": str(root),
    "bddl_files": str(root / "bddl_files"),
    "init_states": str(root / "init_files"),
    "datasets": str(config.parent / "datasets"),
    "assets": str(assets),
}
(config / "config.yaml").write_text(json.dumps(paths) + "\n")
