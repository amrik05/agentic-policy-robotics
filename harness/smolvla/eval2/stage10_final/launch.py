
import os
import sys
import runpy
from pathlib import Path

i = int(os.environ["SLURM_ARRAY_TASK_ID"])
assert 0 <= i < 10

os.environ["FORMAL_SEED"] = str(1 + i // 6)
os.environ["SLURM_ARRAY_TASK_ID"] = str(i % 6)

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder))
runpy.run_path(str(folder / "live.py"),
               run_name="__main__")
