import os
import sys
import runpy
from pathlib import Path


i = int(os.environ["SLURM_ARRAY_TASK_ID"])
assert 0 <= i < 10

# The first six episodes use seed 1 and the remaining four use seed 2.
# The modulo lets us reuse the task combinations in cases.py.
os.environ["FORMAL_SEED"] = str(1 + i // 6)
os.environ["SLURM_ARRAY_TASK_ID"] = str(i % 6)

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder))

# Run the live evaluation with the selected task and seed.
runpy.run_path(
    str(folder / "live.py"),
    run_name="__main__"
)