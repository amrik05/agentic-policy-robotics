import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path

from rpent.components.models.facade import BaseVLAFacade
from worker import send, receive

root = Path(__file__).resolve().parents[1]


# This class allows RPent to communicate with SmolVLA even though
# they run in separate Python environments.
class Adapter(BaseVLAFacade):
    def __init__(self, proc, k):
        self.proc = proc
        self.k = k

        # This line prevents multiple requests from being sent to the worker at once.
        self.lock = threading.Lock()

        super().__init__()
        self._rpc['vla.status'] = lambda: {'action_chunk': self.k}

    def predict(self, obs, options=None):
        with self.lock:
            keys = (
                'main_images',
                'wrist_images',
                'states',
                'task_descriptions'
            )

            # Here we pass only the inputs that SmolVLA needs to predict the next set of actions.
            data = {key: obs[key] for key in keys}
            send(self.proc.stdin, **data)

            reply = receive(self.proc.stdout)

            # This records the prediction time so we can compare it with pi0.5 later.
            print(
                f"policy_seconds={float(reply['seconds']):.6f}",
                file=sys.stderr
            )

            return reply['actions']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # The default is 5 actions so the robot can observe the scene again before continuing.
    parser.add_argument('--k', type=int, default=5, choices=range(1, 51))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args()

    env = dict(
        os.environ,
        HF_HOME=str(root / 'cache/huggingface'),
        HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
        PYTHONDONTWRITEBYTECODE='1'
    )

    # Removing PYTHONPATH helps prevent RPent's dependencies from interfering with SmolVLA.
    env.pop('PYTHONPATH', None)

    cmd = [
        root / '.venv/bin/python',
        Path(__file__).with_name('worker.py'),
        str(args.seed),
        str(args.k)
    ]

    if args.synthetic:
        cmd.append('--synthetic')

    # Here the worker runs as a separate process and communicates with RPent through pipes.
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env
    ) as child:
        try:
            receive(child.stdout)

            Adapter(child, args.k).serve(
                transport='socket',
                host='127.0.0.1',
                port=args.port
            )
        finally:
            child.terminate()