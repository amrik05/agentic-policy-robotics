import argparse, os, subprocess, sys, threading
from pathlib import Path
from rpent.components.models.facade import BaseVLAFacade
from worker import send, receive

root = Path(__file__).resolve().parents[1]

class Adapter(BaseVLAFacade):
    def __init__(self, proc, k):
        self.proc, self.k = proc, k
        self.lock = threading.Lock()
        super().__init__()
        self._rpc['vla.status'] = lambda: {'action_chunk': self.k}

    def predict(self, obs, options=None):
        with self.lock:
            send(self.proc.stdin, **{key:obs[key] for key in
                 ('main_images','wrist_images','states','task_descriptions')})
            reply = receive(self.proc.stdout)
            print(f"policy_seconds={float(reply['seconds']):.6f}", file=sys.stderr)
            return reply['actions']

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', type=int, default=5, choices=range(1,51))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args()
    env = dict(os.environ, HF_HOME=str(root/'cache/huggingface'), HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    cmd = [root/'.venv/bin/python', Path(__file__).with_name('worker.py'), str(args.seed), str(args.k)]
    if args.synthetic:
        cmd.append('--synthetic')
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as child:
        try:
            receive(child.stdout)
            Adapter(child,args.k).serve(transport='socket',host='127.0.0.1',port=args.port)
        finally:
            child.terminate()
