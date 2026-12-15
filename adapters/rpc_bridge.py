import sys
import subprocess
import struct
import pickle
import threading
import numpy as np

from rpent.components.models.facade import BaseVLAFacade

worker_python, worker_script, checkpoint, steps, k = sys.argv[1:6]
k = int(k)

class PolicyFacade(BaseVLAFacade):
    def __init__(self):
        self.lock = threading.Lock()
        self.worker = subprocess.Popen(
            [worker_python, "-u", worker_script,
             checkpoint, steps, str(k)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE
        )
        assert self.receive() == "ready"
        super().__init__()

    def receive(self):
        header = self.worker.stdout.read(8)
        if len(header) != 8:
            raise RuntimeError("Policy worker exited")
        size = struct.unpack("!Q", header)[0]
        return pickle.loads(self.worker.stdout.read(size))

    def _register_rpc(self):
        super()._register_rpc()
        self._rpc["vla.status"] = self.get_status
        self._readonly_methods.add("vla.status")

    def get_status(self):
        return {"action_chunk": k}

    def predict(self, obs, options=None):
        with self.lock:
            data = pickle.dumps(obs)
            self.worker.stdin.write(
                struct.pack("!Q", len(data)) + data
            )
            self.worker.stdin.flush()
            result = self.receive()

        if isinstance(result, dict):
            raise RuntimeError(result["error"])

        result = np.asarray(result, dtype=np.float32)
        assert result.shape == (1, k, 7)
        assert np.isfinite(result).all()
        return result

facade = PolicyFacade()
try:
    facade.serve(
        transport="http",
        host="127.0.0.1",
        port=0,
        parent_watch=False
    )
finally:
    facade.worker.terminate()
