"""Relay one smoke run's loopback RPent endpoints through an SSH/Slurm pipe."""
import base64
import http.client
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

SERVICES = ("env", "pi05", "sam3")
MAX_BODY = 64 * 1024 * 1024


def serve_compute(endpoints):
    ports = {}
    for line in Path(endpoints).read_text().splitlines():
        name, url = line.split()
        address = urlsplit(url)
        service = Path(name).stem
        if service in SERVICES and address.hostname == "127.0.0.1":
            ports[service] = address.port

    print(json.dumps({"ready": sorted(ports)}), flush=True)
    for line in sys.stdin.buffer:
        try:
            service, encoded_body = json.loads(line)
            connection = http.client.HTTPConnection("127.0.0.1", ports[service], timeout=150)
            try:
                connection.request("POST", "/call", body=base64.b64decode(encoded_body),
                                   headers={"Content-Type": "application/json"})
                response = connection.getresponse()
                payload = [response.status, base64.b64encode(response.read()).decode("ascii")]
            finally:
                connection.close()
        except (OSError, KeyError, ValueError, http.client.HTTPException) as error:
            payload = [502, base64.b64encode(json.dumps(
                {"ok": False, "error": f"RPC forwarding error: {type(error).__name__}"}
            ).encode()).decode("ascii")]
        print(json.dumps(payload), flush=True)


def serve_laptop(output, command):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as bridge:
        assert bridge.stdin is not None and bridge.stdout is not None
        if json.loads(bridge.stdout.readline()).get("ready") != sorted(SERVICES):
            raise RuntimeError("Missing compute-node RPC services")
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                if self.path != "/call":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    self.send_error(413)
                    return
                body = base64.b64encode(self.rfile.read(length)).decode("ascii")
                with lock:
                    bridge.stdin.write(json.dumps([self.server.service, body]).encode() + b"\n")
                    bridge.stdin.flush()
                    reply = bridge.stdout.readline()
                if not reply:
                    self.send_error(502)
                    return
                status, encoded = json.loads(reply)
                response = base64.b64decode(encoded)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        servers = {}
        try:
            for service in SERVICES:
                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                server.service = service
                servers[service] = server
                threading.Thread(target=server.serve_forever, daemon=True).start()
            urls = {name: f"http://127.0.0.1:{server.server_port}" for name, server in servers.items()}
            Path(output).write_text(json.dumps(urls))
            print(json.dumps(urls), flush=True)
            if bridge.wait() != 0:
                raise RuntimeError("Slurm RPC pipe ended")
        finally:
            for server in servers.values():
                server.shutdown()
                server.server_close()
            if bridge.poll() is None:
                bridge.terminate()


if __name__ == "__main__":
    if sys.argv[1] == "compute":
        serve_compute(sys.argv[2])
    else:
        serve_laptop(sys.argv[2], sys.argv[3:])
