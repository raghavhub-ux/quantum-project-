"""Local quantum experiment dashboard. Start with: python dashboard.py"""
import argparse
import hashlib
import json
import mimetypes
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
PROFILES = {"full": ["--mode", "full"], "demo": [], "wide": ["--original-range"], "legacy": ["--legacy"]}
LOCK = threading.Lock()


class Dashboard(BaseHTTPRequestHandler):
    def reply(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parts = urlsplit(self.path).path.strip("/").split("/")
        if len(parts) == 1 and parts[0] in ("", "app.js", "style.css", "fibroadenoma.jpg"):
            path = WEB / (parts[0] or "index.html")
            return self.reply(200, path.read_bytes(), mimetypes.guess_type(path)[0])
        if len(parts) in (3, 4) and parts[0] == "data" and parts[1] in ("recorded", "live") and parts[2] in PROFILES:
            folder = (ROOT / ("research/verification" if parts[1] == "recorded" else "runs/dashboard")) / parts[2]
            manifest = folder / "metrics_summary.json"
            if manifest.exists():
                data = json.loads(manifest.read_bytes())
                if len(parts) == 3:
                    return self.reply(200, json.dumps(data).encode(), "application/json")
                if parts[3] in data["plot_sha256"]:
                    blob = (folder / "plots" / parts[3]).read_bytes()
                    if hashlib.sha256(blob).hexdigest() == data["plot_sha256"][parts[3]]:
                        return self.reply(200, blob, "image/png")
                    return self.send_error(409, "Plot changed; reload the run")
        self.send_error(404)

    def do_POST(self):
        profile = self.path.removeprefix("/run/")
        allowed = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != allowed or self.headers.get("Origin") != f"http://{allowed}":
            return self.send_error(403)
        if self.path != "/run/" + profile or profile not in PROFILES:
            return self.send_error(404)
        if not LOCK.acquire(blocking=False):
            return self.send_error(409, "Another experiment is running")
        try:
            status = subprocess.run([sys.executable, "main.py", "--no-show", *PROFILES[profile],
                "--output-dir", str(ROOT / "runs/dashboard" / profile)], cwd=ROOT, timeout=300)
            if status.returncode:
                return self.send_error(500, "Pipeline failed; see the server console")
            self.reply(200, b'{"complete":true}', "application/json")
        except subprocess.TimeoutExpired:
            self.send_error(504, "Experiment timed out")
        finally:
            LOCK.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard)
    print(f"http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()
