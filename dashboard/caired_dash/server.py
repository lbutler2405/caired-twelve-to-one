"""Local web server for the CAIRED dashboard (Python standard library only).

    cd dashboard && python -m caired_dash.server      # http://127.0.0.1:8765

It listens on this machine only (a non-loopback address needs CAIRED_DASH_ALLOW_REMOTE=1). For
access from elsewhere it should sit behind an access-controlled tunnel. CAIRED_DASH_USER and
CAIRED_DASH_PASSWORD add HTTP basic authentication as a second layer. Uploads are handled in
memory, one analysis runs at a time and a second upload is told to wait. Only the request line,
status and duration are logged. The model weights are never served.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import os
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # CPU inference, leaving the GPU to training jobs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from . import model as md                              # noqa: E402
from .analyse import analyse                           # noqa: E402
from .ecg_input import InputError, MAX_BYTES           # noqa: E402
from .report import build_pdf                          # noqa: E402

HERE = Path(__file__).resolve().parent
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
STATIC = {k: ((HERE / "static" / n).read_bytes(), t) for k, (n, t) in STATIC.items()}   # loaded once
EXAMPLES = HERE.parent / "examples/uploads"            # open data and synthetic files only
EXAMPLE_LIST = {
    "ptb_healthy_control": "PTB, healthy control, 12-lead",
    "ptb_myocardial_infarction": "PTB, myocardial infarction, 12-lead",
    "cinc2017_normal_rhythm.mat": "CinC 2017 handheld, normal rhythm",
    "cinc2017_atrial_fibrillation.mat": "CinC 2017 handheld, atrial fibrillation",
    "synthetic_watch_export.csv": "Synthetic watch export",
    "synthetic_watch_export_reversed.csv": "Synthetic watch export, reversed",
}
USER = os.environ.get("CAIRED_DASH_USER", "caired")
PASSWORD = os.environ.get("CAIRED_DASH_PASSWORD", "")
_CRED = hashlib.sha256(f"{USER}:{PASSWORD}".encode()).digest()
MAX_BODY = int(MAX_BYTES * 4 / 3) + 100_000            # base64 adds a third
MAX_CONNECTIONS = 16
# Host names the server answers to. Add the tunnel's public name with CAIRED_DASH_HOSTNAMES.
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"} | {
    h.strip().lower() for h in os.environ.get("CAIRED_DASH_HOSTNAMES", "").split(",") if h.strip()}
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; object-src 'self' blob:; "
                               "frame-src 'self' blob:; style-src 'self'; base-uri 'none'; form-action 'self'; "
                               "frame-ancestors 'none'",
}
_busy = threading.Lock()                               # one analysis at a time keeps memory bounded
_ready = threading.Event()
VERSIONS = {}


def _summary(res):
    out = {"id": res["id"], "primary": res["primary"], "age": res["age"], "sex": res["sex"],
           "source": res["source"], "leads": len(res["leads"]), "duration": round(res["duration"], 1),
           "flags": [{"level": l, "title": t, "text": x} for l, t, x in res["flags"]], "removed": res["removed"],
           "results": {}}
    for w, r in res["results"].items():
        out["results"][w] = {k: r.get(k) for k in ("probability", "threshold", "positive", "fold_positive",
                                                   "age_sex_probability", "combined_probability")}
        out["results"][w]["fold_range"] = [min(r["rec_per_fold"]), max(r["rec_per_fold"])]
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "CAIRED"
    sys_version = ""
    timeout = 30                                       # a stalled client is dropped after 30 s
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):                 # request line, status and duration, never content
        pass

    def log_request(self, code="-", size="-"):
        dt = time.time() - getattr(self, "_t0", time.time())
        print(time.strftime("%Y-%m-%d %H:%M:%S"), self.command, self.path.split("?")[0], code, f"{dt:.1f}s", flush=True)

    def end_headers(self):                             # every response, errors included, gets these
        for k, v in SECURITY_HEADERS.items():
            self.send_header(k, v)
        super().end_headers()

    def parse_request(self):
        self._t0 = time.time()
        return super().parse_request()

    def _auth(self):
        if not PASSWORD:
            return True
        h = self.headers.get("Authorization", "")
        ok = False
        if h.startswith("Basic "):
            try:
                ok = hmac.compare_digest(hashlib.sha256(base64.b64decode(h[6:], validate=True)).digest(), _CRED)
            except (binascii.Error, ValueError):
                ok = False
        if not ok:
            time.sleep(1.0)                            # a brake on guessing
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="CAIRED", charset="UTF-8"')
            self.send_header("Content-Length", "0")
            self.end_headers()
        return ok

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj, extra=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if not self._same_origin():
            return self._json(403, {"error": "Forbidden."})
        if path == "/healthz":                         # no auth and no detail beyond readiness and versions
            return self._json(200 if _ready.is_set() else 503, {"ready": _ready.is_set(), **VERSIONS})
        if not self._auth():
            return
        if path == "/api/examples":
            return self._json(200, [{"id": k, "label": v} for k, v in EXAMPLE_LIST.items() if (EXAMPLES / k).exists()])
        if path.startswith("/api/example/"):
            key = path.rsplit("/", 1)[1]
            if key not in EXAMPLE_LIST or not (EXAMPLES / key).exists():
                return self._send(404, b"Not found", "text/plain")
            p = EXAMPLES / key
            fl = sorted(p.iterdir()) if p.is_dir() else [p]
            return self._json(200, [{"name": f.name, "data": base64.b64encode(f.read_bytes()).decode()} for f in fl])
        if path not in STATIC:
            return self._send(404, b"Not found", "text/plain")
        body, ctype = STATIC[path]
        self._send(200, body, ctype)

    def _same_origin(self):
        """Refuse requests whose Host is not this server's name (DNS rebinding) and cross-site POSTs."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host not in ALLOWED_HOSTS:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin.split("://", 1)[-1].rsplit(":", 1)[0].strip("[]").lower() in ALLOWED_HOSTS

    def do_POST(self):
        if not self._same_origin():
            return self._json(403, {"error": "Forbidden."})
        if not self._auth():
            return
        if self.path != "/api/analyse":
            return self._send(404, b"Not found", "text/plain")
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._json(415, {"error": "Expected JSON."})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n <= 0 or n > MAX_BODY:
            return self._json(413, {"error": "The upload is empty or larger than 25 MB."})
        if not _busy.acquire(timeout=0.5):             # refuse before reading the body, not after
            return self._json(503, {"error": "Another report is being made. Please try again in a minute."},
                              {"Retry-After": "30"})
        try:
            try:
                req = json.loads(self.rfile.read(n))
                files = {str(f["name"]): base64.b64decode(f["data"], validate=True) for f in req.get("files", [])}
                opts = {k: (req.get(k) or None) for k in ("fs", "units", "age", "sex")}
                opts["fs"] = float(opts["fs"]) if opts["fs"] is not None else None
            except Exception:
                return self._json(400, {"error": "The request could not be read."})
            req = None
            try:
                res = analyse(files, **opts)
                pdf = build_pdf(res)
            except InputError as e:
                return self._json(422, {"error": str(e)})
            except Exception as e:
                ref = uuid.uuid4().hex[:8]
                print("analysis failed", ref, type(e).__name__, flush=True)
                return self._json(500, {"error": f"The analysis failed (reference {ref}). Please check the file."})
            finally:
                files = None
            self._json(200, {"summary": _summary(res), "pdf": base64.b64encode(pdf).decode()})
        finally:
            _busy.release()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    _slots = threading.BoundedSemaphore(MAX_CONNECTIONS)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):    # too many open connections: drop this one
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def _versions():
    import numpy, tensorflow
    p = HERE.parent / "params/caired_params.json"
    weights = sorted((md.RUN / w / f"fold{f}.keras") for w in ("12lead", "lead1") for f in range(5))
    h = hashlib.sha256()
    for f in weights:
        h.update(f.read_bytes())
    return {"tensorflow": tensorflow.__version__, "numpy": numpy.__version__,
            "params_sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16], "weights_sha256": h.hexdigest()[:16]}


def main():
    host = os.environ.get("CAIRED_DASH_HOST", "127.0.0.1")
    port = int(os.environ.get("CAIRED_DASH_PORT", "8765"))
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback and os.environ.get("CAIRED_DASH_ALLOW_REMOTE") != "1":
        sys.exit(f"Refusing to listen on {host}. Use a tunnel, or set CAIRED_DASH_ALLOW_REMOTE=1.")
    srv = Server((host, port), Handler)
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=srv.shutdown, daemon=True).start())

    def warm():
        VERSIONS.update(_versions())
        md.warm_up()
        _ready.set()
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "models loaded", json.dumps(VERSIONS), flush=True)
    threading.Thread(target=warm, daemon=True).start()
    print(f"CAIRED dashboard on http://{host}:{port} (research use only)", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
