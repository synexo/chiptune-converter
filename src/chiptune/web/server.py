"""A small local web page for the converter (no extra dependencies).

    chiptune serve [--port 8765] [--host 127.0.0.1]

Drop an audio file on the page, pick a preset, and listen to / download the
chiptune cover (MP3 or WAV) and its MIDI file.  Everything runs on your own
machine; nothing is uploaded anywhere else.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import threading
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

JOBS: dict = {}
_LOCK = threading.Lock()
_WORK = threading.Semaphore(1)  # one conversion at a time; they are CPU heavy
MAX_UPLOAD = 300 * 1024 * 1024


def _run_job(job_id: str, path: str, params: dict):
    from .. import audio as A
    from ..arrange import ArrangeOptions
    from ..export.midi import to_midi
    from ..pipeline import ConvertOptions, convert

    job = JOBS[job_id]
    try:
        with _WORK:
            job["status"] = "converting"
            opts = ConvertOptions(
                preset=params.get("preset", "nes"),
                tempo=float(params["tempo"]) if params.get("tempo") else None,
                arrange=ArrangeOptions(harmony=params.get("harmony", "auto"),
                                       drums=params.get("drums", "1") != "0"),
            )
            res = convert(path, opts)
            buf = io.BytesIO()
            import soundfile as sf

            sf.write(buf, res.audio, res.sample_rate, format="WAV", subtype="PCM_16")
            job["wav"] = buf.getvalue()
            mid = io.BytesIO()
            to_midi(res.arrangement, expand_arpeggios=True).write(mid)
            job["mid"] = mid.getvalue()
            an = res.arrangement.analysis
            names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
            job["info"] = {
                "tempo": round(an.tempo, 1),
                "key": f"{names[an.key_tonic]} {an.key_mode}",
                "notes": {k: len(v) for k, v in res.arrangement.channels.items()},
                "seconds": {k: round(v, 1) for k, v in res.timings.items()},
            }
            job["status"] = "done"
    except Exception as e:  # report to the page
        traceback.print_exc()
        job["status"] = "error"
        job["error"] = str(e)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


class Handler(BaseHTTPRequestHandler):
    server_version = "chiptune-converter"

    def log_message(self, fmt, *args):  # quieter console
        pass

    def _send(self, code, body: bytes, ctype: str, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            html = resources.files("chiptune.web").joinpath("index.html").read_bytes()
            return self._send(200, html, "text/html; charset=utf-8")
        parts = u.path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "status":
            job = JOBS.get(parts[1])
            if not job:
                return self._send(404, b"{}", "application/json")
            data = {k: job.get(k) for k in ("status", "error", "info", "name")}
            return self._send(200, json.dumps(data).encode(), "application/json")
        if len(parts) == 2 and parts[0] in ("wav", "mid"):
            job = JOBS.get(parts[1])
            if not job or job.get("status") != "done":
                return self._send(404, b"not ready", "text/plain")
            base = os.path.splitext(job.get("name") or "song")[0] + "_chiptune"
            if parts[0] == "wav":
                return self._send(200, job["wav"], "audio/wav",
                                  {"Content-Disposition": f'inline; filename="{base}.wav"'})
            return self._send(200, job["mid"], "audio/midi",
                              {"Content-Disposition": f'attachment; filename="{base}.mid"'})
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/convert":
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_UPLOAD:
            return self._send(413, b'{"error":"file too large or empty"}', "application/json")
        params = {k: v[0] for k, v in parse_qs(u.query).items()}
        name = os.path.basename(params.get("name", "song.mp3"))[:200]
        suffix = os.path.splitext(name)[1][:8] or ".mp3"
        fd, path = tempfile.mkstemp(suffix=suffix, prefix="chiptune-")
        with os.fdopen(fd, "wb") as fh:
            remaining = n
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                fh.write(chunk)
                remaining -= len(chunk)
        job_id = uuid.uuid4().hex[:12]
        with _LOCK:
            # keep memory bounded: forget old finished jobs
            if len(JOBS) > 20:
                for k in list(JOBS)[:-20]:
                    JOBS.pop(k, None)
            JOBS[job_id] = {"status": "queued", "name": name}
        threading.Thread(target=_run_job, args=(job_id, path, params), daemon=True).start()
        return self._send(200, json.dumps({"job": job_id}).encode(), "application/json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="chiptune serve", description="Local web page for chiptune-converter")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://{a.host}:{a.port}/"
    print(f"chiptune-converter is running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
