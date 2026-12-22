"""Download the real-recording test set (openly licensed songs) and cut excerpts.

    python eval/fetch_real.py --out eval/data/real

Every song in ``real_songs.json`` is Creative Commons Attribution (BY or BY-SA)
or public domain; see ``eval/REAL_SONGS.md`` for credits.  For archive.org
items the licence recorded on the item is checked against the manifest before
the file is used.  Excerpts are written as WAV plus a small JSON with metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "chiptune-converter-testset/1.0"}
LIBROSA_DATA = "https://raw.githubusercontent.com/librosa/data/main/audio/"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def _norm_lic(u: str) -> str:
    return (u or "").replace("https://", "").replace("http://", "").rstrip("/")


def fetch(song: dict, out_dir: str, cache_dir: str) -> str:
    dest = os.path.join(out_dir, song["id"] + ".wav")
    if os.path.exists(dest):
        return dest
    os.makedirs(cache_dir, exist_ok=True)
    raw = os.path.join(cache_dir, song["id"] + os.path.splitext(song["file"])[1])
    if not os.path.exists(raw):
        if song["source"] == "archive.org":
            meta = json.loads(_get(f"https://archive.org/metadata/{song['item']}"))
            lic = meta.get("metadata", {}).get("licenseurl")
            if _norm_lic(lic) != _norm_lic(song["license_url"]):
                raise RuntimeError(f"{song['id']}: licence on archive.org is {lic!r}, manifest says {song['license_url']!r}")
            url = f"https://archive.org/download/{song['item']}/" + urllib.parse.quote(song["file"])
        elif song["source"] == "librosa-data":
            url = LIBROSA_DATA + urllib.parse.quote(song["file"])
        else:
            raise ValueError(song["source"])
        data = _get(url)
        with open(raw, "wb") as fh:
            fh.write(data)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(song["start"]), "-t", str(song["duration"]),
                    "-i", raw, "-ac", "2", "-ar", "44100", dest], check=True)
    with open(os.path.join(out_dir, song["id"] + ".json"), "w") as fh:
        json.dump(song, fh, indent=1)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data", "real"))
    ap.add_argument("--cache", default=os.path.join(HERE, "data", "downloads"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(HERE, "real_songs.json")) as fh:
        songs = json.load(fh)
    failed = 0
    for s in songs:
        if a.only and s["id"] not in a.only:
            continue
        try:
            print("ok  ", fetch(s, a.out, a.cache))
        except Exception as e:  # keep going; report at the end
            failed += 1
            print("FAIL", s["id"], e, file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
