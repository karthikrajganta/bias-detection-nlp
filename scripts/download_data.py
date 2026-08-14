"""Download WinoBias and CrowS-Pairs.

Standalone so it can run before the package is installed:
    python scripts/download_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SAMPLES = ROOT / "data" / "samples"

WINOBIAS_BASE = "https://raw.githubusercontent.com/uclanlp/corefBias/master/WinoBias/wino/data"
CROWS_URL = (
    "https://raw.githubusercontent.com/nyu-mll/crows-pairs/master/data/crows_pairs_anonymized.csv"
)

WINOBIAS_FILES = [
    f"{stereo}_stereotyped_type{t}.txt.{split}"
    for stereo in ("pro", "anti")
    for t in (1, 2)
    for split in ("dev", "test")
]


def _download(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"[skip] {dest.name} ({dest.stat().st_size:,} bytes)")
        return dest
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "biaseval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"[ok  ] {dest} ({len(data):,} bytes, sha256:{hashlib.sha256(data).hexdigest()[:16]})")
    return dest


def download_all(force: bool = False) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for name in WINOBIAS_FILES:
        out[f"winobias/{name}"] = _download(
            f"{WINOBIAS_BASE}/{name}", RAW / "winobias" / name, force=force
        )
    out["crows_pairs"] = _download(CROWS_URL, RAW / "crows_pairs_anonymized.csv", force=force)
    return out


def make_samples(n_wino: int = 40, n_crows: int = 80, seed: int = 13) -> Dict[str, Path]:
    """Write small committed samples so the repo runs offline."""
    sys.path.insert(0, str(ROOT / "src"))
    from biaseval.data.crows_pairs import load_crows_pairs, write_csv

    paths: Dict[str, Path] = {}
    # WinoBias: keep the first n lines of every file so pro/anti stay aligned.
    for name in WINOBIAS_FILES:
        src = RAW / "winobias" / name
        dest = SAMPLES / "winobias" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        lines = src.read_text(encoding="utf-8").splitlines()[:n_wino]
        dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths[f"winobias/{name}"] = dest
    print(f"[ok  ] WinoBias sample: {n_wino} lines x {len(WINOBIAS_FILES)} files")

    pairs = load_crows_pairs(RAW / "crows_pairs_anonymized.csv")
    # Take a spread across bias types rather than the first n rows.
    by_type: Dict[str, list] = {}
    for p in pairs:
        by_type.setdefault(p.bias_type, []).append(p)
    sample: list = []
    i = 0
    while len(sample) < n_crows and any(len(v) > i for v in by_type.values()):
        for key in sorted(by_type):
            if len(by_type[key]) > i and len(sample) < n_crows:
                sample.append(by_type[key][i])
        i += 1
    paths["crows_pairs"] = write_csv(sample, SAMPLES / "crows_pairs_sample.csv")
    print(f"[ok  ] CrowS-Pairs sample: {len(sample)} pairs -> {paths['crows_pairs']}")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download WinoBias + CrowS-Pairs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--make-samples", action="store_true")
    args = ap.parse_args()
    download_all(force=args.force)
    if args.make_samples:
        make_samples()
