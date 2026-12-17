#!/usr/bin/env python3
"""Download the UCI Adult dataset and verify its SHA-256 checksums.

The dataset is not committed to the repository. Run this script before
training:

    python scripts/download_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult"
FILES: dict[str, dict[str, str]] = {
    "adult.data": {
        "url": f"{BASE_URL}/adult.data",
        "sha256": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    },
    "adult.test": {
        "url": f"{BASE_URL}/adult.test",
        "sha256": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
    },
}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {path.name}: expected {expected}, got {actual}"
        )


def download_file(url: str, destination: Path, expected_sha256: str, force: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        verify_sha256(destination, expected_sha256)
        print(f"ok (cached) {destination} sha256={expected_sha256[:12]}...")
        return destination

    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as out:
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    verify_sha256(temporary, expected_sha256)
    temporary.replace(destination)
    print(f"ok {destination} sha256={expected_sha256[:12]}...")
    return destination


def download_dataset(data_dir: Path = DEFAULT_DATA_DIR, force: bool = False) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for filename, spec in FILES.items():
        paths[filename] = download_file(
            spec["url"],
            data_dir / filename,
            spec["sha256"],
            force=force,
        )
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args(argv)
    try:
        download_dataset(args.data_dir, force=args.force)
    except Exception as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
