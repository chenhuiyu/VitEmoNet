"""Fetch the video DE derivative for the complete cohort of EmoEEG-MC."""

import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://s3.amazonaws.com/openneuro.org/ds005540/derivatives/"
ROOT = Path("data/emo")


def fetch(entry):
    filename, digest = entry.split()
    path = ROOT / filename
    relative = f"{filename[:6]}/ses-vid/eeg/{filename}"
    for attempt in range(4):
        try:
            if (
                path.exists()
                and hashlib.sha256(path.read_bytes()).hexdigest() == digest
            ):
                return
            with urllib.request.urlopen(BASE + relative, timeout=60) as response:
                blob = response.read()
            if digest != "-" and hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError("Digest mismatch")
            path.write_bytes(blob)
            print(filename, hashlib.sha256(blob).hexdigest(), flush=True)
            return
        except (ValueError, OSError) as error:
            print("retry", filename, error, flush=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=7) as pool:
        list(pool.map(fetch, Path("emo.sha256").read_text().splitlines()))
