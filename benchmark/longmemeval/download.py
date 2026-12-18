"""Download the LongMemEval cleaned-S dataset used by ReMe.

Source: https://huggingface.co/datasets/agentscope-ai/ReMe_longmemeval_clean_s_v2
(downloaded via the hf-mirror.com mirror for reliability).

The file ``longmemeval_s_reme_cleaned.json`` is saved under ``dataset/`` next to this
script using the same name as on the remote (``benchmark/longmemeval/config.yaml``
points to it).

Usage:
    python download.py           # download cleaned-S (skip if it already exists)
"""

import os
import sys
import tempfile
import urllib.request

BASE_URL = "https://hf-mirror.com/datasets/agentscope-ai/ReMe_longmemeval_clean_s_v2/resolve/main"
TARGET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")

# Files to download (saved with the same name as on the remote).
FILES = [
    "longmemeval_s_reme_cleaned.json",
]


def download_file(filename: str):
    """Download a single file from the mirror to the target directory."""
    url = f"{BASE_URL}/{filename}"
    dest = os.path.join(TARGET_DIR, filename)

    if os.path.exists(dest):
        size = os.path.getsize(dest)
        print(f"  [skip] {filename} already exists ({size / 1024 / 1024:.1f} MB)")
        return

    print(f"  [downloading] {filename} ...")
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{filename}.", suffix=".part", dir=TARGET_DIR, delete=False
        ) as temporary:
            temporary_path = temporary.name
        urllib.request.urlretrieve(url, temporary_path, reporthook=_progress)
        size = os.path.getsize(temporary_path)
        os.replace(temporary_path, dest)
        print(f"\n  [done] {filename} ({size / 1024 / 1024:.1f} MB)")
    except Exception as e:
        print(f"\n  [error] {filename}: {e}")
        sys.exit(1)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.remove(temporary_path)


def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 / total_size)
        mb = downloaded / 1024 / 1024
        total_mb = total_size / 1024 / 1024
        sys.stdout.write(f"\r    {mb:.1f}/{total_mb:.1f} MB ({pct:.1f}%)")
    else:
        mb = downloaded / 1024 / 1024
        sys.stdout.write(f"\r    {mb:.1f} MB downloaded")
    sys.stdout.flush()


if __name__ == "__main__":
    os.makedirs(TARGET_DIR, exist_ok=True)
    print(f"Downloading LongMemEval cleaned-S dataset to: {TARGET_DIR}\n")
    for fname in FILES:
        download_file(fname)
    print("\nAll files downloaded successfully!")
