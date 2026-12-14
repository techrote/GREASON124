#!/usr/bin/env python3
"""Fetch Sophontic's exact vanilla GPT-2 comparison weights without importing a model."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

MODEL_ID = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
URL = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/model.safetensors?download=true"

def hash_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("demo/models/weights/gpt2-124m.safetensors"))
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    target = args.output
    if target.exists():
        if hash_file(target) != SHA256:
            p.exit(1, f"SHA-256 mismatch; existing file left untouched: {target}\n")
        print(f"Verified {target}: {target.stat().st_size} bytes, SHA-256 {SHA256}")
        return
    if args.verify_only:
        p.exit(1, f"Missing file: {target}\n")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".partial")
    temp = Path(name)
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as output, urlopen(URL, timeout=45) as source:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            p.exit(1, "SHA-256 mismatch; no model was installed.\n")
        # Never replace bytes another process has placed here.
        try:
            os.link(temp, target)
        except FileExistsError:
            if hash_file(target) != SHA256:
                p.exit(1, f"Conflicting concurrent file left untouched: {target}\n")
        print(f"Verified {target}: {target.stat().st_size} bytes, SHA-256 {SHA256}")
    finally:
        temp.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
