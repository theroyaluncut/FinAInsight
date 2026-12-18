"""Download the local embedding model (about 80 MB) into Chroma's cache folder.

    python -m app.embeddings.fetch

TLS certificates are always verified. If your network uses a TLS-inspecting proxy whose root certificate is installed in the
operating system (common on corporate machines), `pip install truststore` and this tool will use the OS certificate store.
"""
from __future__ import annotations

import sys
import tarfile
import tempfile
from pathlib import Path

import httpx

from app.embeddings.local import MODEL_SUBDIR

URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"


def main() -> int:
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    if (MODEL_SUBDIR / "model.onnx").exists():
        print(f"Model already present in {MODEL_SUBDIR}")
        return 0
    MODEL_SUBDIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "onnx.tar.gz"
        with httpx.stream("GET", URL, timeout=httpx.Timeout(30, read=180), follow_redirects=True) as r:
            r.raise_for_status()
            with archive.open("wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        with tarfile.open(archive) as tar:
            tar.extractall(MODEL_SUBDIR.parent, filter="data")
    print(f"Model installed in {MODEL_SUBDIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
