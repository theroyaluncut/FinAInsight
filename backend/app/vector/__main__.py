"""python -m app.vector [--rebuild] [--missing]   (re)build the ChromaDB index from the documents in the database."""
import argparse
import logging

from app.db.session import init_db
from app.vector import indexer


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m app.vector")
    ap.add_argument("--rebuild", action="store_true", help="drop every vector collection first")
    ap.add_argument("--missing", action="store_true", help="only index documents that are not fully indexed yet")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    init_db()
    result = indexer.reindex_all(
        rebuild=a.rebuild, only_missing=a.missing,
        progress=lambda n, total: print(f"\r  {n}/{total} documents", end="", flush=True) if n % 10 == 0 or n == total else None,
    )
    print("\n", result)


if __name__ == "__main__":
    main()
