"""Text to learn from, all of it already on your machine."""
import os
import sysconfig
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]          # the 100-days repository


def python_stdlib(limit_files=None):
    """Python's own standard library source code. Returns (train, held_out)."""
    lib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(lib.glob("*.py"))[:limit_files]
    return _split([f.read_text(encoding="utf-8", errors="ignore") for f in files])


def readmes():
    """Every README in this repository: the model learns to write like these project write-ups."""
    files = sorted(REPO.glob("projects/*/README.md")) + [REPO / "README.md"]
    return _split([f.read_text(encoding="utf-8", errors="ignore") for f in files if f.exists()])


def folder(path, pattern="*.txt"):
    files = sorted(Path(path).rglob(pattern))
    if not files:
        raise SystemExit(f"no {pattern} files under {path}")
    return _split([f.read_text(encoding="utf-8", errors="ignore") for f in files])


def _split(docs):
    """Hold out every 10th document, so the test text was never seen in training."""
    train = "\n".join(d for i, d in enumerate(docs) if i % 10 != 9)
    held = "\n".join(d for i, d in enumerate(docs) if i % 10 == 9)
    return train, held


CORPORA = {"python": python_stdlib, "readmes": readmes}


def load(name):
    if name in CORPORA:
        return CORPORA[name]()
    if os.path.isdir(name):
        return folder(name)
    raise SystemExit(f"unknown corpus {name!r}: use python, readmes, or a folder of .txt files")
