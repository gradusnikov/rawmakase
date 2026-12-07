"""What produced a dataset or a run, by content: a digest of this package's source files and
of the native program, so two different uncommitted versions never share an identity."""
from __future__ import annotations

import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def code_digest() -> dict:
    h = hashlib.sha256()
    for path in sorted(PACKAGE.glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    out = {"python": h.hexdigest()}
    try:
        from . import native
        binary = native.binary()
        out["native"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    except FileNotFoundError:
        out["native"] = None
    return out
