import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from film_dust import native  # noqa: E402


def have_native() -> bool:
    try:
        native.binary()
        return True
    except FileNotFoundError:
        return False


needs_native = pytest.mark.skipif(not have_native(), reason="the native film-dust program is not built")
needs_runtime = pytest.mark.skipif(not os.environ.get("RAWMAKASE_ORT_LIB"), reason="RAWMAKASE_ORT_LIB is not set")
