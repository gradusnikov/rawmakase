import os
from pathlib import Path

import pytest

from conftest import needs_native, needs_runtime

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")


@needs_native
@needs_runtime
def test_an_untrained_export_runs_natively_within_tolerance(tmp_path):
    from film_dust import export
    report = export.export(None, tmp_path / "pack", {"base": 4, "depth": 2}, tile=64, overlap=16, seed=0,
                           model_id="test", version="0", runtime=Path(os.environ["RAWMAKASE_ORT_LIB"]),
                           real=None, force=False)
    assert report["passed"]
    assert set(report["cases"]) == {"tile", "odd_frame", "small_frame"}
