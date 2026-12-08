"""3-channel RGB + monochrome dust support: tiling, log-opponent model, colour synthesis,
mixed mono/RGB training (including 1ch -> 3ch warm-start), repair benchmark, and export parity."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from conftest import needs_native, needs_runtime
from film_dust import LABEL_DEFECT, LABEL_IGNORE, repairbench, synth, tiling


def test_rgb_tiling_matches_at_odd_sizes():
    rng = np.random.default_rng(0)
    for h, w in [(97, 131), (9, 17), (1, 1), (129, 65)]:
        img = rng.random((h, w, 3)).astype(np.float32)
        out = tiling.run_frame(lambda t: t.mean(axis=-1), img, 64, 16)
        assert np.allclose(out, img.mean(axis=-1), atol=1e-6)


def test_rgb_model_log_opponent_invariance_and_warm_start():
    torch = pytest.importorskip("torch")
    from film_dust import model, train

    m1 = model.build({"base": 4, "depth": 2, "in_channels": 1}).eval()
    m3 = model.build({"base": 4, "depth": 2, "in_channels": 3}).eval()

    # Monochrome replicated [I, I, I] maps to exact zero chroma in transform().
    grey = torch.rand(1, 1, 32, 32) * 0.8 + 0.1
    mono_rgb = grey.repeat(1, 3, 1, 1)
    t3 = m3.transform(mono_rgb)
    assert torch.allclose(t3[:, 0:1], m1.transform(grey), atol=1e-6)
    assert torch.allclose(t3[:, 1:], torch.zeros_like(t3[:, 1:]), atol=1e-6)

    # Achromatic attenuation leaves log-chroma channels unchanged.
    rgb = torch.rand(1, 3, 32, 32) * 0.7 + 0.2
    attenuated = rgb * 0.4
    assert torch.allclose(m3.transform(rgb)[:, 1:], m3.transform(attenuated)[:, 1:], atol=1e-5)

    # Warm-starting a 3-channel model from a 1-channel checkpoint matches on monochrome.
    sd, adapted = train.adapt_init_state_dict(m1.state_dict(), m3)
    assert adapted == 1
    m3.load_state_dict(sd)
    with torch.no_grad():
        assert torch.allclose(m3(mono_rgb), m1(grey), atol=1e-6)


@needs_native
def test_color_synthesis_is_deterministic_and_preserves_rgb():
    c = synth.SynthConfig(size=128, color=True, zero_defect_share=0.0, zero_grain_share=0.0)
    a = synth.generate(4, 11, c, [], None, "train")
    b = synth.generate(4, 11, c, [], None, "train")
    for k in ("clean", "damaged", "coverage", "label"):
        assert np.array_equal(a[k], b[k])
    assert a["clean"].shape == a["damaged"].shape == (128, 128, 3)
    assert a["coverage"].shape == a["label"].shape == (128, 128)
    assert a["meta"]["color"] is True
    assert a["meta"]["grain"]["amount"] > 0
    # Away from any defect's blurred reach both branches are identical across all 3 channels.
    far = ~ndimage.binary_dilation(a["coverage"] > 0, iterations=4)
    assert np.array_equal(a["clean"][far], a["damaged"][far])
    assert (a["coverage"][a["label"] == LABEL_DEFECT] >= c.coverage_ignore).all()


def test_color_training_with_mixed_mono_rgb_and_ir_visible(tmp_path):
    torch = pytest.importorskip("torch")
    from film_dust import model, train

    mono_cfg = synth.SynthConfig(size=64, color=False, zero_defect_share=0.0, zero_grain_share=1.0)
    color_cfg = synth.SynthConfig(size=64, color=True, zero_defect_share=0.0, zero_grain_share=1.0)
    synth.run(tmp_path / "tr-mono", 2, 1, mono_cfg, "train", [], None)
    synth.run(tmp_path / "tr-rgb", 2, 2, color_cfg, "train", [], None)
    synth.run(tmp_path / "va-mono", 2, 3, mono_cfg, "validation", [], None)
    synth.run(tmp_path / "va-rgb", 2, 4, color_cfg, "validation", [], None)

    # IR frame with 16-bit RGB visible.npy.
    (tmp_path / "split.json").write_text(json.dumps({"frames": {"c/f1": "train"}, "groups": {}}))
    (tmp_path / "canonical" / "c" / "f1").mkdir(parents=True)
    (tmp_path / "labels" / "c" / "f1").mkdir(parents=True)
    vis = np.full((64, 64, 3), 32768, np.uint16)
    vis[..., 0] = 45000
    np.save(tmp_path / "canonical" / "c" / "f1" / "visible.npy", vis)
    np.save(tmp_path / "canonical" / "c" / "f1" / "intensity.npy", vis.mean(axis=-1).astype(np.float32) / 65535.0)
    np.save(tmp_path / "labels" / "c" / "f1" / "labels.npy", np.zeros((64, 64), np.uint8))
    (tmp_path / "labels" / "c" / "f1" / "meta.json").write_text(json.dumps({"usable": True}))

    # Warm-start 3-channel model from a 1-channel checkpoint.
    m1 = model.build({"base": 4, "depth": 2, "in_channels": 1})
    torch.save({"model": m1.state_dict(), "meta": {}}, tmp_path / "init1.pt")

    cfg = {
        "seed": 0, "out": "runs/rgb",
        "model": {"base": 4, "depth": 2, "in_channels": 3},
        "init": "init1.pt",
        "workers": 0, "crop": 32, "batch": 2, "steps": 2, "lr": 1e-3,
        "data": {
            "synthetic": ["tr-mono", "tr-rgb"],
            "ir": {"split": "split.json", "canonical": "canonical", "labels": "labels"},
            "mix": {"synthetic": 0.7, "ir": 0.3},
        },
        "augment": {
            "exposure": [0.8, 1.25],
            "channel_exposure": [0.7, 1.4],
            "chroma_dropout": 0.3,
            "channel_permute": True,
        },
        "validation": {
            "synthetic": ["va-mono", "va-rgb"],
            "every": 2, "patience": None, "select": "macro", "guard": None,
        },
    }
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    summary = train.train(tmp_path / "run.json")
    meta = json.loads((tmp_path / "runs" / "rgb" / "run.json").read_text())
    assert meta["in_channels"] == 3
    assert meta["ir_rgb_frames"] == 1
    assert meta["init"]["adapted_from_channels"] == 1
    assert set(summary["history"][-1]["strata"]) == {"va-mono", "va-rgb"}


def test_repairbench_measure_handles_rgb():
    clean = np.full((64, 64, 3), [0.7, 0.45, 0.25], np.float64)
    damaged = clean.copy()
    damaged[26:32, 26:32] *= 0.2
    support = np.zeros((64, 64), bool)
    support[26:32, 26:32] = True
    m = repairbench.measure(clean, damaged, clean, support, support)
    assert m["support_px"] == 36
    assert m["support_abs_error"] == 0.0
    assert m["outside_changed_px"] == 0


@needs_native
@needs_runtime
def test_rgb_untrained_export_runs_natively_within_tolerance(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from film_dust import export

    report = export.export(
        None, tmp_path / "pack-rgb", {"base": 4, "depth": 2, "in_channels": 3},
        tile=64, overlap=16, seed=0, model_id="test-rgb", version="0",
        runtime=Path(os.environ["RAWMAKASE_ORT_LIB"]), real=None, force=False,
    )
    assert report["passed"]
    assert set(report["cases"]) == {"tile", "odd_frame", "small_frame", "mono_frame"}
    manifest = json.loads((tmp_path / "pack-rgb" / "dust-model.json").read_text())
    assert manifest["input"] == {"name": "rgb", "channels": 3}
    assert manifest["preprocessing"] == {"name": "scanner-rgb-transmission", "version": 1}
