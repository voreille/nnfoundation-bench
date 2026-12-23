"""nnfb-features time: per-phase seconds per case of the frozen models (D51)."""

import json

import numpy as np
import pytest
import torch

from nnfoundation_bench.modeling import features, predict, timing
from tests.test_ctfm import _write_task

TASK = "brats_gbm_t1c"  # MR, one ROI


@pytest.fixture
def task(tmp_path, monkeypatch):
    for module in (features, timing):
        monkeypatch.setattr(module, "PROCESSED_DATA_DIR", tmp_path / "processed")
        monkeypatch.setattr(module, "INTERIM_DATA_DIR", tmp_path / "interim")
    monkeypatch.setattr(timing, "TIMING_DIR", tmp_path / "timing")
    monkeypatch.setattr(features, "features_dir", lambda t, m: tmp_path / "features" / t / m)
    rng = np.random.default_rng(0)
    crops, masks = {}, {}
    for k in range(5):
        crops[f"c{k}"] = rng.normal(100, 20, (32, 32, 32)).astype(np.float32)
        masks[f"c{k}"] = np.zeros((32, 32, 32), np.uint8)
        masks[f"c{k}"][10:20, 10:20, 10:20] = 1
    _write_task(tmp_path, TASK, crops, masks)
    return tmp_path


def _fake_cnn(monkeypatch):
    seen = []

    def fake_feature_map(encoder, x):
        seen.append(tuple(x.shape))
        return torch.nn.functional.avg_pool3d(x.float(), 8).repeat(1, 4, 1, 1, 1)

    monkeypatch.setattr(features, "build_encoder", lambda model, device: object())
    monkeypatch.setattr(features, "feature_map", fake_feature_map)
    return seen


def test_time_runs_warmup_plus_cases_and_writes_only_the_summary(task, monkeypatch):
    seen = _fake_cnn(monkeypatch)
    result = timing.time_model(TASK, "cnn", cases=3, warmup=1, device="cpu")
    assert len(seen) == 4  # 1 warm-up + 3 timed, the first cases in sorted order
    assert result["cases"] == 3 and result["warmup"] == 1
    assert result["feature_map_shape"] == [4, 4, 4, 4]
    assert result["peak_gpu_gb"] is None
    per_case = result["seconds_per_case"]
    assert set(per_case) == {"load", "forward", "pool", "total"}
    parts = sum(per_case[p]["mean"] for p in timing.PHASES)
    assert per_case["total"]["mean"] == pytest.approx(parts)
    assert result["cases_per_s"] == pytest.approx(1 / per_case["total"]["mean"])
    saved = json.loads(timing.timing_path(TASK, "cnn").read_text())
    assert saved["model"] == "cnn" and saved["checkpoint"].startswith("MIC-DKFZ/")
    assert not (task / "features").exists()  # no feature files, unlike extract


def test_time_refuses_too_few_cases_organ_tasks_and_fomo_on_ct(task, monkeypatch):
    _fake_cnn(monkeypatch)
    with pytest.raises(ValueError, match="need more than warmup"):
        timing.time_model(TASK, "cnn", cases=3, warmup=5, device="cpu")
    with pytest.raises(ValueError, match="organ tasks"):
        timing.time_model("totalseg_ct_organs", "cnn", device="cpu")
    with pytest.raises(ValueError, match="brain-MRI"):
        timing.time_model("kits_liver", "fomo25_latent", device="cpu")


def test_radiomics_is_timed_on_the_qc_crop(task):
    import SimpleITK as sitk

    qc_masks = task / "interim" / TASK / "masks"
    qc_masks.mkdir()
    for k in range(5):
        mask = np.zeros((32, 32, 32), np.uint8)
        mask[10:20, 10:20, 10:20] = 1
        sitk.WriteImage(sitk.GetImageFromArray(mask), str(qc_masks / f"c{k}.nii.gz"))
    result = timing.time_model(TASK, "radiomics", cases=2, warmup=1, device="cpu")
    assert result["cases"] == 2 and result["encoder_load_s"] == 0.0
    assert result["device"].startswith("CPU") and result["peak_gpu_gb"] is None
    assert result["seconds_per_case"]["forward"]["mean"] > 0
    assert result["seconds_per_case"]["pool"]["mean"] == 0.0


def test_timing_block_lists_models_in_timed_order(task, monkeypatch):
    _fake_cnn(monkeypatch)
    timing.time_model(TASK, "vit", cases=2, warmup=1, device="cpu")
    timing.time_model(TASK, "cnn", cases=2, warmup=1, device="cpu")
    lines = predict.render_block(f"timing {TASK}").splitlines()
    assert lines[0].startswith("| Model | Total (s/case) | Load | Forward | Pool |")
    assert [line.split("|")[1].strip() for line in lines[2:]] == ["cnn", "vit"]
    assert lines[2].endswith("(n=2) |") and "4 x 4 x 4 x 4" in lines[2]
    assert predict.render_block("timing other") == "No results yet."
