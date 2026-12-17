"""Extra CT-FM tests added after code review (not part of the frozen set)."""

import numpy as np

from nnfoundation_bench.modeling import ctfm, features
from nnfoundation_bench.modeling.features import ROI_MARGIN_MM, dilate, pool_features
from tests.test_ctfm import (
    PET_TASK,
    FakeCTFM,
    _expected_input,
    _extract,
    _fake_fmap,
    _patch_data_dirs,
    _patch_model,
    _write_task,
)


def test_view_box_is_the_native_view_region():
    box = ctfm.view_box((192, 192, 192), ctfm.CTFM_MODELS["ctfm_native"])
    assert box == (slice(60, 132), slice(32, 160), slice(32, 160))
    assert ctfm.view_box((192,) * 3, ctfm.CTFM_MODELS["ctfm"]) == (slice(0, 192),) * 3


def test_native_roi_margin_reaches_in_from_just_outside_the_slab(tmp_path, monkeypatch):
    """ROI at z 52-57, slab z 60-131: the ROI itself is outside, its 10 mm margin is not."""
    _patch_data_dirs(tmp_path, monkeypatch)
    z, y, x = np.indices((192, 192, 192), dtype=np.float32)
    crop = 0.05 * z + 0.02 * y + 0.01 * x
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[52:58, 40:60, 40:60] = 1
    _write_task(tmp_path, PET_TASK, {"p0": crop}, {"p0": mask})
    _patch_model(monkeypatch, FakeCTFM())
    _extract(PET_TASK, "ctfm_native")

    pooled = np.load(features.features_dir(PET_TASK, "ctfm_native") / "p0.npz")
    fmap = _fake_fmap(_expected_input(crop, "ctfm_native", "PT"))
    box = (slice(60, 132), slice(32, 160), slice(32, 160))
    margin = dilate(mask > 0, ROI_MARGIN_MM)[box]
    assert margin.any() and not mask[box].any()
    reference = pool_features(fmap, mask[box], margin=margin)
    np.testing.assert_allclose(pooled["roi_margin_mean"], reference["roi_margin_mean"], rtol=1e-5)
    np.testing.assert_allclose(pooled["roi_mean"], pooled["mean"], rtol=1e-6)
    assert not np.allclose(pooled["roi_margin_mean"], pooled["mean"])
