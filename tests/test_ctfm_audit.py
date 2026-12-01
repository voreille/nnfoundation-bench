"""Audit of the CT-FM frozen encoder (issue #7): edge cases and plausible wrong
implementations the frozen tests in ``test_ctfm.py`` do not pin down.

No network, no real weights, no 192^3 forward passes: the encoder is faked
(``FakeCTFM``) or a random-init MONAI ``SegResEncoder`` on tiny inputs.
"""

import json

import numpy as np
import pytest

from nnfoundation_bench.modeling import ctfm, features
from tests.test_ctfm import (
    CT_TASK,
    MR_TASK,
    ORGAN_TASK,
    PET_TASK,
    FakeCTFM,
    _block_network,
    _ct_crop,
    _extract,
    _patch_data_dirs,
    _patch_model,
    _patch_pretrained_dir,
    _random_encoder,
    _save_state_dict,
    _write_task,
)

NATIVE = ctfm.CTFM_MODELS["ctfm_native"]
WHOLE = ctfm.CTFM_MODELS["ctfm"]


def _coded(shape):
    z, y, x = np.indices(shape)
    return (10000.0 * z + 100.0 * y + x).astype(np.float32)


# ----------------------------------------------------------------------------- to_unit


def test_to_unit_accepts_integer_ct_like_float():
    hu = np.array([[-2000, -1024, 512], [2048, 3000, 0]], np.int16)
    out = ctfm.to_unit(hu, "CT")
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ctfm.to_unit(hu.astype(np.float32), "CT"), atol=1e-7)


def test_to_unit_maps_infinities_to_the_window_ends():
    out = ctfm.to_unit(np.array([-np.inf, 0.0, np.inf]), "CT")
    np.testing.assert_allclose(out, [0.0, 1024.0 / 3072.0, 1.0], atol=1e-6)
    out = ctfm.to_unit(np.array([-np.inf, 10.0, np.inf]), "PT")
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0], atol=1e-6)


def test_to_unit_does_not_modify_its_input():
    ct = np.array([-3000.0, 0.0, 5000.0], np.float32)
    before = ct.copy()
    ctfm.to_unit(ct, "CT")
    np.testing.assert_array_equal(ct, before)


def test_to_unit_mr_is_robust_to_a_few_outliers():
    rng = np.random.default_rng(0)
    mr = rng.gamma(2.0, 100.0, size=(10, 12, 14))
    spiked = mr.copy()
    spiked[0, 0, :3] = 1e9  # 3 of 1680 voxels, well below 0.5 %
    out, ref = ctfm.to_unit(spiked, "MR"), ctfm.to_unit(mr, "MR")
    assert np.all(out[0, 0, :3] == 1.0)
    keep = np.ones(mr.shape, bool)
    keep[0, 0, :3] = False
    # The scaling of the other voxels barely moves (the upper percentile shifts by a rank).
    assert np.abs(out[keep] - ref[keep]).max() < 0.05


def test_to_unit_mr_with_a_nan_voxel_keeps_the_rest_finite():
    """A single NaN in an MR crop (e.g. a conversion artefact) should not turn the whole
    model input into NaN: np.percentile propagates NaN into both bounds."""
    rng = np.random.default_rng(0)
    mr = rng.gamma(2.0, 100.0, size=(10, 12, 14))
    mr[0, 0, 0] = np.nan
    out = ctfm.to_unit(mr, "MR")
    assert np.isfinite(out.reshape(-1)[1:]).all()


@pytest.mark.parametrize("modality", ["ct", "PET", "MRI", ""])
def test_to_unit_is_case_sensitive_on_task_modalities(modality):
    with pytest.raises(ValueError):
        ctfm.to_unit(np.zeros((2, 2, 2)), modality)


def test_registered_task_modalities_are_all_supported():
    """Every registered non-organ task must have a modality to_unit knows, or CT-FM
    extraction fails mid-run on that task."""
    from nnfoundation_bench.datasets import TASKS

    for task in TASKS.values():
        if task.organ_task:
            continue
        ctfm.to_unit(np.zeros((2, 2, 2), np.float32), task.modality)  # no ValueError


# ------------------------------------------------------------------------- native_view


def test_native_view_rounds_odd_margins_down():
    volume = _coded((73, 129, 131))
    mask = np.zeros(volume.shape, np.uint8)
    view, view_mask = ctfm.native_view(volume, mask, NATIVE)
    # Margins 1, 1, 3 -> starts 0, 0, 1.
    assert view_mask.shape == (72, 128, 128)
    assert view[0, 0, 0] == pytest.approx(10000.0 * 1 + 0 + 1)  # z mean of 0, 1, 2
    assert view[-1, -1, -1] == pytest.approx(10000.0 * 70 + 100.0 * 127 + 128)


def test_ctfm_view_of_a_larger_crop_is_its_centred_192_cube():
    volume = _coded((195, 192, 194))
    mask = np.zeros(volume.shape, np.uint8)
    view, view_mask = ctfm.native_view(volume, mask, WHOLE)
    assert view.shape == view_mask.shape == (192, 192, 192)
    np.testing.assert_array_equal(view, volume[1:193, :, 1:193])


def test_native_view_refuses_mismatched_volume_and_mask():
    with pytest.raises(ValueError):
        ctfm.native_view(
            np.zeros((192, 192, 192), np.float32), np.zeros((192, 192, 191), np.uint8), NATIVE
        )


def test_native_view_refuses_a_2d_or_4d_array():
    for shape in ((192, 192), (1, 192, 192, 192)):
        with pytest.raises(ValueError):
            ctfm.native_view(np.zeros(shape, np.float32), np.zeros(shape, np.uint8), NATIVE)


def test_native_view_keeps_mask_dtype_and_labels_and_casts_volume_to_float32():
    volume = np.arange(192**3, dtype=np.int32).reshape(192, 192, 192) % 1000
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[100, 100, 100] = 7
    v_before, m_before = volume.copy(), mask.copy()
    view, view_mask = ctfm.native_view(volume, mask, NATIVE)
    assert view.dtype == np.float32
    assert view_mask.dtype == np.uint8 and set(np.unique(view_mask)) == {0, 7}
    np.testing.assert_array_equal(volume, v_before)
    np.testing.assert_array_equal(mask, m_before)


def test_native_view_mask_tiles_the_native_feature_grid():
    from nnfoundation_bench.modeling.features import cell_weights

    mask = np.zeros((192, 192, 192), np.uint8)
    mask[60:96, 32:48, 32:48] = 1  # exactly the first (z, y, x) cell of the 2 x 8 x 8 grid
    _, view_mask = ctfm.native_view(np.zeros(mask.shape, np.float32), mask, NATIVE)
    w = cell_weights(view_mask, (2, 8, 8))
    assert w[0, 0, 0] == 1.0 and w.sum() == 1.0


# ------------------------------------------------------------------------ build / weights


def test_get_hub_model_downloads_when_only_config_json_exists(tmp_path, monkeypatch):
    import huggingface_hub

    from nnfoundation_bench import weights

    target = _patch_pretrained_dir(tmp_path, monkeypatch)
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}")
    calls = []

    def fake_snapshot(repo_id, revision=None, local_dir=None, allow_patterns=None, **kw):
        calls.append((repo_id, revision, allow_patterns))
        (target / "model.safetensors").write_bytes(b"x")
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    assert weights.get_hub_model("ctfm") == target
    assert len(calls) == 1
    repo, revision, patterns = calls[0]
    assert (repo, revision) == (
        weights.HUB_MODELS["ctfm"].repo,
        weights.HUB_MODELS["ctfm"].revision,
    )
    assert "model.safetensors" in patterns


def test_build_ctfm_refuses_a_tensor_of_the_wrong_shape(tmp_path, monkeypatch):
    import torch

    target = _patch_pretrained_dir(tmp_path, monkeypatch)
    _block_network(monkeypatch)
    state = dict(_random_encoder().state_dict())
    key = next(k for k, v in state.items() if k.endswith(".weight") and v.ndim == 5)
    state[key] = torch.zeros(*state[key].shape[:-1], state[key].shape[-1] + 1)
    _save_state_dict(state, target)
    with pytest.raises(RuntimeError, match="size mismatch"):
        ctfm.build_ctfm("cpu")


def test_build_ctfm_moves_the_model_to_the_requested_device(tmp_path, monkeypatch):
    target = _patch_pretrained_dir(tmp_path, monkeypatch)
    _block_network(monkeypatch)
    _save_state_dict(_random_encoder().state_dict(), target)
    model = ctfm.build_ctfm("meta")
    assert {p.device.type for p in model.parameters()} == {"meta"}
    assert not model.training


def test_ctfm_checkpoint_string():
    assert ctfm.checkpoint() == (
        "project-lighter/ct_fm_feature_extractor@527b0d1c262b433396c85ff2de84c427b26945a1"
    )


# ------------------------------------------------------------------------- feature map


def test_ctfm_feature_map_is_exact_float32_last_stage_on_a_small_volume():
    """float32 forward (D45): matches the encoder's last output to float precision, which a
    bf16 autocast would not."""
    import torch

    rng = np.random.default_rng(3)
    volume = rng.random((16, 32, 48))  # float64, non-cubic
    model = _random_encoder(seed=2)
    fmap = ctfm.ctfm_feature_map(model, volume, "cpu")
    with torch.no_grad():
        expected = model(torch.from_numpy(volume.astype(np.float32))[None, None])[-1][0].numpy()
    assert fmap.dtype == np.float32 and fmap.shape == (512, 1, 2, 3)
    np.testing.assert_allclose(fmap, expected, rtol=1e-5, atol=1e-6)


def test_ctfm_feature_map_accepts_non_contiguous_input_without_axis_reordering():
    import torch

    rng = np.random.default_rng(4)
    base = rng.random((48, 32, 16), dtype=np.float32)
    volume = base.transpose(2, 1, 0)  # (16, 32, 48), not C-contiguous
    model = _random_encoder(seed=5)
    fmap = ctfm.ctfm_feature_map(model, volume, "cpu")
    with torch.no_grad():
        ref = model(torch.from_numpy(np.ascontiguousarray(volume))[None, None])[-1][0].numpy()
    np.testing.assert_allclose(fmap, ref, rtol=1e-5, atol=1e-6)


def test_ctfm_feature_map_sends_the_input_to_the_device_without_grad():
    import torch

    seen = {}

    class Recorder(torch.nn.Module):
        def forward(self, x):
            seen["device"], seen["shape"] = x.device.type, tuple(x.shape)
            seen["grad"], seen["dtype"] = torch.is_grad_enabled(), x.dtype
            return [torch.ones(1, 32, 2, 2, 2), torch.full((1, 512, 1, 1, 1), 2.0)]

    fmap = ctfm.ctfm_feature_map(Recorder(), np.zeros((16, 16, 16)), "meta")
    assert seen == {"device": "meta", "shape": (1, 1, 16, 16, 16), "grad": False,
                    "dtype": torch.float32}  # fmt: skip
    assert fmap.shape == (512, 1, 1, 1) and np.all(fmap == 2.0)


# ------------------------------------------------------------------ extract (wiring)


def test_extract_native_windows_the_whole_crop_before_z_averaging(tmp_path, monkeypatch):
    """Slices alternating far outside the CT window: clip-then-mean differs from
    mean-then-clip. The frozen tests keep every voxel inside the window."""
    _patch_data_dirs(tmp_path, monkeypatch)
    z = np.arange(192)[:, None, None]
    crop = np.where(z % 3 == 0, 4000.0, -500.0) * np.ones((1, 192, 192))
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:100, 90:100, 90:100] = 1
    _write_task(tmp_path, CT_TASK, {"c0": crop}, {"c0": mask})
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    _extract(CT_TASK, "ctfm_native")
    unit = (np.clip(crop, -1024, 2048) + 1024) / 3072
    expected = unit[60:132, 32:160, 32:160].reshape(24, 3, 128, 128).mean(axis=1)
    np.testing.assert_allclose(fake.inputs[0], expected, atol=1e-5)


def test_extract_native_mr_percentiles_come_from_the_whole_crop(tmp_path, monkeypatch):
    """The frozen MR test only runs ``ctfm``: percentiles from the native sub-crop would
    slip through. Here the outside of the slab is much brighter than the inside."""
    _patch_data_dirs(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    crop = rng.gamma(2.0, 50.0, size=(192, 192, 192)).astype(np.float32)
    crop[:60] *= 10.0
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:110, 90:110, 90:110] = 1
    _write_task(tmp_path, MR_TASK, {"m0": crop}, {"m0": mask})
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    _extract(MR_TASK, "ctfm_native")
    lo, hi = np.percentile(crop, [0.5, 99.5])
    unit = np.clip((crop - lo) / (hi - lo), 0, 1)
    expected = unit[60:132, 32:160, 32:160].reshape(24, 3, 128, 128).mean(axis=1)
    np.testing.assert_allclose(fake.inputs[0], expected, atol=1e-5)


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_extract_info_json_and_npz_keys_are_exact(tmp_path, monkeypatch, model):
    """No ``_l2`` poolings and no ``map`` for CT-FM; info.json records float32."""
    _patch_data_dirs(tmp_path, monkeypatch)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:100, 90:100, 90:100] = 1
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": mask})
    _patch_model(monkeypatch, FakeCTFM())
    _extract(CT_TASK, model)
    out = features.features_dir(CT_TASK, model)
    info = json.loads((out / "info.json").read_text())
    assert info == {
        "model": model,
        "checkpoint": ctfm.checkpoint(),
        "feature_dim": 512,
        "grid": [12, 12, 12] if model == "ctfm" else [2, 8, 8],
        "poolings": ["mean", "roi_mean", "roi_margin_mean"],
        "roi_margin_mm": 10.0,
        "precision": "float32",
    }
    assert sorted(np.load(out / "c0.npz").files) == ["mean", "roi_margin_mean", "roi_mean"]
    assert not list(out.glob(".partial.*"))


def test_extract_named_roi_poolings_without_concat_in_info(tmp_path, monkeypatch):
    _patch_data_dirs(tmp_path, monkeypatch)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[80:100, 80:100, 80:100] = 1
    mask[100:115, 120:140, 60:80] = 2
    _write_task(tmp_path, PET_TASK, {"p0": np.ones((192,) * 3, np.float32)}, {"p0": mask})
    _patch_model(monkeypatch, FakeCTFM())
    _extract(PET_TASK, "ctfm_native")
    info = json.loads((features.features_dir(PET_TASK, "ctfm_native") / "info.json").read_text())
    assert info["poolings"] == ["mean", "roi_mean", "roi_margin_mean", "gtvp_mean", "gtvn_mean"]


def test_extract_native_named_roi_outside_the_slab_is_nan(tmp_path, monkeypatch):
    """GTVn outside the 72 mm slab: ``gtvn_mean`` NaN in the native view (imputed by the
    probe) but present in the 192^3 view."""
    _patch_data_dirs(tmp_path, monkeypatch)
    z, y, x = np.indices((192, 192, 192), dtype=np.float32)
    crop = 0.05 * z + 0.02 * y + 0.01 * x
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[80:100, 80:100, 80:100] = 1
    mask[150:170, 80:100, 80:100] = 2  # z >= 132: outside the slab
    _write_task(tmp_path, PET_TASK, {"p0": crop}, {"p0": mask})
    _patch_model(monkeypatch, FakeCTFM())
    _extract(PET_TASK, "ctfm_native")
    _extract(PET_TASK, "ctfm")
    native = np.load(features.features_dir(PET_TASK, "ctfm_native") / "p0.npz")
    whole = np.load(features.features_dir(PET_TASK, "ctfm") / "p0.npz")
    assert np.isnan(native["gtvn_mean"]).all() and np.isfinite(native["gtvp_mean"]).all()
    assert np.isfinite(whole["gtvn_mean"]).all()
    # The union ROI in the native view is GTVp alone.
    np.testing.assert_allclose(native["roi_mean"], native["gtvp_mean"], rtol=1e-6)


def test_extract_empty_mask_falls_back_to_the_whole_mean(tmp_path, monkeypatch):
    _patch_data_dirs(tmp_path, monkeypatch)
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": np.zeros((192,) * 3, np.uint8)})
    _patch_model(monkeypatch, FakeCTFM())
    for model in ("ctfm", "ctfm_native"):
        _extract(CT_TASK, model)
        pooled = np.load(features.features_dir(CT_TASK, model) / "c0.npz")
        for key in ("roi_mean", "roi_margin_mean"):
            np.testing.assert_allclose(pooled[key], pooled["mean"], rtol=1e-6)


def test_extract_mask_labels_above_one_count_as_roi(tmp_path, monkeypatch):
    """A binary-ROI task whose mask stores 255 (or any label > 1): still the ROI."""
    _patch_data_dirs(tmp_path, monkeypatch)
    mask1 = np.zeros((192, 192, 192), np.uint8)
    mask1[90:110, 90:110, 90:110] = 1
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": mask1})
    _patch_model(monkeypatch, FakeCTFM())
    _extract(CT_TASK, "ctfm_native")
    ref = np.load(features.features_dir(CT_TASK, "ctfm_native") / "c0.npz")["roi_mean"].copy()
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": mask1 * 255})
    _extract(CT_TASK, "ctfm_native", overwrite=True)
    got = np.load(features.features_dir(CT_TASK, "ctfm_native") / "c0.npz")["roi_mean"]
    np.testing.assert_allclose(got, ref, rtol=1e-6)


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_extract_refuses_a_qc_crop_on_another_grid(tmp_path, monkeypatch, model):
    _patch_data_dirs(tmp_path, monkeypatch)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:100, 90:100, 90:100] = 1
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": mask})
    import SimpleITK as sitk

    path = tmp_path / "interim" / CT_TASK / "images" / "c0.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((192, 192, 190), np.float32)), str(path))
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    with pytest.raises(ValueError, match="not on the mask grid"):
        _extract(CT_TASK, model)
    assert fake.inputs == []
    assert not list(features.features_dir(CT_TASK, model).glob("*.npz"))


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_extract_with_a_missing_qc_crop_fails_loudly(tmp_path, monkeypatch, model):
    _patch_data_dirs(tmp_path, monkeypatch)
    mask = np.zeros((192, 192, 192), np.uint8)
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": mask})
    (tmp_path / "interim" / CT_TASK / "images" / "c0.nii.gz").unlink()
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    with pytest.raises(RuntimeError):  # SimpleITK: unable to read the file
        _extract(CT_TASK, model)
    assert fake.inputs == []


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_extract_save_maps_stores_the_float16_map(tmp_path, monkeypatch, model):
    _patch_data_dirs(tmp_path, monkeypatch)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:100, 90:100, 90:100] = 1
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": mask})
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    features.extract(CT_TASK, model=model, device="cpu", save_maps=True, overwrite=False)
    saved = np.load(features.features_dir(CT_TASK, model) / "c0.npz")
    grid = (12, 12, 12) if model == "ctfm" else (2, 8, 8)
    assert saved["map"].dtype == np.float16 and saved["map"].shape == (512, *grid)
    from tests.test_ctfm import _fake_fmap

    np.testing.assert_allclose(
        saved["map"].astype(np.float32), _fake_fmap(fake.inputs[0]), rtol=2e-3
    )


def test_extract_recomputes_an_npz_missing_a_pooling(tmp_path, monkeypatch):
    _patch_data_dirs(tmp_path, monkeypatch)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:100, 90:100, 90:100] = 1
    crops = {"c0": _ct_crop(0.0), "c1": _ct_crop(50.0)}
    _write_task(tmp_path, CT_TASK, crops, {c: mask for c in crops})
    _patch_model(monkeypatch, FakeCTFM())
    _extract(CT_TASK, "ctfm")
    out = features.features_dir(CT_TASK, "ctfm")
    full = dict(np.load(out / "c1.npz"))
    np.savez(out / "c1.npz", mean=full["mean"])  # e.g. an old or truncated file
    (out / ".partial.c0.npz").write_bytes(b"garbage")  # leftover of a killed run
    again = FakeCTFM()
    _patch_model(monkeypatch, again)
    _extract(CT_TASK, "ctfm")
    assert len(again.inputs) == 1
    np.testing.assert_allclose(np.load(out / "c1.npz")["roi_mean"], full["roi_mean"], rtol=1e-6)


def test_extract_does_not_build_ctfm_when_everything_is_done(tmp_path, monkeypatch):
    _patch_data_dirs(tmp_path, monkeypatch)
    mask = np.zeros((192, 192, 192), np.uint8)
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": mask})
    _patch_model(monkeypatch, FakeCTFM())
    _extract(CT_TASK, "ctfm_native")
    idle = FakeCTFM(fail=True)
    _patch_model(monkeypatch, idle)
    _extract(CT_TASK, "ctfm_native")
    assert idle.builds == []


def test_extract_ctfm_builds_on_the_requested_device(tmp_path, monkeypatch):
    _patch_data_dirs(tmp_path, monkeypatch)
    _write_task(tmp_path, CT_TASK, {"c0": _ct_crop(0.0)}, {"c0": np.zeros((192,) * 3, np.uint8)})
    fake = FakeCTFM()
    devices = []
    _patch_model(monkeypatch, fake)

    def feature_map(model, volume, device):
        devices.append(device)
        return fake.feature_map(model, volume, device)

    monkeypatch.setattr(ctfm, "ctfm_feature_map", feature_map)
    features.extract(CT_TASK, model="ctfm", device="cuda:1", save_maps=False, overwrite=False)
    assert fake.builds == ["cuda:1"] and devices == ["cuda:1"]


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_organ_extract_builds_ct_fm_once_on_the_device_and_reads_no_qc_crop(
    tmp_path, monkeypatch, model
):
    """Organ tasks: CT-FM is built once on the requested device, every sample's map runs
    there, and no QC NIfTI is read (organ tasks have none)."""
    import SimpleITK as sitk

    from tests.test_features import _write_scan_layout

    _patch_data_dirs(tmp_path, monkeypatch)
    cases, _ = _write_scan_layout(tmp_path / "processed" / ORGAN_TASK)

    def no_qc_crop(*args, **kwargs):
        raise AssertionError(f"QC crop read on an organ task: {args}")

    monkeypatch.setattr(sitk, "ReadImage", no_qc_crop)
    fake, devices = FakeCTFM(), []
    _patch_model(monkeypatch, fake)

    def feature_map(model, volume, device):
        devices.append(device)
        return fake.feature_map(model, volume, device)

    monkeypatch.setattr(ctfm, "ctfm_feature_map", feature_map)
    features.extract(ORGAN_TASK, model=model, device="cuda:1", save_maps=False, overwrite=False)
    assert fake.builds == ["cuda:1"] and devices == ["cuda:1"] * len(cases)
    out = features.features_dir(ORGAN_TASK, model)
    assert sorted(p.stem for p in out.glob("*.npz")) == cases
    info = json.loads((out / "info.json").read_text())
    assert info["model"] == model and info["precision"] == "float32"
    assert info["poolings"] == ["mean", "roi_mean", "roi_margin_mean"]


def test_extract_dinov2_still_reads_the_qc_crop_and_adds_l2_poolings(tmp_path, monkeypatch):
    """Regression for the ``_qc_crop`` refactor of the 2D slice path."""
    import torch

    from nnfoundation_bench.modeling import slice_features

    _patch_data_dirs(tmp_path, monkeypatch)
    crop = _ct_crop(0.0)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:100, 90:100, 90:100] = 1
    _write_task(tmp_path, CT_TASK, {"c0": crop}, {"c0": mask})
    ctfm_fake = FakeCTFM(fail=True)
    _patch_model(monkeypatch, ctfm_fake)
    seen = []

    def fake_map(model, volume, planes, device, to_numpy=False, encoder=None):
        seen.append(np.asarray(volume))
        return torch.ones(8, 12, 12, 12)

    monkeypatch.setattr(slice_features, "build_slice_encoder", lambda name, device: "m")
    monkeypatch.setattr(slice_features, "slice_feature_map", fake_map)
    _extract(CT_TASK, "dinov2")
    expected = slice_features.prepare(crop, "CT", slice_features.SLICE_ENCODERS["dinov2"])
    np.testing.assert_allclose(seen[0], expected, atol=1e-5)
    out = features.features_dir(CT_TASK, "dinov2")
    assert "roi_mean_l2" in np.load(out / "c0.npz").files
    info = json.loads((out / "info.json").read_text())
    assert info["precision"] == "bf16 autocast" and ctfm_fake.builds == []


# ------------------------------------------------------------------ probes / grids


def test_cox_run_name_and_probe_run_name_for_ctfm():
    from nnfoundation_bench.modeling.cox_probe import cox_run_name

    assert cox_run_name("ctfm_native", "roi_mean") == "ctfm_native_frozen_roi_mean_cox"
    assert features.probe_run_name("ctfm", "gtvp_mean") == "ctfm_frozen_gtvp_mean_logreg"


def test_ctfm_task_poolings_have_no_l2():
    for task in (CT_TASK, PET_TASK):
        for model in ("ctfm", "ctfm_native"):
            assert not any(p.endswith("_l2") for p in features.task_poolings(task, model))


def test_features_probe_default_poolings_for_ctfm_on_a_named_roi_task(tmp_path, monkeypatch):
    """``nnfb-features probe <hecktor> --model ctfm`` with no ``--pooling``: every pooling
    in task_poolings is read from the npz files (none of them ``_l2``)."""
    calls = []
    monkeypatch.setattr(features, "task_labels", lambda task: (["a", "b"], None, None))
    monkeypatch.setattr(features, "probe_kind", lambda task: "logreg")
    monkeypatch.setattr(
        features, "load_pooled", lambda task, model, pool, cases: calls.append(pool) or 0
    )
    monkeypatch.setattr(features, "probe_folds", lambda task, run, x: calls.append(run))
    features.probe(PET_TASK, model="ctfm_native", pooling=None)
    pools = calls[::2]
    assert pools == ["mean", "roi_mean", "roi_margin_mean", "gtvp_mean", "gtvn_mean",
                     "roi_concat_mean"]  # fmt: skip
    assert calls[1] == "ctfm_native_frozen_mean_logreg"


def test_cindex_and_within_blocks_have_no_g_rows_without_ctfm_results(tmp_path, monkeypatch):
    import pandas as pd

    from nnfoundation_bench.modeling.predict import render_block
    from tests.test_ctfm import _write_fold_results
    from tests.test_modeling import _patch_dirs

    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    root.mkdir(parents=True)
    cases = [f"c{i:02d}" for i in range(8)]
    labels = [i % 2 for i in range(8)]
    pd.DataFrame({"case_id": cases, "label": labels, "group": list("AABBAABB")}).to_csv(
        root / "labels.csv", index=False
    )
    preds = pd.DataFrame({"case_id": cases, "label": labels, "score": labels})
    _write_fold_results(tmp_path, CT_TASK, "cnn_frozen_mean_logreg", [0.7] * 5, predictions=preds)
    for block in ("design", "design-within"):
        lines = render_block(block).splitlines()
        assert not any(line.startswith("| G") for line in lines), block
