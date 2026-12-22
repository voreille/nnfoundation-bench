"""CT-FM (Pai et al., arXiv:2501.09001) as a frozen encoder (issue #7).

The ``ctfm`` module is imported inside each test so that its absence only fails these
tests, never the collection of the others. No network, no real data, no real weights:
the HF download is faked and the model is a random-init MONAI ``SegResEncoder`` (or a
cheap fake feature map in the extract-wiring tests).
"""

import json
import shutil
from fnmatch import fnmatch

import numpy as np
import pandas as pd
import pytest

from nnfoundation_bench.modeling import features

CTFM_REPO = "project-lighter/ct_fm_feature_extractor"
CTFM_REVISION = "527b0d1c262b433396c85ff2de84c427b26945a1"
CTFM_CHECKPOINT = f"{CTFM_REPO}@{CTFM_REVISION}"
ENCODER_ARGS = {
    "spatial_dims": 3,
    "in_channels": 1,
    "init_filters": 32,
    "blocks_down": (1, 2, 2, 4, 4),
}
CT_TASK = "kits_liver"  # CT, no named ROIs
PET_TASK = "hecktor2022_rfs_pet"  # PT, named ROIs GTVp (1) and GTVn (2)
MR_TASK = "mrnet_abnormal_sagittal"  # MR, no named ROIs
ORGAN_TASK = "totalseg_ct_organs"


def _ctfm():
    from nnfoundation_bench.modeling import ctfm

    return ctfm


def _ctfm_or_none():
    """The module, or None before it exists (for regression tests of existing paths)."""
    try:
        return _ctfm()
    except ImportError:
        return None


def _random_encoder(seed=0):
    import torch
    from monai.networks.nets.segresnet_ds import SegResEncoder

    torch.manual_seed(seed)
    return SegResEncoder(**ENCODER_ARGS).eval()


def _block_network(monkeypatch):
    """Any real Hugging Face download fails the test."""
    import huggingface_hub

    def refuse(*args, **kwargs):
        raise AssertionError(f"network download attempted: {args} {kwargs}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", refuse)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)


def _patch_pretrained_dir(tmp_path, monkeypatch):
    from nnfoundation_bench import config, weights

    pretrained = tmp_path / "pretrained"
    monkeypatch.setattr(weights, "PRETRAINED_DIR", pretrained)
    monkeypatch.setattr(config, "PRETRAINED_DIR", pretrained)
    ctfm = _ctfm_or_none()
    if ctfm is not None and hasattr(ctfm, "PRETRAINED_DIR"):
        monkeypatch.setattr(ctfm, "PRETRAINED_DIR", pretrained)
    return pretrained / "ct_fm_feature_extractor"


def _save_state_dict(state_dict, folder):
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in state_dict.items()}, str(folder / "model.safetensors")
    )
    (folder / "config.json").write_text(json.dumps({"architecture": "SegResEncoder"}))


# ----------------------------------------------------------------------------- weights


def test_hub_model_entry_is_pinned_ctfm_repo():
    from nnfoundation_bench.weights import HUB_MODELS, HubModel

    assert HUB_MODELS["ctfm"] == HubModel(CTFM_REPO, CTFM_REVISION)


def test_ctfm_weights_download_on_first_use_into_pretrained_dir(tmp_path, monkeypatch):
    import huggingface_hub

    from nnfoundation_bench import weights

    target = _patch_pretrained_dir(tmp_path, monkeypatch)
    assert weights.HUB_MODELS["ctfm"].path == target
    remote = tmp_path / "remote"
    _save_state_dict(_random_encoder().state_dict(), remote)
    calls = []

    def fake_snapshot(repo_id, *args, revision=None, local_dir=None, allow_patterns=None, **kw):
        calls.append((repo_id, revision))
        for src in remote.iterdir():
            if allow_patterns is None or any(fnmatch(src.name, p) for p in allow_patterns):
                (tmp_path / local_dir).mkdir(parents=True, exist_ok=True)
                shutil.copy(src, (tmp_path / local_dir) / src.name)
        return str(local_dir)

    def fake_file(repo_id, filename, *args, revision=None, local_dir=None, **kw):
        calls.append((repo_id, revision))
        (tmp_path / local_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy(remote / filename, (tmp_path / local_dir) / filename)
        return str((tmp_path / local_dir) / filename)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_file)
    for name, fake in (("snapshot_download", fake_snapshot), ("hf_hub_download", fake_file)):
        if hasattr(weights, name):
            monkeypatch.setattr(weights, name, fake)

    path = weights.get_hub_model("ctfm")
    assert path == target
    assert (target / "config.json").is_file()
    assert (target / "model.safetensors").is_file()
    assert calls and all(call == (CTFM_REPO, CTFM_REVISION) for call in calls)
    # Second use: no download.
    n_calls = len(calls)
    assert weights.get_hub_model("ctfm") == target
    assert len(calls) == n_calls


def test_build_ctfm_loads_the_snapshot_weights_strictly_frozen_in_eval(tmp_path, monkeypatch):
    import torch
    from monai.networks.nets.segresnet_ds import SegResEncoder

    target = _patch_pretrained_dir(tmp_path, monkeypatch)
    _block_network(monkeypatch)
    reference = _random_encoder(seed=123).state_dict()
    _save_state_dict(reference, target)

    model = _ctfm().build_ctfm("cpu")
    assert isinstance(model, SegResEncoder)
    assert not model.training
    params = list(model.parameters())
    assert params and not any(p.requires_grad for p in params)
    loaded = model.state_dict()
    assert set(loaded) == set(reference)
    for key, value in reference.items():
        assert torch.equal(loaded[key].cpu(), value), key
    assert next(model.parameters()).device.type == "cpu"


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_build_ctfm_refuses_a_state_dict_that_does_not_match(tmp_path, monkeypatch, change):
    import torch

    target = _patch_pretrained_dir(tmp_path, monkeypatch)
    _block_network(monkeypatch)
    state = dict(_random_encoder().state_dict())
    weight_keys = [k for k in state if k.endswith(".weight")]
    if change == "missing":
        key = weight_keys[-1]
        del state[key]
    else:
        key = "unexpected_head.weight"
        state[key] = torch.zeros(3)
    _save_state_dict(state, target)
    with pytest.raises((RuntimeError, KeyError, ValueError)) as err:
        _ctfm().build_ctfm("cpu")
    assert key in str(err.value)


# ------------------------------------------------------------------------- input specs


def test_ctfm_input_specs():
    ctfm = _ctfm()
    assert set(ctfm.CTFM_MODELS) == {"ctfm", "ctfm_native"}
    assert ctfm.CTFM_MODELS["ctfm"] == ctfm.CTFMInput(1, (192, 192, 192))
    assert ctfm.CTFM_MODELS["ctfm_native"] == ctfm.CTFMInput(3, (24, 128, 128))
    assert ctfm.CTFM_MODELS["ctfm_native"].z_block == 3
    assert ctfm.CTFM_MODELS["ctfm_native"].size == (24, 128, 128)
    assert ctfm.CT_WINDOW == (-1024.0, 2048.0)


# ----------------------------------------------------------------------------- to_unit


def test_to_unit_ct_clips_to_window_and_scales_linearly():
    ct = np.array([-3000.0, -1025.0, -1024.0, -256.0, 512.0, 2048.0, 2049.0, 5000.0])
    out = _ctfm().to_unit(ct, "CT")
    assert out.dtype == np.float32 and out.shape == ct.shape
    np.testing.assert_allclose(out, [0, 0, 0, 0.25, 0.5, 1, 1, 1], atol=1e-6)


def test_to_unit_pet_clips_suv_0_to_20():
    suv = np.array([-2.0, 0.0, 5.0, 10.0, 20.0, 35.0])
    out = _ctfm().to_unit(suv, "PT")
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [0, 0, 0.25, 0.5, 1, 1], atol=1e-6)


def test_to_unit_mr_uses_per_volume_percentiles():
    rng = np.random.default_rng(0)
    mr = rng.gamma(2.0, 100.0, size=(10, 12, 14))
    lo, hi = np.percentile(mr, [0.5, 99.5])
    out = _ctfm().to_unit(mr, "MR")
    assert out.dtype == np.float32 and out.shape == mr.shape
    np.testing.assert_allclose(out, np.clip((mr - lo) / (hi - lo), 0, 1), atol=1e-5)
    assert out.min() == 0.0 and out.max() == 1.0
    # Per volume: scaling the volume does not change the result.
    np.testing.assert_allclose(_ctfm().to_unit(mr * 7.0 + 3.0, "MR"), out, atol=1e-5)


def test_to_unit_flat_mr_volume_is_finite():
    out = _ctfm().to_unit(np.full((4, 5, 6), 7.0), "MR")
    assert out.shape == (4, 5, 6)
    assert np.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_to_unit_unknown_modality_raises():
    with pytest.raises(ValueError):
        _ctfm().to_unit(np.zeros((2, 2, 2)), "US")


# ------------------------------------------------------------------------- native_view


def _coded_volume(shape):
    """value = 10000 z + 100 y + x: exact, and every index is recoverable."""
    z, y, x = np.indices(shape)
    return (10000.0 * z + 100.0 * y + x).astype(np.float32)


def test_native_view_is_centred_with_z_block_means_from_a_192_crop():
    ctfm = _ctfm()
    volume = _coded_volume((192, 192, 192))
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[60:62, 32:34, 32:34] = 1  # first voxels of the view
    mask[131, 159, 159] = 2  # last voxel of the view
    mask[59, 100, 100] = 1  # just outside, in z
    view, view_mask = ctfm.native_view(volume, mask, ctfm.CTFM_MODELS["ctfm_native"])
    assert view.shape == (24, 128, 128)
    assert view_mask.shape == (72, 128, 128)
    # Centred: z 60..131, y and x 32..159; z mean over slices (60, 61, 62), (63, 64, 65)...
    k, y, x = np.indices((24, 128, 128))
    expected = 10000.0 * (60 + 3 * k + 1) + 100.0 * (32 + y) + (32 + x)
    np.testing.assert_allclose(view, expected, rtol=0, atol=1e-2)
    # The mask is cut from the same region, at 1 mm, values kept.
    np.testing.assert_array_equal(view_mask, mask[60:132, 32:160, 32:160])
    assert view_mask[0, 0, 0] == 1 and view_mask[-1, -1, -1] == 2
    assert int((view_mask > 0).sum()) == 2 * 2 * 2 + 1


def test_native_view_centres_a_non_cubic_crop():
    ctfm = _ctfm()
    volume = _coded_volume((100, 140, 130))
    mask = np.zeros((100, 140, 130), np.uint8)
    view, view_mask = ctfm.native_view(volume, mask, ctfm.CTFM_MODELS["ctfm_native"])
    # Starts (100 - 72) / 2 = 14, (140 - 128) / 2 = 6, (130 - 128) / 2 = 1.
    assert view.shape == (24, 128, 128) and view_mask.shape == (72, 128, 128)
    assert view[0, 0, 0] == pytest.approx(10000.0 * 15 + 100.0 * 6 + 1)
    assert view[-1, -1, -1] == pytest.approx(10000.0 * (14 + 70) + 100.0 * 133 + 128)


def test_native_view_is_identity_for_ctfm():
    ctfm = _ctfm()
    rng = np.random.default_rng(0)
    volume = rng.normal(size=(192, 192, 192)).astype(np.float32)
    mask = (rng.random((192, 192, 192)) > 0.99).astype(np.uint8)
    view, view_mask = ctfm.native_view(volume, mask, ctfm.CTFM_MODELS["ctfm"])
    assert view.shape == view_mask.shape == (192, 192, 192)
    np.testing.assert_array_equal(view, volume)
    np.testing.assert_array_equal(view_mask, mask)


@pytest.mark.parametrize(
    ("model", "shape"),
    [
        ("ctfm_native", (71, 192, 192)),
        ("ctfm_native", (192, 127, 192)),
        ("ctfm_native", (192, 192, 100)),
        ("ctfm", (191, 192, 192)),
        ("ctfm", (192, 192, 128)),
    ],
)
def test_native_view_refuses_a_crop_smaller_than_the_view(model, shape):
    ctfm = _ctfm()
    with pytest.raises(ValueError):
        ctfm.native_view(
            np.zeros(shape, np.float32), np.zeros(shape, np.uint8), ctfm.CTFM_MODELS[model]
        )


# ---------------------------------------------------------- feature map (real encoder)


def test_ctfm_feature_map_of_the_protocol_crop_is_512_x_12_cubed():
    """One real-shaped CPU forward (about 20 s)."""
    rng = np.random.default_rng(0)
    volume = rng.random((192, 192, 192), dtype=np.float32)
    fmap = _ctfm().ctfm_feature_map(_random_encoder(), volume, "cpu")
    assert isinstance(fmap, np.ndarray)
    assert fmap.dtype == np.float32
    assert fmap.shape == (512, 12, 12, 12)
    assert np.isfinite(fmap).all()


def test_ctfm_feature_map_of_the_native_view_is_the_last_encoder_stage():
    import torch

    rng = np.random.default_rng(1)
    volume = rng.random((24, 128, 128), dtype=np.float32)
    model = _random_encoder(seed=7)
    fmap = _ctfm().ctfm_feature_map(model, volume, "cpu")
    assert isinstance(fmap, np.ndarray) and fmap.dtype == np.float32
    assert fmap.shape == (512, 2, 8, 8)
    with torch.no_grad():
        outputs = model(torch.from_numpy(volume)[None, None])
    expected = outputs[-1][0].float().numpy()
    assert expected.shape == fmap.shape
    # Tolerance allows a bf16 autocast; the map must be the last stage, not another one.
    scale = float(np.abs(expected).max())
    np.testing.assert_allclose(fmap, expected, rtol=0.05, atol=0.05 * scale)
    assert np.corrcoef(fmap.ravel(), expected.ravel())[0, 1] > 0.999


# ------------------------------------------------------------------ extract (wiring)


def _patch_data_dirs(tmp_path, monkeypatch):
    """Every data root in tmp_path, in every module that may hold a copy."""
    from nnfoundation_bench import config
    from nnfoundation_bench.modeling import cox_probe, predict, runs, slice_features, survival

    modules = [config, features, predict, runs, survival, cox_probe, slice_features]
    if (ctfm := _ctfm_or_none()) is not None:
        modules.append(ctfm)
    roots = {
        "PROCESSED_DATA_DIR": tmp_path / "processed",
        "INTERIM_DATA_DIR": tmp_path / "interim",
        "RESULTS_DIR": tmp_path / "results",
    }
    for module in modules:
        for name, value in roots.items():
            if hasattr(module, name):
                monkeypatch.setattr(module, name, value)
    (tmp_path / "results").mkdir(exist_ok=True)
    _patch_pretrained_dir(tmp_path, monkeypatch)
    _block_network(monkeypatch)


def _fake_fmap(volume):
    """512-channel map of a (z, y, x) model input: channel k = (k + 1) x cell mean, on the
    contract's grid (12^3 for 192^3, 2 x 8 x 8 for 24 x 128 x 128)."""
    grid = (2, 8, 8) if volume.shape == (24, 128, 128) else tuple(s // 16 for s in volume.shape)
    f = [s // g for s, g in zip(volume.shape, grid, strict=True)]
    cells = (
        volume.astype(np.float64)
        .reshape(grid[0], f[0], grid[1], f[1], grid[2], f[2])
        .mean(axis=(1, 3, 5))
    )
    return (cells[None] * np.arange(1, 513)[:, None, None, None]).astype(np.float32)


class FakeCTFM:
    """Stands in for the heavy encoder: records each model input, returns ``_fake_fmap``."""

    def __init__(self, factor=1.0, fail=False):
        self.inputs, self.builds, self.factor, self.fail = [], [], factor, fail

    def build(self, device):
        self.builds.append(device)
        return "fake-ctfm"

    def feature_map(self, model, volume, device):
        if self.fail:
            raise AssertionError("feature map recomputed")
        if hasattr(volume, "detach"):
            volume = volume.detach().cpu().numpy()
        volume = np.asarray(volume, np.float32)
        volume = volume.reshape(volume.shape[-3:])
        self.inputs.append(volume.copy())
        return _fake_fmap(volume) * self.factor


def _patch_model(monkeypatch, fake):
    ctfm = _ctfm()
    for module in (ctfm, features):
        for name, value in (("build_ctfm", fake.build), ("ctfm_feature_map", fake.feature_map)):
            if module is ctfm or hasattr(module, name):
                monkeypatch.setattr(module, name, value)


def _write_task(tmp_path, task, crops, masks):
    """QC crops (NIfTI, physical units), prepared masks (b2nd) and z-scored decoy images."""
    import SimpleITK as sitk

    from nnfoundation_bench.preprocessing import write_b2nd

    interim = tmp_path / "interim" / task / "images"
    root = tmp_path / "processed" / task
    for folder in (interim, root / "images", root / "masks"):
        folder.mkdir(parents=True, exist_ok=True)
    for case, crop in crops.items():
        image = sitk.GetImageFromArray(crop.astype(np.float32))
        image.SetSpacing((1.0, 1.0, 1.0))
        sitk.WriteImage(image, str(interim / f"{case}.nii.gz"))
        zscored = (crop - crop.mean()) / crop.std()
        write_b2nd(zscored[None].astype(np.float32), root / "images" / f"{case}.b2nd")
        write_b2nd(masks[case][None].astype(np.uint8), root / "masks" / f"{case}.b2nd")
    cases = sorted(crops)
    (root / "labels.json").write_text(json.dumps({c: i % 2 for i, c in enumerate(cases)}))
    (root / "splits.json").write_text(json.dumps([{"train": cases, "val": [], "test": []}]))
    return root


def _ct_crop(offset):
    z, y, x = np.indices((192, 192, 192), dtype=np.float32)
    return -1000.0 + offset + 6.0 * z + 2.0 * y + 0.5 * x  # stays inside the CT window


def _expected_input(crop, model, modality):
    """Model input computed independently with numpy (window, centre, z block mean)."""
    if modality == "CT":
        unit = (np.clip(crop, -1024.0, 2048.0) + 1024.0) / 3072.0
    elif modality == "PT":
        unit = np.clip(crop, 0.0, 20.0) / 20.0
    else:
        lo, hi = np.percentile(crop, [0.5, 99.5])
        unit = np.clip((crop - lo) / (hi - lo), 0.0, 1.0)
    if model == "ctfm":
        return unit
    sub = unit[60:132, 32:160, 32:160]
    return sub.reshape(24, 3, 128, 128).mean(axis=1)


def _native_mask(mask, model):
    return mask if model == "ctfm" else mask[60:132, 32:160, 32:160]


def _extract(task, model, overwrite=False):
    features.extract(task, model=model, device="cpu", save_maps=False, overwrite=overwrite)


@pytest.mark.parametrize(
    ("model", "grid"), [("ctfm", [12, 12, 12]), ("ctfm_native", [2, 8, 8])]
)  # fmt: skip
def test_extract_ct_task_writes_pooled_features_and_info(tmp_path, monkeypatch, model, grid):
    from nnfoundation_bench.modeling.features import features_dir, pool_features

    _patch_data_dirs(tmp_path, monkeypatch)
    crops = {"c0": _ct_crop(0.0), "c1": _ct_crop(150.0)}
    masks = {c: np.zeros((192, 192, 192), np.uint8) for c in crops}
    masks["c0"][70:90, 50:70, 100:130] = 1
    masks["c1"][100:120, 120:150, 40:60] = 1
    _write_task(tmp_path, CT_TASK, crops, masks)
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)

    _extract(CT_TASK, model)

    out = features_dir(CT_TASK, model)
    assert out == tmp_path / "processed" / CT_TASK / "features" / model
    assert sorted(p.name for p in out.glob("*.npz")) == ["c0.npz", "c1.npz"]
    info = json.loads((out / "info.json").read_text())
    assert info["checkpoint"] == CTFM_CHECKPOINT
    assert info["feature_dim"] == 512
    assert info["grid"] == grid
    # The model saw the windowed physical-unit crop (not the z-scored b2nd), cut as specified.
    assert len(fake.inputs) == 2
    expected_inputs = {c: _expected_input(crops[c], model, "CT") for c in crops}
    for seen in fake.inputs:
        assert seen.shape == ((192, 192, 192) if model == "ctfm" else (24, 128, 128))
        matches = [c for c, e in expected_inputs.items() if np.allclose(seen, e, atol=1e-5)]
        assert len(matches) == 1
    for case in crops:
        pooled = np.load(out / f"{case}.npz")
        assert {"mean", "roi_mean", "roi_margin_mean"} <= set(pooled.files)
        reference = pool_features(
            _fake_fmap(expected_inputs[case]), _native_mask(masks[case], model)
        )
        for key in ("mean", "roi_mean", "roi_margin_mean"):
            assert pooled[key].shape == (512,)
            np.testing.assert_allclose(pooled[key], reference[key], rtol=1e-4, err_msg=key)
        assert not np.allclose(pooled["roi_mean"], pooled["mean"])


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_extract_task_with_named_rois_pools_each_roi(tmp_path, monkeypatch, model):
    from nnfoundation_bench.modeling.features import features_dir, pool_features

    _patch_data_dirs(tmp_path, monkeypatch)
    z, y, x = np.indices((192, 192, 192), dtype=np.float32)
    crop = 0.05 * z + 0.02 * y + 0.01 * x  # SUV 0..15, inside the PET window
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[80:100, 80:100, 80:100] = 1  # GTVp
    mask[100:115, 120:140, 60:80] = 2  # GTVn; both inside the native 72 mm slab
    _write_task(tmp_path, PET_TASK, {"p0": crop}, {"p0": mask})
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)

    _extract(PET_TASK, model)

    pooled = np.load(features_dir(PET_TASK, model) / "p0.npz")
    keys = ("mean", "roi_mean", "roi_margin_mean", "gtvp_mean", "gtvn_mean")
    assert set(keys) <= set(pooled.files)
    expected_input = _expected_input(crop, model, "PT")
    np.testing.assert_allclose(fake.inputs[0], expected_input, atol=1e-5)
    reference = pool_features(
        _fake_fmap(expected_input), _native_mask(mask, model), ((1, "gtvp"), (2, "gtvn"))
    )
    for key in keys:
        assert pooled[key].shape == (512,)
        np.testing.assert_allclose(pooled[key], reference[key], rtol=1e-4, err_msg=key)
    assert not np.allclose(pooled["gtvp_mean"], pooled["gtvn_mean"])


def test_extract_mr_task_scales_by_crop_percentiles(tmp_path, monkeypatch):
    from nnfoundation_bench.modeling.features import features_dir

    _patch_data_dirs(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    crop = rng.gamma(2.0, 150.0, size=(192, 192, 192)).astype(np.float32)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:110, 90:110, 90:110] = 1
    _write_task(tmp_path, MR_TASK, {"m0": crop}, {"m0": mask})
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)

    _extract(MR_TASK, "ctfm")

    np.testing.assert_allclose(fake.inputs[0], _expected_input(crop, "ctfm", "MR"), atol=1e-5)
    assert fake.inputs[0].min() == 0.0 and fake.inputs[0].max() == 1.0
    assert (features_dir(MR_TASK, "ctfm") / "m0.npz").is_file()


def test_extract_native_roi_outside_the_slab_falls_back_to_the_view_mean(tmp_path, monkeypatch):
    from nnfoundation_bench.modeling.features import features_dir

    _patch_data_dirs(tmp_path, monkeypatch)
    crop = _ct_crop(0.0)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[5:15, 90:100, 90:100] = 1  # z < 60 - 10 mm: outside the native slab and margin
    _write_task(tmp_path, CT_TASK, {"c0": crop}, {"c0": mask})
    _patch_model(monkeypatch, FakeCTFM())

    _extract(CT_TASK, "ctfm_native")
    _extract(CT_TASK, "ctfm")

    native = np.load(features_dir(CT_TASK, "ctfm_native") / "c0.npz")
    np.testing.assert_allclose(native["roi_mean"], native["mean"], rtol=1e-6)
    np.testing.assert_allclose(native["roi_margin_mean"], native["mean"], rtol=1e-6)
    assert np.isfinite(native["roi_mean"]).all()
    whole = np.load(features_dir(CT_TASK, "ctfm") / "c0.npz")
    assert not np.allclose(whole["roi_mean"], whole["mean"])  # the ROI is in the 192^3 crop


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_extract_resumes_and_overwrite_recomputes(tmp_path, monkeypatch, model):
    from nnfoundation_bench.modeling.features import features_dir

    _patch_data_dirs(tmp_path, monkeypatch)
    crops = {"c0": _ct_crop(0.0), "c1": _ct_crop(100.0)}
    masks = {c: np.zeros((192, 192, 192), np.uint8) for c in crops}
    for m in masks.values():
        m[90:100, 90:100, 90:100] = 1
    _write_task(tmp_path, CT_TASK, crops, masks)
    _patch_model(monkeypatch, FakeCTFM())
    _extract(CT_TASK, model)
    out = features_dir(CT_TASK, model)
    first = {c: np.load(out / f"{c}.npz")["mean"].copy() for c in crops}
    mtimes = {c: (out / f"{c}.npz").stat().st_mtime_ns for c in crops}

    # Complete features: nothing recomputed.
    _patch_model(monkeypatch, FakeCTFM(fail=True))
    _extract(CT_TASK, model)
    assert {c: (out / f"{c}.npz").stat().st_mtime_ns for c in crops} == mtimes

    # One case missing: only that one.
    (out / "c1.npz").unlink()
    partial = FakeCTFM()
    _patch_model(monkeypatch, partial)
    _extract(CT_TASK, model)
    assert len(partial.inputs) == 1
    np.testing.assert_allclose(np.load(out / "c1.npz")["mean"], first["c1"], rtol=1e-6)
    assert (out / "c0.npz").stat().st_mtime_ns == mtimes["c0"]

    # overwrite=True: every case again.
    doubled = FakeCTFM(factor=2.0)
    _patch_model(monkeypatch, doubled)
    _extract(CT_TASK, model, overwrite=True)
    assert len(doubled.inputs) == 2
    for case in crops:
        np.testing.assert_allclose(
            np.load(out / f"{case}.npz")["mean"], 2 * first[case], rtol=1e-5
        )


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_extract_supports_organ_tasks_on_the_physical_unit_crop(tmp_path, monkeypatch, model):
    """CLI ``extract <organ task> --model ctfm|ctfm_native``: one CT-FM input per (scan,
    organ) sample, the organ's 192^3 crop in HU (z-scores * std + mean, -1024 HU outside
    the scan) through the CT window, cut to the model's view (D43-D45)."""
    from typer.testing import CliRunner

    from tests.test_features import _write_scan_layout

    _patch_data_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / ORGAN_TASK
    cases, _ = _write_scan_layout(root)
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)

    result = CliRunner().invoke(
        features.app, ["extract", ORGAN_TASK, "--model", model, "--device", "cpu"]
    )
    assert result.exit_code == 0, f"{result.output} {result.exception!r}"

    # Independent reference: the scan in HU (mean 24, std 500), organ-centred window.
    image = features._read_b2nd(root / "images" / "s0001.b2nd")[0] * 500.0 + 24.0
    labels = features._read_b2nd(root / "masks" / "s0001.b2nd")[0]
    expected = {}
    for case, label_id in zip(cases, (3, 5), strict=True):
        nz = np.nonzero(labels == label_id)
        start = [int(np.floor((nz[a].min() + nz[a].max()) / 2 - 95.5 + 0.5)) for a in range(3)]
        crop = np.full((192, 192, 192), -1024.0, np.float32)
        organ = np.zeros((192, 192, 192), np.uint8)
        src = tuple(slice(max(0, s), min(40, s + 192)) for s in start)
        dst = tuple(slice(sl.start - s, sl.stop - s) for sl, s in zip(src, start, strict=True))
        crop[dst], organ[dst] = image[src], labels[src] == label_id
        expected[case] = (_expected_input(crop, model, "CT"), organ)
    assert len(fake.inputs) == 2
    for seen in fake.inputs:
        hits = [c for c, (e, _) in expected.items() if np.allclose(seen, e, atol=1e-4)]
        assert len(hits) == 1
    out = features.features_dir(ORGAN_TASK, model)
    for case, (expected_input, organ) in expected.items():
        pooled = np.load(out / f"{case}.npz")
        assert set(pooled.files) == {"mean", "roi_mean", "roi_margin_mean", "roi_inside"}
        assert float(pooled["roi_inside"]) == 1.0
        margin = features.dilate(organ > 0, 10.0)
        reference = features.pool_features(
            _fake_fmap(expected_input),
            _native_mask(organ, model),
            margin=_native_mask(margin, model),
        )
        for key in ("mean", "roi_mean", "roi_margin_mean"):
            np.testing.assert_allclose(pooled[key], reference[key], rtol=1e-4, err_msg=key)
    info = json.loads((out / "info.json").read_text())
    assert info["checkpoint"] == CTFM_CHECKPOINT and info["precision"] == "float32"


def test_extract_cnn_still_uses_the_nnfoundation_encoder(tmp_path, monkeypatch):
    """Regression: the cnn/vit path is untouched by the CT-FM dispatch."""
    import torch

    from nnfoundation_bench.modeling.features import features_dir

    _patch_data_dirs(tmp_path, monkeypatch)
    crop = _ct_crop(0.0)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:100, 90:100, 90:100] = 1
    root = _write_task(tmp_path, CT_TASK, {"c0": crop}, {"c0": mask})
    ctfm_fake = FakeCTFM(fail=True)
    if _ctfm_or_none() is not None:
        _patch_model(monkeypatch, ctfm_fake)
    seen = []

    def fake_feature_map(encoder, x):
        seen.append(x.detach().float().cpu().numpy())
        return torch.nn.functional.avg_pool3d(x.float(), 32).repeat(1, 4, 1, 1, 1)

    monkeypatch.setattr(features, "build_encoder", lambda model, device: object())
    monkeypatch.setattr(features, "feature_map", fake_feature_map)
    _extract(CT_TASK, "cnn")

    assert len(seen) == 1 and ctfm_fake.builds == []
    zscored = features._read_b2nd(root / "images" / "c0.b2nd")
    np.testing.assert_allclose(seen[0][0], zscored, atol=0.05)  # z-scored b2nd, bf16 cast
    info = json.loads((features_dir(CT_TASK, "cnn") / "info.json").read_text())
    assert info["checkpoint"].startswith("MIC-DKFZ/nnFoundationCNN@")
    assert info["grid"] == [6, 6, 6] and info["feature_dim"] == 4


# ------------------------------------------------------------------- feature models


EXISTING_FEATURE_MODELS = (
    "cnn", "vit", "dinov2", "dinov2_3p", "curia", "curia_3p", "curia2", "curia2_3p",
    "curia_512", "curia2_512", "dinov2_base", "dinov2_base_3p",
)  # fmt: skip


def test_feature_models_append_ctfm_after_the_existing_models():
    models = features.FEATURE_MODELS
    assert tuple(models[: len(EXISTING_FEATURE_MODELS)]) == EXISTING_FEATURE_MODELS
    n = len(EXISTING_FEATURE_MODELS)
    assert tuple(models[n : n + 2]) == ("ctfm", "ctfm_native")


def test_ctfm_poolings_are_the_frozen_encoder_poolings():
    assert {"mean", "roi_mean", "roi_margin_mean"} <= set(features.task_poolings(CT_TASK, "ctfm"))
    hecktor = features.task_poolings(PET_TASK, "ctfm_native")
    assert {"gtvp_mean", "gtvn_mean", "roi_concat_mean"} <= set(hecktor)


# ---------------------------------------------------------------- probe commands


def _copy_features(root, source, target):
    shutil.copytree(root / "features" / source, root / "features" / target)


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_features_probe_names_ctfm_runs(tmp_path, monkeypatch, model):
    from tests.test_cox_probe import _survival_task

    _survival_task(tmp_path, monkeypatch)
    monkeypatch.setattr(
        features,
        "results_dir",
        lambda t, run, fold: tmp_path / "results" / t / run / f"fold{fold}",
    )
    _copy_features(tmp_path / "processed" / "t", "vit", model)
    features.probe("t", model=model, pooling=["roi_mean"])
    metrics = json.loads(
        (tmp_path / "results/t" / f"{model}_frozen_roi_mean_logreg/fold0/metrics.json").read_text()
    )
    assert metrics["n"] == 20 and 0.0 <= metrics["auroc"] <= 1.0


@pytest.mark.parametrize("model", ["ctfm", "ctfm_native"])
def test_cox_probe_accepts_ctfm(tmp_path, monkeypatch, model):
    from nnfoundation_bench.modeling import cox_probe, predict
    from tests.test_cox_probe import _survival_task

    _survival_task(tmp_path, monkeypatch)
    _copy_features(tmp_path / "processed" / "t", "vit", model)
    cox_probe.probe("t", model=model, pooling=["roi_mean"], column=None)
    out = tmp_path / "results" / "t" / f"{model}_frozen_roi_mean_cox"
    metrics = json.loads((out / "fold0/metrics.json").read_text())
    assert metrics["cindex"] > 0.6 and metrics["n"] == 20
    row = "G2" if model == "ctfm" else "G5"
    grid = predict.render_block("cindex t").splitlines()
    assert any(line.startswith(f"| {row} | 0.") for line in grid), grid


def test_combine_and_cox_combine_accept_ctfm(tmp_path, monkeypatch):
    from nnfoundation_bench.modeling import cox_probe
    from tests.test_cox_probe import _survival_task

    _survival_task(tmp_path, monkeypatch)
    monkeypatch.setattr(
        features,
        "results_dir",
        lambda t, run, fold: tmp_path / "results" / t / run / f"fold{fold}",
    )
    _copy_features(tmp_path / "processed" / "t", "vit", "ctfm_native")
    features.combine("t", model="ctfm_native", pooling=["roi_mean"], column=["age"])
    cox_probe.combine("t", model="ctfm_native", pooling=["roi_mean"], column=["age"])
    out = tmp_path / "results" / "t"
    assert (out / "ctfm_native_frozen_roi_mean_plus_age_logreg/fold0/metrics.json").is_file()
    assert (out / "ctfm_native_frozen_roi_mean_plus_age_cox/fold0/metrics.json").is_file()


def test_fuse_accepts_ctfm(tmp_path, monkeypatch):
    from tests.test_features import _fusion_fixture

    _fusion_fixture(tmp_path, monkeypatch)
    for task in ("a", "b"):
        _copy_features(tmp_path / "processed" / task, "vit", "ctfm")
    features.fuse(["a", "b"], name="ab", model="ctfm", pooling=["roi_mean"], method=["concat"])
    metrics = json.loads(
        (tmp_path / "results/ab/ctfm_fused_concat_roi_mean_logreg/0/metrics.json").read_text()
    )
    assert metrics["task"] == "ab" and metrics["auroc"] > 0.9


# ------------------------------------------------------------------ design grids

G_RUNS = {
    "G1": "ctfm_frozen_mean",
    "G2": "ctfm_frozen_roi_mean",
    "G3": "ctfm_frozen_roi_margin_mean",
    "G4": "ctfm_native_frozen_mean",
    "G5": "ctfm_native_frozen_roi_mean",
    "G6": "ctfm_native_frozen_roi_margin_mean",
}
EXISTING_DESIGN_ROWS = [
    "F1", "F2", "F3", "F5", "F6", "F7", "T1", "T1-last", "R1", "B1", "B2", "B3", "B4", "B5",
    "B6", "B8", "B9", "B10", "B11", "B12", "B13", "B14", "B15", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12",
    "C13", "C14", "C15", "C16", "C17", "C18", "M2", "M3", "M4", "ref-age", "ref-age+site",
    "ref-age+hpv",
]  # fmt: skip
EXISTING_COX_ROWS = [
    "F1", "F2", "F3", "R1", "B1", "B2", "B3", "B4", "B5", "B6", "B8", "B9", "B10", "B11", "B12", "B13", "B14", "B15", "C1", "C2", "C3",
    "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14", "C15", "C16", "C17",
    "C18", "ref-age", "ref-age+hpv", "ref-site",
]  # fmt: skip


def test_g_rows_are_model_independent_ctfm_runs():
    from nnfoundation_bench.modeling.predict import (
        COX_DESIGN_RUNS,
        DESIGN_RUNS,
        MULTICLASS_DESIGNS,
        model_independent,
    )

    for row, stem in G_RUNS.items():
        for designs in (DESIGN_RUNS, COX_DESIGN_RUNS, MULTICLASS_DESIGNS):
            assert model_independent(designs[row]), row
        assert DESIGN_RUNS[row]("logreg") == f"{stem}_logreg"
        assert DESIGN_RUNS[row]("cox") == f"{stem}_cox"
        assert MULTICLASS_DESIGNS[row]("logreg") == f"{stem}_logreg"
        assert COX_DESIGN_RUNS[row]("logreg") == f"{stem}_cox"  # kind fixed to cox
        assert COX_DESIGN_RUNS[row]("cox") == f"{stem}_cox"
    for designs in (DESIGN_RUNS, COX_DESIGN_RUNS, MULTICLASS_DESIGNS):
        assert [k for k in designs if k.startswith("G")] == list(G_RUNS)


def test_existing_design_rows_are_unchanged():
    from nnfoundation_bench.modeling.predict import (
        COX_DESIGN_RUNS,
        DESIGN_RUNS,
        MULTICLASS_DESIGNS,
        design_ids,
    )

    assert [k for k in DESIGN_RUNS if k not in G_RUNS and k[0] not in "HL"] == EXISTING_DESIGN_ROWS
    assert [
        k for k in COX_DESIGN_RUNS if k not in G_RUNS and k[0] not in "HL"
    ] == EXISTING_COX_ROWS
    # Organ tasks also show R1 and the 2D slice encoders' B and C rows since #6 (D44).
    bc_rows = [k for k in EXISTING_DESIGN_ROWS if k[0] in "BC"]
    multiclass = [k for k in MULTICLASS_DESIGNS if k not in G_RUNS and k[0] != "H"]
    assert multiclass == ["F1", "F2", "F3", "R1", *bc_rows]
    ids = design_ids()
    assert ids["cnn_frozen_mean_logreg"] == "F1" and ids["vit_frozen_roi_mean_logreg"] == "F2"
    assert ids["dinov2_3p_frozen_roi_margin_mean_logreg"] == "B6"
    assert ids["curia2_512_frozen_roi_mean_logreg"] == "C17"
    assert ids["radiomics_original_logreg"] == "R1"
    assert ids["ctfm_frozen_roi_mean_logreg"] == "G2"
    assert ids["ctfm_native_frozen_roi_margin_mean_logreg"] == "G6"
    assert design_ids(kind="cox")["ctfm_native_frozen_mean_cox"] == "G4"


def test_design_table_shows_g_rows_one_value_per_cell():
    from nnfoundation_bench.modeling.predict import design_table

    summary = pd.Series(
        {"cnn_frozen_mean_logreg": "0.51", "vit_frozen_mean_logreg": "0.77",
         "ctfm_frozen_mean_logreg": "0.61", "ctfm_native_frozen_roi_margin_mean_logreg": "0.66",
         "group_prior": "0.80"}
    )  # fmt: skip
    lines = design_table({"t": summary}).splitlines()
    assert "| F1 | 0.51 / 0.77 |" in lines
    assert "| G1 | 0.61 |" in lines
    assert "| G6 | 0.66 |" in lines
    assert not any(line.startswith(("| G2 ", "| G3 ", "| G4 ", "| G5 ")) for line in lines)
    assert lines[-1] == "| ref | 0.80 |"
    survival = design_table(
        {"s": pd.Series({"ctfm_native_frozen_mean_cox": "0.70"})}, kinds={"s": "cox"}
    ).splitlines()
    assert "| G4 | 0.70 |" in survival


def test_design_table_has_no_g_rows_without_ctfm_results():
    from nnfoundation_bench.modeling.predict import COX_DESIGN_RUNS, design_table

    summary = pd.Series(
        {"cnn_frozen_mean_logreg": "0.51", "vit_frozen_mean_logreg": "0.77",
         "dinov2_frozen_mean_logreg": "0.55", "group_prior": "0.80"}
    )  # fmt: skip
    lines = design_table({"t": summary}).splitlines()
    assert not any(line.startswith("| G") for line in lines)
    assert "| B1 | 0.55 |" in lines
    cox = design_table(
        {"t": pd.Series({"vit_frozen_mean_cox": "0.6"})}, designs=COX_DESIGN_RUNS, ref=None
    ).splitlines()
    assert not any(line.startswith("| G") for line in cox)


def _write_fold_results(tmp_path, task, run, values, key="auroc", predictions=None):
    for fold, v in enumerate(values):
        out = tmp_path / "results" / task / run / f"fold{fold}"
        out.mkdir(parents=True)
        metrics = {"task": task, "run": run, "fold": fold, key: v, "n": 40}
        if key == "balanced_accuracy":
            metrics |= {"accuracy": v, "auroc_macro": v}
        (out / "metrics.json").write_text(json.dumps(metrics))
        if predictions is not None:
            predictions.to_csv(out / "predictions.csv", index=False)


def test_design_and_within_blocks_render_g_rows_from_results(tmp_path, monkeypatch):
    from nnfoundation_bench.modeling.predict import render_block
    from tests.test_modeling import _patch_dirs

    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    root.mkdir(parents=True)
    cases = [f"c{i:02d}" for i in range(8)]
    labels = [i % 2 for i in range(8)]
    pd.DataFrame({"case_id": cases, "label": labels, "group": list("AABBAABB")}).to_csv(
        root / "labels.csv", index=False
    )
    perfect = pd.DataFrame(
        {"case_id": cases, "label": labels, "score": [0.1 + 0.8 * lab for lab in labels]}
    )
    values = [0.70, 0.71, 0.72, 0.73, 0.74]
    _write_fold_results(tmp_path, CT_TASK, "cnn_frozen_mean_logreg", values, predictions=perfect)
    _write_fold_results(
        tmp_path, CT_TASK, "ctfm_frozen_roi_mean_logreg", values, predictions=perfect
    )
    design = render_block("design").splitlines()
    assert "| G2 | 0.720 ± 0.016 |" in design
    assert not any(line.startswith(("| G1 ", "| G4 ")) for line in design)
    within = render_block("design-within").splitlines()
    assert "| G2 | 1.000 ± 0.000 |" in within


def test_multiclass_block_renders_g_rows_only_with_ctfm_results(tmp_path, monkeypatch):
    from nnfoundation_bench.modeling.predict import render_block
    from tests.test_modeling import _patch_dirs, _write_organ_results

    _patch_dirs(tmp_path, monkeypatch)
    _write_organ_results(tmp_path)
    before = render_block(f"multiclass {ORGAN_TASK}").splitlines()
    assert not any(line.startswith("| G") for line in before)
    assert any(line.startswith("| F1 |") for line in before)
    _write_fold_results(
        tmp_path,
        ORGAN_TASK,
        "ctfm_native_frozen_mean_logreg",
        [0.5, 0.5, 0.5, 0.5, 0.5],
        key="balanced_accuracy",
    )
    after = render_block(f"multiclass {ORGAN_TASK}").splitlines()
    row = next(line for line in after if line.startswith("| G4 |"))
    assert row == "| G4 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |"
