"""FOMO25 brain-MRI foundation model (``jbanusco/fomo25``) as a frozen 3D encoder (issue #10).

The ``fomo25`` module is imported inside each test (``_fomo25()``) so that its absence only
fails these tests, never the collection of the others. No network, no real weights: the
GitHub release download is a fake ``requests.get``, the model is a random-init
``FomoFeatures`` (small inputs only), and the extract-wiring tests replace
``fomo25.build_fomo25`` / ``fomo25.fomo25_feature_map`` with a cheap fake, so ``extract``
must call them through the module (as it does for ``ctfm``).
"""

import hashlib
import json
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest

from nnfoundation_bench.modeling import features
from tests.test_ctfm import _ct_crop, _write_fold_results, _write_task
from tests.test_ctfm import _patch_data_dirs as _patch_ctfm_data_dirs

MR_TASK = "mrnet_abnormal_sagittal"  # MR, no named ROIs
CT_TASK = "kits_liver"
PET_TASK = "hecktor2022_rfs_pet"
MR_ORGANS = "totalseg_mri_organs"
CT_ORGANS = "totalseg_ct_organs"

CHECKPOINT = "jbanusco/fomo25@v1.0.1"
FILENAME = "fomo25_mmunetvae_pretrained.ckpt"
FEATURES = ("bottleneck", "shared", "modality", "latent")
CHANNELS = {"bottleneck": 512, "shared": 256, "modality": 256, "latent": 512}
# Table row order (predict.FOMO25_ROW_MODELS): per feature type, 192^3 then native 64^3.
ROW_MODELS = (
    "fomo25", "fomo25_native", "fomo25_shared", "fomo25_shared_native",
    "fomo25_modality", "fomo25_modality_native", "fomo25_latent", "fomo25_latent_native",
)  # fmt: skip
POOLINGS = ("mean", "roi_mean", "roi_margin_mean")
NATIVE_BOX = (slice(64, 128),) * 3  # central 64^3 of a 192^3 crop
STAGES = ("in_conv", "encoder_conv1", "encoder_conv2", "encoder_conv3", "encoder_conv4")
STAGE_CHANNELS = (32, 64, 128, 256, 512)


def _fomo25():
    from nnfoundation_bench.modeling import fomo25

    return fomo25


def _expected_keys() -> dict[str, tuple[int, ...]]:
    """The 44 tensors ``build_fomo25`` loads (``model.`` stripped) and their shapes."""
    keys, c_in = {}, 1
    for stage, c in zip(STAGES, STAGE_CHANNELS, strict=True):
        for block, cin in (("conv1", c_in), ("conv2", c)):
            p = f"encoder.{stage}.{block}"
            keys |= {
                f"{p}.conv.weight": (c, cin, 3, 3, 3),
                f"{p}.conv.bias": (c,),
                f"{p}.norm.weight": (c,),
                f"{p}.norm.bias": (c,),
            }
        c_in = c
    for head in ("conv_mu_shared", "conv_mu_modality"):
        keys |= {f"{head}.weight": (256, 992, 1, 1, 1), f"{head}.bias": (256,)}
    return keys


def _random_features(seed=0):
    """Random-init ``FomoFeatures`` with non-trivial norm affines (default init is 1 / 0)."""
    import torch

    torch.manual_seed(seed)
    model = _fomo25().FomoFeatures()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".norm.weight" in name:
                p.uniform_(0.5, 1.5)
            elif name.endswith(".norm.bias") or name.startswith("conv_mu") and "bias" in name:
                p.normal_(0.0, 0.3)
    return model.eval()


def _ref_to_unit(volume):
    """Independent FOMO25 normalisation: foreground = voxels above the minimum, clip at the
    foreground 99th percentile, min-max to [0, 1], background 0. (Min taken over the whole
    volume; every test input whose expected values depend on it has a foreground minimum
    within 0.01 of the background, so a foreground-min variant agrees to < 1e-4.)"""
    v = np.asarray(volume, np.float64)
    lo = v.min()
    fg = v > lo
    if not fg.any():
        return np.zeros(v.shape, np.float32)
    hi = np.percentile(v[fg], 99)
    out = (np.minimum(v, hi) - lo) / (hi - lo)
    out[~fg] = 0.0
    return out.astype(np.float32)


# ----------------------------------------------------------------------------- weights


class _FakeResponse:
    """Works for ``requests.get(url).content`` and for streaming (``iter_content``), with or
    without a ``with`` block."""

    def __init__(self, payload: bytes):
        self.content = payload
        self.status_code = 200
        self.ok = True
        self.headers = {"content-length": str(len(payload))}

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=1, decode_unicode=False):
        step = chunk_size or len(self.content)
        for i in range(0, len(self.content), step):
            yield self.content[i : i + step]

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_downloads(tmp_path, monkeypatch, payload: bytes, sha256: str):
    """PRETRAINED_DIR in tmp_path, the fomo25 entry's sha256 set to ``sha256``, and
    ``requests.get`` serving ``payload``; any other network path fails the test."""
    import dataclasses
    import urllib.request

    import requests
    import torch

    from nnfoundation_bench import config, weights

    pretrained = tmp_path / "pretrained"
    monkeypatch.setattr(weights, "PRETRAINED_DIR", pretrained)
    monkeypatch.setattr(config, "PRETRAINED_DIR", pretrained)
    entry = weights.RELEASE_MODELS["fomo25"]
    monkeypatch.setitem(
        weights.RELEASE_MODELS, "fomo25", dataclasses.replace(entry, sha256=sha256)
    )
    calls = []

    def fake_get(url, *args, **kwargs):
        calls.append(url)
        return _FakeResponse(payload)

    def refuse(*args, **kwargs):
        raise AssertionError(f"unexpected network access: {args}")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(urllib.request, "urlretrieve", refuse)
    monkeypatch.setattr(torch.hub, "download_url_to_file", refuse)
    return pretrained / "fomo25", calls, entry.url


def test_release_model_entry_pins_fomo25_v1_0_1():
    from nnfoundation_bench.weights import RELEASE_MODELS, ReleaseModel

    entry = RELEASE_MODELS["fomo25"]
    assert isinstance(entry, ReleaseModel)
    assert "github.com/jbanusco/fomo25/" in entry.url
    assert entry.url.endswith(f"/v1.0.1/{FILENAME}")
    assert entry.filename == FILENAME
    assert len(entry.sha256) == 64 and entry.sha256.startswith("15263929")


def test_get_release_model_downloads_checks_sha256_then_reuses_the_file(tmp_path, monkeypatch):
    from nnfoundation_bench import weights

    payload = b"fake fomo25 checkpoint " * 5000
    folder, calls, url = _patch_downloads(
        tmp_path, monkeypatch, payload, hashlib.sha256(payload).hexdigest()
    )
    path = weights.get_release_model("fomo25")
    assert path == folder / FILENAME
    assert path.read_bytes() == payload
    assert calls == [url]
    assert sorted(p.name for p in folder.iterdir()) == [FILENAME]  # no temporary file left
    # Present with the right checksum: no new download.
    assert weights.get_release_model("fomo25") == path
    assert calls == [url]


def test_get_release_model_with_a_bad_checksum_raises_and_leaves_no_file(tmp_path, monkeypatch):
    from nnfoundation_bench import weights

    payload = b"truncated or corrupted download"
    _, calls, _ = _patch_downloads(
        tmp_path, monkeypatch, payload, hashlib.sha256(b"the real checkpoint").hexdigest()
    )
    with pytest.raises(ValueError):
        weights.get_release_model("fomo25")
    assert len(calls) == 1
    root = tmp_path / "pretrained"
    assert [p for p in root.rglob("*") if p.is_file()] == []


# ------------------------------------------------------------------------- input specs


def test_fomo25_models_are_the_eight_specs_and_feature_models():
    fomo25 = _fomo25()
    expected = {
        f"fomo25{'' if f == 'bottleneck' else '_' + f}{suffix}": fomo25.Fomo25Input(size, f)
        for f in FEATURES
        for suffix, size in (("", (192, 192, 192)), ("_native", (64, 64, 64)))
    }
    assert fomo25.FOMO25_MODELS == expected
    assert fomo25.FOMO25_MODELS["fomo25_shared_native"].size == (64, 64, 64)
    assert fomo25.FOMO25_MODELS["fomo25_shared_native"].features == "shared"
    # Appended after the existing frozen encoders, whose order is unchanged.
    existing = (
        "cnn", "vit", "dinov2", "dinov2_3p", "curia", "curia_3p", "curia2", "curia2_3p",
        "curia_512", "curia2_512", "dinov2_base", "dinov2_base_3p", "ctfm", "ctfm_native",
    )  # fmt: skip
    models = tuple(features.FEATURE_MODELS)
    assert models[: len(existing)] == existing
    assert sorted(models[len(existing) :]) == sorted(ROW_MODELS)


# ----------------------------------------------------------------------------- to_unit


def test_to_unit_clips_at_the_foreground_99th_percentile_with_background_zero():
    """10 000 background voxels (0) and 1 000 foreground ones: a ramp 10..100 (900), a
    plateau at 200 (95) holding the foreground 99th percentile whatever the interpolation,
    5 outliers at 5000. Counting the background, the 99th percentile would fall in the
    ramp (~99) instead."""
    ramp = np.linspace(10.0, 100.0, 900)
    volume = np.concatenate([np.zeros(10_000), ramp, np.full(95, 200.0), np.full(5, 5000.0)])
    volume = volume.reshape(11, 10, 100).astype(np.float32)
    before = volume.copy()

    out = _fomo25().to_unit(volume)

    np.testing.assert_array_equal(volume, before)  # input untouched
    assert out.dtype == np.float32 and out.shape == volume.shape
    flat = out.reshape(-1)
    assert (flat[:10_000] == 0.0).all()  # background
    assert (flat[10_900:] == 1.0).all()  # the plateau (= p99) and the outliers
    assert flat[10_899] < 0.6  # the ramp top (100) is well below the clip point (200)
    # Foreground below the clip point: affine with a positive slope (min-max scaling).
    slope, intercept = np.polyfit(ramp, flat[10_000:10_900], 1)
    assert slope > 0
    np.testing.assert_allclose(flat[10_000:10_900], slope * ramp + intercept, atol=1e-5)
    np.testing.assert_allclose(slope * 200.0 + intercept, 1.0, atol=1e-5)
    assert 0.0 <= flat.min() and flat.max() == 1.0


def test_to_unit_constant_volume_is_all_zeros_without_division_by_zero():
    volume = np.full((8, 9, 10), 37.5, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a 0 / 0 RuntimeWarning fails the test
        out = _fomo25().to_unit(volume)
    assert out.dtype == np.float32 and out.shape == volume.shape
    assert (out == 0.0).all()


# ------------------------------------------------------------------- orientation, views


def test_to_ras_puts_an_lps_corner_at_the_ras_index_and_from_ras_inverts_it():
    fomo25 = _fomo25()
    volume = np.zeros((4, 5, 6), np.float32)  # (z, y, x) LPS
    volume[1, 2, 3] = 1.0
    volume[0, 0, 0] = 2.0  # inferior, anterior, right corner
    ras = np.asarray(fomo25.to_ras(volume))
    assert ras.shape == (6, 5, 4)  # (x, y, z)
    # x: L -> R index 6 - 1 - x; y: P -> A index 5 - 1 - y; z unchanged.
    assert ras[2, 2, 1] == 1.0 and ras[5, 4, 0] == 2.0 and ras.sum() == 3.0
    rng = np.random.default_rng(0)
    lps = rng.normal(size=(4, 5, 6)).astype(np.float32)
    np.testing.assert_array_equal(fomo25.to_ras(lps), np.flip(lps.transpose(2, 1, 0), (0, 1)))
    # A (C, x, y, z) map made by to_ras-ing each channel of a (C, z, y, x) array comes back.
    channels = rng.normal(size=(3, 4, 5, 6)).astype(np.float32)
    fmap = np.stack([np.asarray(fomo25.to_ras(c)) for c in channels])
    back = np.asarray(fomo25.from_ras(fmap))
    assert back.shape == (3, 4, 5, 6)
    np.testing.assert_array_equal(back, channels)


def test_view_box_and_native_view_are_centred_and_refuse_small_crops():
    fomo25 = _fomo25()
    assert fomo25.view_box((192, 192, 192), (64, 64, 64)) == NATIVE_BOX
    assert fomo25.view_box((192, 192, 192), (192, 192, 192)) == (slice(0, 192),) * 3
    # Odd margins round the start down.
    assert fomo25.view_box((193, 100, 65), (64, 64, 64)) == (
        slice(64, 128), slice(18, 82), slice(0, 64),
    )  # fmt: skip
    rng = np.random.default_rng(1)
    volume = rng.normal(size=(96, 80, 70)).astype(np.float32)
    mask = (rng.random((96, 80, 70)) > 0.5).astype(np.uint8)
    sub, sub_mask = fomo25.native_view(volume, mask, (64, 64, 64))
    np.testing.assert_array_equal(sub, volume[16:80, 8:72, 3:67])
    np.testing.assert_array_equal(sub_mask, mask[16:80, 8:72, 3:67])
    with pytest.raises(ValueError):
        fomo25.view_box((63, 192, 192), (64, 64, 64))
    with pytest.raises(ValueError):
        fomo25.native_view(
            np.zeros((192, 192, 191), np.float32),
            np.zeros((192, 192, 191), np.uint8),
            (192, 192, 192),
        )


# ----------------------------------------------------------------------------- network


def _reference_stages(encoder, x):
    """Upstream UNetEncoder by hand: per stage [MaxPool3d(2)], 2 x (Conv3d 3^3 + bias ->
    InstanceNorm3d(affine, eps 1e-5) -> LeakyReLU(0.01))."""
    import torch.nn.functional as F

    sd = encoder.state_dict()

    def block(h, p):
        h = F.conv3d(h, sd[f"{p}.conv.weight"], sd[f"{p}.conv.bias"], padding=1)
        h = F.instance_norm(h, weight=sd[f"{p}.norm.weight"], bias=sd[f"{p}.norm.bias"], eps=1e-5)
        return F.leaky_relu(h, 0.01)

    outs = []
    for i, stage in enumerate(STAGES):
        if i:
            x = F.max_pool3d(x, 2)
        x = block(block(x, f"{stage}.conv1"), f"{stage}.conv2")
        outs.append(x)
    return outs


def test_fomo_encoder_has_the_40_upstream_tensors_and_matches_a_hand_computation():
    import torch

    model = _random_features(seed=3)
    encoder = model.encoder
    assert isinstance(encoder, _fomo25().FomoEncoder)
    expected = {k.removeprefix("encoder."): v for k, v in _expected_keys().items()}
    expected = {k: v for k, v in expected.items() if not k.startswith("conv_mu")}
    state = encoder.state_dict()
    assert len(state) == 40
    assert {k: tuple(v.shape) for k, v in state.items()} == expected

    x = torch.randn(1, 1, 32, 32, 32, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        outs = encoder(x)
        reference = _reference_stages(encoder, x)
    assert len(outs) == 5
    for i, (out, ref) in enumerate(zip(outs, reference, strict=True)):
        assert tuple(out.shape) == (1, STAGE_CHANNELS[i], *(32 >> i,) * 3), i
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("kind", FEATURES)
def test_fomo_features_match_the_upstream_mu_heads(kind):
    """mu_shared / mu_modality: the 5 stages adaptive-avg-pooled to the bottleneck grid,
    concatenated in stage order (992 ch), then the 1x1 heads; the latent is [shared,
    modality]; the bottleneck is the last stage. Means, no sampling (deterministic)."""
    import torch
    import torch.nn.functional as F

    model = _random_features(seed=4)
    for head in (model.conv_mu_shared, model.conv_mu_modality):
        assert isinstance(head, torch.nn.Conv3d) and head.bias is not None
        assert tuple(head.weight.shape) == (256, 992, 1, 1, 1)
    x = torch.randn(2, 1, 32, 32, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out = model(x, kind)
        again = model(x, kind)
        stages = _reference_stages(model.encoder, x)
        grid = stages[-1].shape[2:]
        pooled = torch.cat([F.adaptive_avg_pool3d(s, grid) for s in stages], dim=1)
        shared = model.conv_mu_shared(pooled)
        modality = model.conv_mu_modality(pooled)
    expected = {
        "bottleneck": stages[-1],
        "shared": shared,
        "modality": modality,
        "latent": torch.cat([shared, modality], dim=1),
    }[kind]
    assert tuple(out.shape) == (2, CHANNELS[kind], 2, 2, 2)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out, again, rtol=0, atol=0)


def test_fomo25_feature_map_takes_lps_and_returns_an_lps_map():
    """Non-cubic input: the model sees (x, y, z) RAS, the map comes back (C, gz, gy, gx)
    LPS, float32 (CPU: no autocast)."""
    import torch

    model = _random_features(seed=5)
    rng = np.random.default_rng(2)
    volume = rng.random((32, 48, 64)).astype(np.float32)  # (z, y, x) LPS, already in [0, 1]
    before = volume.copy()

    fmap = _fomo25().fomo25_feature_map(model, volume, "latent", "cpu")

    np.testing.assert_array_equal(volume, before)
    ras = np.ascontiguousarray(np.flip(volume.transpose(2, 1, 0), (0, 1)))
    with torch.no_grad():
        ras_map = model(torch.from_numpy(ras)[None, None], "latent")[0].numpy()
    expected = np.flip(ras_map, (1, 2)).transpose(0, 3, 2, 1)
    assert isinstance(fmap, np.ndarray) and fmap.dtype == np.float32
    assert fmap.shape == (512, 2, 3, 4)
    np.testing.assert_allclose(fmap, expected, rtol=1e-4, atol=1e-5)


def _lightning_checkpoint(tmp_path, state):
    import torch

    path = tmp_path / "remote" / FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"epoch": 7, "global_step": 1234, "pytorch-lightning_version": "2.5.2",
         "state_dict": state},
        path,
    )  # fmt: skip
    return path


def _full_state(model):
    """Lightning-style state dict: ``model.``-prefixed tensors plus heads build ignores."""
    import torch

    state = {f"model.{k}": v.clone() for k, v in model.state_dict().items()}
    state |= {
        "model.decoder.upsample1.weight": torch.zeros(256, 512, 2, 2, 2),
        "model.decoder.decoder_conv1.conv1.conv.bias": torch.zeros(256),
        "model.conv_logvar_shared.weight": torch.zeros(256, 992, 1, 1, 1),
        "model.conv_logvar_modality.bias": torch.zeros(256),
        "model.modality_classifier.weight": torch.zeros(4, 256),
    }
    return state


def _patch_release_model(monkeypatch, path):
    from nnfoundation_bench import weights

    fomo25 = _fomo25()

    def fake(name):
        assert name == "fomo25"
        return path

    monkeypatch.setattr(weights, "get_release_model", fake, raising=False)
    if hasattr(fomo25, "get_release_model"):
        monkeypatch.setattr(fomo25, "get_release_model", fake)


def test_build_fomo25_loads_the_lightning_checkpoint_strictly_frozen_in_eval(
    tmp_path, monkeypatch
):
    import torch

    fomo25 = _fomo25()
    reference = _random_features(seed=6)
    path = _lightning_checkpoint(tmp_path, _full_state(reference))
    _patch_release_model(monkeypatch, path)
    loads = []
    real_load = torch.load

    def spy_load(*args, **kwargs):
        loads.append(kwargs.get("weights_only"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)

    model = fomo25.build_fomo25("cpu")

    assert loads and all(w is True for w in loads)
    assert isinstance(model, fomo25.FomoFeatures)
    assert not model.training
    params = list(model.parameters())
    assert params and not any(p.requires_grad for p in params)
    assert next(model.parameters()).device.type == "cpu"
    loaded = model.state_dict()
    assert {k: tuple(v.shape) for k, v in loaded.items()} == _expected_keys()
    for key, value in reference.state_dict().items():
        assert torch.equal(loaded[key], value), key


@pytest.mark.parametrize(
    ("change", "key"),
    [
        ("missing", "conv_mu_modality.bias"),
        ("renamed", "encoder_conv4.conv2.norm.weight"),
    ],
)
def test_build_fomo25_refuses_a_checkpoint_missing_a_tensor(tmp_path, monkeypatch, change, key):
    state = _full_state(_random_features())
    full_key = next(k for k in state if k.endswith(key))
    value = state.pop(full_key)
    if change == "renamed":
        state[full_key.replace(".norm.", ".bn.")] = value
    _patch_release_model(monkeypatch, _lightning_checkpoint(tmp_path, state))
    with pytest.raises((RuntimeError, KeyError, ValueError)) as err:
        _fomo25().build_fomo25("cpu")
    assert key in str(err.value)


# ------------------------------------------------------------------ extract (wiring)


def _fake_map(volume, channels):
    """(channels, z/16, y/16, x/16) map of an LPS input: channel k = (k + 1) / channels x
    the cell mean, so ROI poolings differ from the whole mean when the input varies."""
    grid = tuple(s // 16 for s in volume.shape)
    cells = (
        volume.astype(np.float64)
        .reshape(grid[0], 16, grid[1], 16, grid[2], 16)
        .mean(axis=(1, 3, 5))
    )
    scale = np.arange(1, channels + 1) / channels
    return (cells[None] * scale[:, None, None, None]).astype(np.float32)


class FakeFomo:
    """Stands in for the network: records (input, features) of every call."""

    def __init__(self):
        self.inputs, self.kinds, self.builds = [], [], []

    def build(self, device):
        self.builds.append(device)
        return "fake-fomo25"

    def feature_map(self, model, volume, features, device="cpu"):
        assert model == "fake-fomo25"
        volume = np.asarray(volume, np.float32)
        self.inputs.append(volume.copy())
        self.kinds.append(features)
        return _fake_map(volume, CHANNELS[features])


def _patch_fomo(tmp_path, monkeypatch, fake):
    _patch_ctfm_data_dirs(tmp_path, monkeypatch)
    fomo25 = _fomo25()
    for name in ("PROCESSED_DATA_DIR", "INTERIM_DATA_DIR", "RESULTS_DIR"):
        if hasattr(fomo25, name):
            monkeypatch.setattr(fomo25, name, getattr(features, name))
    if hasattr(fomo25, "PRETRAINED_DIR"):
        monkeypatch.setattr(fomo25, "PRETRAINED_DIR", tmp_path / "pretrained")
    for module in (fomo25, features):
        for name, value in (
            ("build_fomo25", fake.build),
            ("fomo25_feature_map", fake.feature_map),
        ):
            if module is fomo25 or hasattr(module, name):
                monkeypatch.setattr(module, name, value)


def _mr_crop():
    """192^3 MR-like crop: background 0 outside [16, 176)^3, a foreground ramp from 0.01
    (so the background and foreground minima agree to 0.01) and a few bright outliers."""
    z, y, x = np.indices((192, 192, 192), dtype=np.float32)
    ramp = 0.01 + 3.0 * (z - 16) + 0.5 * (y - 16) + 0.25 * (x - 16)
    crop = np.zeros((192, 192, 192), np.float32)
    inside = (slice(16, 176),) * 3
    crop[inside] = ramp[inside]
    crop[100:104, 100:104, 100:104] += 5000.0
    return crop


def _extract(task, model):
    features.extract(task, model=model, device="cpu", save_maps=False, overwrite=False)


@pytest.mark.parametrize(
    ("model", "kind", "grid"),
    [
        ("fomo25", "bottleneck", [12, 12, 12]),
        ("fomo25_shared_native", "shared", [4, 4, 4]),
        ("fomo25_modality", "modality", [12, 12, 12]),
        ("fomo25_latent_native", "latent", [4, 4, 4]),
    ],
)
def test_extract_mr_task_writes_every_pooling_and_info(tmp_path, monkeypatch, model, kind, grid):
    """QC crop (MR units) -> to_unit on the whole crop -> view -> map (LPS in, LPS out) ->
    poolings on the view's mask, margin from the whole crop."""
    fake = FakeFomo()
    _patch_fomo(tmp_path, monkeypatch, fake)
    crop = _mr_crop()
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:110, 70:100, 100:120] = 1
    _write_task(tmp_path, MR_TASK, {"m0": crop}, {"m0": mask})

    _extract(MR_TASK, model)

    out = features.features_dir(MR_TASK, model)
    assert sorted(p.name for p in out.iterdir()) == ["info.json", "m0.npz"]
    assert fake.builds == ["cpu"] and fake.kinds == [kind]
    native = model.endswith("_native")
    view = NATIVE_BOX if native else (slice(None),) * 3
    seen = fake.inputs[0]
    assert seen.shape == ((64,) * 3 if native else (192,) * 3)
    # to_unit of the whole crop, then the view; fed as (z, y, x) LPS.
    np.testing.assert_allclose(seen, _ref_to_unit(crop)[view], atol=2e-3, rtol=0)
    pooled = np.load(out / "m0.npz")
    assert set(POOLINGS) <= set(pooled.files)
    reference = features.pool_features(
        _fake_map(seen, CHANNELS[kind]),
        mask[view],
        margin=features.dilate(mask > 0, 10.0)[view],
    )
    for key in POOLINGS:
        assert pooled[key].shape == (CHANNELS[kind],)
        np.testing.assert_allclose(pooled[key], reference[key], rtol=1e-4, atol=1e-6, err_msg=key)
    assert not np.allclose(pooled["roi_mean"], pooled["mean"])
    info = json.loads((out / "info.json").read_text())
    assert info["model"] == model
    assert info["checkpoint"] == CHECKPOINT
    assert info["feature_dim"] == CHANNELS[kind]
    assert info["grid"] == grid


@pytest.mark.parametrize(
    ("roi_z", "margin_reaches_view"), [((56, 62), True), ((5, 15), False)]
)  # fmt: skip
def test_extract_native_roi_outside_the_view_falls_back_and_margin_comes_from_the_crop(
    tmp_path, monkeypatch, roi_z, margin_reaches_view
):
    """ROI entirely outside the central 64^3 (z 64..127): roi_mean falls back to the view
    mean. 2..8 mm outside, its + 10 mm margin (dilated on the whole crop) reaches into the
    view; 49+ mm outside, it does not."""
    _patch_fomo(tmp_path, monkeypatch, FakeFomo())
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[slice(*roi_z), 90:100, 90:100] = 1
    _write_task(tmp_path, MR_TASK, {"m0": _mr_crop()}, {"m0": mask})

    _extract(MR_TASK, "fomo25_native")

    pooled = np.load(features.features_dir(MR_TASK, "fomo25_native") / "m0.npz")
    assert np.isfinite(pooled["roi_mean"]).all()
    np.testing.assert_allclose(pooled["roi_mean"], pooled["mean"], rtol=1e-6)
    if margin_reaches_view:
        assert not np.allclose(pooled["roi_margin_mean"], pooled["mean"], rtol=1e-4)
    else:
        np.testing.assert_allclose(pooled["roi_margin_mean"], pooled["mean"], rtol=1e-6)


def test_extract_mr_organ_task_feeds_the_unit_scaled_physical_organ_crop(tmp_path, monkeypatch):
    """Organ task: each (scan, organ) sample's 192^3 crop in MR units (pad 0 outside the
    scan), through to_unit, then the central 64^3; no QC NIfTI read."""
    from tests.test_ctfm_organs import _forbid_qc_crops, _write_organ_layout
    from tests.test_organ_units import _expected_crop

    fake = FakeFomo()
    _patch_fomo(tmp_path, monkeypatch, fake)
    _forbid_qc_crops(monkeypatch)
    z, y, x = np.indices((40, 40, 40), dtype=np.float32)
    image = 0.01 + 4.0 * z + 2.0 * y + x  # scan minimum 0.01, just above the pad (0)
    mask = np.zeros((40, 40, 40), np.uint8)
    mask[10:22, 10:22, 10:22] = 3
    mask[0:12, 28:40, 28:40] = 5
    image[mask == 5] += 300.0
    root = tmp_path / "processed" / MR_ORGANS
    cases = _write_organ_layout(root, "MR", {"s0001": (image, mask, {"liver": 3, "spleen": 5})})

    _extract(MR_ORGANS, "fomo25_native")

    expected = {}
    for case, label_id in (("s0001__liver", 3), ("s0001__spleen", 5)):
        crop = _expected_crop(image, mask, label_id, 0.0)[0]
        expected[case] = _ref_to_unit(crop)[NATIVE_BOX]
    assert len(fake.inputs) == len(cases) == 2
    hits = [
        c
        for seen in fake.inputs
        for c, e in expected.items()
        if np.allclose(seen, e, atol=2e-3, rtol=0)
    ]
    assert sorted(hits) == cases
    out = features.features_dir(MR_ORGANS, "fomo25_native")
    for case in cases:
        pooled = np.load(out / f"{case}.npz")
        assert set(pooled.files) == {*POOLINGS, "roi_inside"}
        assert pooled["mean"].shape == (512,)
    assert json.loads((out / "info.json").read_text())["grid"] == [4, 4, 4]


@pytest.mark.parametrize("task", [CT_TASK, PET_TASK, CT_ORGANS])
def test_extract_refuses_non_mr_tasks_and_writes_nothing(tmp_path, monkeypatch, task):
    """A fully prepared CT / PET task (the fake model would accept it): the CLI exits
    non-zero, builds nothing and creates no feature folder."""
    from typer.testing import CliRunner

    from tests.test_organ_units import _write_physical_layout

    fake = FakeFomo()
    _patch_fomo(tmp_path, monkeypatch, fake)
    if task == CT_ORGANS:
        _write_physical_layout(tmp_path / "processed" / task, task, "CT")
    else:
        mask = np.zeros((192, 192, 192), np.uint8)
        mask[90:100, 90:100, 90:100] = 1
        crop = _ct_crop(0.0) if task == CT_TASK else _mr_crop() / 100.0
        _write_task(tmp_path, task, {"c0": crop}, {"c0": mask})

    result = CliRunner().invoke(
        features.app, ["extract", task, "--model", "fomo25_native", "--device", "cpu"]
    )

    assert result.exit_code != 0
    assert "MR" in f"{result.output} {result.exception}"
    assert fake.builds == [] and fake.inputs == []
    assert not features.features_dir(task, "fomo25_native").exists()


# ---------------------------------------------------------------- probe commands


@pytest.mark.parametrize(("model", "row"), [("fomo25", "H2"), ("fomo25_latent_native", "H23")])
def test_probe_commands_accept_fomo25_models(tmp_path, monkeypatch, model, row):
    from nnfoundation_bench.modeling import cox_probe, predict
    from tests.test_cox_probe import _survival_task

    _survival_task(tmp_path, monkeypatch)
    monkeypatch.setattr(
        features,
        "results_dir",
        lambda t, run, fold: tmp_path / "results" / t / run / f"fold{fold}",
    )
    root = tmp_path / "processed" / "t" / "features"
    shutil.copytree(root / "vit", root / model)

    features.probe("t", model=model, pooling=["roi_mean"])
    cox_probe.probe("t", model=model, pooling=["roi_mean"], column=None)
    features.combine("t", model=model, pooling=["roi_mean"], column=["age"])
    cox_probe.combine("t", model=model, pooling=["roi_mean"], column=["age"])

    out = tmp_path / "results" / "t"
    for run in ("roi_mean_logreg", "roi_mean_cox", "roi_mean_plus_age_logreg",
                "roi_mean_plus_age_cox"):  # fmt: skip
        assert (out / f"{model}_frozen_{run}" / "fold0" / "metrics.json").is_file(), run
    assert cox_probe.cox_run_name(model, "mean") == f"{model}_frozen_mean_cox"
    cox = json.loads((out / f"{model}_frozen_roi_mean_cox/fold0/metrics.json").read_text())
    assert cox["cindex"] > 0.6
    grid = predict.render_block("cindex t").splitlines()
    assert any(line.startswith(f"| {row} | 0.") for line in grid), grid


# ------------------------------------------------------------------ design grids

H_RUNS = {
    f"H{3 * k + i}": f"{m}_frozen_{pool}"
    for k, m in enumerate(ROW_MODELS)
    for i, pool in enumerate(POOLINGS, start=1)
}
DESIGN_ROWS_BEFORE = [
    "F1", "F2", "F3", "F5", "F6", "F7", "T1", "T1-last", "R1", "B1", "B2", "B3", "B4", "B5",
    "B6", "B8", "B9", "B10", "B11", "B12", "B13", "B14", "B15", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12",
    "C13", "C14", "C15", "C16", "C17", "C18", "G1", "G2", "G3", "G4", "G5", "G6", "M2", "M3",
    "M4", "ref-age", "ref-age+site", "ref-age+hpv",
]  # fmt: skip
COX_ROWS_BEFORE = [
    "F1", "F2", "F3", "R1", "B1", "B2", "B3", "B4", "B5", "B6", "B8", "B9", "B10", "B11", "B12", "B13", "B14", "B15", "C1", "C2", "C3",
    "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14", "C15", "C16", "C17",
    "C18", "G1", "G2", "G3", "G4", "G5", "G6", "ref-age", "ref-age+hpv", "ref-site",
]  # fmt: skip


def test_h_rows_are_the_fomo25_runs_in_every_design_and_other_rows_are_unchanged():
    from nnfoundation_bench.modeling.predict import (
        COX_DESIGN_RUNS,
        DESIGN_RUNS,
        FOMO25_ROW_MODELS,
        MULTICLASS_DESIGNS,
        design_ids,
        model_independent,
    )

    assert tuple(FOMO25_ROW_MODELS) == ROW_MODELS
    assert H_RUNS["H11"] == "fomo25_shared_native_frozen_roi_mean"  # sanity of the fixture
    for designs in (DESIGN_RUNS, COX_DESIGN_RUNS, MULTICLASS_DESIGNS):
        assert [k for k in designs if k.startswith("H")] == list(H_RUNS)
    for row, stem in H_RUNS.items():
        for designs in (DESIGN_RUNS, COX_DESIGN_RUNS, MULTICLASS_DESIGNS):
            assert model_independent(designs[row]), row
        assert DESIGN_RUNS[row]("logreg") == f"{stem}_logreg"
        assert DESIGN_RUNS[row]("cox") == f"{stem}_cox"
        assert COX_DESIGN_RUNS[row]("logreg") == f"{stem}_cox"  # kind fixed to cox
        assert MULTICLASS_DESIGNS[row]("logreg") == f"{stem}_logreg"
    assert design_ids()["fomo25_modality_frozen_roi_margin_mean_logreg"] == "H15"
    assert design_ids(kind="cox")["fomo25_native_frozen_mean_cox"] == "H4"
    # Regression: every other row keeps its id and order.
    assert [k for k in DESIGN_RUNS if not k.startswith(("H", "L"))] == DESIGN_ROWS_BEFORE
    assert [k for k in COX_DESIGN_RUNS if not k.startswith(("H", "L"))] == COX_ROWS_BEFORE
    assert [k for k in MULTICLASS_DESIGNS if not k.startswith("H")] == [
        "F1", "F2", "F3", "R1", *(k for k in DESIGN_ROWS_BEFORE if k[0] in "BCG"),
    ]  # fmt: skip


def test_design_within_and_multiclass_blocks_show_h_rows_only_with_results(tmp_path, monkeypatch):
    from nnfoundation_bench.modeling.predict import render_block
    from tests.test_modeling import _patch_dirs, _write_organ_results

    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / MR_TASK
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
    _write_fold_results(tmp_path, MR_TASK, "cnn_frozen_mean_logreg", values, predictions=perfect)
    design = render_block("design").splitlines()
    assert not any(line.startswith("| H") for line in design)

    _write_fold_results(
        tmp_path, MR_TASK, "fomo25_shared_native_frozen_roi_mean_logreg", values,
        predictions=perfect,
    )  # fmt: skip
    design = render_block("design").splitlines()
    assert "| H11 | 0.720 ± 0.016 |" in design
    assert [line.split("|")[1].strip() for line in design if line.startswith("| H")] == ["H11"]
    within = render_block("design-within").splitlines()
    assert "| H11 | 1.000 ± 0.000 |" in within

    _write_organ_results(tmp_path, MR_ORGANS)
    before = render_block(f"multiclass {MR_ORGANS}").splitlines()
    assert not any(line.startswith("| H") for line in before)
    assert any(line.startswith("| F1 |") for line in before)
    _write_fold_results(
        tmp_path, MR_ORGANS, "fomo25_latent_frozen_mean_logreg", [0.5] * 5,
        key="balanced_accuracy",
    )  # fmt: skip
    after = render_block(f"multiclass {MR_ORGANS}").splitlines()
    assert [line for line in after if line.startswith("| H")] == [
        "| H19 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |"
    ]
