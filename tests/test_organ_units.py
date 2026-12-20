"""Organ tasks in physical units (issue #6): 2D slice encoders and radiomics on organ crops.

Organ tasks store z-scored whole scans only; the organ crop in HU / MR units is cut in
memory (``organ_crop_units``) and only pooled features / radiomics values are stored.
No network, no real data: the pretrained 2D networks are replaced by fakes.
"""

import json
import re

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import typer

from nnfoundation_bench.modeling import features, slice_features
from nnfoundation_bench.modeling import radiomics_baseline as rb
from nnfoundation_bench.modeling.features import pool_features

CT_TASK = "totalseg_ct_organs"
MR_TASK = "totalseg_mri_organs"
SIZE = 192
# Physical intensity of each organ region per modality (background, liver, spleen).
VALUES = {"CT": (-800.0, 60.0, 140.0), "MR": (50.0, 300.0, 600.0)}
PADS = {"CT": -1024.0, "MR": 0.0}
LIVER = (slice(10, 22), slice(10, 22), slice(10, 22))  # label 3, centred in the scan
SPLEEN = (slice(0, 12), slice(28, 40), slice(28, 40))  # label 5, at the scan border
ORGAN_LABELS = {"liver": 3, "spleen": 5}


# ----------------------------------------------------------------------------- helpers


def _patch_dirs(tmp_path, monkeypatch):
    """Every data root in tmp_path, for every module that may read it."""
    from nnfoundation_bench.modeling import predict, runs, survival

    for module in (features, rb, predict, survival):
        monkeypatch.setattr(module, "PROCESSED_DATA_DIR", tmp_path / "processed")
    for module in (features, predict, runs):
        monkeypatch.setattr(module, "RESULTS_DIR", tmp_path / "results")
    for module in (features, rb):
        monkeypatch.setattr(module, "INTERIM_DATA_DIR", tmp_path / "interim")
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)


def _physical_scan(modality: str, seed: int, shape=(40, 40, 40)):
    """(image in HU / MR units, label map): liver (3) in the middle, spleen (5) at the
    border, distinct intensities plus noise."""
    rng = np.random.default_rng(seed)
    background, liver, spleen = VALUES[modality]
    image = (background + rng.normal(0, 10, shape)).astype(np.float32)
    mask = np.zeros(shape, np.uint8)
    image[LIVER] = liver + rng.normal(0, 10, image[LIVER].shape)
    image[SPLEEN] = spleen + rng.normal(0, 10, image[SPLEEN].shape)
    mask[LIVER], mask[SPLEEN] = ORGAN_LABELS["liver"], ORGAN_LABELS["spleen"]
    return image, mask


def _write_physical_layout(root, task, modality, n_scans=1, splits=None):
    """Organ-task layout (issue #4 contract) built from known physical-unit scans, z-scored
    with whole-scan mean / std like ``preprocessing._process_scan``.

    Returns (cases, {scan_id: (physical image, label map, mean, std)}).
    """
    from nnfoundation_bench.preprocessing import write_b2nd, zscore

    for name in ("images", "masks"):
        (root / name).mkdir(parents=True)
    pad = PADS[modality]
    scans, scan_rows, organ_rows, label_rows = {}, [], [], []
    for i in range(n_scans):
        scan = f"s{i + 1:04d}"
        image, mask = _physical_scan(modality, seed=i)
        mean, std = float(image.mean()), float(image.std())
        write_b2nd(zscore(image, mean, std)[None], root / "images" / f"{scan}.b2nd")
        write_b2nd(mask[None], root / "masks" / f"{scan}.b2nd")
        scans[scan] = (image, mask, mean, std)
        scan_rows.append({"scan_id": scan, "shape": str(image.shape), "mean": mean,
                          "std": std, "pad_z": (pad - mean) / max(std, 1e-8),
                          "split": "train"})  # fmt: skip
        for label, (organ, label_id) in enumerate(ORGAN_LABELS.items()):
            organ_rows.append({"scan_id": scan, "organ": organ, "label_id": label_id,
                               "voxels": int((mask == label_id).sum()),
                               "overlap_voxels": 0})  # fmt: skip
            label_rows.append({"case_id": f"{scan}__{organ}", "scan_id": scan,
                               "organ": organ, "label": label,
                               "official_split": "train"})  # fmt: skip
    pd.DataFrame(scan_rows).to_csv(root / "scans.csv", index=False)
    pd.DataFrame(organ_rows).to_csv(root / "organs.csv", index=False)
    labels = pd.DataFrame(label_rows).sort_values("case_id")
    labels.to_csv(root / "labels.csv", index=False)
    cases = labels["case_id"].tolist()
    (root / "labels.json").write_text(
        json.dumps(dict(zip(cases, labels["label"].astype(int).tolist(), strict=True)))
    )
    splits = splits or [{"train": cases, "val": [], "test": []}]
    (root / "splits.json").write_text(json.dumps(splits))
    (root / "dataset.json").write_text(
        json.dumps({"layout": "scan", "num_classes": 2, "modality": modality,
                    "pad_value": pad, "classes": {"0": "liver", "1": "spleen"}})
    )  # fmt: skip
    return cases, scans


def _expected_crop(image, mask, label_id, pad, size=SIZE):
    """Independent reference: ``size``^3 window centred on the organ's bounding-box centre
    (``floor(centre - (size - 1) / 2 + 0.5)``), ``pad`` outside the scan."""
    nz = np.nonzero(mask == label_id)
    starts = [
        int(np.floor((nz[a].min() + nz[a].max()) / 2 - (size - 1) / 2 + 0.5)) for a in range(3)
    ]
    crop = np.full((size,) * 3, pad, np.float32)
    organ = np.zeros((size,) * 3, np.uint8)
    src = tuple(
        slice(max(0, s), min(n, s + size)) for s, n in zip(starts, image.shape, strict=True)
    )
    dst = tuple(slice(sl.start - s, sl.stop - s) for sl, s in zip(src, starts, strict=True))
    crop[dst] = image[src]
    organ[dst] = mask[src] == label_id
    inside = float(organ.sum() / (mask == label_id).sum())
    return crop, organ, inside, dst


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    return x.detach().float().cpu().numpy()


class FakeSliceMaps:
    """Stand-in for ``slice_features.slice_feature_map`` (the pretrained 2D network):
    channel 0 = mean of every 8^3 block of the volume it gets, channel 1 = 1, on a 24^3
    grid. Records each volume it is given."""

    def __init__(self):
        self.volumes = []

    def __call__(self, model, volume, planes, device, batch_size=32, to_numpy=True,
                 encoder=None):  # fmt: skip
        import torch

        volume = _to_numpy(volume).astype(np.float32)
        self.volumes.append(volume.copy())
        g = volume.shape[0] // 8
        cells = volume.reshape(g, 8, g, 8, g, 8).mean(axis=(1, 3, 5))
        fmap = np.stack([cells, np.ones_like(cells)]).astype(np.float32)
        return fmap if to_numpy else torch.from_numpy(fmap).to(device)


def _install_fake_slice_encoder(monkeypatch):
    """Replace the pretrained 2D network (builder and slice-wise map) by fakes."""
    builds = []
    fake = FakeSliceMaps()

    def build(name, device):
        builds.append(name)
        return object()

    monkeypatch.setattr(slice_features, "build_slice_encoder", build)
    monkeypatch.setattr(slice_features, "slice_feature_map", fake)
    # In case the implementation imports them into features at module level.
    monkeypatch.setattr(features, "slice_feature_map", fake, raising=False)
    monkeypatch.setattr(features, "build_slice_encoder", build, raising=False)
    return fake, builds


def _expected_pooled(crop, organ_mask, modality, model):
    """Poolings the extract must store for one sample, built from the reference crop."""
    encoder = slice_features.SLICE_ENCODERS[model]
    volume = slice_features.prepare(crop, modality, encoder)
    fmap = FakeSliceMaps()(None, volume, encoder.planes, "cpu")
    return pool_features(fmap, organ_mask, (), l2=True)


def _pooling_keys(task, model):
    return {p for p in features.task_poolings(task, model) if p != features.CONCAT_POOLING}


# ---------------------------------------------------------------- organ_crop_units (AC1)


def _zscored(image, mean, std):
    return ((image - mean) / std).astype(np.float32)


def test_organ_crop_units_maps_the_zscored_scan_back_to_physical_units():
    image, mask = _physical_scan("CT", seed=1)
    mean, std = float(image.mean()), float(image.std())
    image_z = _zscored(image, mean, std)
    crop, organ_mask, inside = features.organ_crop_units(
        image_z, mask, 3, mean=mean, std=std, pad=-1024.0, size=16
    )
    expected, expected_mask, expected_inside, _ = _expected_crop(image, mask, 3, -1024.0, 16)
    assert crop.shape == organ_mask.shape == (16, 16, 16)
    assert crop.dtype == np.float32 and organ_mask.dtype == np.uint8
    np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0)
    np.testing.assert_array_equal(organ_mask, expected_mask)
    assert inside == expected_inside == 1.0
    # Same window and mask as the z-scored organ_crop, intensities mapped back.
    crop_z, mask_z, inside_z = features.organ_crop(image_z, mask, 3, size=16, pad=0.0)
    np.testing.assert_allclose(crop, crop_z * std + mean, atol=1e-3, rtol=0)
    np.testing.assert_array_equal(organ_mask, mask_z)
    assert inside == inside_z
    assert crop[organ_mask > 0].mean() == pytest.approx(image[LIVER].mean(), abs=1e-2)


def test_organ_crop_units_pads_the_scan_border_with_the_physical_pad():
    """Outside the scan the crop holds -1024 HU, not the z-scored pad nor the scan mean."""
    image, mask = _physical_scan("CT", seed=2)
    mean, std = float(image.mean()), float(image.std())
    crop, organ_mask, inside = features.organ_crop_units(
        _zscored(image, mean, std), mask, 5, mean=mean, std=std, pad=-1024.0, size=16
    )
    expected, expected_mask, _, dst = _expected_crop(image, mask, 5, -1024.0, 16)
    outside = np.ones(crop.shape, bool)
    outside[dst] = False
    assert outside.sum() > 0  # the spleen sits at the scan border: the crop pads
    np.testing.assert_allclose(crop[outside], -1024.0, atol=1e-3, rtol=0)
    np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0)
    np.testing.assert_array_equal(organ_mask, expected_mask)
    assert int(organ_mask.sum()) == 12**3 and inside == 1.0


def test_organ_crop_units_mri_pad_is_zero_in_mr_units():
    image, mask = _physical_scan("MR", seed=3)
    mean, std = float(image.mean()), float(image.std())
    assert mean > 50  # a pad of 0 differs from the scan mean and from the z-scored 0
    crop, organ_mask, _ = features.organ_crop_units(
        _zscored(image, mean, std), mask, 5, mean=mean, std=std, pad=0.0, size=16
    )
    expected, _, _, dst = _expected_crop(image, mask, 5, 0.0, 16)
    outside = np.ones(crop.shape, bool)
    outside[dst] = False
    np.testing.assert_allclose(crop[outside], 0.0, atol=1e-3)
    np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0)
    assert crop[organ_mask > 0].mean() == pytest.approx(image[SPLEEN].mean(), abs=1e-2)


def test_organ_crop_units_organ_larger_than_the_crop_reports_the_fraction_inside():
    image = np.full((40, 20, 20), 100.0, np.float32)
    image[:, ::2] = 200.0
    mask = np.zeros(image.shape, np.uint8)
    mask[4:36, 8:12, 8:12] = 2  # 32 voxels along z, crop of 16
    mean, std = float(image.mean()), float(image.std())
    crop, organ_mask, inside = features.organ_crop_units(
        _zscored(image, mean, std), mask, 2, mean=mean, std=std, pad=-1024.0, size=16
    )
    assert inside == pytest.approx(0.5)
    assert int(organ_mask.sum()) == 16 * 16
    expected, _, _, _ = _expected_crop(image, mask, 2, -1024.0, 16)
    np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0)


def test_organ_crop_units_bbox_and_default_size():
    from scipy.ndimage import find_objects

    image, mask = _physical_scan("CT", seed=4)
    mean, std = float(image.mean()), float(image.std())
    image_z = _zscored(image, mean, std)
    crop, organ_mask, inside = features.organ_crop_units(
        image_z, mask, 3, mean=mean, std=std, pad=-1024.0
    )
    assert crop.shape == organ_mask.shape == (SIZE,) * 3 and inside == 1.0
    with_box = features.organ_crop_units(
        image_z, mask, 3, mean=mean, std=std, pad=-1024.0, bbox=find_objects(mask)[2]
    )
    np.testing.assert_array_equal(with_box[0], crop)
    np.testing.assert_array_equal(with_box[1], organ_mask)
    assert with_box[2] == inside
    expected, _, _, _ = _expected_crop(image, mask, 3, -1024.0)
    np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0)


def test_organ_crop_units_absent_organ_raises():
    image, mask = _physical_scan("CT", seed=5)
    with pytest.raises(ValueError):
        features.organ_crop_units(image, mask, 9, mean=0.0, std=1.0, pad=-1024.0, size=8)


# ------------------------------------------------------------------ _organ_cases(units)


@pytest.mark.parametrize(("task", "modality"), [(CT_TASK, "CT"), (MR_TASK, "MR")])
def test_organ_cases_in_units_yield_physical_crops_padded_with_the_task_pad(
    tmp_path, monkeypatch, task, modality
):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / task
    cases, scans = _write_physical_layout(root, task, modality, n_scans=2)
    wanted = [c for c in cases if c != "s0001__liver"]  # a subset: only those come out
    out = {case: rest for case, *rest in features._organ_cases(root, wanted, units=True)}
    assert sorted(out) == sorted(wanted)
    pad = PADS[modality]
    for case, (crop, organ_mask, extra) in out.items():
        scan, organ = case.split("__")
        image, mask, _, _ = scans[scan]
        expected, expected_mask, inside, _ = _expected_crop(image, mask, ORGAN_LABELS[organ], pad)
        assert crop.shape == (SIZE,) * 3  # no channel axis in units
        np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0)
        np.testing.assert_array_equal(organ_mask, expected_mask)
        assert float(extra["roi_inside"]) == pytest.approx(inside) == 1.0
        assert crop[0, 0, 0] == pytest.approx(pad, abs=1e-3)  # outside every 40^3 scan


def test_organ_cases_default_is_still_zscored_with_a_channel_axis(tmp_path, monkeypatch):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    cases, scans = _write_physical_layout(root, CT_TASK, "CT")
    image, mask, mean, std = scans["s0001"]
    pad_z = (-1024.0 - mean) / std
    for case, crop, organ_mask, extra in features._organ_cases(root, cases):
        organ = case.split("__")[1]
        expected, expected_mask, _, _ = _expected_crop(
            _zscored(image, mean, std), mask, ORGAN_LABELS[organ], pad_z
        )
        assert crop.shape == (1, SIZE, SIZE, SIZE)
        np.testing.assert_allclose(crop[0], expected, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(organ_mask, expected_mask)
        assert set(extra) == {"roi_inside"}


# ------------------------------------------------------- _slice_map refactor (regression)


def _write_qc_crop(tmp_path, task, case, volume):
    folder = tmp_path / "interim" / task / "images"
    folder.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(volume)
    image.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(image, str(folder / f"{case}.nii.gz"))


@pytest.mark.parametrize(
    ("task", "model"),
    [("kits_liver", "dinov2"), ("kits_liver", "curia2_3p"), ("mrnet_acl_sagittal", "dinov2")],
)
def test_slice_map_of_a_qc_crop_equals_slice_map_array_and_the_old_pipeline(
    tmp_path, monkeypatch, task, model
):
    """``_slice_map`` (QC crop NIfTI) is a thin wrapper of ``_slice_map_array``: same map
    as before the refactor (``prepare`` + ``slice_feature_map``)."""
    from nnfoundation_bench.datasets import get_task
    from tests.test_slice_features import PatchMeanModel

    _patch_dirs(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    volume = rng.normal(0, 200, (16, 16, 16)).astype(np.float32)
    volume[4:8, 6:10, 9:13] += 300.0
    _write_qc_crop(tmp_path, task, "c01", volume)
    encoder = slice_features.SLICE_ENCODERS[model]
    net = PatchMeanModel(14 if encoder.size == slice_features.SLICE_SIZE else 16)
    modality = get_task(task).modality

    wrapped = _to_numpy(features._slice_map(task, "c01", net, encoder, "cpu", (16, 16, 16)))
    direct = _to_numpy(features._slice_map_array(volume, modality, net, encoder, "cpu"))
    reference = slice_features.slice_feature_map(
        net,
        slice_features.prepare(volume, modality, encoder),
        encoder.planes,
        "cpu",
        encoder=encoder,
    )
    assert wrapped.shape == direct.shape == reference.shape
    np.testing.assert_allclose(wrapped, reference, atol=1e-5)
    np.testing.assert_allclose(direct, reference, atol=1e-5)


def test_slice_map_still_refuses_a_qc_crop_off_the_mask_grid(tmp_path, monkeypatch):
    from tests.test_slice_features import PatchMeanModel

    _patch_dirs(tmp_path, monkeypatch)
    _write_qc_crop(tmp_path, "kits_liver", "c01", np.zeros((16, 16, 16), np.float32))
    encoder = slice_features.SLICE_ENCODERS["dinov2"]
    with pytest.raises(ValueError, match="c01"):
        features._slice_map("kits_liver", "c01", PatchMeanModel(), encoder, "cpu", (8, 16, 16))


# ------------------------------------------------- slice-encoder extract (AC2, AC3)


@pytest.mark.parametrize(
    ("task", "modality", "model"),
    [(CT_TASK, "CT", "dinov2"), (CT_TASK, "CT", "curia"), (MR_TASK, "MR", "curia2_3p")],
)
def test_slice_encoder_extract_on_organ_task_pools_the_physical_unit_crop(
    tmp_path, monkeypatch, task, modality, model
):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / task
    cases, scans = _write_physical_layout(root, task, modality)
    fake, builds = _install_fake_slice_encoder(monkeypatch)
    features.extract(task, model=model, device="cpu", save_maps=False, overwrite=False)

    out = root / "features" / model
    assert sorted(p.name for p in out.glob("*.npz")) == [f"{c}.npz" for c in cases]
    assert not list(out.glob(".partial*"))
    assert builds == [model] and len(fake.volumes) == len(cases)
    encoder = slice_features.SLICE_ENCODERS[model]
    image, mask, _, _ = scans["s0001"]
    expected_inputs = {}
    for case in cases:
        organ = case.split("__")[1]
        crop, organ_mask, inside, _ = _expected_crop(
            image, mask, ORGAN_LABELS[organ], PADS[modality]
        )
        expected_inputs[case] = slice_features.prepare(crop, modality, encoder)
        pooled = np.load(out / f"{case}.npz")
        assert set(pooled.files) == _pooling_keys(task, model) | {"roi_inside"}
        assert float(pooled["roi_inside"]) == pytest.approx(inside) == 1.0
        expected = _expected_pooled(crop, organ_mask, modality, model)
        for key in _pooling_keys(task, model):
            np.testing.assert_allclose(pooled[key], expected[key], rtol=1e-4, atol=1e-4)
    # The 2D encoder saw each organ crop in physical units (through ``prepare``).
    for seen in fake.volumes:
        matches = [
            c
            for c, ref in expected_inputs.items()
            if np.allclose(seen, ref, atol=1e-3 if encoder.inputs == "zscore" else 1e-5)
        ]
        assert len(matches) == 1


def test_slice_encoder_extract_on_organ_task_sees_hu_not_zscores(tmp_path, monkeypatch):
    """Curia's inputs are the raw crop: the organ holds its HU and the pad is -1024 HU."""
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    _write_physical_layout(root, CT_TASK, "CT")
    fake, _ = _install_fake_slice_encoder(monkeypatch)
    features.extract(CT_TASK, model="curia", device="cpu", save_maps=False, overwrite=False)
    centres = sorted(round(float(v[94:98, 94:98, 94:98].mean()), -1) for v in fake.volumes)
    assert centres == [60.0, 140.0]  # liver and spleen at the crop centre, in HU
    for volume in fake.volumes:
        assert volume[0, 0, 0] == pytest.approx(-1024.0, abs=1e-3)  # outside the scan
        assert volume.min() == pytest.approx(-1024.0, abs=1e-3)


def test_slice_encoder_extract_reruns_skip_finished_samples_and_overwrite_recomputes(
    tmp_path, monkeypatch
):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    cases, _ = _write_physical_layout(root, CT_TASK, "CT", n_scans=2)
    fake, builds = _install_fake_slice_encoder(monkeypatch)
    out = root / "features" / "dinov2"
    features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False, overwrite=False)
    assert len(fake.volumes) == 4
    first = {c: np.load(out / f"{c}.npz")["roi_mean"].copy() for c in cases}
    stamps = {c: (out / f"{c}.npz").stat().st_mtime_ns for c in cases}

    # Everything done: nothing to compute, the encoder is not even built.
    features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False, overwrite=False)
    assert len(fake.volumes) == 4 and builds == ["dinov2"]
    assert {c: (out / f"{c}.npz").stat().st_mtime_ns for c in cases} == stamps

    # One sample missing: only that one is recomputed.
    (out / "s0002__spleen.npz").unlink()
    features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False, overwrite=False)
    assert len(fake.volumes) == 5
    assert (out / "s0002__spleen.npz").exists()
    for c in cases:
        if c != "s0002__spleen":
            assert (out / f"{c}.npz").stat().st_mtime_ns == stamps[c]
    np.testing.assert_allclose(np.load(out / "s0002__spleen.npz")["roi_mean"],
                               first["s0002__spleen"], rtol=1e-6)  # fmt: skip

    # A sample lacking a pooling (e.g. written before the _l2 ones) is recomputed.
    pooled = dict(np.load(out / "s0001__liver.npz"))
    del pooled["roi_mean_l2"]
    np.savez(out / "s0001__liver.npz", **pooled)
    features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False, overwrite=False)
    assert len(fake.volumes) == 6
    assert "roi_mean_l2" in np.load(out / "s0001__liver.npz").files

    # overwrite: every sample again.
    features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False, overwrite=True)
    assert len(fake.volumes) == 10
    for c in cases:
        np.testing.assert_allclose(np.load(out / f"{c}.npz")["roi_mean"], first[c], rtol=1e-6)
    assert sorted(p.name for p in out.iterdir() if p.name.startswith(".partial")) == []
    assert sorted(p.stem for p in out.glob("*.npz")) == cases


def test_slice_encoder_extract_on_a_binary_task_still_reads_the_qc_crop(tmp_path, monkeypatch):
    """Non-organ tasks are unchanged: the 2D encoder gets ``prepare(QC crop)`` and the
    poolings use the processed ROI mask."""
    from nnfoundation_bench.preprocessing import write_b2nd

    _patch_dirs(tmp_path, monkeypatch)
    task, case = "kits_liver", "case_00001"
    root = tmp_path / "processed" / task
    (root / "masks").mkdir(parents=True)
    z, y, x = np.indices((SIZE,) * 3, dtype=np.float32)
    qc = (z - 0.5 * y + 0.25 * x - 100.0).astype(np.float32)  # HU ramp, compresses well
    mask = np.zeros((SIZE,) * 3, np.uint8)
    mask[80:112, 80:112, 80:112] = 1
    qc[mask > 0] += 100.0
    write_b2nd(mask[None], root / "masks" / f"{case}.b2nd")
    _write_qc_crop(tmp_path, task, case, qc)
    (root / "labels.json").write_text(json.dumps({case: 1}))
    fake, _ = _install_fake_slice_encoder(monkeypatch)
    features.extract(task, model="dinov2", device="cpu", save_maps=False, overwrite=False)
    assert len(fake.volumes) == 1
    expected_input = slice_features.prepare(qc, "CT", slice_features.SLICE_ENCODERS["dinov2"])
    np.testing.assert_allclose(fake.volumes[0], expected_input, atol=1e-6)
    pooled = np.load(root / "features" / "dinov2" / f"{case}.npz")
    expected = pool_features(FakeSliceMaps()(None, expected_input, ("axial",), "cpu"), mask,
                             (), l2=True)  # fmt: skip
    assert set(pooled.files) == _pooling_keys(task, "dinov2")
    for key in _pooling_keys(task, "dinov2"):
        np.testing.assert_allclose(pooled[key], expected[key], rtol=1e-5, atol=1e-6)


# ------------------------------------------------------- features probe (AC4, end to end)


def _scan_splits(n_scans):
    scans = [f"s{i + 1:04d}" for i in range(n_scans)]

    def cases_of(ids):
        return sorted(f"{s}__{o}" for s in ids for o in ORGAN_LABELS)

    return [{"train": cases_of(scans[:4]), "val": cases_of(scans[4:6]),
             "test": cases_of(scans[6:])}]  # fmt: skip


def test_slice_encoder_extract_then_probe_writes_multiclass_results(tmp_path, monkeypatch):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    splits = _scan_splits(8)
    _write_physical_layout(root, CT_TASK, "CT", n_scans=8, splits=splits)
    _install_fake_slice_encoder(monkeypatch)
    features.extract(CT_TASK, model="curia", device="cpu", save_maps=False, overwrite=False)
    features.probe(CT_TASK, model="curia", pooling=None)

    test_cases = splits[0]["test"]
    for pool in _pooling_keys(CT_TASK, "curia"):
        out = tmp_path / "results" / CT_TASK / f"curia_frozen_{pool}_logreg" / "fold0"
        metrics = json.loads((out / "metrics.json").read_text())
        assert metrics["run"] == f"curia_frozen_{pool}_logreg"
        assert {"balanced_accuracy", "accuracy", "auroc_macro"} <= set(metrics)
        assert metrics["n"] == len(test_cases) == 4
        pred = pd.read_csv(out / "predictions.csv", dtype={"case_id": str, "scan_id": str})
        assert list(pred.columns) == ["case_id", "scan_id", "organ", "label", "pred", "p_pred"]
        assert sorted(pred["case_id"]) == test_cases
        probs = np.load(out / "probs.npz")
        assert probs["probs"].shape == (4, 2)
    roi = json.loads(
        (
            tmp_path / "results" / CT_TASK / "curia_frozen_roi_mean_logreg/fold0/metrics.json"
        ).read_text()
    )
    assert roi["balanced_accuracy"] == 1.0  # 60 vs 140 HU in the organ


def test_features_probe_on_organ_task_with_a_slice_encoder(tmp_path, monkeypatch):
    """Pre-extracted slice-encoder features (every pooling incl. _l2) probe like cnn/vit."""
    _patch_dirs(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    root = tmp_path / "processed" / CT_TASK
    organs = ("aorta", "heart", "liver")
    rows = [{"case_id": f"s{i:04d}__{o}", "scan_id": f"s{i:04d}", "organ": o, "label": k}
            for i in range(24) for k, o in enumerate(organs)]  # fmt: skip
    table = pd.DataFrame(rows).sort_values("case_id")
    root.mkdir(parents=True)
    table.to_csv(root / "labels.csv", index=False)
    cases = table["case_id"].tolist()
    (root / "labels.json").write_text(
        json.dumps(dict(zip(cases, table["label"].astype(int).tolist(), strict=True)))
    )
    scan_of = dict(zip(table["case_id"], table["scan_id"], strict=True))
    split = {
        name: [c for c in cases if lo <= int(scan_of[c][1:]) < hi]
        for name, lo, hi in (("train", 0, 12), ("val", 12, 16), ("test", 16, 24))
    }
    (root / "splits.json").write_text(json.dumps([split]))  # fmt: skip
    folder = root / "features" / "dinov2_3p"
    folder.mkdir(parents=True)
    keys = _pooling_keys(CT_TASK, "dinov2_3p")
    for case, label in zip(cases, table["label"], strict=True):
        vecs = {}
        for key in keys:
            vec = rng.normal(size=5) * 0.3
            vec[label] += 4.0
            vecs[key] = vec.astype(np.float32)
        np.savez(folder / f"{case}.npz", roi_inside=np.float32(1.0), **vecs)
    features.probe(CT_TASK, model="dinov2_3p", pooling=None)
    for key in keys:
        out = tmp_path / "results" / CT_TASK / f"dinov2_3p_frozen_{key}_logreg" / "fold0"
        metrics = json.loads((out / "metrics.json").read_text())
        assert metrics["balanced_accuracy"] == 1.0 and metrics["n"] == 24
        assert (out / "predictions.csv").exists()
        assert np.load(out / "probs.npz")["probs"].shape == (24, 3)


# ----------------------------------------------------------- radiomics arrays (AC5)


def _sphere_arrays(radius=6, shape=(32, 32, 32)):
    z, y, x = np.mgrid[: shape[0], : shape[1], : shape[2]]
    centre = [s // 2 for s in shape]
    inside = ((z - centre[0]) ** 2 + (y - centre[1]) ** 2 + (x - centre[2]) ** 2) <= radius**2
    rng = np.random.default_rng(0)
    image = (inside * 40 + rng.normal(0, 5, inside.shape)).astype(np.float32)
    return image, inside.astype(np.uint8)


def test_extract_arrays_equals_extract_case_on_the_same_volume(tmp_path):
    image, mask = _sphere_arrays()
    for array, name in ((image, "img.nii.gz"), (mask, "mask.nii.gz")):
        itk = sitk.GetImageFromArray(array)
        itk.SetSpacing((1.0, 1.0, 1.0))
        sitk.WriteImage(itk, str(tmp_path / name))
    settings, types = rb.extractor_settings("CT"), rb.FEATURE_SETS["original"]
    from_files = rb.extract_case(tmp_path / "img.nii.gz", tmp_path / "mask.nii.gz", settings,
                                 types)  # fmt: skip
    from_arrays = rb.extract_arrays(image, mask, settings, types)
    assert len(from_arrays) == 107
    assert sorted(from_arrays) == sorted(from_files)
    for key, value in from_files.items():
        assert from_arrays[key] == pytest.approx(value, rel=1e-6, abs=1e-9), key
    assert from_arrays["original_shape_VoxelVolume"] == pytest.approx(mask.sum())


def test_extract_arrays_empty_mask_gives_no_features():
    image, _ = _sphere_arrays()
    settings = rb.extractor_settings("CT")
    assert rb.extract_arrays(image, np.zeros(image.shape, np.uint8), settings,
                             rb.FEATURE_SETS["original"]) == {}  # fmt: skip


def test_extract_arrays_uses_the_given_spacing():
    image, mask = _sphere_arrays()
    settings, types = rb.extractor_settings("CT"), rb.FEATURE_SETS["original"]
    one = rb.extract_arrays(image, mask, settings, types)
    two = rb.extract_arrays(image, mask, settings, types, spacing=(2.0, 2.0, 2.0))
    assert one["original_shape_VoxelVolume"] == pytest.approx(mask.sum())
    assert two["original_shape_VoxelVolume"] == pytest.approx(8 * mask.sum())
    assert two["original_firstorder_Mean"] == pytest.approx(one["original_firstorder_Mean"])


# ------------------------------------------------------------ radiomics extract (AC5)


def _radiomics_dir(tmp_path, task):
    return tmp_path / "processed" / task / "radiomics" / "original"


@pytest.mark.parametrize(("task", "modality"), [(CT_TASK, "CT"), (MR_TASK, "MR")])
def test_radiomics_extract_on_organ_task_writes_one_json_per_sample_in_physical_units(
    tmp_path, monkeypatch, task, modality
):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / task
    cases, scans = _write_physical_layout(root, task, modality, n_scans=2)
    rb.extract(task, features="original", jobs=2, overwrite=False)

    out = _radiomics_dir(tmp_path, task)
    assert sorted(p.name for p in out.glob("*.json") if p.name != "info.json") == [
        f"{c}.json" for c in cases
    ]
    assert not list(out.glob(".partial*"))
    for case in cases:
        scan, organ = case.split("__")
        image, mask, _, _ = scans[scan]
        region = mask == ORGAN_LABELS[organ]
        feats = json.loads((out / f"{case}.json").read_text())
        assert len(feats) == 107
        assert all(k.startswith("original_") for k in feats)
        # 1 mm voxels: the organ's voxel count; intensities in HU / MR units.
        assert feats["original_shape_VoxelVolume"] == pytest.approx(region.sum())
        assert feats["original_firstorder_Mean"] == pytest.approx(image[region].mean(), abs=0.05)
        assert feats["original_firstorder_Maximum"] == pytest.approx(image[region].max(), abs=0.05)
    info = json.loads((out / "info.json").read_text())
    assert info["source"] == "organ crops in memory (physical units)"
    assert info["failed"] == []
    assert info["modality"] == modality
    assert info["settings"] == rb.extractor_settings(modality)
    assert info["image_types"] == rb.FEATURE_SETS["original"]


def test_radiomics_extract_on_organ_task_matches_extract_arrays_on_the_reference_crop(
    tmp_path, monkeypatch
):
    """The values come from the organ mask of the 192^3 physical-unit crop at 1 mm."""
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    _, scans = _write_physical_layout(root, CT_TASK, "CT")
    rb.extract(CT_TASK, features="original", jobs=1, overwrite=False)
    image, mask, _, _ = scans["s0001"]
    crop, organ_mask, _, _ = _expected_crop(image, mask, ORGAN_LABELS["spleen"], -1024.0)
    expected = rb.extract_arrays(
        crop, organ_mask, rb.extractor_settings("CT"), rb.FEATURE_SETS["original"]
    )
    got = json.loads((_radiomics_dir(tmp_path, CT_TASK) / "s0001__spleen.json").read_text())
    assert sorted(got) == sorted(expected)
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, rel=1e-4, abs=1e-4), key


def _counting_fake(tmp_path, value=1.0):
    """extract_arrays stand-in that leaves one marker file per call (works across forked
    workers) and returns a single fake feature."""
    calls = tmp_path / "calls"
    calls.mkdir(exist_ok=True)

    def fake(image, mask, settings, image_types, spacing=(1.0, 1.0, 1.0)):
        import os
        import uuid

        (calls / f"{os.getpid()}_{uuid.uuid4().hex}").write_text(
            str(float(image[mask > 0].mean()))
        )
        return {"original_firstorder_Mean": float(image[mask > 0].mean()), "fake": value}

    return fake, calls


def test_radiomics_extract_on_organ_task_skips_finished_samples_and_overwrite_recomputes(
    tmp_path, monkeypatch
):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    cases, _ = _write_physical_layout(root, CT_TASK, "CT", n_scans=2)
    out = _radiomics_dir(tmp_path, CT_TASK)
    fake, calls = _counting_fake(tmp_path, value=1.0)
    monkeypatch.setattr(rb, "extract_arrays", fake)
    rb.extract(CT_TASK, features="original", jobs=2, overwrite=False)
    assert len(list(calls.iterdir())) == 4
    assert all(json.loads((out / f"{c}.json").read_text())["fake"] == 1.0 for c in cases)
    stamps = {c: (out / f"{c}.json").stat().st_mtime_ns for c in cases}

    # Nothing to do (empty todo): no extraction, files untouched, no failure.
    rb.extract(CT_TASK, features="original", jobs=2, overwrite=False)
    assert len(list(calls.iterdir())) == 4
    assert {c: (out / f"{c}.json").stat().st_mtime_ns for c in cases} == stamps

    # One sample missing: only that one.
    (out / "s0001__spleen.json").unlink()
    rb.extract(CT_TASK, features="original", jobs=2, overwrite=False)
    assert len(list(calls.iterdir())) == 5
    assert (out / "s0001__spleen.json").exists()
    for c in cases:
        if c != "s0001__spleen":
            assert (out / f"{c}.json").stat().st_mtime_ns == stamps[c]

    # overwrite: every sample again, with the new values.
    fake2, _ = _counting_fake(tmp_path, value=2.0)
    monkeypatch.setattr(rb, "extract_arrays", fake2)
    rb.extract(CT_TASK, features="original", jobs=2, overwrite=True)
    assert len(list(calls.iterdir())) == 9
    assert all(json.loads((out / f"{c}.json").read_text())["fake"] == 2.0 for c in cases)
    assert not list(out.glob(".partial*"))
    assert json.loads((out / "info.json").read_text())["failed"] == []


def test_radiomics_extract_on_organ_task_logs_and_lists_a_failing_sample(tmp_path, monkeypatch):
    from loguru import logger

    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    cases, _ = _write_physical_layout(root, CT_TASK, "CT", n_scans=2)

    def flaky(image, mask, settings, image_types, spacing=(1.0, 1.0, 1.0)):
        mean = float(image[mask > 0].mean())
        if mean > 100:  # the spleens (140 HU)
            raise RuntimeError("pyradiomics exploded")
        return {"original_firstorder_Mean": mean}

    monkeypatch.setattr(rb, "extract_arrays", flaky)
    messages = []
    sink = logger.add(lambda m: messages.append(str(m)), level="ERROR")
    try:
        rb.extract(CT_TASK, features="original", jobs=2, overwrite=False)
    finally:
        logger.remove(sink)
    out = _radiomics_dir(tmp_path, CT_TASK)
    written = sorted(p.stem for p in out.glob("*.json") if p.name != "info.json")
    assert written == ["s0001__liver", "s0002__liver"]
    assert not list(out.glob(".partial*"))
    failed = json.loads((out / "info.json").read_text())["failed"]
    assert len(failed) == 2
    for case in ("s0001__spleen", "s0002__spleen"):
        assert sum(case in f for f in failed) == 1
        assert any(case in m and "pyradiomics exploded" in m for m in messages), messages
    assert not any("liver" in f for f in failed)

    # The failed samples are NaN in the matrix (imputed by the probe).
    x, names = rb.load_features(CT_TASK, "original", cases)
    assert names == ["original_firstorder_Mean"]
    spleen_rows = [i for i, c in enumerate(cases) if c.endswith("spleen")]
    assert np.isnan(x[spleen_rows]).all() and not np.isnan(np.delete(x, spleen_rows, 0)).any()


def test_radiomics_extract_on_binary_task_still_reads_the_qc_crops(tmp_path, monkeypatch):
    """Non-organ tasks are unchanged: features from the QC crop NIfTI and its ROI."""
    _patch_dirs(tmp_path, monkeypatch)
    task = "kits_liver"
    image, mask = _sphere_arrays()
    root = tmp_path / "processed" / task
    root.mkdir(parents=True)
    (root / "labels.json").write_text(json.dumps({"a": 0, "b": 1}))
    (root / "splits.json").write_text(json.dumps([{"train": ["a", "b"], "val": [], "test": []}]))
    for case, offset in (("a", 0.0), ("b", 100.0)):
        _write_qc_crop(tmp_path, task, case, image + offset)
        folder = tmp_path / "interim" / task / "masks"
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(sitk.GetImageFromArray(mask), str(folder / f"{case}.nii.gz"))
    rb.extract(task, features="original", jobs=1, overwrite=False)
    out = _radiomics_dir(tmp_path, task)
    a = json.loads((out / "a.json").read_text())
    b = json.loads((out / "b.json").read_text())
    assert len(a) == 107
    assert b["original_firstorder_Mean"] == pytest.approx(a["original_firstorder_Mean"] + 100)
    info = json.loads((out / "info.json").read_text())
    assert info["source"] == "QC crops in data/interim/<task> (1 mm, physical units)"


# -------------------------------------------------------------- radiomics probe (AC6)


def _radiomics_probe_fixture(tmp_path, monkeypatch, task=CT_TASK, missing=()):
    """3 organ classes over 24 scans; radiomics JSONs with 4 informative features, an
    exact monotonic copy of the first and a constant one. ``missing`` cases get no JSON
    (failed extraction)."""
    _patch_dirs(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    root = tmp_path / "processed" / task
    root.mkdir(parents=True)
    organs = ("aorta", "heart", "liver")
    rows = [{"case_id": f"s{i:04d}__{o}", "scan_id": f"s{i:04d}", "organ": o, "label": k,
             "official_split": "train"}
            for i in range(24) for k, o in enumerate(organs)]  # fmt: skip
    table = pd.DataFrame(rows).sort_values("case_id")
    table.to_csv(root / "labels.csv", index=False)
    cases = table["case_id"].tolist()
    (root / "labels.json").write_text(
        json.dumps(dict(zip(cases, table["label"].astype(int).tolist(), strict=True)))
    )
    scan_of = dict(zip(table["case_id"], table["scan_id"], strict=True))
    split = {
        name: [c for c in cases if lo <= int(scan_of[c][1:]) < hi]
        for name, lo, hi in (("train", 0, 12), ("val", 12, 16), ("test", 16, 24))
    }
    (root / "splits.json").write_text(json.dumps([split]))  # fmt: skip
    (root / "dataset.json").write_text(json.dumps({"layout": "scan", "num_classes": 3}))
    out = _radiomics_dir(tmp_path, task)
    out.mkdir(parents=True)
    for case, label in zip(cases, table["label"], strict=True):
        if case in missing:
            continue
        vec = rng.normal(size=4) * 0.3
        vec[label] += 4.0
        feats = {f"original_f{j}": float(v) for j, v in enumerate(vec)}
        feats["original_f0_exp"] = float(np.exp(vec[0]))
        feats["original_const"] = 3.0
        (out / f"{case}.json").write_text(json.dumps(feats))
    return cases, split


def test_radiomics_probe_on_organ_task_fits_the_multinomial_logreg(tmp_path, monkeypatch):
    _cases, split = _radiomics_probe_fixture(tmp_path, monkeypatch)
    rb.probe(CT_TASK, features="original", corr_threshold=None, classifier=None)
    out = tmp_path / "results" / CT_TASK / "radiomics_original_logreg" / "fold0"
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["run"] == "radiomics_original_logreg"
    assert metrics["balanced_accuracy"] == 1.0 and metrics["n"] == 24
    assert metrics["n_classes"] == 3 and metrics["num_features"] == 6
    pred = pd.read_csv(out / "predictions.csv", dtype={"case_id": str, "scan_id": str})
    assert list(pred.columns) == ["case_id", "scan_id", "organ", "label", "pred", "p_pred"]
    assert sorted(pred["case_id"]) == split["test"]
    assert np.load(out / "probs.npz")["probs"].shape == (24, 3)


def test_radiomics_probe_on_organ_task_explicit_logreg_same_run(tmp_path, monkeypatch):
    _radiomics_probe_fixture(tmp_path, monkeypatch)
    rb.probe(CT_TASK, features="original", corr_threshold=None, classifier="logreg")
    runs = sorted(p.name for p in (tmp_path / "results" / CT_TASK).iterdir())
    assert runs == ["radiomics_original_logreg"]


def test_radiomics_probe_on_organ_task_with_correlation_filter(tmp_path, monkeypatch):
    _radiomics_probe_fixture(tmp_path, monkeypatch)
    rb.probe(CT_TASK, features="original", corr_threshold=0.9, classifier=None)
    out = tmp_path / "results" / CT_TASK / "radiomics_original_corr0.9_logreg" / "fold0"
    metrics = json.loads((out / "metrics.json").read_text())
    # The exp copy of f0 and the constant are dropped on train.
    assert metrics["num_features"] == 4
    assert metrics["balanced_accuracy"] == 1.0
    assert (out / "probs.npz").exists() and (out / "predictions.csv").exists()


def test_radiomics_probe_on_organ_task_refuses_the_elastic_net(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    _radiomics_probe_fixture(tmp_path, monkeypatch)
    result = CliRunner().invoke(rb.app, ["probe", CT_TASK, "--classifier", "enet"])
    assert result.exit_code != 0, result.output
    message = f"{result.output} {result.exception}"
    assert not isinstance(result.exception, (FileNotFoundError, KeyError)), message
    assert re.search(r"enet|elastic|organ|multi-?class", message, re.IGNORECASE), message
    assert list((tmp_path / "results").glob("**/metrics.json")) == []


def test_radiomics_probe_on_organ_task_refuses_cox(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    _radiomics_probe_fixture(tmp_path, monkeypatch)
    result = CliRunner().invoke(rb.app, ["probe", CT_TASK, "--classifier", "cox"])
    assert result.exit_code != 0, result.output
    assert list((tmp_path / "results").glob("**/metrics.json")) == []


def test_radiomics_probe_on_organ_task_imputes_a_failed_sample(tmp_path, monkeypatch):
    _cases, split = _radiomics_probe_fixture(
        tmp_path, monkeypatch, missing=("s0003__heart", "s0020__liver")
    )
    rb.probe(CT_TASK, features="original", corr_threshold=None, classifier=None)
    out = tmp_path / "results" / CT_TASK / "radiomics_original_logreg" / "fold0"
    pred = pd.read_csv(out / "predictions.csv")
    assert "s0020__liver" in set(pred["case_id"])  # kept, with imputed features
    assert len(pred) == len(split["test"]) == 24
    assert np.isfinite(np.load(out / "probs.npz")["probs"]).all()


def test_radiomics_cli_runs_on_organ_tasks(tmp_path, monkeypatch):
    """The organ-task guard no longer blocks radiomics (extract and probe)."""
    from typer.testing import CliRunner

    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / MR_TASK
    _write_physical_layout(root, MR_TASK, "MR")
    fake, _ = _counting_fake(tmp_path)
    monkeypatch.setattr(rb, "extract_arrays", fake)
    result = CliRunner().invoke(rb.app, ["extract", MR_TASK, "--jobs", "1"])
    assert result.exit_code == 0, f"{result.output} {result.exception}"
    out = _radiomics_dir(tmp_path, MR_TASK)
    assert sorted(p.stem for p in out.glob("*.json") if p.name != "info.json") == [
        "s0001__liver",
        "s0001__spleen",
    ]


def test_sharded_extract_covers_every_sample_once_and_keeps_each_scan_in_one_shard(
    tmp_path, monkeypatch
):
    """``--shard k/n`` processes together extract each sample exactly once, split by scan."""
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    cases, _ = _write_physical_layout(root, CT_TASK, "CT", n_scans=3)
    fake, _ = _install_fake_slice_encoder(monkeypatch)
    out = root / "features" / "dinov2"
    seen = {}
    for k in (1, 2):
        before = {p.stem for p in out.glob("*.npz")} if out.exists() else set()
        features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False,
                         overwrite=False, shard=f"{k}/2")  # fmt: skip
        seen[k] = {p.stem for p in out.glob("*.npz")} - before
    assert seen[1] and seen[2] and not seen[1] & seen[2]
    assert seen[1] | seen[2] == set(cases) and len(fake.volumes) == len(cases)
    scans = [{c.split("__")[0] for c in part} for part in seen.values()]
    assert not scans[0] & scans[1]


@pytest.mark.parametrize("shard", ["0/2", "3/2", "2", "a/b"])
def test_extract_refuses_a_bad_shard(tmp_path, monkeypatch, shard):
    _patch_dirs(tmp_path, monkeypatch)
    _write_physical_layout(tmp_path / "processed" / CT_TASK, CT_TASK, "CT")
    _install_fake_slice_encoder(monkeypatch)
    with pytest.raises(typer.BadParameter):
        features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False,
                         overwrite=False, shard=shard)  # fmt: skip
