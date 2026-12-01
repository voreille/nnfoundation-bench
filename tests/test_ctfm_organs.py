"""CT-FM (``ctfm``, ``ctfm_native``) on organ tasks (D43, D44, D45).

Organ tasks store z-scored whole scans; CT-FM gets each (scan, organ) sample's 192^3 crop
mapped back to physical units in memory (``organ_crop_units``, the task's ``pad_value``
outside the scan), exactly as the 2D slice encoders do, then ``to_unit`` with the task's
modality, ``native_view`` and the CT-FM map. No QC NIfTI is read (organ tasks have none).

No network, no real weights: the encoder is ``FakeCTFM`` (records every model input).
Expected inputs and poolings are rebuilt independently with numpy from the known
physical-unit scans.
"""

import json

import numpy as np
import pandas as pd
import pytest

from nnfoundation_bench.modeling import features
from nnfoundation_bench.modeling.features import pool_features
from tests.test_ctfm import (
    CT_TASK as BINARY_CT_TASK,
)
from tests.test_ctfm import (
    CTFM_CHECKPOINT,
    FakeCTFM,
    _ct_crop,
    _expected_input,
    _fake_fmap,
    _patch_data_dirs,
    _patch_model,
    _write_task,
)
from tests.test_organ_units import (
    ORGAN_LABELS,
    PADS,
    _expected_crop,
    _install_fake_slice_encoder,
    _scan_splits,
    _write_physical_layout,
)

CT_ORGANS = "totalseg_ct_organs"
MR_ORGANS = "totalseg_mri_organs"
MODELS = ("ctfm", "ctfm_native")
GRIDS = {"ctfm": [12, 12, 12], "ctfm_native": [2, 8, 8]}
INPUT_SHAPES = {"ctfm": (192, 192, 192), "ctfm_native": (24, 128, 128)}
NATIVE_BOX = (slice(60, 132), slice(32, 160), slice(32, 160))  # 72 x 128 x 128 mm, centred
POOLINGS = ("mean", "roi_mean", "roi_margin_mean")
NPZ_KEYS = {*POOLINGS, "roi_inside"}


# ----------------------------------------------------------------------------- helpers


def _extract(task, model, overwrite=False, device="cpu"):
    features.extract(task, model=model, device=device, save_maps=False, overwrite=overwrite)


def _forbid_qc_crops(monkeypatch):
    """Organ tasks have no QC NIfTI: any attempt to read one fails the test."""
    import SimpleITK as sitk

    def refuse(*args, **kwargs):
        raise AssertionError(f"QC crop read on an organ task: {args}")

    monkeypatch.setattr(sitk, "ReadImage", refuse)
    monkeypatch.setattr(features, "_qc_crop", refuse, raising=False)


def _view(array, model):
    return array if model == "ctfm" else array[NATIVE_BOX]


def _full_margin(organ_mask):
    """ROI + 10 mm on the whole 192^3 crop: plain full-volume Euclidean distance."""
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(organ_mask == 0) <= 10.0


def _reference(crop, organ_mask, model, modality, margin=None):
    """(expected model input, expected poolings) of one sample, from its physical crop."""
    expected_input = _expected_input(crop, model, modality)
    full_margin = features.dilate(organ_mask > 0, 10.0) if margin is None else margin
    pooled = pool_features(
        _fake_fmap(expected_input),
        _view(organ_mask, model),
        (),
        margin=_view(full_margin, model),
    )
    return expected_input, pooled


def _match(seen, expected_inputs, atol):
    """The one case whose expected input equals ``seen``."""
    hits = [c for c, e in expected_inputs.items() if np.allclose(seen, e, atol=atol, rtol=0)]
    assert len(hits) == 1, hits
    return hits[0]


def _write_organ_layout(root, modality, scans, splits=None):
    """Organ-task layout from physical-unit scans ``{scan: (image, label map, {organ:
    label_id})}``, z-scored with whole-scan mean / std like ``_write_physical_layout``."""
    from nnfoundation_bench.preprocessing import write_b2nd, zscore

    for name in ("images", "masks"):
        (root / name).mkdir(parents=True)
    pad = PADS[modality]
    organ_names = sorted({o for _, _, organs in scans.values() for o in organs})
    scan_rows, organ_rows, label_rows = [], [], []
    for scan, (image, mask, organs) in scans.items():
        mean, std = float(image.mean()), float(image.std())
        write_b2nd(zscore(image, mean, std)[None], root / "images" / f"{scan}.b2nd")
        write_b2nd(mask[None], root / "masks" / f"{scan}.b2nd")
        scan_rows.append({"scan_id": scan, "shape": str(image.shape), "mean": mean, "std": std,
                          "pad_z": (pad - mean) / std, "split": "train"})  # fmt: skip
        for organ, label_id in organs.items():
            organ_rows.append({"scan_id": scan, "organ": organ, "label_id": label_id,
                               "voxels": int((mask == label_id).sum()),
                               "overlap_voxels": 0})  # fmt: skip
            label_rows.append({"case_id": f"{scan}__{organ}", "scan_id": scan, "organ": organ,
                               "label": organ_names.index(organ),
                               "official_split": "train"})  # fmt: skip
    pd.DataFrame(scan_rows).to_csv(root / "scans.csv", index=False)
    pd.DataFrame(organ_rows).to_csv(root / "organs.csv", index=False)
    labels = pd.DataFrame(label_rows).sort_values("case_id")
    labels.to_csv(root / "labels.csv", index=False)
    cases = labels["case_id"].tolist()
    (root / "labels.json").write_text(
        json.dumps(dict(zip(cases, labels["label"].astype(int).tolist(), strict=True)))
    )
    (root / "splits.json").write_text(
        json.dumps(splits or [{"train": cases, "val": [], "test": []}])
    )
    (root / "dataset.json").write_text(
        json.dumps({"layout": "scan", "num_classes": len(organ_names), "modality": modality,
                    "pad_value": pad,
                    "classes": {str(i): o for i, o in enumerate(organ_names)}})
    )  # fmt: skip
    return cases


def _irregular_scans():
    """Two CT scans with organs the standard layout does not have:

    - s0001 (100 x 40 x 40): ``liver`` (3) is two blobs 82 mm apart in z, so its bounding
      box centre (the crop centre) lies between them; in the crop they sit at z 52..57 and
      134..139, just outside the native 72 mm slab (z 60..131) but within 10 mm of it.
      ``spleen`` (5) is a compact cube in the middle.
    - s0002 (230 x 32 x 32): ``aorta`` (7) is 210 mm long in z, longer than the 192 mm
      crop: only 192 / 210 of it is inside.
    """
    rng = np.random.default_rng(3)
    image1 = -600.0 + 3.0 * np.indices((100, 40, 40))[2] + rng.normal(0, 5, (100, 40, 40))
    mask1 = np.zeros((100, 40, 40), np.uint8)
    mask1[6:12, 8:16, 8:16] = 3
    mask1[88:94, 24:32, 24:32] = 3
    mask1[40:50, 10:20, 10:20] = 5  # bbox centre differs from the liver's
    image1[mask1 == 3] = 200.0 + rng.normal(0, 5, int((mask1 == 3).sum()))
    image1[mask1 == 5] = 90.0 + rng.normal(0, 5, int((mask1 == 5).sum()))
    image2 = -500.0 + rng.normal(0, 5, (230, 32, 32))
    mask2 = np.zeros((230, 32, 32), np.uint8)
    mask2[10:220, 12:18, 12:18] = 7
    mask2[100:110, 22:30, 22:30] = 5
    image2[mask2 == 7] = 300.0
    image2[mask2 == 5] = 90.0
    return {
        "s0001": (image1.astype(np.float32), mask1, {"liver": 3, "spleen": 5}),
        "s0002": (image2.astype(np.float32), mask2, {"aorta": 7, "spleen": 5}),
    }


# ------------------------------------------------------------- extract: inputs, npz, info


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(("task", "modality"), [(CT_ORGANS, "CT"), (MR_ORGANS, "MR")])
def test_extract_organ_task_feeds_ctfm_the_physical_unit_crop(
    tmp_path, monkeypatch, task, modality, model
):
    """Model input = to_unit(organ crop in HU / MR units, task pad outside the scan), cut
    to the model's view; npz keys and values exact; info.json as for other CT-FM runs."""
    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / task
    cases, scans = _write_physical_layout(root, task, modality)
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)

    _extract(task, model)

    out = features.features_dir(task, model)
    assert out == root / "features" / model
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [f"{c}.npz" for c in cases] + ["info.json"]
    )
    assert fake.builds == ["cpu"]
    assert len(fake.inputs) == len(cases) == 2

    image, mask, _, _ = scans["s0001"]
    expected_inputs, expected_pooled, insides = {}, {}, {}
    for case in cases:
        label_id = ORGAN_LABELS[case.split("__")[1]]
        crop, organ_mask, inside, _ = _expected_crop(image, mask, label_id, PADS[modality])
        expected_inputs[case], expected_pooled[case] = _reference(
            crop, organ_mask, model, modality
        )
        insides[case] = inside

    # The model saw the physical-unit organ crops (not z-scores), windowed and cut.
    seen_cases = []
    for seen in fake.inputs:
        assert seen.shape == INPUT_SHAPES[model]
        assert seen.dtype == np.float32
        assert seen.min() >= 0.0 and seen.max() <= 1.0
        assert seen[0, 0, 0] == 0.0  # the task pad (-1024 HU / MR 0) maps to 0
        seen_cases.append(_match(seen, expected_inputs, atol=1e-4))
    assert sorted(seen_cases) == cases
    if modality == "CT":
        # Organ centres in HU through CT-FM's window: liver 60 HU, spleen 140 HU.
        centre = (96, 96, 96) if model == "ctfm" else (12, 64, 64)
        values = sorted(float(s[centre]) for s in fake.inputs)
        np.testing.assert_allclose(values, [1084 / 3072, 1164 / 3072], atol=0.01)
    else:
        assert max(float(s.max()) for s in fake.inputs) == 1.0  # MR percentiles: full range

    for case in cases:
        pooled = np.load(out / f"{case}.npz")
        assert set(pooled.files) == NPZ_KEYS
        assert float(pooled["roi_inside"]) == pytest.approx(insides[case]) == 1.0
        for key in POOLINGS:
            assert pooled[key].shape == (512,)
            np.testing.assert_allclose(
                pooled[key], expected_pooled[case][key], rtol=1e-4, atol=1e-6, err_msg=key
            )
        assert not np.allclose(pooled["roi_mean"], pooled["mean"])

    info = json.loads((out / "info.json").read_text())
    assert info == {
        "model": model,
        "checkpoint": CTFM_CHECKPOINT,
        "feature_dim": 512,
        "grid": GRIDS[model],
        "poolings": list(POOLINGS),
        "roi_margin_mm": 10.0,
        "precision": "float32",
    }


@pytest.mark.parametrize("model", MODELS)
def test_extract_mr_organ_percentiles_come_from_the_whole_192_crop(tmp_path, monkeypatch, model):
    """MR scaling uses the 0.5 / 99.5 percentiles of the whole 192^3 organ crop (pad
    included), not of the scan or of the native view (``_expected_input`` takes them on
    the whole crop before cutting the view)."""
    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / MR_ORGANS
    cases, scans = _write_physical_layout(root, MR_ORGANS, "MR")
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    _extract(MR_ORGANS, model)

    image, mask, _, _ = scans["s0001"]
    crop, _, _, _ = _expected_crop(image, mask, ORGAN_LABELS["liver"], 0.0)
    right = _expected_input(crop, model, "MR")
    # A plausible wrong input: percentiles over the 40^3 scan instead of the 192^3 crop.
    lo, hi = np.percentile(image, [0.5, 99.5])
    wrong = np.clip((crop - lo) / (hi - lo), 0, 1)
    if model == "ctfm_native":
        wrong = wrong[NATIVE_BOX].reshape(24, 3, 128, 128).mean(axis=1)
    seen = [s for s in fake.inputs if np.allclose(s, right, atol=1e-4, rtol=0)]
    assert len(seen) == 1
    assert not np.allclose(seen[0], wrong, atol=1e-3)
    assert len(fake.inputs) == len(cases)


@pytest.mark.parametrize(
    ("task", "modality"), [(f"{CT_ORGANS}_official", "CT"), (f"{MR_ORGANS}_official", "MR")]
)
def test_extract_official_organ_variants_use_the_parent_modality_and_pad(
    tmp_path, monkeypatch, task, modality
):
    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / task
    cases, scans = _write_physical_layout(root, task, modality)
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    _extract(task, "ctfm_native")

    image, mask, _, _ = scans["s0001"]
    expected = {}
    for case in cases:
        crop, _, _, _ = _expected_crop(
            image, mask, ORGAN_LABELS[case.split("__")[1]], PADS[modality]
        )
        expected[case] = _expected_input(crop, "ctfm_native", modality)
    assert sorted(_match(s, expected, atol=1e-4) for s in fake.inputs) == cases
    out = features.features_dir(task, "ctfm_native")
    assert sorted(p.stem for p in out.glob("*.npz")) == cases


def test_extract_cli_on_an_organ_task_writes_ctfm_features(tmp_path, monkeypatch):
    """``nnfb-features extract totalseg_ct_organs --model ctfm_native`` exits 0."""
    from typer.testing import CliRunner

    from tests.test_features import _write_scan_layout

    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    cases, _ = _write_scan_layout(tmp_path / "processed" / CT_ORGANS)
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    result = CliRunner().invoke(
        features.app, ["extract", CT_ORGANS, "--model", "ctfm_native", "--device", "cpu"]
    )
    assert result.exit_code == 0, f"{result.output} {result.exception!r}"
    out = features.features_dir(CT_ORGANS, "ctfm_native")
    assert sorted(p.stem for p in out.glob("*.npz")) == cases
    assert len(fake.inputs) == 2


# --------------------------------------------------- margin rule, roi_inside (irregular)


def test_native_margin_is_dilated_on_the_whole_crop_for_an_organ_outside_the_slab(
    tmp_path, monkeypatch
):
    """An organ whose voxels all lie just outside the native 72 mm slab: no ROI in the
    view (roi_mean falls back to the view mean), but its ROI + 10 mm, dilated on the full
    192^3 organ mask, reaches into the view (roi_margin_mean is not the mean)."""
    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / CT_ORGANS
    scans = _irregular_scans()
    _write_organ_layout(root, "CT", scans)
    image, mask, _ = scans["s0001"]
    crop, organ_mask, inside, _ = _expected_crop(image, mask, 3, -1024.0)
    # Fixture sanity: the liver is in the crop, at z 52..57 and 134..139, none in the slab.
    assert inside == 1.0
    assert np.flatnonzero(organ_mask.any(axis=(1, 2))).tolist() == [
        *range(52, 58), *range(134, 140)
    ]  # fmt: skip
    assert not organ_mask[NATIVE_BOX].any()
    margin = _full_margin(organ_mask)
    assert margin[NATIVE_BOX].any()

    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    _extract(CT_ORGANS, "ctfm_native")
    _extract(CT_ORGANS, "ctfm")

    expected_input, expected = _reference(crop, organ_mask, "ctfm_native", "CT", margin=margin)
    native_inputs = [s for s in fake.inputs if s.shape == INPUT_SHAPES["ctfm_native"]]
    assert sum(np.allclose(s, expected_input, atol=1e-4, rtol=0) for s in native_inputs) == 1
    native = np.load(features.features_dir(CT_ORGANS, "ctfm_native") / "s0001__liver.npz")
    assert set(native.files) == NPZ_KEYS
    assert float(native["roi_inside"]) == 1.0
    np.testing.assert_allclose(native["mean"], expected["mean"], rtol=1e-4)
    np.testing.assert_allclose(native["roi_mean"], native["mean"], rtol=1e-6)
    np.testing.assert_allclose(native["roi_margin_mean"], expected["roi_margin_mean"], rtol=1e-4)
    assert not np.allclose(native["roi_margin_mean"], native["mean"], rtol=1e-3)
    assert np.isfinite(native["roi_margin_mean"]).all()

    _, whole = _reference(crop, organ_mask, "ctfm", "CT", margin=margin)
    full = np.load(features.features_dir(CT_ORGANS, "ctfm") / "s0001__liver.npz")
    for key in POOLINGS:
        np.testing.assert_allclose(full[key], whole[key], rtol=1e-4, err_msg=key)
    assert not np.allclose(full["roi_mean"], full["mean"])  # the ROI is in the 192^3 crop


@pytest.mark.parametrize("model", MODELS)
def test_roi_inside_of_an_organ_longer_than_the_crop_matches_the_other_encoders(
    tmp_path, monkeypatch, model
):
    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / CT_ORGANS
    scans = _irregular_scans()
    cases = _write_organ_layout(root, "CT", scans)
    _patch_model(monkeypatch, FakeCTFM())
    _extract(CT_ORGANS, model)

    image, mask, _ = scans["s0002"]
    crop, organ_mask, inside, _ = _expected_crop(image, mask, 7, -1024.0)
    assert inside == pytest.approx(192 / 210)
    out = features.features_dir(CT_ORGANS, model)
    aorta = np.load(out / "s0002__aorta.npz")
    assert float(aorta["roi_inside"]) == pytest.approx(192 / 210, abs=1e-6)
    _, expected = _reference(crop, organ_mask, model, "CT")
    for key in POOLINGS:
        np.testing.assert_allclose(aorta[key], expected[key], rtol=1e-4, err_msg=key)

    # The 2D slice encoders report the same fraction for every sample.
    _install_fake_slice_encoder(monkeypatch)
    _extract(CT_ORGANS, "curia")
    curia = features.features_dir(CT_ORGANS, "curia")
    for case in cases:
        assert float(np.load(out / f"{case}.npz")["roi_inside"]) == pytest.approx(
            float(np.load(curia / f"{case}.npz")["roi_inside"]), abs=1e-7
        ), case


# --------------------------------------------------------------- resume and overwrite


@pytest.mark.parametrize("model", MODELS)
def test_extract_organ_task_resumes_and_overwrite_recomputes(tmp_path, monkeypatch, model):
    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / CT_ORGANS
    cases, _ = _write_physical_layout(root, CT_ORGANS, "CT", n_scans=2)
    _patch_model(monkeypatch, FakeCTFM())
    _extract(CT_ORGANS, model)
    out = features.features_dir(CT_ORGANS, model)
    assert sorted(p.stem for p in out.glob("*.npz")) == cases
    first = {c: dict(np.load(out / f"{c}.npz")) for c in cases}
    stamps = {c: (out / f"{c}.npz").stat().st_mtime_ns for c in cases}

    # Everything done: nothing recomputed, CT-FM not even built.
    idle = FakeCTFM(fail=True)
    _patch_model(monkeypatch, idle)
    _extract(CT_ORGANS, model)
    assert idle.builds == [] and idle.inputs == []
    assert {c: (out / f"{c}.npz").stat().st_mtime_ns for c in cases} == stamps

    # One sample missing, one lacking a pooling: only those two.
    (out / "s0002__spleen.npz").unlink()
    truncated = first["s0001__liver"]
    np.savez(out / "s0001__liver.npz", mean=truncated["mean"], roi_inside=truncated["roi_inside"])
    partial = FakeCTFM()
    _patch_model(monkeypatch, partial)
    _extract(CT_ORGANS, model)
    assert len(partial.inputs) == 2
    for case in cases:
        again = np.load(out / f"{case}.npz")
        assert set(again.files) == NPZ_KEYS
        for key in NPZ_KEYS:
            np.testing.assert_allclose(again[key], first[case][key], rtol=1e-6, err_msg=key)
    for case in ("s0001__spleen", "s0002__liver"):
        assert (out / f"{case}.npz").stat().st_mtime_ns == stamps[case]

    # overwrite: every sample again.
    doubled = FakeCTFM(factor=2.0)
    _patch_model(monkeypatch, doubled)
    _extract(CT_ORGANS, model, overwrite=True)
    assert len(doubled.inputs) == 4
    for case in cases:
        again = np.load(out / f"{case}.npz")
        for key in POOLINGS:
            np.testing.assert_allclose(again[key], 2 * first[case][key], rtol=1e-5)
        assert float(again["roi_inside"]) == float(first[case]["roi_inside"])
    assert not list(out.glob(".partial*"))


# ------------------------------------------------------- probe and the multiclass block


@pytest.mark.parametrize("model", MODELS)
def test_probe_on_ctfm_organ_features_fills_the_multiclass_g_rows(tmp_path, monkeypatch, model):
    from nnfoundation_bench.modeling.predict import render_block

    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / CT_ORGANS
    splits = _scan_splits(8)
    _write_physical_layout(root, CT_ORGANS, "CT", n_scans=8, splits=splits)
    _patch_model(monkeypatch, FakeCTFM())
    _extract(CT_ORGANS, model)
    features.probe(CT_ORGANS, model=model, pooling=None)

    test_cases = splits[0]["test"]
    results = tmp_path / "results" / CT_ORGANS
    assert sorted(p.name for p in results.iterdir()) == [
        f"{model}_frozen_{p}_logreg" for p in sorted(POOLINGS)
    ]
    for pool in POOLINGS:
        out = results / f"{model}_frozen_{pool}_logreg" / "fold0"
        metrics = json.loads((out / "metrics.json").read_text())
        assert metrics["run"] == f"{model}_frozen_{pool}_logreg"
        assert {"balanced_accuracy", "accuracy", "auroc_macro"} <= set(metrics)
        assert metrics["n"] == len(test_cases) == 4 and metrics["n_classes"] == 2
        pred = pd.read_csv(out / "predictions.csv", dtype={"case_id": str, "scan_id": str})
        assert list(pred.columns) == ["case_id", "scan_id", "organ", "label", "pred", "p_pred"]
        assert sorted(pred["case_id"]) == test_cases
        assert np.load(out / "probs.npz")["probs"].shape == (4, 2)
    roi = json.loads((results / f"{model}_frozen_roi_mean_logreg/fold0/metrics.json").read_text())
    assert roi["balanced_accuracy"] == 1.0  # liver 60 HU vs spleen 140 HU

    lines = render_block(f"multiclass {CT_ORGANS}").splitlines()
    rows, absent = (("G1", "G2", "G3"), ("G4", "G5", "G6"))[:: 1 if model == "ctfm" else -1]
    for row in rows:
        assert sum(line.startswith(f"| {row} | ") for line in lines) == 1, (row, lines)
    assert not any(line.startswith(tuple(f"| {r} " for r in absent)) for line in lines)
    g2 = next(line for line in lines if line.startswith(f"| {rows[1]} | "))
    assert g2.startswith(f"| {rows[1]} | 1.000 (n=1) |"), g2  # roi_mean, one fold
    assert any(line.startswith("| F1 |") for line in lines)


# ----------------------------------------------------------------------- regressions


@pytest.mark.parametrize("model", ["cnn", "vit"])
def test_cnn_vit_organ_path_still_feeds_the_zscored_crop(tmp_path, monkeypatch, model):
    import torch

    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / CT_ORGANS
    cases, scans = _write_physical_layout(root, CT_ORGANS, "CT")
    ctfm_fake = FakeCTFM(fail=True)
    _patch_model(monkeypatch, ctfm_fake)
    seen = []

    def fake_feature_map(encoder, x):
        seen.append(x.detach().float().cpu().numpy()[0, 0])
        return torch.nn.functional.avg_pool3d(x.float(), 32).repeat(1, 3, 1, 1, 1)

    monkeypatch.setattr(features, "build_encoder", lambda model, device: object())
    monkeypatch.setattr(features, "feature_map", fake_feature_map)
    _extract(CT_ORGANS, model)

    assert ctfm_fake.builds == [] and ctfm_fake.inputs == []
    image, mask, mean, std = scans["s0001"]
    expected = {}
    for case in cases:
        zcrop, _, _, _ = _expected_crop(
            (image - mean) / std, mask, ORGAN_LABELS[case.split("__")[1]], (-1024.0 - mean) / std
        )
        expected[case] = zcrop
    assert sorted(_match(s, expected, atol=1e-4) for s in seen) == cases
    out = features.features_dir(CT_ORGANS, model)
    assert set(np.load(out / f"{cases[0]}.npz").files) == NPZ_KEYS
    info = json.loads((out / "info.json").read_text())
    assert info["precision"] == "bf16 autocast" and info["grid"] == [6, 6, 6]


def test_slice_encoder_organ_path_is_unchanged(tmp_path, monkeypatch):
    _patch_data_dirs(tmp_path, monkeypatch)
    _forbid_qc_crops(monkeypatch)
    root = tmp_path / "processed" / CT_ORGANS
    cases, scans = _write_physical_layout(root, CT_ORGANS, "CT")
    ctfm_fake = FakeCTFM(fail=True)
    _patch_model(monkeypatch, ctfm_fake)
    fake, builds = _install_fake_slice_encoder(monkeypatch)
    _extract(CT_ORGANS, "curia")

    assert ctfm_fake.builds == [] and builds == ["curia"]
    image, mask, _, _ = scans["s0001"]
    expected = {
        case: _expected_crop(image, mask, ORGAN_LABELS[case.split("__")[1]], -1024.0)[0]
        for case in cases
    }  # curia's input is the raw HU crop
    assert sorted(_match(v, expected, atol=1e-3) for v in fake.volumes) == cases
    pooled = np.load(features.features_dir(CT_ORGANS, "curia") / f"{cases[0]}.npz")
    assert {"roi_mean_l2", "roi_inside"} <= set(pooled.files)


@pytest.mark.parametrize("model", MODELS)
def test_ctfm_on_a_binary_task_still_reads_the_qc_nifti(tmp_path, monkeypatch, model):
    import SimpleITK as sitk

    _patch_data_dirs(tmp_path, monkeypatch)
    crop = _ct_crop(0.0)
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:100, 90:100, 90:100] = 1
    _write_task(tmp_path, BINARY_CT_TASK, {"c0": crop}, {"c0": mask})
    reads = []
    real_read = sitk.ReadImage

    def spy(path, *args, **kwargs):
        reads.append(str(path))
        return real_read(path, *args, **kwargs)

    def no_organs(*args, **kwargs):
        raise AssertionError("organ path used on a binary task")

    monkeypatch.setattr(sitk, "ReadImage", spy)
    monkeypatch.setattr(features, "_organ_cases", no_organs)
    fake = FakeCTFM()
    _patch_model(monkeypatch, fake)
    _extract(BINARY_CT_TASK, model)

    assert reads == [str(tmp_path / "interim" / BINARY_CT_TASK / "images" / "c0.nii.gz")]
    np.testing.assert_allclose(fake.inputs[0], _expected_input(crop, model, "CT"), atol=1e-5)
    pooled = np.load(features.features_dir(BINARY_CT_TASK, model) / "c0.npz")
    assert sorted(pooled.files) == sorted(POOLINGS)  # no roi_inside off organ tasks
