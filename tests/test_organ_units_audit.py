"""Audit tests for issue #6 (organ tasks in physical units): edge cases and misuse not
covered by ``test_organ_units.py``. No network, no real data."""

import json

import numpy as np
import pandas as pd
import pytest

from nnfoundation_bench.modeling import features
from nnfoundation_bench.modeling import radiomics_baseline as rb
from tests.test_organ_units import (
    CT_TASK,
    MR_TASK,
    ORGAN_LABELS,
    PADS,
    _counting_fake,
    _expected_crop,
    _install_fake_slice_encoder,
    _patch_dirs,
    _radiomics_dir,
    _write_physical_layout,
    _zscored,
)

# ------------------------------------------------------------ organ_crop_units edge cases


def test_organ_crop_units_organ_on_three_borders_and_wider_than_the_crop():
    """Organ touching the low border on z, y and x and longer than the crop along y."""
    rng = np.random.default_rng(7)
    image = (-500 + rng.normal(0, 50, (30, 50, 45))).astype(np.float32)
    mask = np.zeros(image.shape, np.uint8)
    mask[0:6, 0:40, 0:5] = 4  # 40 voxels along y, crop of 16
    image[mask > 0] = 300 + rng.normal(0, 5, int((mask > 0).sum()))
    mean, std = float(image.mean()), float(image.std())
    crop, organ_mask, inside = features.organ_crop_units(
        _zscored(image, mean, std), mask, 4, mean=mean, std=std, pad=-1024.0, size=16
    )
    expected, expected_mask, expected_inside, dst = _expected_crop(image, mask, 4, -1024.0, 16)
    np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0)
    np.testing.assert_array_equal(organ_mask, expected_mask)
    assert inside == pytest.approx(expected_inside) == pytest.approx(16 / 40)
    # Padded on the low side of z and x (the organ sits at the corner).
    assert all(d.start > 0 for d in (dst[0], dst[2]))
    outside = np.ones(crop.shape, bool)
    outside[dst] = False
    np.testing.assert_array_equal(crop[outside], -1024.0)


def test_organ_crop_units_from_a_lazy_volume_matches_the_in_memory_array(tmp_path):
    from nnfoundation_bench.preprocessing import write_b2nd

    rng = np.random.default_rng(8)
    image = (rng.normal(0, 300, (30, 50, 45))).astype(np.float32)
    mask = np.zeros(image.shape, np.uint8)
    mask[25:30, 0:40, 40:45] = 2  # high z, low y, high x borders
    mean, std = float(image.mean()), float(image.std())
    write_b2nd(_zscored(image, mean, std)[None], tmp_path / "scan.b2nd")
    lazy = features.LazyVolume(tmp_path / "scan.b2nd")
    got = features.organ_crop_units(lazy, mask, 2, mean, std, -1024.0, size=16)
    expected, expected_mask, inside, _ = _expected_crop(image, mask, 2, -1024.0, 16)
    np.testing.assert_allclose(got[0], expected, atol=1e-3, rtol=0)
    np.testing.assert_array_equal(got[1], expected_mask)
    assert got[2] == pytest.approx(inside)


def test_organ_crop_units_keeps_large_hu_values_exact_enough():
    """Bone / metal values (3071 HU) survive the float32 z-score round trip."""
    image = np.full((20, 20, 20), -1000.0, np.float32)
    image[5:15, 5:15, 5:15] = 3071.0
    image[8:12, 8:12, 8:12] = -1024.0
    mask = (image > 0).astype(np.uint8)
    mean, std = float(image.mean()), float(image.std())
    crop, organ_mask, _ = features.organ_crop_units(
        _zscored(image, mean, std), mask, 1, mean, std, -1024.0, size=24
    )
    assert crop.max() == pytest.approx(3071.0, abs=0.01)
    assert crop[organ_mask > 0].min() == pytest.approx(3071.0, abs=0.01)
    assert crop.min() == pytest.approx(-1024.0, abs=0.01)


def test_organ_crop_units_tiny_and_zero_std():
    """A nearly constant scan (tiny std) and a constant one (std 0, ``zscore`` divides by
    1e-8) map back to their physical values, not to the pad."""
    from nnfoundation_bench.preprocessing import zscore

    rng = np.random.default_rng(9)
    image = (40.0 + rng.normal(0, 1e-3, (12, 12, 12))).astype(np.float32)
    mask = np.zeros(image.shape, np.uint8)
    mask[4:8, 4:8, 4:8] = 1
    mean, std = float(image.mean()), float(image.std())
    crop, _, _ = features.organ_crop_units(zscore(image, mean, std), mask, 1, mean, std, 0.0, 16)
    expected, _, _, dst = _expected_crop(image, mask, 1, 0.0, 16)
    np.testing.assert_allclose(crop, expected, atol=1e-4, rtol=0)

    constant = np.full((12, 12, 12), 250.0, np.float32)
    crop, _, _ = features.organ_crop_units(
        zscore(constant, 250.0, 0.0), mask, 1, 250.0, 0.0, -1024.0, 16
    )
    np.testing.assert_array_equal(crop[dst], 250.0)
    assert crop[0, 0, 0] == -1024.0


# ------------------------------------------------------------ _organ_cases(units) misuse


@pytest.mark.parametrize(
    ("task", "modality"), [(f"{CT_TASK}_official", "CT"), (f"{MR_TASK}_official", "MR")]
)
def test_organ_cases_units_on_the_official_variant_use_the_task_pad(
    tmp_path, monkeypatch, task, modality
):
    """``root.name`` of an _official variant resolves to a task with the parent's pad."""
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / task
    cases, scans = _write_physical_layout(root, task, modality)
    for case, crop, organ_mask, _ in features._organ_cases(root, cases, units=True):
        scan, organ = case.split("__")
        image, mask, _, _ = scans[scan]
        expected, expected_mask, _, _ = _expected_crop(
            image, mask, ORGAN_LABELS[organ], PADS[modality]
        )
        np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0)
        np.testing.assert_array_equal(organ_mask, expected_mask)


def test_organ_cases_units_interleaved_cases_and_shuffled_scans_csv(tmp_path, monkeypatch):
    """Samples of several scans in any order and scans.csv rows in another order: each
    sample gets its own scan's image, mean and std."""
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    _, scans = _write_physical_layout(root, CT_TASK, "CT", n_scans=3)
    table = pd.read_csv(root / "scans.csv", dtype={"scan_id": str})
    table.iloc[::-1].to_csv(root / "scans.csv", index=False)
    assert len({round(m, 3) for _, _, m, _ in scans.values()}) == 3
    wanted = ["s0003__liver", "s0001__spleen", "s0002__liver", "s0001__liver", "s0003__spleen"]
    out = {c: (crop, m) for c, crop, m, _ in features._organ_cases(root, wanted, units=True)}
    assert sorted(out) == sorted(wanted)
    for case, (crop, organ_mask) in out.items():
        scan, organ = case.split("__")
        image, mask, _, _ = scans[scan]
        expected, expected_mask, _, _ = _expected_crop(image, mask, ORGAN_LABELS[organ], -1024.0)
        np.testing.assert_allclose(crop, expected, atol=1e-3, rtol=0, err_msg=case)
        np.testing.assert_array_equal(organ_mask, expected_mask)


# ------------------------------------------------------------ slice-encoder extract


def test_slice_encoder_extract_on_the_official_variant_pads_in_hu(tmp_path, monkeypatch):
    _patch_dirs(tmp_path, monkeypatch)
    task = f"{CT_TASK}_official"
    root = tmp_path / "processed" / task
    cases, _ = _write_physical_layout(root, task, "CT")
    fake, _ = _install_fake_slice_encoder(monkeypatch)
    features.extract(task, model="curia", device="cpu", save_maps=False, overwrite=False)
    assert sorted(p.stem for p in (root / "features" / "curia").glob("*.npz")) == cases
    for volume in fake.volumes:
        assert volume[0, 0, 0] == pytest.approx(-1024.0, abs=1e-3)


def test_slice_encoder_extract_does_not_read_scans_without_pending_samples(tmp_path, monkeypatch):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    _write_physical_layout(root, CT_TASK, "CT", n_scans=2)
    fake, _ = _install_fake_slice_encoder(monkeypatch)
    features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False, overwrite=False)
    out = root / "features" / "dinov2"
    (root / "images" / "s0001.b2nd").unlink()  # finished scan: must not be opened again
    (out / "s0002__liver.npz").unlink()
    features.extract(CT_TASK, model="dinov2", device="cpu", save_maps=False, overwrite=False)
    assert (out / "s0002__liver.npz").exists() and len(fake.volumes) == 5


# ------------------------------------------------------------ radiomics extract


def _written(out):
    return sorted(p.stem for p in out.glob("*.json") if p.name != "info.json")


@pytest.mark.parametrize("jobs", [1, 3])
def test_radiomics_missing_scan_reports_each_pending_sample_once(tmp_path, monkeypatch, jobs):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    cases, _ = _write_physical_layout(root, CT_TASK, "CT", n_scans=3)
    fake, _ = _counting_fake(tmp_path)
    monkeypatch.setattr(rb, "extract_arrays", fake)
    (root / "images" / "s0002.b2nd").unlink()
    rb.extract(CT_TASK, features="original", jobs=jobs, overwrite=False)
    out = _radiomics_dir(tmp_path, CT_TASK)
    assert _written(out) == [c for c in cases if not c.startswith("s0002")]
    failed = json.loads((out / "info.json").read_text())["failed"]
    assert len(failed) == 2
    for case in ("s0002__liver", "s0002__spleen"):
        assert sum(f.startswith(f"{case}:") for f in failed) == 1, failed


def test_radiomics_unreadable_mask_reports_each_pending_sample_once(tmp_path, monkeypatch):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    _write_physical_layout(root, CT_TASK, "CT", n_scans=2)
    fake, _ = _counting_fake(tmp_path)
    monkeypatch.setattr(rb, "extract_arrays", fake)
    (root / "masks" / "s0001.b2nd").write_bytes(b"not a b2nd file")
    rb.extract(CT_TASK, features="original", jobs=2, overwrite=False)
    out = _radiomics_dir(tmp_path, CT_TASK)
    assert _written(out) == ["s0002__liver", "s0002__spleen"]
    failed = json.loads((out / "info.json").read_text())["failed"]
    assert sorted(f.split(":")[0] for f in failed) == ["s0001__liver", "s0001__spleen"]


def test_radiomics_does_not_read_scans_without_pending_samples(tmp_path, monkeypatch):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    cases, _ = _write_physical_layout(root, CT_TASK, "CT", n_scans=2)
    fake, calls = _counting_fake(tmp_path)
    monkeypatch.setattr(rb, "extract_arrays", fake)
    rb.extract(CT_TASK, features="original", jobs=2, overwrite=False)
    out = _radiomics_dir(tmp_path, CT_TASK)
    (root / "images" / "s0001.b2nd").unlink()
    (out / "s0002__spleen.json").unlink()
    rb.extract(CT_TASK, features="original", jobs=2, overwrite=False)
    assert _written(out) == cases
    assert json.loads((out / "info.json").read_text())["failed"] == []
    assert len(list(calls.iterdir())) == 5


@pytest.mark.parametrize("broken", ["liver", "spleen"])
def test_radiomics_crop_failure_mid_scan_loses_no_sample(tmp_path, monkeypatch, broken):
    """An organ whose label is not in the mask (crop fails inside the generator): every
    sample of the scan is either written or listed once in ``failed``."""
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    cases, _ = _write_physical_layout(root, CT_TASK, "CT", n_scans=2)
    organs = pd.read_csv(root / "organs.csv", dtype={"scan_id": str})
    organs.loc[(organs["scan_id"] == "s0001") & (organs["organ"] == broken), "label_id"] = 9
    organs.to_csv(root / "organs.csv", index=False)
    fake, _ = _counting_fake(tmp_path)
    monkeypatch.setattr(rb, "extract_arrays", fake)
    rb.extract(CT_TASK, features="original", jobs=1, overwrite=False)
    out = _radiomics_dir(tmp_path, CT_TASK)
    failed = [f.split(":")[0] for f in json.loads((out / "info.json").read_text())["failed"]]
    written = _written(out)
    assert f"s0001__{broken}" in failed and f"s0001__{broken}" not in written
    assert len(failed) == len(set(failed)) and not set(failed) & set(written)
    assert sorted(written + failed) == cases
    assert {"s0002__liver", "s0002__spleen"} <= set(written)


def test_radiomics_scan_worker_directly_returns_errors_for_its_cases_only(tmp_path, monkeypatch):
    _patch_dirs(tmp_path, monkeypatch)
    root = tmp_path / "processed" / CT_TASK
    _write_physical_layout(root, CT_TASK, "CT", n_scans=1)
    out = tmp_path / "out"
    out.mkdir()

    def flaky(image, mask, settings, image_types, spacing=(1.0, 1.0, 1.0)):
        if image[mask > 0].mean() < 100:
            raise ValueError("liver boom")
        return {"x": 1.0}

    monkeypatch.setattr(rb, "extract_arrays", flaky)
    errors = rb._extract_scan_to_files((root, ["s0001__liver", "s0001__spleen"], out, {}, {}))
    assert errors == ["s0001__liver: ValueError: liver boom"]
    assert _written(out) == ["s0001__spleen"]


def test_radiomics_binary_task_missing_qc_crop_is_listed_once(tmp_path, monkeypatch):
    """Non-organ worker: one message per failing case (list contract), others written."""
    import SimpleITK as sitk

    from tests.test_organ_units import _sphere_arrays, _write_qc_crop

    _patch_dirs(tmp_path, monkeypatch)
    task = "kits_liver"
    image, mask = _sphere_arrays()
    root = tmp_path / "processed" / task
    root.mkdir(parents=True)
    (root / "labels.json").write_text(json.dumps({"a": 0, "b": 1}))
    (root / "splits.json").write_text(json.dumps([{"train": ["a", "b"], "val": [], "test": []}]))
    folder = tmp_path / "interim" / task / "masks"
    folder.mkdir(parents=True)
    for case in ("a", "b"):
        sitk.WriteImage(sitk.GetImageFromArray(mask), str(folder / f"{case}.nii.gz"))
    _write_qc_crop(tmp_path, task, "a", image)  # "b" has no QC image
    rb.extract(task, features="original", jobs=1, overwrite=False)
    out = _radiomics_dir(tmp_path, task)
    assert _written(out) == ["a"]
    info = json.loads((out / "info.json").read_text())
    assert len(info["failed"]) == 1 and info["failed"][0].startswith("b: ")
    assert info["source"] == "QC crops in data/interim/<task> (1 mm, physical units)"


# ------------------------------------------------------------ tables


def _write_runs(tmp_path, runs, task=CT_TASK, key="balanced_accuracy"):
    for run in runs:
        for fold, v in enumerate((0.5, 0.6, 0.7)):
            out = tmp_path / "results" / task / run / f"fold{fold}"
            out.mkdir(parents=True)
            metrics = {"task": task, "run": run, "fold": fold, key: v, "accuracy": v,
                       "auroc_macro": v, "n": 10}  # fmt: skip
            (out / "metrics.json").write_text(json.dumps(metrics))


def _rows(text):
    return [line.split("|")[1].strip() for line in text.splitlines()[2:]]


@pytest.mark.parametrize(
    "runs",
    [
        ["dinov2_3p_frozen_roi_mean_logreg"],
        ["curia2_frozen_mean_logreg"],
        ["dinov2_3p_frozen_roi_mean_l2_logreg"],
    ],
)
def test_multiclass_table_with_only_b_or_c_results(tmp_path, monkeypatch, runs):
    from nnfoundation_bench.modeling.predict import DESIGN_RUNS, multiclass_table

    _patch_dirs(tmp_path, monkeypatch)
    _write_runs(tmp_path, runs)
    # The expected row ids from DESIGN_RUNS itself (do not hard-code the numbering).
    expected = ["F1", "F2", "F3"] + [
        k for k, f in DESIGN_RUNS.items() if k[0] in "BC" and f("logreg") in runs
    ]
    assert len(expected) == 4
    text = multiclass_table([CT_TASK])
    assert _rows(text) == expected
    assert "R1" not in _rows(text)
    assert all(not line.startswith("| ref ") for line in text.splitlines())


def test_design_block_of_a_binary_task_still_shows_r1_and_hides_empty_b_rows(
    tmp_path, monkeypatch
):
    from nnfoundation_bench.modeling.predict import render_block

    _patch_dirs(tmp_path, monkeypatch)
    _write_runs(tmp_path, ["vit_frozen_mean_logreg"], task="kits_liver", key="auroc")
    rows = _rows(render_block("design kits_liver"))
    assert rows[:3] == ["F1", "F2", "F3"] and "R1" in rows
    assert not any(r[0] in "BC" for r in rows)
    assert rows[-1] == "ref"
