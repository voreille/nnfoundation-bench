"""The model-comparison grid at one fixed design per model (D50, ``models roi|whole``)."""

import json

import pytest

from nnfoundation_bench.modeling import predict


def _metrics(root, task, run, key, values):
    for k, v in enumerate(values):
        path = root / task / run / f"fold{k}" / "metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"run": run, key: v}))


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_roi_table_has_one_column_per_model_at_its_roi_design(results):
    _metrics(results, "t", "cnn_frozen_roi_mean_logreg", "auroc", [0.7, 0.8])
    _metrics(results, "t", "curia_3p_frozen_roi_mean_logreg", "auroc", [0.9, 0.9])
    _metrics(results, "t", "curia_3p_frozen_mean_logreg", "auroc", [0.95])  # other design
    _metrics(results, "t", "radiomics_original_logreg", "auroc", [0.6])
    lines = predict.render_block("models roi").splitlines()
    assert lines[0] == (
        "| Task | CNN (F2) | ViT (F2) | Radiomics (R1) | DINOv2 ViT-L (B5) | DINOv2 ViT-B (B14) "
        "| Curia (C5) | Curia-2 (C11) | CT-FM (G2) | FOMO25 (H20) |"
    )
    cells = [c.strip() for c in lines[2].strip("|").split("|")]
    assert cells[0] == "t"
    assert cells[1] == "0.750 ± 0.071 (n=2)"
    assert cells[2] == "-"
    assert cells[3] == "0.600 (n=1)"
    assert cells[6] == "**0.900 ± 0.000 (n=2)**"  # best of the row, the whole-crop run ignored


def test_whole_table_uses_the_whole_crop_and_has_no_radiomics(results):
    _metrics(results, "t", "curia_3p_frozen_mean_logreg", "auroc", [0.8] * 5)
    _metrics(results, "t", "curia_3p_frozen_roi_mean_logreg", "auroc", [0.9] * 5)
    _metrics(results, "t", "radiomics_original_logreg", "auroc", [0.6] * 5)
    lines = predict.render_block("models whole").splitlines()
    assert "Radiomics" not in lines[0]
    assert "Curia (C4)" in lines[0] and "FOMO25 (H19)" in lines[0]
    assert "**0.800 ± 0.000**" in lines[2]


def test_survival_task_uses_the_cox_run_and_its_c_index(results, monkeypatch):
    monkeypatch.setattr(predict, "probe_kind", lambda t: "cox" if t == "s" else "logreg")
    monkeypatch.setattr(predict, "survival_table", lambda t: object() if t == "s" else None)
    _metrics(results, "s", "vit_frozen_roi_mean_cox", "cindex", [0.61])
    _metrics(results, "s", "vit_frozen_roi_mean_logreg", "auroc", [0.99])  # old AUROC run
    _metrics(results, "empty", "vit_frozen_roi_margin_mean_logreg", "auroc", [0.7])
    lines = predict.render_block("models roi").splitlines()
    assert len(lines) == 3  # the task without a compared run is left out
    assert lines[2].startswith("| s (C-index) | - | **0.610 (n=1)** |")


def test_organ_task_reports_balanced_accuracy(results):
    task = "totalseg_ct_organs"
    _metrics(results, task, "curia2_3p_frozen_roi_mean_logreg", "balanced_accuracy", [0.94])
    line = predict.render_block(f"models roi {task}").splitlines()[2]
    assert line.startswith(f"| {task} (balanced accuracy) |")
    assert "**0.940 (n=1)**" in line


def test_models_block_without_results(results):
    assert predict.render_block("models whole") == "No results yet."
