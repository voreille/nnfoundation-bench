"""Test-set inference and AUROC evaluation (``uv run nnfb-predict --help``)."""

import json
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger
from sklearn.metrics import average_precision_score, roc_auc_score

from nnfoundation_bench.config import PROCESSED_DATA_DIR, RESULTS_DIR
from nnfoundation_bench.datasets import TASKS
from nnfoundation_bench.modeling.runs import (
    eval_run_name,
    is_organ_task,
    processed_task,
    refuse_organ_tasks,
    results_dir,
    run_dir,
    run_name,
)
from nnfoundation_bench.modeling.survival import (
    group_hazard_scores,
    probe_kind,
    survival_metrics,
    survival_table,
    within_group_cindex,
)
from nnfoundation_bench.weights import MODELS

app = typer.Typer(no_args_is_help=True, add_completion=False)


def binary_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    """AUROC (paper metric) and AP; NaN when the split holds a single class."""
    single_class = len(np.unique(labels)) < 2
    return {
        "auroc": float("nan") if single_class else float(roc_auc_score(labels, scores)),
        "ap": float("nan") if single_class else float(average_precision_score(labels, scores)),
        "n": len(labels),
        "n_positive": int(labels.sum()),
    }


def balanced_accuracy(labels: np.ndarray, pred: np.ndarray) -> float:
    """Mean recall over the classes present in ``labels``."""
    labels, pred = np.asarray(labels), np.asarray(pred)
    return float(np.mean([np.mean(pred[labels == k] == k) for k in np.unique(labels)]))


def multiclass_metrics(labels: np.ndarray, proba: np.ndarray, classes) -> dict:
    """Organ tasks (D43): balanced accuracy (headline), accuracy and macro one-vs-rest
    AUROC over the classes present in ``labels`` (NaN with fewer than two). ``proba`` has
    one column per entry of ``classes``."""
    labels, classes = np.asarray(labels), np.asarray(classes)
    pred = classes[np.asarray(proba).argmax(1)]
    column = {c: i for i, c in enumerate(classes.tolist())}
    present = np.unique(labels).tolist()
    auroc_macro = (
        float(np.mean([roc_auc_score(labels == k, proba[:, column[k]]) for k in present]))
        if len(present) > 1
        else float("nan")
    )
    return {
        "balanced_accuracy": balanced_accuracy(labels, pred),
        "accuracy": float(np.mean(pred == labels)),
        "auroc_macro": auroc_macro,
        "n": len(labels),
        "n_classes": len(classes),
    }


def within_group_auroc(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> float:
    """AUROC over (positive, negative) pairs from the same group only, pooled over groups.

    A stratified Mann-Whitney statistic: each pair counts once, ties count 1/2. A score
    that depends on the group alone (``group_prior``) gets exactly 0.5, so the group
    shortcut is removed from the metric. NaN if no group holds both classes.
    """
    concordant, pairs = 0.0, 0
    for group in np.unique(groups):
        in_group = groups == group
        pos = scores[in_group & (labels == 1)]
        neg = scores[in_group & (labels == 0)]
        if len(pos) and len(neg):
            diff = pos[:, None] - neg[None, :]
            concordant += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            pairs += diff.size
    return concordant / pairs if pairs else float("nan")


def evaluate_predictions(pred_path: Path) -> pd.DataFrame:
    """Turn glovita's ``predictions.pt`` into a per-case table (score = P(class 1))."""
    import torch

    out = torch.load(pred_path, map_location="cpu")
    return pd.DataFrame(
        {
            "case_id": out["case_ids"],
            "label": out["labels"].numpy(),
            "score": out["probs"][:, 1].float().numpy(),
        }
    )


@app.command()
def predict(
    task: str,
    model: str = typer.Option("cnn", help=f"Pretrained model: {', '.join(MODELS)}"),
    fold: int = typer.Option(0),
    lr: float | None = typer.Option(None, help="LR of the run (default: paper value)"),
    scratch: bool = typer.Option(False),
    tag: str = typer.Option(""),
    checkpoint: str = typer.Option(
        "best",
        help="best (by val AUROC) or last (end of the schedule); last goes to <run>_last",
    ),
    num_workers: int = typer.Option(8),
) -> None:
    """Run a checkpoint of a run on the fold's test split and compute AUROC.

    Results go to ``outputs/results/<task>/<run>/`` for ``best`` and
    ``<run>_last/`` for ``last``, so evaluating one never overwrites the other.
    """
    refuse_organ_tasks(task, what="glovita inference")
    run = run_name(model, lr, scratch, tag)
    result_run = eval_run_name(run, checkpoint)
    out_dir = results_dir(task, result_run, fold)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.pt"
    cmd = [
        sys.executable, "-m", "glovita.cli.infer",
        "--exp_dir", str(run_dir(task, run)),
        "--fold", str(fold),
        "--checkpoint", checkpoint,
        "--dataloading.batch_size", "1",
        "--dataloading.num_workers", str(num_workers),
        "--pred_output", str(pred_path),
        "data:generic3d_dataset_config",
        "--data.data_root_dir", str(PROCESSED_DATA_DIR / task),
        "--data.fold", str(fold),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)

    cases = evaluate_predictions(pred_path)
    cases.to_csv(out_dir / "predictions.csv", index=False)
    metrics = {"task": task, "run": result_run, "fold": fold, "checkpoint": checkpoint}
    metrics |= binary_metrics(cases["label"].to_numpy(), cases["score"].to_numpy())
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.success(f"{task} {result_run} fold {fold}: AUROC {metrics['auroc']:.4f}")


def group_prior_scores(labels: pd.DataFrame, split: dict[str, list[str]]) -> pd.DataFrame:
    """Score test cases by the positive rate of their group in train+val."""
    fit = labels[labels["case_id"].isin(split["train"] + split["val"])]
    prior = fit.groupby("group")["label"].mean()
    test = labels[labels["case_id"].isin(split["test"])]
    score = test["group"].map(prior).fillna(fit["label"].mean())
    return test[["case_id", "label"]].assign(score=score.to_numpy())


@app.command("group-baseline")
def group_baseline(task: str) -> None:
    """Reference run 'group_prior': predict from the case's group (e.g. centre) alone.

    Needs a ``group`` column in labels.csv. Shows how much of a task is solvable from
    confounders; model AUROCs should be read against it. Survival tasks: risk = the
    group's events per day of follow-up, scored by C-index.
    """
    refuse_organ_tasks(task, what="the group baseline")
    root = PROCESSED_DATA_DIR / processed_task(task)
    labels = pd.read_csv(root / "labels.csv", dtype={"case_id": str})
    if "group" not in labels:
        raise typer.Exit(f"{task} has no group column in labels.csv")
    labels = labels[labels["case_id"].isin(json.loads((root / "labels.json").read_text()))]
    survival = survival_table(task) is not None
    key = metric_key(task)
    for fold, split in enumerate(json.loads((root / "splits.json").read_text())):
        if survival:
            cases = group_hazard_scores(labels, split)
            scores = survival_metrics(cases["event"], cases["time"], cases["score"])
        else:
            cases = group_prior_scores(labels, split)
            scores = binary_metrics(cases["label"].to_numpy(), cases["score"].to_numpy())
        out_dir = results_dir(task, "group_prior", fold)
        out_dir.mkdir(parents=True, exist_ok=True)
        cases.to_csv(out_dir / "predictions.csv", index=False)
        metrics = {"task": task, "run": "group_prior", "fold": fold} | scores
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        logger.info(f"group_prior fold {fold}: {key} {metrics[key]:.4f}")


def covariate_matrix(labels: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Numeric columns as they are (NaN kept: the probe imputes the train median),
    other columns one-hot encoded (e.g. ``group``)."""
    parts = []
    for column in columns:
        values = labels[column]
        if pd.api.types.is_numeric_dtype(values):
            parts.append(values.to_numpy(dtype=float)[:, None])
        else:
            parts.append(pd.get_dummies(values.astype(str)).to_numpy(dtype=float))
    return np.hstack(parts)


def covariate_run_name(columns: list[str], kind: str = "logreg") -> str:
    return "covariates_" + "_".join(columns) + f"_{kind}"


@app.command("covariate-baseline")
def covariate_baseline(
    task: str,
    column: Annotated[
        list[str] | None, typer.Option(help="labels.csv columns to use (default: age)")
    ] = None,
) -> None:
    """Reference run from case covariates alone (e.g. age, or age and group).

    Same probe and splits as the frozen features (L2 logistic regression, C chosen on
    val). Run ``covariates_<columns>_logreg``; design rows ``ref-age`` and
    ``ref-age+site`` (D29).
    """
    from nnfoundation_bench.modeling.features import probe_folds, task_labels

    refuse_organ_tasks(task, what="covariate baselines")
    columns = column or ["age"]
    labels = pd.read_csv(
        PROCESSED_DATA_DIR / processed_task(task) / "labels.csv", dtype={"case_id": str}
    ).set_index("case_id")
    if missing := [c for c in columns if c not in labels]:
        raise typer.Exit(f"{task}: no column {missing} in labels.csv")
    cases, _, _ = task_labels(task)
    run = covariate_run_name(columns, probe_kind(task))  # Cox on survival-only tasks
    probe_folds(task, run, covariate_matrix(labels.loc[cases], columns))


@app.command()
def summarize(task: str) -> None:
    """Mean/std AUROC (C-index for survival tasks) over folds for every run of TASK."""
    rows = [
        json.loads(p.read_text())
        for p in sorted((RESULTS_DIR / task).glob("*/fold*/metrics.json"))
    ]
    if not rows:
        raise typer.Exit(f"No results under {RESULTS_DIR / task}")
    df = pd.DataFrame(rows)
    summary = df.groupby("run")[metric_key(task)].agg(["mean", "std", "count"])
    summary = summary.sort_values("mean")
    summary.to_csv(RESULTS_DIR / task / "summary.csv")
    typer.echo(summary.to_string(float_format="%.4f"))


def slice_rows(
    prefix: str, models: tuple[str, ...], kind: str | None = None, first: int = 1
) -> dict:
    """Rows ``<prefix><first>``... for model-independent frozen encoders (2D slice encoders,
    CT-FM, FOMO25): whole crop, ROI and ROI + 10 mm means per model (as F1-F3), in the order of
    ``models``. ``kind`` fixes the probe kind."""
    return {
        f"{prefix}{first - 1 + i + 3 * k}": (
            lambda p, m=m, pool=pool: f"{m}_frozen_{pool}_{kind or p}"
        )
        for k, m in enumerate(models)
        for i, pool in enumerate(("mean", "roi_mean", "roi_margin_mean"), start=1)
    }


# DINOv2 ViT-B (B10-B15: axial, 3 planes; D49).
DINOV2_BASE_MODELS = ("dinov2_base", "dinov2_base_3p")
# Curia (C1-C6: axial, 3 planes) and Curia-2 (C7-C12), 2D radiology encoders (D40).
CURIA_MODELS = ("curia", "curia_3p", "curia2", "curia2_3p")
# Axial slices at 512 px (D42): Curia (C13-C15), Curia-2 (C16-C18).
CURIA_512_MODELS = ("curia_512", "curia2_512")
# CT-FM, 3D CT encoder (D45): 192^3 crop (G1-G3), its native 3 mm patch (G4-G6).
CTFM_ROW_MODELS = ("ctfm", "ctfm_native")
# FOMO25, brain-MRI encoder (D47): bottleneck (H1-H6), mu_shared (H7-H12), mu_modality
# (H13-H18), [mu_shared, mu_modality] (H19-H24); each on the 192^3 crop, then the central 64^3.
FOMO25_ROW_MODELS = (
    "fomo25", "fomo25_native", "fomo25_shared", "fomo25_shared_native",
    "fomo25_modality", "fomo25_modality_native", "fomo25_latent", "fomo25_latent_native",
)  # fmt: skip

# Design-benchmark rows (docs/progress.md) -> run name, given the pretrained model ``m``
# and the probe kind ``p`` (``logreg``, or ``cox`` on survival tasks).
DESIGN_RUNS = {
    "F1": lambda m, p: f"{m}_frozen_mean_{p}",
    "F2": lambda m, p: f"{m}_frozen_roi_mean_{p}",
    "F3": lambda m, p: f"{m}_frozen_roi_margin_mean_{p}",
    # Tasks with several named ROIs (HECKTOR 2022: GTVp, GTVn; D27).
    "F5": lambda m, p: f"{m}_frozen_gtvp_mean_{p}",
    "F6": lambda m, p: f"{m}_frozen_gtvn_mean_{p}",
    "F7": lambda m, p: f"{m}_frozen_roi_concat_mean_{p}",
    "T1": lambda m, p: run_name(m),
    "T1-last": lambda m, p: eval_run_name(run_name(m), "last"),
    # Model-independent rows (one value per cell): handcrafted radiomics baselines.
    # R2-R5 (filtered set, correlation filter, elastic net) were dropped (D25); their past
    # runs still show in the runs tables.
    "R1": lambda p: f"radiomics_original_{p}",
    # 2D natural-image baseline, DINOv2 ViT-L/14 slice by slice (D38): axial slices (B1-B3),
    # axial + coronal + sagittal averaged on a 24^3 grid (B4-B6); same poolings as F1-F3.
    **slice_rows("B", ("dinov2", "dinov2_3p")),
    # B2 and B5 over L2-normalised tokens (D39).
    "B8": lambda p: f"dinov2_frozen_roi_mean_l2_{p}",
    "B9": lambda p: f"dinov2_3p_frozen_roi_mean_l2_{p}",
    # DINOv2 ViT-B/14, the size of Curia / Curia-2 (D49): axial (B10-B12), 3 planes (B13-B15).
    **slice_rows("B", DINOV2_BASE_MODELS, first=10),
    **slice_rows("C", CURIA_MODELS),
    **slice_rows("C", CURIA_512_MODELS, first=13),
    **slice_rows("G", CTFM_ROW_MODELS),
    **slice_rows("H", FOMO25_ROW_MODELS),
    # Light per-task fine-tuning of the slice encoders, AnyMC3D recipe (D48): LoRA with
    # attention over the slices' CLS tokens (as published), LoRA with attention over the ROI
    # tokens, and frozen backbone + ROI attention head; 16 random slices per training step.
    **{
        f"L{1 + 3 * k + i}": (lambda p, run=f"{m}_{kind}_k16": run)
        for k, m in enumerate(("dinov2", "curia", "curia2"))
        for i, kind in enumerate(
            ("lora_cls_attention", "lora_roi_attention", "head_roi_attention")
        )
    },
    # Late fusion of per-modality ROI-mean embeddings (D14, D30), on a fused task
    # (``nnfb-features fuse``): concatenation, mean, score stacking on val.
    "M2": lambda m, p: f"{m}_fused_concat_roi_mean_{p}",
    "M3": lambda m, p: f"{m}_fused_mean_roi_mean_{p}",
    "M4": lambda m, p: f"{m}_fused_stack_roi_mean_{p}",
    # Confounder references from labels.csv covariates (D29); ``ref`` (group alone) is
    # the last row of the grid.
    "ref-age": lambda p: f"covariates_age_{p}",
    "ref-age+site": lambda p: f"covariates_age_group_{p}",
    "ref-age+hpv": lambda p: f"covariates_age_hpv_{p}",
}


def model_independent(run) -> bool:
    """Design row taking only the probe kind (one value per cell, e.g. radiomics)."""
    return run.__code__.co_argcount - len(run.__defaults__ or ()) == 1


def metric_key(task: str) -> str:
    """metrics.json key of the task's main metric: ``balanced_accuracy`` (organ tasks, D43),
    ``cindex`` or ``auroc``."""
    if is_organ_task(task):
        return "balanced_accuracy"
    return "cindex" if survival_table(task) is not None else "auroc"


def metric_label(task: str) -> str:
    if is_organ_task(task):
        return "balanced accuracy"
    return "C-index" if survival_table(task) is not None else "AUROC"


def metric_stats(task: str, key: str) -> pd.DataFrame:
    """Test ``mean``, ``std`` and fold ``count`` of metrics.json ``key`` per run of TASK
    (runs without that key are left out; empty if none)."""
    paths = (RESULTS_DIR / task).glob("*/fold*/metrics.json")
    rows = [r for p in paths if key in (r := json.loads(p.read_text()))]
    if not rows:
        return pd.DataFrame(columns=["mean", "std", "count"])
    return pd.DataFrame(rows).groupby("run")[key].agg(["mean", "std", "count"])


def task_groups(task: str) -> pd.Series | None:
    """case_id -> group (e.g. centre) from labels.csv, or None if the task has no groups."""
    path = PROCESSED_DATA_DIR / processed_task(task) / "labels.csv"
    if not path.exists():
        return None
    labels = pd.read_csv(path, dtype={"case_id": str})
    return labels.set_index("case_id")["group"] if "group" in labels else None


def auroc_stats(task: str, within_group: bool = False) -> pd.DataFrame:
    """Test ``mean``, ``std`` and fold ``count`` of the task's metric per run (AUROC, or
    C-index on survival tasks); empty if nothing is evaluated.

    ``within_group`` recomputes each fold's metric from its ``predictions.csv`` with
    ``within_group_auroc`` / ``within_group_cindex`` (tasks with a ``group`` column;
    empty otherwise).
    """
    empty = pd.DataFrame(columns=["mean", "std", "count"])
    key = metric_key(task)
    if not within_group:
        # Only runs reporting the task's metric: nnfb-cox runs on a task with a binary
        # label (D32) report a C-index and are left out of its AUROC tables.
        return metric_stats(task, key)
    if (groups := task_groups(task)) is None:
        return empty
    rows = []
    for path in (RESULTS_DIR / task).glob("*/fold*/predictions.csv"):
        cases = pd.read_csv(path, dtype={"case_id": str})
        group = cases["case_id"].map(groups).to_numpy()
        if key == "cindex":
            # Survival task: Cox runs only, whichever command wrote them (D46).
            if (risk := risk_column(cases)) is None:
                continue
            value = within_group_cindex(
                cases["event"].to_numpy(), cases["time"].to_numpy(), risk, group
            )
        else:
            if "score" not in cases:  # nnfb-cox runs (D32): ``risk``, no class score
                continue
            value = within_group_auroc(cases["label"].to_numpy(), cases["score"].to_numpy(), group)
        rows.append({"run": path.parent.parent.name, key: value})
    if not rows:
        return empty
    return pd.DataFrame(rows).groupby("run")[key].agg(["mean", "std", "count"])


def risk_column(cases: pd.DataFrame) -> np.ndarray | None:
    """Cox risk of a predictions.csv: ``risk`` (nnfb-cox, Cox stacking and blends) or
    ``score`` (``nnfb-features`` Cox probes on survival tasks); None without time/event
    (an AUROC run)."""
    if not {"time", "event"} <= set(cases):
        return None
    for column in ("risk", "score"):
        if column in cases:
            return cases[column].to_numpy(float)
    return None


def format_auroc(row: pd.Series, n_folds: int = 5) -> str:
    """``"mean ± std"``, with the fold count if it is not the full set; a single fold
    (e.g. an ``_official`` task, D37) has no std."""
    folds = "" if row["count"] == n_folds else f" (n={int(row['count'])})"
    std = "" if row["count"] == 1 else f" ± {row['std']:.3f}"
    return f"{row['mean']:.3f}{std}{folds}"


def format_stats(stats: pd.DataFrame) -> pd.Series:
    """``"mean ± std"`` per run of a ``*_stats`` table (empty Series if empty)."""
    return stats.apply(format_auroc, axis=1) if len(stats) else pd.Series(dtype=str)


def auroc_summary(task: str, within_group: bool = False) -> pd.Series:
    """``"mean ± std"`` test AUROC per run of TASK (empty if nothing is evaluated)."""
    return format_stats(auroc_stats(task, within_group))


def design_table(
    summaries: dict[str, pd.Series],
    models: tuple[str, ...] = ("cnn", "vit"),
    kinds: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    designs: dict | None = None,
    ref: str | None = "group_prior",
    always: tuple[str, ...] = ("F1", "F2", "F3", "T1", "T1-last", "R1"),
) -> str:
    """Markdown grid: one row per design, one column per task, cells ``CNN / ViT``
    (one value for model-independent rows such as radiomics).

    ``kinds`` gives each task's probe kind (default ``logreg``), ``headers`` its column
    title (default the task name). Rows without any run in these tasks are left out.
    ``designs`` defaults to ``DESIGN_RUNS``; ``ref`` (last row) is left out when None.
    Rows in ``always`` are shown even without runs.
    """
    kinds, headers = kinds or {}, headers or {}
    titles = [headers.get(t, t) for t in summaries]
    lines = ["| ID | " + " | ".join(titles) + " |", "|----|" + "---|" * len(summaries)]
    for design, run in (designs or DESIGN_RUNS).items():
        single = model_independent(run)
        cells, found = [], False
        for task, s in summaries.items():
            p = kinds.get(task, "logreg")
            names = [run(p)] if single else [run(m, p) for m in models]
            found |= any(n in s for n in names)
            cells.append(" / ".join(s.get(n, "-") for n in names))
        if found or design in always:
            lines.append(f"| {design} | " + " | ".join(cells) + " |")
    if ref is not None:
        cells = [s.get(ref, "n/a") for s in summaries.values()]
        lines.append("| ref | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# C-index grid (``<!-- generated: cindex [patterns] -->``): Cox probes of nnfb-cox (D32),
# for tasks with a binary label plus time/event (UPENN). Survival-only tasks (D27) show
# their C-index in the ``design`` grid instead.
COX_DESIGN_RUNS = {
    "F1": lambda m, p: f"{m}_frozen_mean_cox",
    "F2": lambda m, p: f"{m}_frozen_roi_mean_cox",
    "F3": lambda m, p: f"{m}_frozen_roi_margin_mean_cox",
    "R1": lambda p: "radiomics_original_cox",
    **slice_rows("B", ("dinov2", "dinov2_3p"), "cox"),
    "B8": lambda p: "dinov2_frozen_roi_mean_l2_cox",
    "B9": lambda p: "dinov2_3p_frozen_roi_mean_l2_cox",
    **slice_rows("B", DINOV2_BASE_MODELS, "cox", first=10),
    **slice_rows("C", CURIA_MODELS, "cox"),
    **slice_rows("C", CURIA_512_MODELS, "cox", first=13),
    **slice_rows("G", CTFM_ROW_MODELS, "cox"),
    **slice_rows("H", FOMO25_ROW_MODELS, "cox"),
    "ref-age": lambda p: "covariates_age_cox",
    "ref-age+hpv": lambda p: "covariates_age_hpv_cox",
    "ref-site": lambda p: "covariates_group_cox",
}


def cindex_stats(task: str, within_group: bool = False) -> pd.DataFrame:
    """Test C-index ``mean``, ``std`` and fold ``count`` per Cox run of TASK (empty if none).

    ``within_group`` recomputes each fold's C-index from its ``predictions.csv`` over pairs
    from the same group only (``within_group_cindex``, D35; tasks with a ``group`` column).
    """
    empty = pd.DataFrame(columns=["mean", "std", "count"])
    if not within_group:
        paths = (RESULTS_DIR / task).glob("*/fold*/metrics.json")
        rows = [r for p in paths if "cindex" in (r := json.loads(p.read_text()))]
    elif (groups := task_groups(task)) is None:
        return empty
    else:
        from nnfoundation_bench.modeling.cox_probe import within_group_cindex

        rows = []
        for path in (RESULTS_DIR / task).glob("*/fold*/predictions.csv"):
            cases = pd.read_csv(path, dtype={"case_id": str})
            if (risk := risk_column(cases)) is None:  # AUROC runs
                continue
            c = within_group_cindex(
                cases["time"].to_numpy(float),
                cases["event"].to_numpy(int),
                risk,
                cases["case_id"].map(groups).to_numpy(),
            )
            rows.append({"run": path.parent.parent.name, "cindex": c})
    if not rows:
        return empty
    return pd.DataFrame(rows).groupby("run")["cindex"].agg(["mean", "std", "count"])


def cindex_summary(task: str, within_group: bool = False) -> pd.Series:
    """``"mean ± std"`` test C-index per Cox run of TASK (empty if none)."""
    stats = cindex_stats(task, within_group)
    return stats.apply(format_auroc, axis=1) if len(stats) else pd.Series(dtype=str)


def adjusted_table(task: str) -> str:
    """Image + covariate blends (D36) of TASK next to their parts: for every
    ``<image>_plus_<columns>`` run, the rows ``covariates_<columns>``, ``<image>`` and the
    blend, with AUROC and C-index (plus within-centre columns for tasks with groups);
    survival-only tasks show the C-index columns only."""
    has_groups = task_groups(task) is not None
    survival_only = survival_table(task) is not None  # C-index only (D46)
    stats = {"C-index": cindex_stats(task)}
    if not survival_only:
        stats["AUROC"] = auroc_stats(task)
    if has_groups:
        stats["Within-centre C-index"] = cindex_stats(task, within_group=True)
        if not survival_only:
            stats["Within-centre AUROC"] = auroc_stats(task, within_group=True)
    columns = [c for c in ("AUROC", "Within-centre AUROC", "C-index", "Within-centre C-index")
               if c in stats]  # fmt: skip
    runs = {r for s in stats.values() for r in s.index}
    stems = []
    for blend_stem in sorted({r.rsplit("_", 1)[0] for r in runs if "_plus_" in r}):
        image, covariates = blend_stem.split("_plus_")
        for stem in (f"covariates_{covariates}", image, blend_stem):
            if stem not in stems:
                stems.append(stem)
    if not stems:
        return "No results yet."
    header = "| Run | " + " | ".join(columns) + " |"
    lines = [header, "|" + "---|" * (len(columns) + 1)]
    for stem in stems:
        cells = []
        for col in columns:
            run = stem + ("_cox" if col.endswith("C-index") else "_logreg")
            if (
                col == "AUROC"
                and stem.startswith("covariates_group")
                and run not in stats[col].index
            ):
                run = "group_prior"  # centre alone, same thing as a logistic probe on group
            s = stats[col]
            cells.append(format_auroc(s.loc[run]) if run in s.index else "-")
        lines.append(f"| `{stem}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def design_ids(models: tuple[str, ...] = ("cnn", "vit"), kind: str = "logreg") -> dict[str, str]:
    """Run name -> design ID (``F1``...), plus ``ref`` for ``group_prior``."""
    ids = {"group_prior": "ref"}
    for design, run in DESIGN_RUNS.items():
        single = model_independent(run)
        for name in [run(kind)] if single else [run(m, kind) for m in models]:
            ids[name] = design
    return ids


def runs_table(
    stats: pd.DataFrame,
    within: pd.DataFrame | None = None,
    kind: str = "logreg",
    metric: str = "AUROC",
) -> str:
    """Markdown table of every run of one task, best mean first; with ``within``
    (within-group metric per run), a second metric column."""
    ids = design_ids(kind=kind)
    header = f"| Run | Design | {metric} |"
    header += f" Within-centre {metric} |" if within is not None else ""
    lines = [header, "|" + "---|" * header.count(" |")]
    for run, row in stats.sort_values("mean", ascending=False).iterrows():
        line = f"| `{run}` | {ids.get(run, '')} | {format_auroc(row)} |"
        if within is not None:
            line += f" {format_auroc(within.loc[run]) if run in within.index else '-'} |"
        lines.append(line)
    return "\n".join(lines)


# Organ tasks (D43): F1-F3 probes, radiomics (R1), the 2D slice encoders (B, C rows; D44) and
# CT-FM (G rows, D45) and FOMO25 (H rows, D47), three metrics per task
# (``<!-- generated: multiclass -->``).
MULTICLASS_DESIGNS = {
    k: run for k, run in DESIGN_RUNS.items() if k in ("F1", "F2", "F3", "R1") or k[0] in "BCGH"
}
MULTICLASS_METRICS = {
    "balanced_accuracy": "balanced accuracy",
    "accuracy": "accuracy",
    "auroc_macro": "macro AUROC",
}


def multiclass_table(tasks: list[str]) -> str:
    """Design grid of organ tasks: one column per (task, metric), cells ``CNN / ViT`` (one
    value for model-independent rows). F1-F3 always, other rows only with results."""
    summaries, headers = {}, {}
    for task in tasks:
        for key, label in MULTICLASS_METRICS.items():
            column = f"{task}:{key}"
            summaries[column] = format_stats(metric_stats(task, key))
            headers[column] = f"{task} ({label})"
    return design_table(
        summaries, headers=headers, designs=MULTICLASS_DESIGNS, ref=None, always=("F1", "F2", "F3")
    )


# Model comparison at one fixed design per model (D50, ``<!-- generated: models roi|whole -->``):
# column title and feature model; 3 planes for the 2D encoders, the 192^3 crop for CT-FM,
# the [mu_shared, mu_modality] latent for FOMO25. Radiomics (ROI only) is in the ROI table.
COMPARED_MODELS = (
    ("CNN", "cnn"),
    ("ViT", "vit"),
    ("DINOv2 ViT-L", "dinov2_3p"),
    ("DINOv2 ViT-B", "dinov2_base_3p"),
    ("Curia", "curia_3p"),
    ("Curia-2", "curia2_3p"),
    ("CT-FM", "ctfm"),
    ("FOMO25", "fomo25_latent"),
)
COMPARED_POOLINGS = {"roi": "roi_mean", "whole": "mean"}


def models_table(tasks: list[str], design: str) -> str:
    """Markdown grid: one row per task, one column per model at its fixed design (D50),
    cells ``mean ± std`` of the task's metric, the best mean of the row in bold. Tasks
    without any of these runs are left out; empty string if none has."""
    pooling = COMPARED_POOLINGS[design]
    columns = [(title, lambda p, m=m: f"{m}_frozen_{pooling}_{p}") for title, m in COMPARED_MODELS]
    if design == "roi":
        columns.insert(2, ("Radiomics", lambda p: f"radiomics_original_{p}"))
    ids = design_ids()
    titles = [f"{title} ({ids[run('logreg')]})" for title, run in columns]
    lines = ["| Task | " + " | ".join(titles) + " |", "|---|" + "---|" * len(columns)]
    for task in tasks:
        stats = auroc_stats(task)
        names = [run(probe_kind(task)) for _, run in columns]
        present = [n for n in names if n in stats.index]
        if not present:
            continue
        best = max(round(stats.loc[n, "mean"], 3) for n in present)
        cells = []
        for n in names:
            if n not in stats.index:
                cells.append("-")
                continue
            cell = format_auroc(stats.loc[n])
            cells.append(f"**{cell}**" if round(stats.loc[n, "mean"], 3) == best else cell)
        label = metric_label(task)
        title = task if label == "AUROC" else f"{task} ({label})"
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines) if len(lines) > 2 else ""


# Generated blocks in a markdown file (task patterns are shell globs, default: all):
#   <!-- generated: design [patterns...] -->         ...  <!-- end generated -->
#   <!-- generated: design-within [patterns...] -->  ...  <!-- end generated -->
#   <!-- generated: runs <task> -->                  ...  <!-- end generated -->
#   <!-- generated: cindex [patterns...] -->         ...  <!-- end generated -->
#   <!-- generated: cindex-within [patterns...] -->  ...  <!-- end generated -->
#   <!-- generated: adjusted <task> -->              ...  <!-- end generated -->
#   <!-- generated: multiclass [patterns...] -->     ...  <!-- end generated -->
#   <!-- generated: models roi|whole [patterns...] --> ... <!-- end generated -->
#   <!-- generated: timing <task> -->               ...  <!-- end generated -->
# timing: seconds per case of each frozen model (``nnfb-features time``, D51).
# models: one row per task, one column per model at its fixed design (D50), any metric.
# design / design-within / runs: binary and survival tasks; organ tasks (D43) only show in
# multiclass (balanced accuracy, accuracy, macro AUROC).
# design-within: within-centre AUROC, for the tasks that have a group column.
# cindex: C-index of the nnfb-cox probes (D32), for tasks with a binary label plus
# time/event; survival-only tasks (D27) show their C-index in the design grids.
# cindex-within: within-centre C-index of those (D35). adjusted: image + covariate
# blends (D36).
GENERATED_BLOCK = re.compile(
    r"(?P<open><!-- generated: (?P<spec>[^>]*?) -->\n).*?(?P<close><!-- end generated -->)",
    re.DOTALL,
)


def match_tasks(patterns: list[str]) -> list[str]:
    """Tasks with results whose name matches one of the glob ``patterns`` (all if none)."""
    tasks = sorted(p.name for p in RESULTS_DIR.iterdir() if p.is_dir())
    return [t for t in tasks if not patterns or any(fnmatch(t, p) for p in patterns)]


def render_block(spec: str) -> str:
    kind, *args = spec.split()
    if kind == "multiclass":
        tasks = [t for t in match_tasks(args) if is_organ_task(t)]
        return multiclass_table(tasks) if tasks else "No results yet."
    if kind in ("design", "design-within"):
        within = kind == "design-within"
        tasks = [
            t
            for t in match_tasks(args)
            if not is_organ_task(t) and (not within or task_groups(t) is not None)
        ]
        if not tasks:
            return "No results yet."
        return design_table(
            {task: auroc_summary(task, within) for task in tasks},
            kinds={task: probe_kind(task) for task in tasks},
            headers={t: f"{t} ({metric_label(t)})" for t in tasks if metric_label(t) != "AUROC"},
        )
    if kind in ("cindex", "cindex-within"):
        within = kind == "cindex-within"
        tasks = [t for t in match_tasks(args) if not within or task_groups(t) is not None]
        summaries = {t: cindex_summary(t, within) for t in tasks}
        summaries = {t: s for t, s in summaries.items() if len(s)}
        if not summaries:
            return "No results yet."
        return design_table(summaries, designs=COX_DESIGN_RUNS, ref=None)
    if kind == "models" and args and args[0] in COMPARED_POOLINGS:
        return models_table(match_tasks(args[1:]), args[0]) or "No results yet."
    if kind == "timing" and len(args) == 1:
        from nnfoundation_bench.modeling.timing import timing_table

        return timing_table(args[0])
    if kind == "adjusted" and len(args) == 1:
        return adjusted_table(args[0])
    if kind == "runs" and len(args) == 1:
        task = args[0]
        if is_organ_task(task):
            return f"{task} is an organ task: see its multiclass block."
        stats = auroc_stats(task)
        if not len(stats):
            return "No results yet."
        within = auroc_stats(task, within_group=True) if task_groups(task) is not None else None
        return runs_table(stats, within, kind=probe_kind(task), metric=metric_label(task))
    raise ValueError(f"Unknown generated block: {spec!r}")


def update_generated(text: str, render=render_block) -> str:
    """Replace the body of every generated block of ``text`` with ``render(spec)``."""
    return GENERATED_BLOCK.sub(lambda m: f"{m['open']}{render(m['spec'])}\n{m['close']}", text)


def _organ_tasks_only(pattern: str) -> list[str]:
    """Registered tasks matching the glob ``pattern`` if they are all organ tasks, else []."""
    matched = [n for n in TASKS if fnmatch(n, pattern)]
    return matched if matched and all(TASKS[n].organ_task for n in matched) else []


@app.command()
def table(
    tasks: Annotated[
        list[str] | None, typer.Argument(help="Task globs (default: all with results)")
    ] = None,
    update: Annotated[
        Path | None,
        typer.Option(help="Rewrite the generated blocks of this markdown file instead"),
    ] = None,
    within: Annotated[
        bool, typer.Option(help="Within-centre AUROC (tasks with a group column)")
    ] = False,
) -> None:
    """Design-benchmark grid (markdown) from every task's results; ref = group_prior.

    With ``--update docs/progress.md``, every ``<!-- generated: ... -->`` block of the
    file is rebuilt from outputs/results, so result tables never come from memory.
    """
    if update is not None:
        update.write_text(update_generated(update.read_text()))
        logger.success(f"Updated the generated tables of {update}")
        return
    # Patterns that select organ tasks alone get the multiclass grid (they have no centres,
    # so --within refuses them); broader ones (``*_official``) are fine, the design grids
    # skip organ tasks.
    organ = {p: _organ_tasks_only(p) for p in tasks or []}
    if within:
        refuse_organ_tasks(
            *(n for names in organ.values() for n in names), what="within-centre AUROC"
        )
    organ_only = bool(tasks) and all(organ.values())
    kind = "multiclass" if organ_only else "design-within" if within else "design"
    typer.echo(render_block(" ".join([kind, *(tasks or [])])))


if __name__ == "__main__":
    app()
