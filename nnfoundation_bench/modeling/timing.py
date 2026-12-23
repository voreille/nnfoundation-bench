"""Computation time of every frozen feature model (``nnfb-features time``, D51).

Times the code path of ``nnfb-features extract`` (and radiomics) on the first cases of a
task, one sample after the other on one device, split into three phases:

- ``load``: reading the sample from disk (prepared crop and mask, plus the QC crop in
  physical units for the encoders that read it; radiomics: both NIfTI files);
- ``forward``: the encoder, up to the feature map on ``device`` (radiomics: pyradiomics);
- ``pool``: every pooling of the feature map (none for radiomics).

The first ``warmup`` samples are run and left out (CUDA kernels, caches). Nothing is
written to the features folders: results go to ``outputs/timing/<task>/<model>.json``.
"""

import json
import platform
import statistics
import time
from datetime import date
from pathlib import Path

from loguru import logger

from nnfoundation_bench.config import INTERIM_DATA_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR
from nnfoundation_bench.datasets import get_task
from nnfoundation_bench.modeling.fomo25 import FOMO25_MODELS
from nnfoundation_bench.modeling.runs import is_organ_task
from nnfoundation_bench.modeling.slice_features import SLICE_ENCODERS

TIMING_DIR = OUTPUTS_DIR / "timing"
PHASES = ("load", "forward", "pool")
# One view of every model family: the 2D encoders axial and in 3 planes, CT-FM and FOMO25
# on the 192^3 crop and their native patch (the other FOMO25 features share its forward).
TIMED_MODELS = (
    "cnn", "vit", "radiomics",
    "dinov2", "dinov2_3p", "dinov2_base", "dinov2_base_3p",
    "curia", "curia_3p", "curia2", "curia2_3p",
    "ctfm", "ctfm_native", "fomo25_latent", "fomo25_latent_native",
)  # fmt: skip


def timing_path(task: str, model: str) -> Path:
    return TIMING_DIR / task / f"{model}.json"


def _clock(device: str):
    """Seconds since an arbitrary origin, after the device's queued work has finished."""
    import torch

    cuda = torch.device(device).type == "cuda"

    def now() -> float:
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    return now


def _summary(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def _radiomics_samples(task: str, cases: list[str], now):
    """Per case: (load s, forward s, pool s = 0) of pyradiomics on the QC crop and mask."""
    import SimpleITK as sitk

    from nnfoundation_bench.modeling.radiomics_baseline import (
        FEATURE_SETS,
        _execute,
        extractor_settings,
    )

    settings = extractor_settings(get_task(task).modality)
    qc = INTERIM_DATA_DIR / task
    for case in cases:
        t0 = now()
        image = sitk.ReadImage(qc / "images" / f"{case}.nii.gz")
        mask = sitk.ReadImage(qc / "masks" / f"{case}.nii.gz")
        t1 = now()
        _execute(image, mask, settings, FEATURE_SETS["original"])
        yield t1 - t0, now() - t1, 0.0


def _encoder_samples(task: str, model: str, encoder, cases: list[str], device: str, now, shape):
    """Per case: (load s, forward s, pool s) of ``extract``'s steps for MODEL."""
    from nnfoundation_bench.modeling import features

    modality, roi_names = get_task(task).modality, get_task(task).roi_names
    units = model in SLICE_ENCODERS or model in features.CTFM_MODELS or model in FOMO25_MODELS
    samples = features._crop_cases(PROCESSED_DATA_DIR / task, cases, images=not units)
    for _ in cases:
        t0 = now()
        case, array, mask, _extra = next(samples)
        crop = features.sample_input(task, case, array, mask, model, organ=False)
        t1 = now()
        fmap, mask, margin = features.sample_feature_map(
            model, encoder, crop, mask, modality, device
        )
        t2 = now()
        features.pool_features(fmap, mask, roi_names, l2=model in SLICE_ENCODERS, margin=margin)
        shape[:] = list(fmap.shape)
        yield t1 - t0, t2 - t1, now() - t2


def time_model(task: str, model: str, cases: int = 50, warmup: int = 5, device: str = "cuda:0"):
    """Time MODEL on the first ``warmup + cases`` cases of TASK; returns and writes the
    summary (seconds per case per phase, cases/s, encoder load time, peak GPU memory)."""
    import torch

    if is_organ_task(task):
        raise ValueError(f"{task}: organ tasks crop in memory; time them as throughput instead")
    modality = get_task(task).modality
    if model in FOMO25_MODELS and modality != "MR":
        raise ValueError(f"{model}: FOMO25 is a brain-MRI encoder, {task} is {modality}")
    root = PROCESSED_DATA_DIR / task
    chosen = sorted(json.loads((root / "labels.json").read_text()))[: warmup + cases]
    if len(chosen) <= warmup:
        raise ValueError(f"{task}: {len(chosen)} cases, need more than warmup={warmup}")
    # pyradiomics runs on the CPU, in one process here (extract spreads cases over workers).
    cuda = torch.device(device).type == "cuda" and model != "radiomics"
    now = _clock(device if cuda else "cpu")
    if cuda:
        torch.empty(0, device=device)  # initialise CUDA on this device before its counters
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    shape, info = [], {}
    t0 = now()
    if model == "radiomics":
        rows = _radiomics_samples(task, chosen, now)
        load_s = 0.0
    else:
        from nnfoundation_bench.modeling.features import load_encoder

        encoder, checkpoint, precision, extra = load_encoder(model, device)
        load_s = now() - t0
        info = {"checkpoint": checkpoint, "precision": precision, **extra}
        rows = _encoder_samples(task, model, encoder, chosen, device, now, shape)
    timed = [row for k, row in enumerate(rows) if k >= warmup]
    phases = {p: _summary([row[i] for row in timed]) for i, p in enumerate(PHASES)}
    totals = [sum(row) for row in timed]
    result = {
        "task": task,
        "model": model,
        "device": torch.cuda.get_device_name(device)
        if cuda
        else f"CPU {platform.processor()}".strip(),
        "date": date.today().isoformat(),
        "cases": len(timed),
        "warmup": warmup,
        "encoder_load_s": load_s,
        "seconds_per_case": {**phases, "total": _summary(totals)},
        "cases_per_s": 1 / statistics.fmean(totals),
        "peak_gpu_gb": torch.cuda.max_memory_allocated(device) / 1e9 if cuda else None,
        "feature_map_shape": shape or None,
        "torch": torch.__version__,
        **info,
    }
    out = timing_path(task, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    total = result["seconds_per_case"]["total"]["mean"]
    logger.success(f"{task} / {model}: {total:.3f} s per case ({result['cases_per_s']:.2f}/s)")
    if cuda:
        del rows
        torch.cuda.empty_cache()
    return result


def load_timings(task: str) -> list[dict]:
    """Every timing summary of TASK, in ``TIMED_MODELS`` order, then any other."""
    found = {p.stem: json.loads(p.read_text()) for p in (TIMING_DIR / task).glob("*.json")}
    order = [m for m in TIMED_MODELS if m in found] + sorted(set(found) - set(TIMED_MODELS))
    return [found[m] for m in order]


def timing_table(task: str) -> str:
    """Markdown table of TASK's timings: one row per model, mean seconds per case per
    phase, cases/s, encoder load time and peak GPU memory."""
    rows = load_timings(task)
    if not rows:
        return "No results yet."
    header = (
        "| Model | Total (s/case) | Load | Forward | Pool | Cases/s | Encoder load (s) "
        "| Peak GPU (GB) | Feature map | Device |"
    )
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["seconds_per_case"]
        gpu = "-" if r["peak_gpu_gb"] is None else f"{r['peak_gpu_gb']:.1f}"
        fmap = " x ".join(map(str, r["feature_map_shape"] or [])) or "-"
        lines.append(
            f"| {r['model']} | {s['total']['mean']:.3f} ± {s['total']['std']:.3f} "
            f"| {s['load']['mean']:.3f} | {s['forward']['mean']:.3f} | {s['pool']['mean']:.3f} "
            f"| {r['cases_per_s']:.2f} | {r['encoder_load_s']:.1f} | {gpu} | {fmap} "
            f"| {r['device']} (n={r['cases']}) |"
        )
    return "\n".join(lines)
