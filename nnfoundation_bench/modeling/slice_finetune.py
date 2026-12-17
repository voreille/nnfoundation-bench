"""Light per-task fine-tuning of the 2D slice encoders, after AnyMC3D (D48).

AnyMC3D (Liu et al., CVPR 2026, arXiv 2512.12887): a frozen 2D foundation model with LoRA
(rank 8, alpha 16) on the patch embedding and the attention projections, each axial
slice's CLS token pooled over slices by attention against one learned task query, and a
linear head, trained per task with a focal loss. Reimplemented here on the encoders of
``slice_features`` (DINOv2, Curia, Curia-2), on the same QC crops, preprocessing and folds
as the frozen probes (B2, C2), so the runs land in the same results tables.

Pooling (``--pooling``):

- ``cls_attention``: AnyMC3D as published, attention over the slices' CLS tokens.
- ``roi_attention``: attention over the patch tokens inside the ROI; each token's logit
  gets ``log`` of its ROI fraction, so with a constant query this is the ROI mean of the
  frozen probes (B2).

``--slices K`` trains on K random slices per case and step (among all slices for
``cls_attention``, among the slices that cross the ROI for ``roi_attention``): ~10x less
compute than all 192 slices, and an augmentation. Validation and test always use every
slice (all, or every ROI slice). ``--head-only`` trains the query and head only, on frozen
features. Heavy imports stay inside the functions.
"""

import json
import math
import time
from dataclasses import dataclass
from typing import Annotated

import numpy as np
import typer
from loguru import logger

from nnfoundation_bench.config import FINETUNED_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from nnfoundation_bench.datasets import get_task
from nnfoundation_bench.modeling.runs import processed_task
from nnfoundation_bench.modeling.slice_features import SLICE_ENCODERS, SliceEncoder

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """Light per-task fine-tuning of the 2D slice encoders (AnyMC3D recipe, D48)."""


POOLINGS = ("cls_attention", "roi_attention")
# LoRA targets in transformers' DINOv2 (also Curia's Dinov2Model): attention projections and
# the patch embedding, as AnyMC3D.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "patch_embeddings.projection"]


@dataclass(frozen=True)
class TrainConfig:
    """AnyMC3D's settings (their appendix, and the AaronC-BME/AnyMC3D reproduction)."""

    lora_rank: int = 8  # 0: frozen backbone, query and head only
    lora_alpha: float = 16.0
    lora_lr: float = 1e-4
    lora_weight_decay: float = 1e-5
    head_lr: float = 1e-3
    head_weight_decay: float = 1e-4
    epochs: int = 50
    batch_cases: int = 2  # cases per optimizer step
    slices: int = 16  # 0: every slice (or every ROI slice)
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    eval_batch: int = 32  # slices per forward pass without gradients


def run_name(model: str, pooling: str, cfg: TrainConfig) -> str:
    """``<model>_<lora|head>_<pooling>[_k<K>]``, e.g. ``dinov2_lora_roi_attention_k16``."""
    kind = "lora" if cfg.lora_rank else "head"
    return f"{model}_{kind}_{pooling}" + (f"_k{cfg.slices}" if cfg.slices else "")


def pick_slices(roi_slices: np.ndarray, n_slices: int, pooling: str, k: int, rng) -> np.ndarray:
    """Sorted slice indices for one training step: all slices (``cls_attention``) or the
    ROI slices (``roi_attention``), subsampled to ``k`` without replacement if ``k``."""
    candidates = np.arange(n_slices) if pooling == "cls_attention" else roi_slices
    if k and len(candidates) > k:
        candidates = np.sort(rng.choice(candidates, k, replace=False))
    return candidates


def token_weights(mask, grid: int):
    """ROI fraction of each token: (n, z-slices) masks (n, a, b) -> (n, grid, grid)."""
    import torch.nn.functional as F

    return F.adaptive_avg_pool2d(mask.float()[:, None], grid)[:, 0]


def attention_pool(tokens, query, log_weights=None):
    """softmax(H q / sqrt(d) [+ log w]) over the rows of H (n, d) -> (d,)."""
    import torch

    logits = tokens @ query / math.sqrt(tokens.shape[-1])
    if log_weights is not None:
        logits = logits + log_weights
    return torch.softmax(logits.float(), 0).to(tokens.dtype) @ tokens


def build_model(name: str, pooling: str, cfg: TrainConfig, device: str):
    """The slice classifier: backbone (LoRA or frozen), task query, linear head."""
    import torch
    from torch import nn
    from transformers import AutoModel

    from nnfoundation_bench.modeling.slice_features import get_hub_model, num_skip_tokens

    encoder = SLICE_ENCODERS[name]
    if encoder.planes != ("axial",):
        raise ValueError(f"{name}: fine-tuning uses axial slices only")
    backbone = AutoModel.from_pretrained(get_hub_model(encoder.weights))
    backbone.requires_grad_(False)
    if cfg.lora_rank:
        from peft import LoraConfig, get_peft_model

        backbone.gradient_checkpointing_enable({"use_reentrant": False})
        lora = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            target_modules=LORA_TARGETS,
            lora_dropout=0.0,
            bias="none",
        )
        backbone = get_peft_model(backbone, lora)

    class SliceClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            dim = backbone.config.hidden_size
            self.query = nn.Parameter(nn.init.trunc_normal_(torch.empty(dim), std=0.02))
            self.head = nn.Linear(dim, 1)
            self.n_skip = num_skip_tokens(backbone)
            self.grid = encoder.size // backbone.config.patch_size

        def tokens(self, x):
            """(n, C, size, size) inputs -> CLS (n, d), patch tokens (n, g, g, d)."""
            hidden = self.backbone(pixel_values=x).last_hidden_state
            patches = hidden[:, self.n_skip :].reshape(len(x), self.grid, self.grid, -1)
            return hidden[:, 0], patches

        def pool(self, cls, patches, weights):
            if pooling == "cls_attention":
                return attention_pool(cls, self.query)
            keep = weights.flatten() > 0
            tokens = patches.reshape(-1, patches.shape[-1])[keep]
            return attention_pool(tokens, self.query, weights.flatten()[keep].log())

    return SliceClassifier().to(torch.device(device))


class CaseStore:
    """Prepared axial volumes and ROI masks of a task's cases, cached in memory (float16:
    ~14 MB + 7 MB per 192^3 case) so epochs do not re-read the NIfTI crops."""

    def __init__(self, task: str, encoder: SliceEncoder, cache: bool = True):
        self.task, self.encoder, self.cache = task, encoder, cache
        self.modality = get_task(task).modality
        self._store: dict[str, tuple] = {}

    def __getitem__(self, case: str):
        if case in self._store:
            return self._store[case]
        import SimpleITK as sitk

        from nnfoundation_bench.modeling.features import _read_b2nd
        from nnfoundation_bench.modeling.slice_features import prepare

        root = processed_task(self.task)
        image = sitk.ReadImage(INTERIM_DATA_DIR / root / "images" / f"{case}.nii.gz")
        volume = prepare(sitk.GetArrayFromImage(image), self.modality, self.encoder)
        mask = _read_b2nd(PROCESSED_DATA_DIR / root / "masks" / f"{case}.b2nd")[0] > 0
        if volume.shape != mask.shape:
            raise ValueError(f"{case}: crop {volume.shape} is not on the mask grid {mask.shape}")
        item = (volume.astype(np.float16), mask, np.flatnonzero(mask.any((1, 2))))
        if self.cache:
            self._store[case] = item
        return item


def case_logit(model, store: CaseStore, case: str, indices, device: str, batch: int):
    """Logit of one case from the slices ``indices`` (gradients if the model trains)."""
    import torch

    from nnfoundation_bench.modeling.slice_features import model_inputs

    volume, mask, _ = store[case]
    enc = store.encoder
    slices = torch.from_numpy(volume[indices].astype(np.float32)).to(device)[:, None]
    weights = token_weights(torch.from_numpy(mask[indices]).to(device), model.grid)
    cls, patches = [], []
    for start in range(0, len(indices), batch):
        x = model_inputs(slices[start : start + batch], enc.size, enc.inputs, enc.clip_min)
        c, p = model.tokens(x)
        cls.append(c)
        patches.append(p)
    pooled = model.pool(torch.cat(cls), torch.cat(patches), weights)
    return model.head(pooled.float()).squeeze(-1)


def predict(model, store, cases, pooling, cfg, device) -> np.ndarray:
    """Scores (sigmoid) of ``cases`` from every slice (``cls_attention``) or ROI slice."""
    import torch

    model.eval()
    scores = []
    with torch.no_grad(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        for case in cases:
            _, mask, roi = store[case]
            indices = np.arange(len(mask)) if pooling == "cls_attention" else roi
            scores.append(
                torch.sigmoid(
                    case_logit(model, store, case, indices, device, cfg.eval_batch)
                ).item()
            )
    return np.array(scores)


def train_fold(
    task, model_name, pooling, cfg: TrainConfig, fold, device, store, seed=0, limit=None
) -> dict:
    """Train on the fold's train cases, keep the epoch with the best val AUROC, score the
    test cases. ``limit`` caps the cases per split (smoke tests)."""
    import torch
    from sklearn.metrics import roc_auc_score
    from torchvision.ops import sigmoid_focal_loss

    from nnfoundation_bench.modeling.features import task_labels

    cases, y, splits = task_labels(task)
    label = dict(zip(cases, y.tolist(), strict=True))
    split = {k: list(v)[:limit] for k, v in splits[fold].items()}
    torch.manual_seed(seed + fold)
    rng = np.random.default_rng(seed + fold)
    model = build_model(model_name, pooling, cfg, device)
    lora = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [
        {
            "params": [model.query, *model.head.parameters()],
            "lr": cfg.head_lr,
            "weight_decay": cfg.head_weight_decay,
        },
    ]
    if lora:
        groups.append({"params": lora, "lr": cfg.lora_lr, "weight_decay": cfg.lora_weight_decay})
    optimizer = torch.optim.AdamW(groups)
    steps = cfg.epochs * math.ceil(len(split["train"]) / cfg.batch_cases)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps, 1))
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    logger.info(
        f"{task} fold {fold} {run_name(model_name, pooling, cfg)}: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M trainable, "
        f"{len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test"
    )
    # Read every case once first, so the epoch times below are training only.
    start = time.time()
    for case in (c for part in split.values() for c in part):
        store[case]
    logger.info(f"cases loaded in {time.time() - start:.0f} s")
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best = {"val_auroc": -1.0, "epoch": -1, "state": None}
    train_seconds = []
    y_val = np.array([label[c] for c in split["val"]])
    for epoch in range(cfg.epochs):
        model.train()
        tic = time.time()
        order = rng.permutation(split["train"])
        losses = []
        for step in range(0, len(order), cfg.batch_cases):
            batch = order[step : step + cfg.batch_cases]
            loss = 0.0
            for case in batch:
                _, mask, roi = store[case]
                indices = pick_slices(roi, len(mask), pooling, cfg.slices, rng)
                with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                    logit = case_logit(model, store, case, indices, device, len(indices))
                target = torch.tensor(float(label[case]), device=device)
                loss = loss + sigmoid_focal_loss(
                    logit.float(), target, cfg.focal_alpha, cfg.focal_gamma, "mean"
                ) / len(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        train_seconds.append(time.time() - tic)
        tic = time.time()
        val = predict(model, store, split["val"], pooling, cfg, device)
        val_auroc = roc_auc_score(y_val, val) if len(set(y_val)) > 1 else float("nan")
        logger.info(
            f"epoch {epoch}: train loss {np.mean(losses):.4f}, val AUROC {val_auroc:.4f} "
            f"({train_seconds[-1]:.0f} s train, {time.time() - tic:.0f} s val)"
        )
        if not val_auroc <= best["val_auroc"]:  # also keeps the first epoch if val is NaN
            state = model.state_dict()
            state = {k: v.detach().cpu().clone() for k, v in state.items() if k in trainable}
            best = {"val_auroc": val_auroc, "epoch": epoch, "state": state}
    model.load_state_dict(best["state"], strict=False)
    test = predict(model, store, split["test"], pooling, cfg, device)
    return {
        "split": split,
        "scores": test,
        "labels": np.array([label[c] for c in split["test"]]),
        "val_auroc": best["val_auroc"],
        "best_epoch": best["epoch"],
        "state": best["state"],
        "peak_gpu_gb": (
            torch.cuda.max_memory_allocated(device) / 1e9
            if torch.device(device).type == "cuda"
            else 0.0
        ),
        "seconds_per_epoch": float(np.mean(train_seconds)),  # training only, without val
    }


@app.command()
def train(
    task: str,
    model: str = typer.Option("dinov2", help=f"Slice encoder: {', '.join(SLICE_ENCODERS)}"),
    pooling: str = typer.Option("roi_attention", help=f"One of {', '.join(POOLINGS)}"),
    folds: Annotated[list[int] | None, typer.Option("--fold", help="Folds (default: all)")] = None,
    slices: int = typer.Option(16, help="Random slices per case and step; 0 = all"),
    lora: bool = typer.Option(
        True, "--lora/--head-only", help="LoRA on the backbone, or query + head only (frozen)"
    ),
    epochs: int = typer.Option(50, help="Epochs over the train cases"),
    device: str = typer.Option("cuda:0", help="Torch device"),
    seed: int = typer.Option(0, help="Seed (plus the fold)"),
    limit: int | None = typer.Option(None, help="Cases per split (smoke tests only)"),
) -> None:
    """Fine-tune a slice encoder per fold of TASK (AnyMC3D recipe) and score the test cases."""
    from nnfoundation_bench.modeling.features import save_fold, task_labels
    from nnfoundation_bench.modeling.survival import survival_table

    if pooling not in POOLINGS:
        raise typer.BadParameter(f"--pooling must be one of {POOLINGS}")
    if survival_table(task) is not None:
        raise typer.BadParameter(f"{task} is a survival task: classification only for now")
    cfg = TrainConfig(lora_rank=8 if lora else 0, epochs=epochs, slices=slices)
    # Smoke runs (``--limit``) get their own name so they never mix with real results.
    run = run_name(model, pooling, cfg) + (f"_smoke{limit}" if limit else "")
    store = CaseStore(task, SLICE_ENCODERS[model])
    n_folds = len(task_labels(task)[2])
    for fold in folds if folds is not None else range(n_folds):
        out = train_fold(task, model, pooling, cfg, fold, device, store, seed, limit)
        ckpt_dir = FINETUNED_DIR / task / "slice_finetune" / run / str(fold)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        import torch

        torch.save(out["state"], ckpt_dir / "best.pt")
        (ckpt_dir / "config.json").write_text(json.dumps(cfg.__dict__ | {"pooling": pooling}))
        info = {"val_auroc": out["val_auroc"], "best_epoch": out["best_epoch"]}
        info |= {k: round(out[k], 2) for k in ("peak_gpu_gb", "seconds_per_epoch")}
        info |= {"config": cfg.__dict__ | {"pooling": pooling}, "limit": limit}
        auroc = save_fold(
            task, run, fold, out["split"]["test"], out["labels"], out["scores"], info
        )
        logger.success(
            f"{run} fold {fold}: test AUROC {auroc:.4f} (best epoch {out['best_epoch']}, "
            f"peak GPU {out['peak_gpu_gb']:.1f} GB, {out['seconds_per_epoch']:.0f} s per epoch)"
        )


if __name__ == "__main__":
    app()
