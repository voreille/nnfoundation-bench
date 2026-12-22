"""Pretrained checkpoints (Hugging Face, pinned revisions): nnFoundation (3D), the 2D
encoders used slice-wise as baselines (D38, D40) and CT-FM (3D, D45); and checkpoints from
GitHub releases, pinned by sha256: FOMO25 (3D brain MRI, D47)."""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from nnfoundation_bench.config import PRETRAINED_DIR


@dataclass(frozen=True)
class Pretrained:
    repo: str
    revision: str
    # Peak fine-tuning learning rate for classification (paper, Table 1).
    lr: float

    @property
    def path(self) -> Path:
        return PRETRAINED_DIR / self.repo.split("/")[-1] / "checkpoint_final.pth"


MODELS = {
    "cnn": Pretrained(
        "MIC-DKFZ/nnFoundationCNN", "f443c09319988e833b3d9589bf95909e4443d7b2", lr=3e-4
    ),
    "vit": Pretrained(
        "MIC-DKFZ/nnFoundationViT", "c691f2115140458ec64017712eb8ebbc8dde6ae4", lr=1e-4
    ),
}


def get_checkpoint(name: str) -> Path:
    """Local path of the ``name`` checkpoint, downloading it on first use."""
    model = MODELS[name]
    if not model.path.exists():
        from huggingface_hub import hf_hub_download

        logger.info(f"Downloading {model.repo}@{model.revision[:8]}")
        for filename in ("checkpoint_final.pth", "adaptation_plan.json"):
            hf_hub_download(
                model.repo, filename, revision=model.revision, local_dir=model.path.parent
            )
    return model.path


@dataclass(frozen=True)
class HubModel:
    """A Hugging Face model (``transformers`` or plain safetensors), stored as a snapshot of
    its repo."""

    repo: str
    revision: str

    @property
    def path(self) -> Path:
        return PRETRAINED_DIR / self.repo.split("/")[-1]


# 2D encoders (natural images), run slice by slice on the crops (D38). DINOv3 is gated
# (access pending), so DINOv2 ViT-L/14 with registers comes first.
HUB_MODELS = {
    "dinov2": HubModel(
        "facebook/dinov2-with-registers-large", "e4c89a4e05589de9b3e188688a303d0f3c04d0f3"
    ),
    # The same at ViT-B/14, the size of Curia and Curia-2 (D49).
    "dinov2_base": HubModel(
        "facebook/dinov2-with-registers-base", "a1d738ccfa7ae170945f210395d99dde8adb1805"
    ),
    # Radiology 2D encoders (Raidium, DINOv2 ViT-B on CT and MR slices, D40). Gated with
    # automatic approval: accept the terms on the model page, then log in (`hf auth login`).
    "curia": HubModel("raidium/curia", "9657dc56276bc6c9503ef6f8d060879c8bee482f"),
    "curia2": HubModel("raidium/curia-2", "645f566dd9e002505691178917cee265b491c7f7"),
    # CT-FM, 3D CT encoder (MONAI SegResEncoder, Apache-2.0, not gated; D45).
    "ctfm": HubModel(
        "project-lighter/ct_fm_feature_extractor", "527b0d1c262b433396c85ff2de84c427b26945a1"
    ),
}


def get_hub_model(name: str) -> Path:
    """Local snapshot of the ``name`` hub model, downloading it on first use."""
    model = HUB_MODELS[name]
    if not (model.path / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        logger.info(f"Downloading {model.repo}@{model.revision[:8]}")
        snapshot_download(
            model.repo,
            revision=model.revision,
            local_dir=model.path,
            allow_patterns=["*.json", "model.safetensors", "LICENSE"],
        )
    return model.path


@dataclass(frozen=True)
class ReleaseModel:
    """A checkpoint file from a GitHub release. Releases have no revision pinning, so the file
    is pinned by its sha256."""

    url: str
    sha256: str
    filename: str


RELEASE_MODELS = {
    # FOMO25 brain-MRI encoder (team FOMO2JOMO, arXiv:2601.13166; D47). Lightning checkpoint,
    # 227 MB, mostly optimiser state; only the encoder and the mu heads are loaded.
    "fomo25": ReleaseModel(
        "https://github.com/jbanusco/fomo25/releases/download/v1.0.1/"
        "fomo25_mmunetvae_pretrained.ckpt",
        "1526392907a4983f2ee4100f667f8998cee5cff940440a5051c66ba8959bfd39",
        "fomo25_mmunetvae_pretrained.ckpt",
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_release_model(name: str) -> Path:
    """Local path of the ``name`` release checkpoint (``models/pretrained/<name>/``),
    downloading it on first use (or when the local copy has the wrong checksum). The download
    goes to a temporary file of its own, renamed only once its sha256 matches; on a mismatch
    it is deleted and ValueError is raised. Concurrent first uses (``run_probes.sh`` runs the
    FOMO25 models in parallel) each download and verify their own copy; the atomic renames
    put identical files in place."""
    import requests

    model = RELEASE_MODELS[name]
    folder = PRETRAINED_DIR / name
    path = folder / model.filename
    if path.exists() and _sha256(path) == model.sha256:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=folder, prefix=f".partial.{model.filename}.")
    tmp = Path(tmp_name)
    logger.info(f"Downloading {model.url}")
    try:
        with os.fdopen(fd, "wb") as f, requests.get(model.url, stream=True, timeout=60) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        if (digest := _sha256(tmp)) != model.sha256:
            raise ValueError(f"{model.filename}: sha256 {digest} != pinned {model.sha256}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
