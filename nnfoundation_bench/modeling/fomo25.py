"""FOMO25 (team FOMO2JOMO, ``jbanusco/fomo25``; arXiv:2601.13166), a brain-MRI foundation
model used as a frozen encoder (D47): the U-Net encoder of a multi-modal U-Net VAE (14.1M
parameters, 5 stages of 32-512 channels, stride 16), pre-trained on ~60k skull-stripped
brain MRI scans (FOMO-60K) with masked and cross-sequence reconstruction, 64^3 patches.

Four feature types, each on two inputs (``FOMO25_MODELS``):

- ``bottleneck``: the last encoder stage (512 channels), as for the other 3D models.
- ``shared``: ``mu_shared`` (256), the sequence-invariant code. Every stage is average-pooled
  to the bottleneck grid, the five are concatenated in stage order (992 channels) and a 1x1
  conv maps them to 256 (upstream ``mmunetvae.py``). Means, never sampled latents.
- ``modality``: ``mu_modality`` (256), the contrast code, from the same 992 channels.
- ``latent``: ``[mu_shared, mu_modality]`` (512), the decoder's input.

Inputs: the QC crop in MR units scaled to [0, 1] as in pre-training (``to_unit``), then
either the whole 192^3 crop (map 12^3) or its central 64^3, the pre-training patch size
(``_native``, map 4^3). Our crops are (z, y, x) LPS; FOMO25 was trained on RAS volumes, so the
model sees (x, y, z) RAS (``to_ras``) and the map comes back to (z, y, x) LPS (``from_ras``).

The encoder is vendored in plain torch (``fomo25_net``; the upstream package pins numpy<2 and imports yucca);
a strict load of the checkpoint guards the architecture. Torch is imported lazily.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from nnfoundation_bench.modeling import ctfm
from nnfoundation_bench.weights import RELEASE_MODELS, get_release_model

Features = Literal["bottleneck", "shared", "modality", "latent"]


@dataclass(frozen=True)
class Fomo25Input:
    size: tuple[int, int, int]  # model view (z, y, x) at 1 mm, centred in the crop
    features: Features


PROTOCOL_SIZE = (192, 192, 192)
NATIVE_SIZE = (64, 64, 64)  # pre-training patch
FOMO25_MODELS = {
    f"fomo25{'' if f == 'bottleneck' else '_' + f}{suffix}": Fomo25Input(size, f)
    for f in ("bottleneck", "shared", "modality", "latent")
    for suffix, size in (("", PROTOCOL_SIZE), ("_native", NATIVE_SIZE))
}
FOREGROUND_PERCENTILE = 99.0
# Fraction of the intensity range above the minimum still counted as background (D47).
BACKGROUND_TOLERANCE = 1e-5
BF16 = "bf16 autocast"


def checkpoint() -> str:
    """``<owner>/<repo>@<tag>`` of the pinned release (from its download URL)."""
    parts = RELEASE_MODELS["fomo25"].url.split("/")  # https: '' github.com owner repo ...
    return f"{parts[3]}/{parts[4]}@{parts[-2]}"


def precision(device: str) -> str:
    """bf16 autocast on CUDA (the model was trained bf16-mixed), float32 elsewhere."""
    return BF16 if device.startswith("cuda") else "float32"


def to_unit(volume: np.ndarray) -> np.ndarray:
    """FOMO25's pre-training intensities (float32, [0, 1]): foreground = voxels above the
    volume minimum, clipped at the foreground 99th percentile, min-max scaled from the volume
    minimum (D47), background (and NaN) 0. A constant volume gives zeros.

    "Above the minimum" allows ``BACKGROUND_TOLERANCE`` of the intensity range: organ crops
    mapped back from z-scores (``organ_crop_units``) bring the scan's background back a
    float32 rounding error away from the exact pad value."""
    v = np.asarray(volume, np.float32)
    finite = np.isfinite(v)
    values = v if finite.all() else v[finite]
    if not values.size:
        return np.zeros(v.shape, np.float32)
    lo, top = values.min(), values.max()
    foreground = finite & (v > lo + BACKGROUND_TOLERANCE * (top - lo))
    if not foreground.any():
        return np.zeros(v.shape, np.float32)
    hi = np.float32(np.percentile(v[foreground], FOREGROUND_PERCENTILE))
    out = np.minimum(v, hi)  # a copy: the caller's array stays as is
    out -= lo
    out /= hi - lo  # hi > lo: the percentile of values above lo
    out[~foreground] = 0.0
    return out


def to_ras(volume):
    """(z, y, x) LPS array -> (x, y, z) RAS view (x: L -> R, y: P -> A)."""
    return np.flip(np.asarray(volume).transpose(2, 1, 0), (0, 1))


def from_ras(fmap):
    """(C, x, y, z) RAS map -> (C, z, y, x) LPS; the inverse of ``to_ras`` per channel."""
    return np.flip(np.asarray(fmap), (1, 2)).transpose(0, 3, 2, 1)


def view_box(shape: tuple[int, ...], size: tuple[int, int, int]) -> tuple[slice, ...]:
    """Centred (z, y, x) box of ``size`` in a crop of ``shape`` (``ctfm.view_box``)."""
    return ctfm.view_box(shape, ctfm.CTFMInput(1, size))


def native_view(volume: np.ndarray, mask: np.ndarray, size: tuple[int, int, int]):
    """Centred ``size`` sub-crop of ``volume`` and ``mask`` (``ctfm.native_view``)."""
    return ctfm.native_view(volume, mask, ctfm.CTFMInput(1, size))


def __getattr__(name: str):
    """``FomoEncoder`` and ``FomoFeatures`` (``fomo25_net``) on first use: torch stays lazy."""
    if name in ("FomoEncoder", "FomoFeatures"):
        from nnfoundation_bench.modeling import fomo25_net

        return getattr(fomo25_net, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Checkpoint tensors loaded (``model.`` stripped); the decoder and other heads are ignored.
LOADED_PREFIXES = ("encoder.", "conv_mu_shared.", "conv_mu_modality.")


def build_fomo25(device: str):
    """FOMO25 encoder + mu heads with the pinned checkpoint (``weights_only`` load, strict),
    in eval mode and frozen."""
    import torch

    from nnfoundation_bench.modeling.fomo25_net import FomoFeatures

    path = get_release_model("fomo25")
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    state = {
        key: value
        for k, value in state.items()
        if (key := k.removeprefix("model.")) != k and key.startswith(LOADED_PREFIXES)
    }
    model = FomoFeatures()
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model.eval().to(device)


def fomo25_feature_map(model, volume: np.ndarray, features: str, device: str) -> np.ndarray:
    """(C, gz, gy, gx) float32 LPS map of a (z, y, x) LPS volume in [0, 1], cut to the view:
    the model sees it as RAS. Precision as ``precision(device)``."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(to_ras(volume), np.float32))[None, None]
    bf16 = precision(device) == BF16
    with (
        torch.no_grad(),
        torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16),
    ):
        fmap = model(x.to(device), features)[0].float().cpu().numpy()
    return np.ascontiguousarray(from_ras(fmap))
