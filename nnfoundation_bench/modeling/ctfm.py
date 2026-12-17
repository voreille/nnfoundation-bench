"""CT-FM (Pai et al., arXiv:2501.09001), a 3D CT foundation model used as a frozen encoder
(D45): MONAI ``SegResEncoder`` (77.8M parameters, SimCLR-style pre-training on 148k CT
scans), 512 channels at stride 16.

Inputs come from the QC crops in physical units (HU / SUV / MR), mapped to [0, 1]
(``to_unit``), then cut to the model's view (``native_view``):

- ``ctfm``: the 192^3 crop at 1 mm, as for every other model -> map (512, 12, 12, 12).
- ``ctfm_native``: CT-FM's pre-training patch, 24 x 128 x 128 voxels of 3 x 1 x 1 mm: the
  central 72 x 128 x 128 mm of the crop with z averaged over blocks of 3 slices -> map
  (512, 2, 8, 8). ROI poolings use the 1 mm mask of the same region.

Our crops are (z, y, x) LPS arrays, the SPL axis order CT-FM was trained on: no
reorientation. Heavy imports (torch, monai) stay inside the functions.
"""

from dataclasses import dataclass

import numpy as np

from nnfoundation_bench.modeling.slice_features import MR_PERCENTILES, WINDOWS
from nnfoundation_bench.weights import HUB_MODELS, get_hub_model


@dataclass(frozen=True)
class CTFMInput:
    z_block: int  # slices (1 mm) averaged into one model slice
    size: tuple[int, int, int]  # model input (z, y, x)


CTFM_MODELS = {
    "ctfm": CTFMInput(1, (192, 192, 192)),
    "ctfm_native": CTFMInput(3, (24, 128, 128)),
}
# CT-FM's own intensity window (``ScaleIntensityRange(-1024, 2048, 0, 1, clip=True)``).
CT_WINDOW = (-1024.0, 2048.0)
# Out of domain (PET, MR): the 2D encoders' SUV 0-20 window and MR per-volume percentiles
# (``slice_features``, D38). ASSUMPTION, D45.
PET_WINDOW = WINDOWS["PT"]
# MONAI ``SegResEncoder`` arguments of the checkpoint's config.json.
ENCODER_ARGS = {
    "spatial_dims": 3,
    "in_channels": 1,
    "init_filters": 32,
    "blocks_down": (1, 2, 2, 4, 4),
}


def checkpoint() -> str:
    model = HUB_MODELS["ctfm"]
    return f"{model.repo}@{model.revision}"


def to_unit(volume: np.ndarray, modality: str) -> np.ndarray:
    """``volume`` in physical units mapped to [0, 1] (float32): CT and PET by a fixed window,
    MR by its own percentiles. ValueError for another modality."""
    if modality == "CT":
        lo, hi = CT_WINDOW
    elif modality == "PT":
        lo, hi = PET_WINDOW
    elif modality == "MR":
        lo, hi = np.nanpercentile(volume, MR_PERCENTILES)
    else:
        raise ValueError(f"CT-FM inputs: unknown modality {modality!r} (CT, PT or MR)")
    out = np.asarray(volume).astype(np.float32)  # a copy: the caller's array stays as is
    out -= np.float32(lo)
    out /= np.float32(max(hi - lo, 1e-8))
    return np.clip(out, 0.0, 1.0, out=out)


def view_box(shape: tuple[int, ...], spec: CTFMInput) -> tuple[slice, ...]:
    """Centred (z, y, x) box of the 1 mm crop ``shape`` that ``spec`` sees (the centre
    rounds down on odd margins). ValueError if the crop is smaller than the view."""
    extent = (spec.size[0] * spec.z_block, *spec.size[1:])
    if len(shape) != len(extent) or any(s < e for s, e in zip(shape, extent, strict=True)):
        raise ValueError(f"Crop {tuple(shape)} is smaller than the CT-FM view {extent}")
    return tuple(slice((s - e) // 2, (s - e) // 2 + e) for s, e in zip(shape, extent, strict=True))


def native_view(
    volume: np.ndarray, mask: np.ndarray, spec: CTFMInput
) -> tuple[np.ndarray, np.ndarray]:
    """Centred sub-crop of ``volume`` and ``mask`` (z, y, x, 1 mm) covering ``spec``: the
    volume with z averaged over blocks of ``spec.z_block`` slices (shape ``spec.size``), the
    mask at 1 mm (``size[0] * z_block``, ``size[1]``, ``size[2]``). ValueError if the crop is
    smaller than the view."""
    if volume.shape != mask.shape:
        raise ValueError(f"Crop {volume.shape} and mask {mask.shape} differ in shape")
    box = view_box(volume.shape, spec)
    sub = volume[box]
    if spec.z_block > 1:
        sub = sub.reshape(spec.size[0], spec.z_block, *spec.size[1:]).mean(axis=1)
    return sub.astype(np.float32, copy=False), mask[box]


def build_ctfm(device: str):
    """CT-FM encoder with the pinned weights (strict load), in eval mode and frozen."""
    from monai.networks.nets.segresnet_ds import SegResEncoder
    from safetensors.torch import load_file

    model = SegResEncoder(**ENCODER_ARGS)
    state = load_file(str(get_hub_model("ctfm") / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model.eval().to(device)


def ctfm_feature_map(model, volume: np.ndarray, device: str) -> np.ndarray:
    """(512, gz, gy, gx) float32 last-stage map of a (z, y, x) volume in [0, 1]."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(volume, np.float32))[None, None].to(device)
    with torch.no_grad():
        return model(x)[-1][0].float().cpu().numpy()
