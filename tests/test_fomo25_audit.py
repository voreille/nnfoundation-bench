"""Audit tests for FOMO25 (issue #10): behaviour the frozen ``test_fomo25.py`` leaves open.

Each test names the wrong implementation it catches. No network, no real weights.
"""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from nnfoundation_bench.modeling import features
from tests.test_ctfm import _write_task
from tests.test_fomo25 import (
    FILENAME,
    MR_TASK,
    FakeFomo,
    _FakeResponse,
    _mr_crop,
    _patch_downloads,
    _patch_fomo,
)


def test_to_unit_scales_from_the_volume_minimum_not_zero_or_the_foreground_minimum():
    """Catches ``v / p99`` (no min subtraction) and min-max from the foreground minimum: the
    frozen tests use a background of 0 and cannot tell them apart (D47)."""
    from nnfoundation_bench.modeling import fomo25

    background = np.full(1000, -50.0)
    foreground = np.concatenate([np.linspace(10.0, 100.0, 980), np.full(20, 1000.0)])
    volume = np.concatenate([background, foreground]).astype(np.float32)

    out = fomo25.to_unit(volume)

    hi = np.percentile(foreground.astype(np.float32), 99.0)
    expected = (np.minimum(foreground, hi) - (-50.0)) / (hi - (-50.0))
    assert (out[:1000] == 0.0).all()
    np.testing.assert_allclose(out[1000:], expected, rtol=1e-5, atol=1e-6)
    assert out[1000] > 0.05  # 60 / 1050: not 0 as from the foreground minimum


def test_get_release_model_redownloads_a_local_file_with_a_wrong_checksum(tmp_path, monkeypatch):
    """Catches ``if path.exists(): return path`` (no checksum check on the existing file)."""
    from nnfoundation_bench import weights

    payload = b"good fomo25 checkpoint " * 1000
    folder, calls, url = _patch_downloads(
        tmp_path, monkeypatch, payload, hashlib.sha256(payload).hexdigest()
    )
    folder.mkdir(parents=True)
    (folder / FILENAME).write_bytes(b"truncated")

    path = weights.get_release_model("fomo25")

    assert calls == [url]
    assert path.read_bytes() == payload
    assert sorted(p.name for p in folder.iterdir()) == [FILENAME]


def test_get_release_model_failing_mid_stream_leaves_no_partial_file(tmp_path, monkeypatch):
    """Catches streaming straight to the final path (or keeping the temporary file) when the
    connection drops: the error propagates and nothing is left in models/pretrained."""
    import requests

    from nnfoundation_bench import weights

    payload = b"x" * (3 << 20)
    _patch_downloads(tmp_path, monkeypatch, payload, hashlib.sha256(payload).hexdigest())

    class Broken(_FakeResponse):
        def iter_content(self, chunk_size=1, decode_unicode=False):
            yield self.content[:chunk_size]
            raise requests.ConnectionError("connection reset")

    monkeypatch.setattr(requests, "get", lambda *a, **k: Broken(payload))

    with pytest.raises(requests.ConnectionError):
        weights.get_release_model("fomo25")
    assert [p for p in (tmp_path / "pretrained").rglob("*") if p.is_file()] == []


def _mr_task(tmp_path):
    mask = np.zeros((192, 192, 192), np.uint8)
    mask[90:110, 90:110, 90:110] = 1
    _write_task(tmp_path, MR_TASK, {"m0": _mr_crop()}, {"m0": mask})


def test_extract_info_records_the_checkpoint_sha256_features_and_cpu_precision(
    tmp_path, monkeypatch
):
    """Catches an info.json without the pinned sha256 (acceptance criterion) and a hard-coded
    "bf16 autocast" precision on CPU (the default of the shared extract loop)."""
    from nnfoundation_bench.weights import RELEASE_MODELS

    _patch_fomo(tmp_path, monkeypatch, FakeFomo())
    _mr_task(tmp_path)

    features.extract(
        MR_TASK, model="fomo25_shared", device="cpu", save_maps=False, overwrite=False
    )

    info = json.loads((features.features_dir(MR_TASK, "fomo25_shared") / "info.json").read_text())
    assert info["sha256"] == RELEASE_MODELS["fomo25"].sha256
    assert info["sha256"].startswith("15263929")
    assert info["features"] == "shared"
    assert info["precision"] == "float32"


def test_extract_resumes_without_building_the_model_again(tmp_path, monkeypatch):
    """Catches building (and so downloading, 227 MB) FOMO25 before checking that every case
    is already done."""
    _patch_fomo(tmp_path, monkeypatch, FakeFomo())
    _mr_task(tmp_path)
    features.extract(
        MR_TASK, model="fomo25_native", device="cpu", save_maps=False, overwrite=False
    )

    again = FakeFomo()
    _patch_fomo(tmp_path, monkeypatch, again)
    features.extract(
        MR_TASK, model="fomo25_native", device="cpu", save_maps=False, overwrite=False
    )

    assert again.builds == [] and again.inputs == []


def test_importing_the_cli_modules_keeps_torch_lazy():
    """Catches a module-level ``fomo25_net`` (torch) import in ``fomo25`` or ``features``:
    project convention, the CLIs must import without torch."""
    code = (
        "import sys; import nnfoundation_bench.modeling.features, "
        "nnfoundation_bench.modeling.fomo25; print('torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
