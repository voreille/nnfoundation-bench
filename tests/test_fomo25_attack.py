"""Attack-pass findings on the FOMO25 change (issue #10). Each test states the behaviour we
expect; a failure reproduces the finding. No network, no real data, CPU only."""

import hashlib
import threading

import numpy as np


class _GatedResponse:
    """Fake streaming response whose ``iter_content`` runs a hook between chunks."""

    def __init__(self, payload: bytes, hook):
        self.payload, self.hook = payload, hook

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size):
        for i in range(0, len(self.payload), chunk_size):
            self.hook(i)
            yield self.payload[i : i + chunk_size]


def test_two_concurrent_first_use_downloads_both_succeed(tmp_path, monkeypatch):
    """scripts/run_probes.sh runs the 8 fomo25 extracts in parallel (4 per GPU); on first use
    each calls get_release_model. Two overlapping honest downloads must both return the
    checkpoint. Both share the same ``.partial.<file>`` path, so the second ``open('wb')``
    truncates the first's file: the first sees a false sha256 mismatch (ValueError) and
    unlinks the temp file, then the second fails with FileNotFoundError."""
    import dataclasses

    import requests

    from nnfoundation_bench import weights

    payload = bytes(range(256)) * (3 << 12)  # 3 MiB, 3 chunks of 1 MiB
    sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(weights, "PRETRAINED_DIR", tmp_path / "pretrained")
    entry = dataclasses.replace(weights.RELEASE_MODELS["fomo25"], sha256=sha)
    monkeypatch.setitem(weights.RELEASE_MODELS, "fomo25", entry)

    b_started, a_done = threading.Event(), threading.Event()
    n_calls = []

    def fake_get(url, *args, **kwargs):
        n_calls.append(url)
        if len(n_calls) == 1:  # A: after its first chunk, wait until B has opened the file

            def hook(i):
                if i == 1 << 20:
                    b_started.wait(5)

        else:  # B: started (file opened, truncated), let A finish first

            def hook(i):
                if i == 0:
                    b_started.set()
                    a_done.wait(5)

        return _GatedResponse(payload, hook)

    monkeypatch.setattr(requests, "get", fake_get)
    results = {}

    def run(name):
        try:
            results[name] = weights.get_release_model("fomo25").read_bytes() == payload
        except Exception as e:  # noqa: BLE001
            results[name] = f"{type(e).__name__}: {e}"
        finally:
            if name == "A":
                a_done.set()

    a = threading.Thread(target=run, args=("A",))
    a.start()
    while not n_calls:
        pass
    b = threading.Thread(target=run, args=("B",))
    b.start()
    a.join(10)
    b.join(10)
    assert results == {"A": True, "B": True}


def test_to_unit_on_an_mr_organ_crop_matches_the_raw_crop(tmp_path):
    """Organ tasks (totalseg_mri_organs) feed FOMO25 ``organ_crop_units``: the z-scored scan
    mapped back to MR units. Background 0 comes back as a tiny non-zero value (float32
    round-off, here -3.05e-5) while the out-of-scan padding is exactly 0.0, so the padding
    is no longer the volume minimum: it counts as foreground and pulls the foreground 99th
    percentile down (~9% here), rescaling the whole input. to_unit of the round-tripped
    crop should match to_unit of the raw crop."""
    from nnfoundation_bench.modeling import fomo25
    from nnfoundation_bench.modeling.features import organ_crop, organ_crop_units
    from nnfoundation_bench.preprocessing import zscore

    rng = np.random.default_rng(0)
    scan = np.zeros((220, 220, 220), np.float32)  # MR with 0 air background
    scan[30:190, 30:190, 30:190] = rng.gamma(4, 1234.5 / 4, (160,) * 3).astype(np.float32)
    mask = np.zeros(scan.shape, np.uint8)
    mask[100:140, 100:140, 10:60] = 1  # organ near the scan edge: the crop is padded
    mean, std = float(scan.mean()), float(scan.std())
    units, _, _ = organ_crop_units(zscore(scan, mean, std), mask, 1, mean, std, 0.0)
    raw, _, _ = organ_crop(scan, mask, 1, pad=0.0)
    assert units.min() < 0.0  # the round-off this test reproduces is present
    np.testing.assert_allclose(fomo25.to_unit(units), fomo25.to_unit(raw), atol=1e-3)


def test_to_unit_with_one_nan_voxel_does_not_blank_the_volume():
    """One NaN makes ``v.min()`` NaN, ``v > NaN`` is all False and to_unit returns all zeros
    silently: the encoder sees an empty volume. (CT-FM's MR path uses nanpercentile and keeps
    the rest of the volume.) Expected: a non-blank output or an explicit error."""
    from nnfoundation_bench.modeling import fomo25

    rng = np.random.default_rng(0)
    v = rng.uniform(10, 100, (16, 16, 16)).astype(np.float32)
    v[:4] = 0
    v[8, 8, 8] = np.nan
    try:
        out = fomo25.to_unit(v)
    except ValueError:
        return
    assert np.nanmax(out) > 0
