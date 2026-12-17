import numpy as np
import torch

from nnfoundation_bench.modeling.slice_finetune import (
    TrainConfig,
    attention_pool,
    pick_slices,
    run_name,
    token_weights,
)


def test_pick_slices_samples_roi_slices_without_replacement():
    rng = np.random.default_rng(0)
    roi = np.arange(40, 80)
    picked = pick_slices(roi, 192, "roi_attention", 16, rng)
    assert len(picked) == 16 and len(set(picked)) == 16 and set(picked) <= set(roi)
    assert np.all(np.diff(picked) > 0)
    assert len(pick_slices(roi, 192, "cls_attention", 0, rng)) == 192  # all slices
    assert np.array_equal(pick_slices(roi[:5], 192, "roi_attention", 16, rng), roi[:5])


def test_token_weights_are_roi_fractions_on_the_token_grid():
    mask = torch.zeros(1, 48, 48, dtype=torch.bool)
    mask[0, :24, :12] = True  # top-left quarter of the rows, eighth of the columns
    w = token_weights(mask, 2)
    assert torch.allclose(w[0], torch.tensor([[0.5, 0.0], [0.0, 0.0]]))


def test_roi_attention_with_a_constant_query_is_the_roi_mean():
    tokens = torch.randn(5, 8)
    weights = torch.tensor([0.1, 0.2, 0.3, 0.2, 0.2])
    pooled = attention_pool(tokens, torch.zeros(8), weights.log())
    assert torch.allclose(pooled, (weights[:, None] * tokens).sum(0), atol=1e-6)


def test_run_names():
    assert run_name("dinov2", "roi_attention", TrainConfig()) == "dinov2_lora_roi_attention_k16"
    cfg = TrainConfig(lora_rank=0, slices=0)
    assert run_name("curia", "cls_attention", cfg) == "curia_head_cls_attention"


def test_design_rows_for_light_fine_tuning():
    from nnfoundation_bench.modeling.predict import design_ids

    ids = design_ids()
    assert ids["dinov2_lora_cls_attention_k16"] == "L1"
    assert ids["dinov2_lora_roi_attention_k16"] == "L2"
    assert ids["curia2_head_roi_attention_k16"] == "L9"
