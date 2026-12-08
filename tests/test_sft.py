"""SFT masks, image-balanced exposure, and a real tiny causal update."""
from collections import Counter

import pytest

from tracer.train_sft import (balanced_batches, canonical_spans, lr_at,
                              per_record_masked_ce, token_mask_from_offsets)


def test_mask_tokens_intersecting_erroneous_prefix_and_keep_eos_separate():
    # The second token straddles the boundary and must be masked too.
    assert token_mask_from_offsets([(0, 2), (2, 5), (5, 8)], [[0, 3]], 8) == [True, True, False]
    assert canonical_spans([[2, 5], [0, 3], [6, 8]], 8) == [(0, 5), (6, 8)]
    with pytest.raises(ValueError):
        token_mask_from_offsets([(0, 0)], [], 8)
    with pytest.raises(ValueError):
        canonical_spans([[0, 9]], 8)


def teacher_rows():
    # Each image has one keep and one variant; 48 disjoint repair images.
    first = [{"image_id": i, "revision_mode": "keep"} for i in range(120)]
    second = [{"image_id": i, "revision_mode": "ancestor_repair" if i < 36
               else "species_repair" if i < 48 else "keep"} for i in range(120)]
    return first + second


def test_balanced_schedule_exposes_all_records_once_with_distinct_images():
    rows = teacher_rows()
    plan = balanced_batches(rows, epoch=0)
    assert len(plan) == 30
    assert Counter(i for batch in plan for i in batch) == Counter(range(240))
    for batch in plan:
        assert len(batch) == len({rows[i]["image_id"] for i in batch}) == 8
        assert any(rows[i]["revision_mode"] != "keep" for i in batch)
    assert plan == balanced_batches(rows, epoch=0)
    assert plan != balanced_batches(rows, epoch=1)


def test_scheduler_uses_full_recipe_for_smoke_prefix():
    assert lr_at(0, 300, 1e-4) == pytest.approx(1e-4 / 9)
    assert lr_at(8, 300, 1e-4) == pytest.approx(1e-4)
    assert lr_at(299, 300, 1e-4) < lr_at(100, 300, 1e-4)


def test_record_mean_ignores_masked_logits_and_updates_tiny_causal_model():
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Embedding(8, 6), torch.nn.Linear(6, 8))
    tokens = torch.tensor([[1, 2, 3, 4, 0], [1, 5, 6, 7, 0]])
    labels = torch.tensor([[-100, -100, 3, 4, -100], [-100, -100, -100, 7, -100]])
    logits = model(tokens)
    before_loss = per_record_masked_ce(logits, labels)
    changed = logits.detach().clone()
    # A masked prediction position can change without changing the loss.
    changed[:, 0, :] = torch.arange(8) * 100.0
    assert torch.allclose(before_loss.detach(), per_record_masked_ce(changed, labels))
    expected_second = torch.nn.functional.cross_entropy(logits[1, 2:3].float(), torch.tensor([7]))
    assert torch.allclose(before_loss[1], expected_second)
    original = model[1].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    before_loss.mean().backward()
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    optimizer.step()
    assert not torch.equal(original, model[1].weight)
    assert torch.isfinite(per_record_masked_ce(model(tokens), labels)).all()
