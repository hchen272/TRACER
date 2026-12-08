"""Small CPU checks for the numerical BPL objective and contextual gradients."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tracer.core.context_fork import bidirectional_loss, bidirectional_value_and_coefficients, safe_negative_candidate
from tracer.core.policy import policy_reference_terms, fork_triplets
from tracer.core.context_mask import verified_branch_mask
from tracer.core.rewards import StaticBagScorer
from tracer.core.reward_state import pair_loo
from tracer.core.reward_guard import install_reward_schema_guard
from tracer.core.auxiliary import auxiliary_gradients, geometry
from tracer.model import logprobs, selected_logprobs


class CharacterTokenizer:
    """Deterministic exact character boundaries; no external vocabulary is needed."""
    def encode(self, text, add_special_tokens=False):
        return [198 if ch == "\n" else ord(ch)+256 for ch in text]

    def decode(self, ids, **unused):
        return "".join("\n" if int(v) == 198 else chr(int(v)-256) for v in ids)


def test_fixed_normalizer_and_loo():
    assert pair_loo([2, 2, 2, 2, 1, 1, 0, 0]) == pytest.approx([6/7]*4+[-2/7]*2+[-10/7]*2)
    new = torch.tensor([-.5, -.6], requires_grad=True)
    old = new.detach().clone(); reference = old.clone()
    advantage = torch.tensor([1., 1.])
    total, pg, kl = policy_reference_terms(new, old, reference, advantage, torch)
    assert pg.item() == pytest.approx(-2/8192)
    assert kl.item() == pytest.approx(0.)
    total.backward()
    assert new.grad.tolist() == pytest.approx([-1/8192]*2)


def test_four_live_scores_and_exact_chain_rule():
    values = [.7, .1, .6, .2]
    scores = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    loss = bidirectional_loss(scores, relation_weight=.5, actor_records=8, coefficient=.1)
    loss.backward()
    unweighted, coefficients, gaps = bidirectional_value_and_coefficients(values, relation_weight=.5)
    assert loss.item() == pytest.approx(.1*unweighted)
    assert scores.grad.tolist() == pytest.approx(coefficients)
    assert scores.grad[0] < 0 and scores.grad[1] > 0
    assert scores.grad[2] < 0 and scores.grad[3] > 0
    assert gaps == pytest.approx([.6, .4])


class TinyCausalModel:
    def __call__(self, input_ids, logits_to_keep, **unused):
        length = input_ids.shape[1]
        logits = torch.arange(length, dtype=torch.float32)[:,None] * torch.arange(8.)[None,:]/10
        logits = logits[None]
        if isinstance(logits_to_keep, int):
            logits = logits[:, -logits_to_keep:]
        else:
            logits = logits[:, logits_to_keep]
        return SimpleNamespace(logits=logits)


def test_causal_scoring_reads_preceding_positions():
    x = {"input_ids":torch.tensor([[1,2]]), "attention_mask":torch.ones(1,2,dtype=torch.long)}
    tail = torch.tensor([3,5])
    all_scores = logprobs(TinyCausalModel(), x, tail, temperature=1.)
    expected = torch.stack([(torch.arange(8.)*.1).log_softmax(-1)[3],
                            (torch.arange(8.)*.2).log_softmax(-1)[5]])
    assert torch.allclose(all_scores, expected)
    assert torch.allclose(selected_logprobs(TinyCausalModel(), x, tail, [0,1], 1.), expected)


def _bag_and_scorer():
    root = Path(__file__).resolve().parents[1] / "assets"
    bag = json.loads((root/"bags240.json").read_text())[0]
    install_reward_schema_guard()
    scorer = StaticBagScorer(root/"taxonomy.json", root/"aliases.json", root/"train_annotations.json")
    return bag, scorer


def _trajectory(row):
    truth = row["known_targets"]
    events = "".join(f'<taxon_detection rank="{rank}">'+json.dumps({"value":value})+'</taxon_detection>'
                     for rank,value in truth.items() if value is not None)
    return '<think>'+events+'</think><answer>'+json.dumps(truth)+'</answer>'


def test_context_excludes_shared_ancestors_and_preserves_original_prefix():
    bag, scorer = _bag_and_scorer()
    row = bag["rows"][0]; relation = fork_triplets(bag)[0]
    tokenizer = CharacterTokenizer(); raw = _trajectory(row); ids = tokenizer.encode(raw)
    mask = verified_branch_mask(raw, ids, tokenizer, scorer, row["class_id"], row["image_id"], "species")
    text = tokenizer.decode([token for token, selected in zip(ids,mask["mask"]) if selected])
    assert row["known_targets"]["species"] in text
    assert row["known_targets"]["order"] not in text
    candidate = safe_negative_candidate(raw, ids, tokenizer, scorer, row["class_id"], row["image_id"],
        relation["rank"], relation["N"], relation["n"]["known_targets"])
    assert candidate["valid"], candidate
    prefix = tokenizer.decode(candidate["prefix_ids"])
    assert raw.startswith(prefix)
    assert relation["N"] in tokenizer.decode(candidate["candidate_tail_ids"])
    assert not candidate["candidate_value_mask"][-1]


def test_auxiliary_reaches_negative_images_and_combines_without_caps():
    bag, scorer = _bag_and_scorer()
    tokenizer = CharacterTokenizer()
    image_ids = list(dict.fromkeys(row["image_id"] for row in bag["rows"]))
    parameters = torch.nn.Parameter(torch.randn(len(image_ids), 512)*.01)
    named = [("test.language.lora_A", parameters)]
    def inputs(row, text):
        return {"input_ids":torch.tensor([[image_ids.index(row["image_id"])+1]]),
                "attention_mask":torch.ones(1,1,dtype=torch.long)}
    xs = {r["image_id"]:inputs(r, "") for r in bag["rows"]}
    records = []
    for row in bag["rows"][:2]:
        raw = _trajectory(row)
        for sample in range(4):
            records.append({"image_id":row["image_id"], "sample":sample,
                            "raw_answer":raw, "generated_ids":tokenizer.encode(raw)})
    def read_scores(model, x, tail, indices, temperature):
        image_index = int(x["input_ids"][0,0])-1
        positions = torch.tensor(indices)
        return (parameters[image_index]/temperature).log_softmax(-1)[tail[positions]]
    # The model-mode API is all this exact-VJP engine needs in a tensor-only test.
    model = SimpleNamespace(eval=lambda:None, train=lambda:None)
    result = auxiliary_gradients(params=named, policy=model, rows=bag["rows"], records=records,
        relations=fork_triplets(bag), scorer=scorer, tokenizer=tokenizer, xs=xs,
        inputs=inputs, selected_logprobs=read_scores, torch=torch)
    assert result["metrics"]["native_context_count"] > 0
    assert result["receipt"]["negative_vjps"]
    for negative in bag["rows"][2:]:
        index = image_ids.index(negative["image_id"])
        assert (result["branch_a"][0][index]+result["branch_n"][0][index]).abs().sum() > 0
    main = [torch.ones_like(parameters)*.001]
    info = geometry(named, main, result["branch_a"], result["branch_n"], result["path"], torch)
    expected = main[0]+result["branch_a"][0]+result["branch_n"][0]+result["path"][0]
    assert torch.allclose(parameters.grad, expected)
    assert info["auxiliary_gradient_cap_enabled"] is False
