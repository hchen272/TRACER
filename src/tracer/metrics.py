"""Frozen scientific-name and identity-equivalent CUB metrics."""
from __future__ import annotations

import unicodedata

from .core.answer_parser import extract_final_content
from .core.identity import Resolver, key

RANKS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")
CORE_RANKS = RANKS[3:]


def scientific_key(value):
    """Strict scientific-name policy: NFKC, whitespace and case only."""
    if not isinstance(value, str) or not value.strip():
        return None
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def score_output(raw, class_id, partition, taxonomy, resolver=None, identity_equivalent=False, truncated=False):
    cl = next(c for c in taxonomy["classes"] if int(c["class_id"]) == int(class_id))
    parsed = extract_final_content(raw)
    answer = parsed["parsed_answer"] if parsed["json_object_valid"] else {}
    reference_names = {scientific_key(ref.get("scientific_name")) for ref in cl["reference_taxa"]}
    observed = scientific_key(answer.get("species"))
    leaf = bool(observed and observed in reference_names)
    resolution = None
    if identity_equivalent:
        if resolver is None:
            raise ValueError("Identity-equivalent scoring requires the frozen global resolver")
        resolution = resolver.resolve(answer.get("species"), answer.get("genus"))
        leaf = (resolution["status"] == "resolved" and len(resolution["identities"]) == 1
                and resolution["identities"][0] in resolver.class_identities[int(class_id)])
    truth = {**taxonomy["constant_context"], **cl["labels"]}
    mask = {rank: True for rank in RANKS[:3]}
    mask.update(cl["rank_mask"])
    mask["species"] = True
    correct = {rank: bool(key(answer.get(rank)) and key(answer.get(rank)) == key(truth.get(rank)))
               if mask[rank] else None for rank in RANKS[:-1]}
    return {
        "class_id": int(class_id), "partition": partition, "leaf_correct": bool(leaf),
        "hca4_eligible": all(mask[r] for r in CORE_RANKS),
        "path7_eligible": all(mask.values()),
        "core_ancestors_correct": all(correct[r] is True for r in CORE_RANKS[:-1]),
        "seven_ancestors_correct": all(correct[r] is True for r in RANKS[:-1]),
        "rank_correct": correct, "predicted_species": answer.get("species"),
        "answer_json_valid": parsed["json_object_valid"], "cot_envelope_valid": parsed["envelope_valid"],
        "seven_answer_keys_valid": set(answer) == set(RANKS), "truncated": bool(truncated),
        "species_resolution": resolution,
    }


def summarize(scores, expected_counts=None):
    """Keep the eligible-leaf denominator explicit; return percentage values."""
    pct = lambda a, b: 100.0 * a / b if b else None
    groups = {}
    for name in ("all", "seen", "unseen"):
        rows = [r for r in scores if name == "all" or r["partition"] == name]
        core = [r for r in rows if r["hca4_eligible"]]
        seven = [r for r in rows if r["path7_eligible"]]
        leaf = sum(r["leaf_correct"] for r in rows)
        eligible_leaf = sum(r["leaf_correct"] for r in core)
        hca = sum(r["leaf_correct"] and r["core_ancestors_correct"] for r in core)
        path = sum(r["leaf_correct"] and r["seven_ancestors_correct"] for r in seven)
        expected = (expected_counts or {}).get(name, len(rows))
        group = {
            "n_scored": len(rows), "n_expected": expected, "is_complete": len(rows) == expected,
            "leaf_correct": leaf, "leaf_denominator": len(rows), "leaf_acc_pct": pct(leaf, len(rows)),
            "hca4_correct": hca, "hca4_denominator": len(core), "hca4_pct": pct(hca, len(core)),
            "hca4_given_leaf_denominator": eligible_leaf, "hca4_given_leaf_pct": pct(hca, eligible_leaf),
            "path_exact7_correct": path, "path_exact7_denominator": len(seven), "path_exact7_pct": pct(path, len(seven)),
            "valid_answer_count": sum(r["answer_json_valid"] for r in rows),
            "truncated_count": sum(r["truncated"] for r in rows),
        }
        if rows and all("rss" in row for row in rows):
            group["rss_pct"] = 100 * sum(r["rss"] for r in rows) / len(rows)
        groups[name] = group
    return groups


def add_rss(scores, taxonomy, model_path, device="cpu", batch_size=64):
    """Score the unchanged species strings with FP32 SigLIP text embeddings.

    This optional step loads no VLM and uses no image or identity expansion.
    All scientific references in the fixed class scope are accepted by max.
    """
    import torch
    from transformers import AutoTokenizer, SiglipTextModel

    references = {int(cl["class_id"]): sorted({ref["scientific_name"] for ref in cl["reference_taxa"] if ref.get("scientific_name")})
                  for cl in taxonomy["classes"]}
    texts = {"bird"}
    texts.update(name for names in references.values() for name in names)
    texts.update(r["predicted_species"] for r in scores if isinstance(r["predicted_species"], str) and r["predicted_species"].strip())
    texts = sorted(texts)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = SiglipTextModel.from_pretrained(str(model_path), local_files_only=True).to(device).float().eval()
    vectors = {}
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            batch = tokenizer(chunk, padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(device)
            features = model(**batch).pooler_output.float()
            features = torch.nn.functional.normalize(features, dim=-1).cpu()
            vectors.update(zip(chunk, features))
    for row in scores:
        prediction = row["predicted_species"]
        if not isinstance(prediction, str) or not prediction.strip():
            row["rss"] = 0.0
            continue
        values = []
        for truth in references[row["class_id"]]:
            left, right, superclass = vectors[prediction], vectors[truth], vectors["bird"]
            # Renormalizing at cosine time follows the original scorer.
            cosine = lambda a, b: float(torch.dot(a, b) / (a.norm() * b.norm()))
            baseline = cosine(superclass, right)
            values.append(max(0.0, min(1.0, (cosine(left, right) - baseline) / (1.0 - baseline))))
        row["rss"] = max(values, default=0.0)
    return scores
