"""Protocol and denominator tests that run without a model or GPU."""
import json

import pytest

from tracer.common import ROOT
from tracer.data import image_path, load_assets, validate
from tracer.metrics import score_output, summarize
from tracer.core.identity import Resolver


@pytest.fixture(scope="module")
def config():
    return {"_root": ROOT, "data_root": "data/CUB_200_2011", "assets_dir": "assets"}


@pytest.fixture(scope="module")
def assets(config):
    return load_assets(config)


def answer(species, labels):
    return "<think>A bird.</think><answer>" + json.dumps({**labels, "species": species}) + "</answer>"


def test_frozen_protocol_complete_and_disjoint(config):
    result = validate(config)
    assert result["support_images"] == 480
    assert result["test_images"] == 5794
    assert result["eligible_test_images"] == 5734


def test_relative_images_cannot_escape_root(config):
    with pytest.raises(ValueError, match="relative"):
        image_path(config, "../outside.jpg")
    with pytest.raises(ValueError, match="relative"):
        image_path(config, "C:/private/photo.jpg")


def test_thinking_name_is_not_an_answer(assets):
    cl = assets["taxonomy"]["classes"][0]
    scientific = cl["reference_taxa"][0]["scientific_name"]
    result = score_output(f"<think>{scientific}</think><answer>{{}}</answer>", cl["class_id"], "seen", assets["taxonomy"])
    assert not result["leaf_correct"]


def test_duplicate_answer_keys_fail(assets):
    cl = assets["taxonomy"]["classes"][0]
    name = cl["reference_taxa"][0]["scientific_name"]
    text = '<answer>{"species":' + json.dumps(name) + ',"species":' + json.dumps(name) + '}</answer>'
    result = score_output(text, cl["class_id"], "seen", assets["taxonomy"])
    assert not result["answer_json_valid"]
    assert not result["leaf_correct"]


def test_strict_scientific_and_identity_views_stay_separate(assets):
    cl = assets["taxonomy"]["classes"][0]
    text = answer(cl["reference_taxa"][0]["common_name"], cl["labels"])
    strict = score_output(text, cl["class_id"], "seen", assets["taxonomy"])
    resolver = Resolver(assets["taxonomy"], assets["aliases"])
    equivalent = score_output(text, cl["class_id"], "seen", assets["taxonomy"], resolver, True)
    assert not strict["leaf_correct"]
    assert equivalent["leaf_correct"]


def test_generated_ancestors_are_never_filled_from_species(assets):
    cl = assets["taxonomy"]["classes"][0]
    species = cl["reference_taxa"][0]["scientific_name"]
    result = score_output(answer(species, {"family": "Incorrectidae"}), cl["class_id"], "seen", assets["taxonomy"])
    assert result["leaf_correct"]
    assert not result["core_ancestors_correct"]
    assert summarize([result])["all"]["hca4_pct"] == 0


def test_hcal_conditions_on_eligible_leaf_population():
    valid = {"partition": "seen", "leaf_correct": True, "hca4_eligible": True, "path7_eligible": True,
             "core_ancestors_correct": True, "seven_ancestors_correct": True,
             "answer_json_valid": True, "truncated": False}
    ineligible_correct = dict(valid, hca4_eligible=False, path7_eligible=False)
    wrong_leaf = dict(valid, leaf_correct=False)
    scores = summarize([valid, ineligible_correct, wrong_leaf])["all"]
    assert scores["leaf_acc_pct"] == pytest.approx(100 * 2 / 3)
    assert scores["hca4_pct"] == 50
    assert scores["hca4_given_leaf_pct"] == 100
    assert scores["hca4_given_leaf_denominator"] == 1


def test_missing_think_closure_does_not_erase_terminal_content(assets):
    cl = assets["taxonomy"]["classes"][0]
    name = cl["reference_taxa"][0]["scientific_name"]
    text = "<think>Incomplete reasoning\n<answer>" + json.dumps({"species": name, **cl["labels"]}) + "</answer>"
    score = score_output(text, cl["class_id"], "seen", assets["taxonomy"])
    assert score["leaf_correct"]
    assert not score["cot_envelope_valid"]


def test_offline_scoring_requires_explicit_partial_flag(config, assets, tmp_path):
    from tracer.evaluate import score_predictions
    ref = assets["evaluation"][0]
    cl = next(c for c in assets["taxonomy"]["classes"] if c["class_id"] == ref["class_id"])
    path = tmp_path / "predictions.jsonl"
    row = {"image_id": ref["image_id"], "class_id": ref["class_id"], "partition": ref["partition"],
           "raw_output": answer(cl["reference_taxa"][0]["scientific_name"], cl["labels"])}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="5,794"):
        score_predictions(config, path)
    report = score_predictions(config, path, allow_partial=True)
    assert not report["is_full_test"]
    assert report["metrics"]["all"]["leaf_acc_pct"] == 100


def test_offline_scoring_rejects_training_images(config, assets, tmp_path):
    from tracer.evaluate import score_predictions
    train = assets["support"][0]
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps({"image_id": train["image_id"], "raw_output": "<answer>{}</answer>"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        score_predictions(config, path, allow_partial=True)
