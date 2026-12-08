"""Load and validate the frozen CUB assets; no model or network is needed."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath

from .common import load_config, read_json, read_jsonl, resolve

RANKS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")
CORE_RANKS = RANKS[3:]


def image_path(config: dict, relative: str) -> Path:
    """Resolve a CUB-relative path without permitting traversal outside its root."""
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Expected a relative CUB image path: {relative!r}")
    root = config.get("_resolved_data_root")
    if root is None:
        root = resolve(config, config["data_root"])
    # Components have already been checked above. Do not stat every image while
    # loading metadata: a fresh clone intentionally has no downloaded images.
    return Path(root).joinpath(*name.parts)


def load_assets(config: dict, check_images: bool = False) -> dict:
    folder = resolve(config, config.get("assets_dir", "assets"))
    config = {**config, "_resolved_data_root": resolve(config, config["data_root"])}
    result = {
        "bags": read_json(folder / "bags240.json"),
        "support": read_json(folder / "support480.json"),
        "teacher": read_jsonl(folder / "teacher240.jsonl"),
        "evaluation": read_jsonl(folder / "evaluation5794.jsonl"),
        "taxonomy": read_json(folder / "taxonomy.json"),
        "aliases": read_json(folder / "aliases.json"),
        "annotations": read_json(folder / "train_annotations.json"),
        "split": read_json(folder / "class_split.json"),
        "prompt": (folder / "student_prompt.txt").read_text(encoding="utf-8").strip(),
    }
    # Persisted assets retain portable paths. Only the in-memory image loader
    # receives a machine-specific absolute path.
    for row in result["support"] + result["evaluation"] + result["teacher"]:
        row["image_path"] = str(image_path(config, row.get("image", row.get("image_path"))))
    for bag in result["bags"]:
        for row in bag["rows"]:
            row["image_path"] = str(image_path(config, row["image_path"]))
    if check_images:
        for row in result["support"] + result["evaluation"]:
            if not Path(row["image_path"]).is_file():
                raise FileNotFoundError(row["image_path"])
    return result


def validate(config: dict, check_images: bool = False, verify_image_hashes: bool = False) -> dict:
    """Validate the packaged protocol, and optionally the separately obtained CUB."""
    folder = resolve(config, config.get("assets_dir", "assets"))
    for filename, expected in read_json(folder / "checksums.json").items():
        observed = hashlib.sha256((folder / filename).read_bytes()).hexdigest()
        if observed != expected:
            raise ValueError(f"Frozen asset checksum mismatch: {filename}")
    data = load_assets(config)
    support, teacher, evaluation, bags = (data[k] for k in ("support", "teacher", "evaluation", "bags"))
    seen, unseen = map(set, (data["split"]["seen_class_ids"], data["split"]["unseen_class_ids"]))
    if len(seen) != 120 or len(unseen) != 80 or seen & unseen or seen | unseen != set(range(1, 201)):
        raise ValueError("Expected disjoint 120/80 seen/unseen classes covering CUB-200")
    train_ids = {r["image_id"] for r in support}
    test_ids = {r["image_id"] for r in evaluation}
    if len(support) != 480 or len(train_ids) != 480 or len(evaluation) != 5794 or len(test_ids) != 5794 or train_ids & test_ids:
        raise ValueError("Expected 480 unique support images and 5,794 disjoint test images")
    counts = Counter(r["class_id"] for r in support)
    if set(counts) != seen or set(counts.values()) != {4} or any(r["split"] != "train" for r in support):
        raise ValueError("Support must contain four official TRAIN images per seen class")
    if len(teacher) != 240 or len({r["case_id"] for r in teacher}) != 240:
        raise ValueError("Expected 240 unique teacher cases")
    if set(Counter(r["image_id"] for r in teacher).values()) != {2} or len({r["class_id"] for r in teacher}) != 120:
        raise ValueError("Expected two teacher targets on one image per seen species")
    if {r["image_id"] for r in teacher} - train_ids:
        raise ValueError("Teacher images must belong to the TRAIN support pool")
    if Counter(r["revision_mode"] for r in teacher) != {"keep": 192, "ancestor_repair": 36, "species_repair": 12}:
        raise ValueError("Unexpected keep/repair mixture")
    for row in teacher:
        text = row["assistant_target"]
        if hashlib.sha256(text.encode()).hexdigest() != row["target_sha256"]:
            raise ValueError("Teacher target text changed")
        if any(not (0 <= a < b <= len(text)) for a, b in row["masked_char_spans"]):
            raise ValueError("Teacher mask is outside its complete assistant target")
    if len(bags) != 240:
        raise ValueError("Expected the fixed 240-bag training schedule")
    actors = []
    for index, bag in enumerate(bags):
        if bag["bag_index"] != index:
            raise ValueError("Bag order changed")
        rows = bag["rows"]
        if {r["role"] for r in rows} != {"anchor", "T_pos", "T_neg", "V_neg"}:
            raise ValueError("A bag must contain all four roles")
        if any(r["image_id"] not in train_ids or r["class_id"] not in seen for r in rows):
            raise ValueError("A bag uses an image outside the seen TRAIN support pool")
        a, p = [next(r for r in rows if r["role"] == role) for role in ("anchor", "T_pos")]
        if a["class_id"] != p["class_id"] or a["image_id"] == p["image_id"]:
            raise ValueError("Anchor/positive must be different images of the same species")
        actors.extend([a["image_id"], p["image_id"]])
        if abs(sum(float(r["weight"]) for r in bag["negative_relations"]) - 1) > 1e-8:
            raise ValueError("Negative relation weights must sum to one")
    if len(actors) != 480 or set(actors) != train_ids:
        raise ValueError("Every support image must generate actor responses exactly once")
    if Counter(r["partition"] for r in evaluation) != {"seen": 3483, "unseen": 2311}:
        raise ValueError("Unexpected test partition counts")
    if any(r["split"] != "test" or ((r["class_id"] in seen) != (r["partition"] == "seen")) for r in evaluation):
        raise ValueError("Test split/class assignment is inconsistent")
    taxonomy = {int(c["class_id"]): c for c in data["taxonomy"]["classes"]}
    eligible = Counter(r["partition"] for r in evaluation if all(taxonomy[r["class_id"]]["rank_mask"][rank] for rank in CORE_RANKS[:-1]))
    if eligible != {"seen": 3453, "unseen": 2281}:
        raise ValueError("Expected 5,734 eligible frozen OFGS references")
    checked = 0
    if check_images or verify_image_hashes:
        root = resolve(config, config["data_root"])
        metadata = read_json(folder / "provenance.json")["metadata_source_sha256"]
        for filename, expected in metadata.items():
            path = root / filename
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"CUB metadata missing or checksum mismatch: {path}")
        labels = dict(line.split() for line in (root / "image_class_labels.txt").read_text().splitlines())
        official = dict(line.split() for line in (root / "train_test_split.txt").read_text().splitlines())
        for row in support + evaluation:
            iid = str(row["image_id"])
            if int(labels[iid]) != row["class_id"] or official[iid] != ("1" if row["split"] == "train" else "0"):
                raise ValueError(f"Official image metadata disagrees at image {iid}")
            path = Path(row["image_path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            if verify_image_hashes and row.get("image_sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
                raise ValueError(f"CUB support image checksum mismatch: {iid}")
            checked += 1
    return {"state": "passed", "seen_classes": 120, "unseen_classes": 80, "support_images": 480,
            "teacher_trajectories": 240, "teacher_images": 120, "bags": 240, "test_images": 5794,
            "eligible_test_images": sum(eligible.values()), "checked_image_files": checked,
            "asset_checksums_verified": True, "model_weights_loaded": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--check-images", action="store_true")
    parser.add_argument("--verify-image-hashes", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(validate(load_config(args.config), args.check_images, args.verify_image_hashes), indent=2))


# Public name used by the combined environment/protocol preflight.
validate_assets = validate


if __name__ == "__main__":
    main()
