# Data and provenance

Download CUB-200-2011 separately from its [official page](https://www.vision.caltech.edu/datasets/cub_200_2011/). The repository contains annotations and manifests, not photographs. `data_root` must name the extracted directory containing `images/`, `images.txt`, `image_class_labels.txt`, `train_test_split.txt`, and `classes.txt`.

## Frozen assets

| File | Role |
| --- | --- |
| `class_split.json` | 120 adaptation-seen / 80 adaptation-unseen class IDs |
| `support480.json` | Four official training images per seen species |
| `teacher240.jsonl` | 240 reviewed SFT targets, two on each of 120 images |
| `bags240.json` | Ordered four-role BPL schedule and frozen negative relations |
| `evaluation5794.jsonl` | All official test IDs, relative filenames and seen/unseen assignments |
| `taxonomy.json` | Frozen rank labels, scientific species identities and eligibility masks |
| `aliases.json` | Frozen identity-equivalent lexicon for RL rewards and diagnostic scoring |
| `train_annotations.json` | Image-scoped training annotations; never applied to test scoring |
| `student_prompt.txt` | Identical candidate-free student prompt for SFT, BPL and evaluation |
| `checksums.json` | SHA-256 hashes of the packaged assets |
| `provenance.json`, `core_provenance.json` | Original data/source hashes and portable-core rename mapping |

All image paths are POSIX-style paths relative to the CUB root, such as `images/001.Black_footed_Albatross/Black_Footed_Albatross_0001_796111.jpg`. Loaders resolve them in memory; no machine-specific location is checked in. Training uses the supplied frozen lists; it does not draw a new four-shot sample each run.

The class partition follows Fine-R1. The four-shot image list and bags were sampled for TRACER, rather than copied from Fine-R1's training-image list. The final 480-image manifest includes two clean training replacements in the historical support pool. It contains four images for every seen class.

## Teacher records

Each JSONL record provides `case_id`, `image_id`, `class_id`, `image`, `assistant_target`, `revision_mode`, `masked_char_spans`, and target/image hashes. Mask intervals are half-open Unicode-character offsets in the complete assistant target. A token overlapping a masked interval receives no SFT label. These intervals preserve an earlier erroneous hypothesis as context and mask unsupported values; they do not remove that context from the model input.

The fixed mixture is 192 keep, 36 ancestor-repair and 12 species-repair records. Teacher provenance includes Qwen3.8-Flash as the primary recorded label, other Qwen teacher labels, and reviewed derived variants. Repair demonstrations are reference-assisted targets. The repository reproduces student training from these targets; it does not require reconstructing private teacher API calls.

Unseen images never enter SFT or BPL. Some teacher negative hypotheses mention names from unseen classes; the protocol excludes unseen images, not all textual occurrences of their names. Pretraining exposure is unknown.

## Validate the installation

```bash
# Verify packaged counts, hashes, class partition, bag roles and image separation.
python -m tracer.data validate --config configs/bpl.yaml

# Also verify the user's dataset metadata and all required image files.
python -m tracer.data validate --config configs/bpl.yaml --check-images

# Additionally verify available per-image training hashes.
python -m tracer.data validate --config configs/bpl.yaml --check-images --verify-image-hashes
```

The metadata check is CPU-only and needs no model. Test-reference eligibility is frozen: 5,734 images, consisting of 3,453 seen and 2,281 unseen examples, have complete order/family/genus references. Species accuracy still uses all 5,794 test images.
