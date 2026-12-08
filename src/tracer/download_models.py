"""Download public base models locally; never upload adapters or weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import ROOT, write_json

MODELS = {
    'backbone': ('Qwen/Qwen2.5-VL-3B-Instruct', 'models/Qwen2.5-VL-3B-Instruct'),
    'rss': ('google/siglip-base-patch16-256', 'models/siglip-base-patch16-256'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--revision', default='main', help='Use a commit hash to pin a download.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    repo, default = MODELS[args.model]
    output = args.output or ROOT / default
    if not output.is_absolute():
        output = ROOT / output
    commit = HfApi().model_info(repo, revision=args.revision).sha
    snapshot_download(repo_id=repo, revision=commit, local_dir=output)
    receipt = {'repo_id': repo, 'commit': commit, 'requested_revision': args.revision}
    write_json(output / 'download_receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
