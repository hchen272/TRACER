"""Shared, side-effect-free configuration and file helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def resolve(config, value):
    """Resolve paths against the repository root, independently of the cwd."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(config.get('_root', ROOT)) / path).resolve()


def load_config(path):
    import yaml
    candidate = Path(path).expanduser()
    if not candidate.is_absolute() and not candidate.is_file():
        candidate = ROOT / candidate
    candidate = candidate.resolve()
    with candidate.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a YAML mapping')
    config['_root'] = ROOT
    return config


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
