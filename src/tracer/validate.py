"""Check packaged metadata, local images, model files and runtime dependencies."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform

from .common import load_config, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/bpl.yaml')
    parser.add_argument('--check-images', action='store_true')
    parser.add_argument('--check-model', action='store_true')
    parser.add_argument('--check-runtime', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    from .data import validate_assets
    report = validate_assets(config, check_images=args.check_images)
    if report is None:
        report = {'assets': 'valid'}
    if not isinstance(report, dict):
        report = {'assets': report}
    if args.check_model:
        model = resolve(config, config['model_path'])
        if not (model / 'config.json').is_file() or not list(model.glob('*.safetensors')):
            raise FileNotFoundError('Backbone missing. Run python -m tracer.download_models backbone.')
        from .model import load_processor
        processor = load_processor(config)
        report['processor'] = type(processor).__name__
    if args.check_runtime:
        import torch
        import transformers
        import peft
        from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: F401
        report['runtime'] = {
            'python': platform.python_version(), 'torch': torch.__version__,
            'transformers': transformers.__version__, 'peft': peft.__version__,
            'cuda_available': torch.cuda.is_available(),
            'bf16_supported': torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            'accelerate': importlib.metadata.version('accelerate'),
        }
    print(json.dumps(report, indent=2, default=str))


if __name__ == '__main__':
    main()
