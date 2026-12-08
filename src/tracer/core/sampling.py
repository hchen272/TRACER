# Adapted from the original TRACER experiment source; see docs/method.md.
"""Pack two original actor inputs for one G4+G4 generation call.

This changes execution batching only. Each sampled answer retains its source
image, and all subsequent scoring and policy objectives use the original inputs.
"""
from __future__ import annotations


def pack_actor_inputs(actor_inputs, pad_token_id):
    """Return a left-padded two-image input batch and its common prompt width."""
    import torch
    import torch.nn.functional as F

    if len(actor_inputs) != 2:
        raise ValueError('Exactly anchor and positive inputs are required')
    if not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError('A nonnegative integer pad token ID is required')
    allowed = {'input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw'}
    for value in actor_inputs:
        if set(value) != allowed:
            raise ValueError('Unexpected/missing multimodal input fields: ' + str(set(value) ^ allowed))
        if not all(isinstance(value[key], torch.Tensor) for key in allowed):
            raise ValueError('Multimodal inputs must be tensors')
        ids, mask = value['input_ids'], value['attention_mask']
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0 or mask.shape != ids.shape:
            raise ValueError('Each original actor must have one nonempty input row')
        if not bool((mask == 1).all()):
            raise ValueError('Original actor rows must be unpadded, as in the matched trainer')
        grid, pixels = value['image_grid_thw'], value['pixel_values']
        if grid.shape != (1, 3) or not bool((grid > 0).all()) or pixels.ndim != 2:
            raise ValueError('Each actor must contain exactly one valid image grid')
        if int(grid.prod()) != pixels.shape[0]:
            raise ValueError('Pixel patches do not match their own image grid')
        if len({tensor.device for tensor in value.values()}) != 1:
            raise ValueError('Each actor input must live on one device')
    left, right = actor_inputs
    if left['input_ids'].device != right['input_ids'].device:
        raise ValueError('Actor inputs must share a device')
    for key in allowed:
        if left[key].dtype != right[key].dtype:
            raise ValueError('Actor tensor dtypes differ: ' + key)
    if left['pixel_values'].shape[1] != right['pixel_values'].shape[1]:
        raise ValueError('Pixel patch widths differ')
    width = max(int(value['input_ids'].shape[1]) for value in actor_inputs)
    packed = {
        'input_ids': torch.cat([F.pad(value['input_ids'], (width - value['input_ids'].shape[1], 0),
                                    value=pad_token_id) for value in actor_inputs]),
        'attention_mask': torch.cat([F.pad(value['attention_mask'],
                                         (width - value['attention_mask'].shape[1], 0), value=0)
                                     for value in actor_inputs]),
        'pixel_values': torch.cat([value['pixel_values'] for value in actor_inputs]),
        'image_grid_thw': torch.cat([value['image_grid_thw'] for value in actor_inputs]),
    }
    return packed, width


def split_actor_pair_generations(generated, packed, eos_ids, per_image_g=4):
    """Validate a0..a3,p0..p3 input ownership and return two groups of G4 tails."""
    import torch

    if per_image_g != 4:
        raise ValueError('The matched per-image rollout budget is fixed at G4')
    if not isinstance(generated, torch.Tensor) or generated.ndim != 2:
        raise ValueError('Generation must be a two-dimensional tensor')
    ids = packed['input_ids']
    if ids.ndim != 2 or ids.shape[0] != 2:
        raise ValueError('Expected the packed anchor/positive prompt pair')
    width = int(ids.shape[-1])
    if generated.shape[0] != 8 or generated.shape[1] <= width:
        raise ValueError('Exactly eight nonempty generated completions are required')
    expected = ids.repeat_interleave(per_image_g, dim=0)
    if not torch.equal(generated[:, :width], expected):
        raise ValueError('Generated rows do not preserve a0..a3,p0..p3 source prompts')
    eos = {int(value) for value in eos_ids}
    if not eos:
        raise ValueError('At least one EOS token is required')
    groups = [[], []]
    for index, value in enumerate(generated[:, width:]):
        tokens = value.tolist()
        stop = next((position + 1 for position, token in enumerate(tokens) if token in eos), len(tokens))
        groups[index // per_image_g].append(value[:stop].detach().clone())
    if [len(group) for group in groups] != [4, 4]:
        raise RuntimeError('Actor rollout ownership differs from G4+G4')
    return groups
