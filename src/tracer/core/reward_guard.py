# Adapted from the original TRACER experiment source; see docs/method.md.
"""Runtime schema guard for generated event enums; frozen scorers stay intact.

JSON lists and objects cannot be members of a Python set. Treating them as
invalid enum values lets the original scorer apply its existing schema penalty
while keeping the generated payload and other events available for auditing.
"""
from __future__ import annotations


REVISION = 'context-bpl-event-string-enum-runtime-guard-v1'


class _JsonStringEnum(frozenset):
    def __contains__(self, value):
        return isinstance(value, str) and super().__contains__(value)


def install_reward_schema_guard():
    """Install idempotently and return JSON-serializable execution metadata."""
    from . import reward_state as core

    enums = {
        'BASES': ('both', 'image', 'taxonomy'),
        'VERDICTS': ('conflict', 'defer', 'keep', 'uncertain'),
    }
    for name, expected in enums.items():
        current = getattr(core, name)
        if set(current) != set(expected):
            raise RuntimeError('Frozen reward enum differs: ' + name)
        if not isinstance(current, _JsonStringEnum):
            setattr(core, name, _JsonStringEnum(current))
    return dict(
        revision=REVISION,
        target_module='cot120_fourrole_core',
        guarded_fields=['taxon_revision.basis', 'taxon_check.basis', 'taxon_check.verdict'],
        accepted_enum_values={name: list(values) for name, values in enums.items()},
        nonstring_enum_values='invalid_event_schema',
        malformed_payload_preserved=True,
        existing_reward_and_penalty_unchanged=True,
        frozen_source_unchanged=True,
    )
