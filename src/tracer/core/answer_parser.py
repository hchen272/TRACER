# Adapted from the original TRACER experiment source; see docs/method.md.
"""Content extraction from one explicit final answer, independent of think format.

No thought search, name lookup, ground truth, model or network operations.
"""
from __future__ import annotations

import re

from .metrics_parser import _json, extract_answer


PARSER_REVISION = 'unique_final_answer_content_v2'


def extract_final_content(raw):
    strict = extract_answer(raw)
    result = dict(strict)
    result.update(parser_revision=PARSER_REVISION,
                  original_answer_block_valid=strict['answer_block_valid'],
                  original_json_object_valid=strict['json_object_valid'],
                  original_errors=list(strict['errors']),
                  content_parse_source='strict_final_answer' if strict['json_object_valid'] else None,
                  recovered_content=False)
    if not isinstance(raw, str):
        return result
    # One explicit terminal answer only. A missing think close does not erase
    # its content; nested/multiple answer blocks or trailing decisions fail.
    if raw.count('<answer>') != 1 or raw.count('</answer>') != 1:
        return result
    match = re.search(r'<answer>([\s\S]*?)</answer>\s*\Z', raw)
    if not match or re.search(r'</?(?:think|answer)\b', match[1]):
        result.update(answer_block_valid=False, answer_text=None,
                      parsed_answer=None, json_object_valid=False,
                      content_parse_source=None)
        return result
    try:
        answer = _json(match[1].strip())
        if not isinstance(answer, dict):
            raise ValueError('Final answer is not one JSON object')
    except (TypeError, ValueError):
        result.update(answer_block_valid=False, answer_text=None,
                      parsed_answer=None, json_object_valid=False,
                      content_parse_source=None)
        return result
    result.update(answer_block_valid=True, answer_text=match[1].strip(),
                  parsed_answer=answer, json_object_valid=True,
                  content_parse_source='unique_terminal_answer_ignoring_think_format',
                  recovered_content=not strict['json_object_valid'])
    # All original CoT/envelope fields deliberately remain unchanged.
    return result
