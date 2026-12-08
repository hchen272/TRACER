import json

from tracer.common import read_jsonl


def test_jsonl_preserves_unicode_line_separators_inside_outputs(tmp_path):
    path = tmp_path / 'predictions.jsonl'
    expected = [{'raw_output': 'before\u0085middle\u2028after\u2029end'}, {'image_id': 2}]
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in expected), encoding='utf-8')
    assert read_jsonl(path) == expected
