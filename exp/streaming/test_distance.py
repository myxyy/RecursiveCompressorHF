import json

from .dialogue_distance import summarize_trace


def test_distance_and_stream_age_are_independent(tmp_path):
    rows = [
        dict(operation='get', start=128, tokens_since_set=32, prediction=[24, 5], target=[24, 5]),
        dict(operation='get', start=32768, tokens_since_set=32, prediction=[24, 6], target=[24, 5]),
        dict(operation='get', start=65535, tokens_since_set=2000, prediction=[25, 5], target=[24, 5]),
        dict(operation='set', start=40000, tokens_since_set=None, prediction=[6, 5], target=[6, 5]),
    ]
    path = tmp_path/'trace.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    result = summarize_trace(path)
    groups = {(row['region'], row['distance_bucket']): row for row in result['groups']}
    assert groups[('early', '64')]['correct'] == 1
    assert groups[('late', '64')]['correct'] == 0
    assert groups[('late', '64')]['first_token_correct'] == 1
    assert groups[('late', 'larger')]['questions'] == 1
    assert groups[('all', 'all')]['questions'] == 3
    assert result['distance_distribution']['late']['within_1024'] == 1
