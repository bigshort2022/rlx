import json

import pytest

from benchmarks.serving_receipt import bind_serving_receipt


def receipt():
    return {'model': 'pinned-model', 'model_key': ['pinned-model', None, None], 'pid': 123,
            'repo': 'repo/model', 'revision': 'revision', 'launcher_sha256': 'launcher',
            'config_sha256': 'config', 'server_args': {'model': 'pinned-model',
                'host': '127.0.0.1', 'port': 8098, 'prompt_cache_size': 1}}


def test_same_model_with_different_cache_has_distinct_serving_identity(tmp_path):
    identities = []
    for size in (1, 4):
        value = receipt()
        value['server_args']['prompt_cache_size'] = size
        path = tmp_path / f'ready-{size}.json'
        path.write_text(json.dumps(value))
        identities.append(bind_serving_receipt(path, 'http://127.0.0.1:8098/v1', 'pinned-model'))
    assert identities[0]['sha256'] != identities[1]['sha256']
    assert [item['receipt']['server_args']['prompt_cache_size'] for item in identities] == [1, 4]


@pytest.mark.parametrize('change', ['label', 'loaded_key', 'endpoint', 'missing_provenance', 'pid', 'model_arg'])
def test_inconsistent_serving_identity_is_rejected(tmp_path, change):
    value = receipt()
    endpoint = 'http://127.0.0.1:8098/v1'
    if change == 'label':
        value['model'] = 'another-model'
    elif change == 'loaded_key':
        value['model_key'][0] = 'another-model'
    elif change == 'endpoint':
        endpoint = 'http://127.0.0.1:8099/v1'
    elif change == 'missing_provenance':
        del value['launcher_sha256']
    elif change == 'pid':
        value['pid'] = True
    else:
        value['server_args']['model'] = 'another-model'
    path = tmp_path / 'ready.json'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        bind_serving_receipt(path, endpoint, 'pinned-model')
