import json

import pytest

from rlx.inference.policy import TabularPolicy


def trained(style):
    policy = TabularPolicy(prompt_style=style)
    policy.update({'id': 'train', 'split': 'train'}, 'initial', 'revise', 1, None)
    return policy.freeze()


@pytest.mark.parametrize('style', ['full', 'compact'])
def test_saved_policy_preserves_profile_and_rejects_other_profile(tmp_path, style):
    policy = trained(style)
    path = tmp_path / 'policy.json'
    policy.save(path)
    restored = TabularPolicy.load(path)
    assert restored.digest == policy.digest
    restored.assert_prompt_compatible(style)
    with pytest.raises(ValueError, match='prompt'):
        restored.assert_prompt_compatible('compact' if style == 'full' else 'full')


@pytest.mark.parametrize('field,value', [
    ('prompt_hash', 'stale'), ('prompt_version', 'old'),
    ('prompt_style', 'unknown'), ('prompt_style', None), ('prompt_style', []),
])
def test_policy_rejects_stale_or_invalid_prompt_identity(tmp_path, field, value):
    document = trained('compact').as_dict()
    document[field] = value
    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        TabularPolicy.load(path)


def test_policy_rejects_missing_prompt_identity(tmp_path):
    document = trained('full').as_dict()
    del document['prompt_hash']
    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='prompt'):
        TabularPolicy.load(path)


def test_policy_rejects_contradictory_persisted_training_profile(tmp_path):
    from rlx.inference.prompts import prompt_identity
    document = trained('full').as_dict()
    document.update(prompt_identity('compact'))
    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='contradicts'):
        TabularPolicy.load(path)
