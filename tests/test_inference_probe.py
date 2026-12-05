import json

import pytest

from benchmarks.probe_inference import probe, select_cases
from rlx.inference.tasks import builtin_tasks
from rlx.inference.transport import Generation, TransportError


def selected():
    tasks = builtin_tasks(seed=3)
    task = next(task for task in tasks if task['split'] == 'train' and task['horizon'] == 'long')
    return tasks, task, [task['id'] + ':1']


def test_probe_latency_excludes_failed_attempts_but_retains_denominator():
    tasks, task, selectors = selected()
    good = json.dumps([{'op': 'project', 'keys': list(task['stages'][0]['_fixture']['expected'][0])}])

    class Transport:
        responses = iter([('[]', 0.3), (good, 0.2), ('[]', 0.1)])

        def generate(self, *_args, **_kwargs):
            content, duration = next(self.responses)
            return Generation(content, 'test', 100, 2, 'stop', 100, duration, 20)

    events = []
    result = probe(tasks, selectors, Transport(), ['compact'], 2, record=lambda kind, row: events.append((kind, row)))
    assert [row['accepted'] for row in result['rows']] == [True, False]
    assert result['summary']['compact']['attempts'] == 2
    assert result['summary']['compact']['accepted'] == 1
    assert result['summary']['compact']['median_accepted_first_exposure_seconds'] == 0.2
    assert result['summary']['compact']['median_accepted_exact_replay_seconds'] is None
    assert result['summary']['compact']['total_attempt_seconds'] == pytest.approx(0.3)
    assert [kind for kind, _ in events] == ['warmup_request', 'warmup', 'attempt', 'attempt']
    assert all(row['cached_prompt_tokens'] == 20 for row in result['rows'])


def test_probe_retains_transport_failures_without_claiming_success_latency():
    tasks, _, selectors = selected()

    class Transport:
        calls = 0

        def generate(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return Generation('[]', 'test', 10, 2, 'stop', 100, 0.1)
            raise TransportError('deadline')

    result = probe(tasks, selectors, Transport(), ['full'], 1)
    assert result['rows'][0]['status'] == 'deadline'
    assert result['summary']['full']['attempts'] == 1
    assert result['summary']['full']['accepted'] == 0
    assert result['summary']['full']['median_accepted_first_exposure_seconds'] is None


@pytest.mark.parametrize('case', ['heldout', 'zero', 'too_large', 'duplicate', 'alias'])
def test_probes_cannot_use_heldout_or_invalid_stage_selectors(case):
    tasks, task, _ = selected()
    selectors = {
        'heldout': [next(task['id'] for task in tasks if task['split'] == 'test') + ':1'],
        'zero': [task['id'] + ':0'], 'too_large': [task['id'] + ':99'],
        'duplicate': [task['id'] + ':1', task['id'] + ':1'],
        'alias': [task['id'] + ':1', task['id'] + ':01'],
    }[case]
    with pytest.raises(ValueError):
        select_cases(tasks, selectors)
    # The public entry point must reject before warming or invoking a model.
    with pytest.raises(ValueError):
        probe(tasks, selectors, None, ['full'], 1)


def test_truncated_warmup_preserves_known_usage_in_journal():
    tasks, _, selectors = selected()

    class Transport:
        def generate(self, *_args, **_kwargs):
            generation = Generation('[', 'test', 100, 16, 'length', 100, 0.2, 50)
            raise TransportError('truncated', generation=generation)

    events = []
    with pytest.raises(TransportError):
        probe(tasks, selectors, Transport(), ['compact'], 1,
              record=lambda kind, row: events.append((kind, row)))
    assert [kind for kind, _ in events] == ['warmup_request', 'warmup']
    assert events[-1][1]['status'] == 'truncated'
    assert events[-1][1]['completion_tokens'] == 16
    assert events[-1][1]['cached_prompt_tokens'] == 50


def test_exact_replay_latency_cannot_lower_first_exposure_estimate():
    tasks, task, selectors = selected()
    good = json.dumps([{'op': 'project', 'keys': list(task['stages'][0]['_fixture']['expected'][0])}])

    class Transport:
        times = iter([0.2, 10.0, 0.1])

        def generate(self, *_args, **_kwargs):
            return Generation(good, 'test', 100, 2, 'stop', 100, next(self.times))

    summary = probe(tasks, selectors, Transport(), ['compact'], 2)['summary']['compact']
    assert summary['accepted'] == 2
    assert summary['median_accepted_first_exposure_seconds'] == 10.0
    assert summary['median_accepted_exact_replay_seconds'] == 0.1
