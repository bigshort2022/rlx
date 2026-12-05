"""Short training-stage latency probes; never label isolated stages as workflows."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import statistics
import time

from rlx.inference.controller import validate_tasks
from rlx.inference.data import _read
from rlx.inference.policy import atomic_json, canonical
from rlx.inference.prompts import build_messages, prompt_identity
from rlx.inference.transport import OpenAITransport, TransportError, strict_json
from rlx.inference.verify import verify_recipe
from benchmarks.run_inference import source_hashes
from benchmarks.serving_receipt import bind_serving_receipt


def select_cases(tasks, selectors):
    validate_tasks(tasks)
    by_id = {task['id']: task for task in tasks}
    cases = []
    identities = set()
    if not 1 <= len(selectors) <= 4 or len(set(selectors)) != len(selectors):
        raise ValueError('Select one to four distinct training stages')
    for selector in selectors:
        task_id, number = selector.rsplit(':', 1)
        task = by_id.get(task_id)
        if task is None or task['split'] != 'train':
            raise ValueError('Development probes require known training tasks, never held-out tasks')
        index = int(number) - 1
        if not 0 <= index < len(task['stages']):
            raise ValueError('Stage index is outside the task')
        identity = (task_id, index)
        if identity in identities:
            raise ValueError('A resolved training stage may only be selected once')
        identities.add(identity)
        cases.append((task_id, task['stages'][index]))
    return cases


def probe(tasks, selectors, transport, styles, repeats, *, response_tokens=512, timeout=60, record=None):
    cases = select_cases(tasks, selectors)
    if not styles or len(set(styles)) != len(styles) or not 1 <= repeats <= 3:
        raise ValueError('Use distinct profiles and one to three repeats')
    for style in styles:
        prompt_identity(style)
    rows, warmups = [], []
    for style in styles:
        # Warm the static prefix; classify later identical stage requests as replays.
        system = build_messages(cases[0][1], style=style)[0]
        warm_messages = [system, {'role': 'user', 'content': 'Return only [].'}]
        warm_row = {**prompt_identity(style), 'status': 'requested',
                    'messages_sha256': hashlib.sha256(canonical(warm_messages).encode()).hexdigest()}
        if record:
            record('warmup_request', warm_row.copy())
        started = time.monotonic()
        try:
            warm = transport.generate(warm_messages, max_tokens=16, deadline=started + timeout)
            warm_row.update(asdict(warm), status='completed')
        except TransportError as error:
            if error.generation is not None:
                warm_row.update(asdict(error.generation))
            warm_row.update(status=error.reason, duration_seconds=time.monotonic() - started)
            raise
        finally:
            warmups.append(warm_row)
            if record:
                record('warmup', warm_row)
        for repeat in range(repeats):
            for task_id, stage in cases:
                previous = stage['_fixture']['previous']
                messages = build_messages(stage, previous, style=style)
                row = {'task_id': task_id, 'stage_id': stage['id'], 'repeat': repeat,
                       **prompt_identity(style), 'accepted': False,
                       'method': 'isolated-training-stage-with-oracle-predecessor'}
                row['exposure'] = 'first' if repeat == 0 else 'exact_replay'
                started = time.monotonic()
                try:
                    generation = transport.generate(messages, max_tokens=response_tokens,
                                                    deadline=started + timeout)
                    row.update(asdict(generation))
                    checked = verify_recipe(stage, generation.content, previous)
                    row.update(accepted=checked['accepted'], status=checked['status'])
                except TransportError as error:
                    if error.generation is not None:
                        row.update(asdict(error.generation))
                    row.update(status=error.reason, duration_seconds=time.monotonic() - started)
                row['messages_sha256'] = hashlib.sha256(canonical(messages).encode('utf-8')).hexdigest()
                rows.append(row)
                if record:
                    record('attempt', row)
    summary = {}
    for style in styles:
        attempts = [row for row in rows if row['prompt_style'] == style]
        first = [row['duration_seconds'] for row in attempts if row['accepted'] and row['exposure'] == 'first']
        replays = [row['duration_seconds'] for row in attempts if row['accepted'] and row['exposure'] == 'exact_replay']
        summary[style] = {
            'attempts': len(attempts), 'accepted': len(first) + len(replays),
            'first_exposure_attempts': sum(row['exposure'] == 'first' for row in attempts),
            'first_exposure_accepted': len(first), 'exact_replay_accepted': len(replays),
            'median_accepted_first_exposure_seconds': statistics.median(first) if first else None,
            'median_accepted_exact_replay_seconds': statistics.median(replays) if replays else None,
            'total_attempt_seconds': sum(row['duration_seconds'] for row in attempts),
        }
    return {'rows': rows, 'warmups': warmups, 'summary': summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--tasks-digest', required=True)
    parser.add_argument('--cases', nargs='+', required=True, help='task-id:one-based-stage')
    parser.add_argument('--styles', nargs='+', choices=('full', 'compact'), default=['full', 'compact'])
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--server-receipt', type=Path, required=True)
    args = parser.parse_args(argv)
    raw = _read(args.tasks)
    if 'sha256:' + hashlib.sha256(raw).hexdigest() != args.tasks_digest:
        parser.error('Task bytes do not match validated materialization')
    tasks = strict_json(raw.decode('utf-8'))
    select_cases(tasks, args.cases)
    binding = bind_serving_receipt(args.server_receipt, args.endpoint, args.model)
    if len(set(args.styles)) != len(args.styles):
        parser.error('Duplicate profiles are not a comparison')
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = {'schema': 'rlx-training-stage-probe/2', 'status': 'running',
              'task_digest': args.tasks_digest, 'requested_model': args.model, 'endpoint': args.endpoint,
              'serving_receipt': binding, 'source_sha256': source_hashes(Path(__file__).resolve().parents[1]),
              'selectors': args.cases, 'styles': args.styles, 'repeats': args.repeats,
              'response_tokens': 512, 'request_timeout': 60,
              'qualification': 'Training stage probes only; not held-out or end-to-end workflow evidence'}
    events = []

    def record(kind, row):
        events.append({'event': kind, **row})
        atomic_json(args.output / 'events.json', events)

    atomic_json(args.output / 'probe.json', report)
    try:
        result = probe(tasks, args.cases, OpenAITransport(args.endpoint, args.model), args.styles,
                       args.repeats, record=record)
        report.update(result, status='completed')
    except BaseException as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        atomic_json(args.output / 'probe.json', report)
    print(report['summary'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
