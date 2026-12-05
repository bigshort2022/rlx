"""Materialize tasks through mlx-data-axi, then run a bounded real-model canary."""

import argparse
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

from rlx.inference.data import materialize_tasks, _read
from rlx.inference.controller import validate_tasks
from rlx.inference.transport import strict_json
from rlx.inference.tasks import builtin_tasks
from rlx.inference.policy import atomic_json
from benchmarks.serving_receipt import bind_serving_receipt


class CampaignInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum


def interrupt(signum, frame):
    raise CampaignInterrupted(signum)


def run_owned(command, log, timeout):
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    finally:
        # Signal the owned group even when its launcher has already exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def source_hashes(root):
    paths = [root / "rlx/__init__.py", *(root / "benchmarks" / name for name in (
        "run_inference.py", "probe_inference.py", "serving_receipt.py", "serve_cached.py"))]
    paths.extend(sorted((root / "rlx/inference").glob("*.py")))
    result = {}
    for path in paths:
        with path.open("rb") as stream:
            result[str(path.relative_to(root))] = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-command', nargs='+', required=True)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8081/v1/planner')
    parser.add_argument('--model', default='planner')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workflow-timeout', type=float, default=120)
    parser.add_argument('--max-calls', type=int, default=24)
    parser.add_argument('--max-rounds', type=int, default=3)
    parser.add_argument('--max-tokens', type=int, default=6144)
    parser.add_argument('--response-tokens', type=int, default=256)
    parser.add_argument('--task-seed', type=int, default=0)
    parser.add_argument('--task-variants', type=int, default=1)
    parser.add_argument('--train-episodes', type=int, default=1)
    parser.add_argument('--task-suite', choices=('maintenance', 'business'), default='maintenance')
    parser.add_argument('--task-file', type=Path, help='Replay a bounded frozen task list through native materialization')
    parser.add_argument('--prompt-style', choices=('full', 'compact'), default='full')
    parser.add_argument('--phase', choices=('train-eval', 'eval'))
    parser.add_argument('--mode', choices=('compare', 'single', 'fixed'))
    parser.add_argument('--server-receipt', type=Path, help='Bind the owned loaded-model receipt to this campaign')
    args = parser.parse_args()
    args.mode = args.mode or ('fixed' if args.task_suite == 'business' else 'compare')
    args.phase = args.phase or ('train-eval' if args.mode == 'compare' else 'eval')
    if not (0 < args.workflow_timeout <= 600):
        parser.error('workflow-timeout must be in (0, 600] seconds')
    if any(value <= 0 for value in (args.max_calls, args.max_rounds, args.max_tokens, args.response_tokens)):
        parser.error('call/round/token budgets must be positive')
    if not 1 <= args.train_episodes <= 16:
        parser.error('train-episodes must be in 1..16')
    if args.phase == 'eval' and args.mode == 'compare':
        parser.error('eval-only campaigns require single or fixed mode; learned comparison requires training')
    if args.task_file:
        if args.task_suite != 'maintenance' or args.task_seed != 0 or args.task_variants != 1:
            parser.error('--task-file cannot be combined with task generation options')
        tasks = strict_json(_read(args.task_file).decode('utf-8'))
    elif args.task_suite == 'business':
        from rlx.inference.business_tasks import business_tasks
        tasks = business_tasks(seed=args.task_seed, variants=args.task_variants)
    else:
        tasks = builtin_tasks(seed=args.task_seed, variants=args.task_variants)
    validate_tasks(tasks)
    train_count = sum(task['split'] == 'train' for task in tasks)
    test_count = sum(task['split'] == 'test' for task in tasks)
    if not test_count or (args.mode == 'compare' and not train_count):
        parser.error('campaign requires test tasks and learned comparison requires train tasks')
    training_workflows = train_count * args.train_episodes if args.mode == 'compare' else 0
    evaluation_workflows = test_count * (3 if args.mode == 'compare' else 1)
    binding = bind_serving_receipt(args.server_receipt, args.endpoint, args.model) if args.server_receipt else None
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    manifest = {
        'schema': 'rlx-mini-inference-campaign/3', 'status': 'preparing_data',
        'workload': 'frozen-task-replay' if args.task_file else 'synthetic-' + args.task_suite,
        'task_source': str(args.task_file.resolve()) if args.task_file else args.task_suite,
        'prompt_style': args.prompt_style, 'phase': args.phase, 'mode': args.mode,
        'training_workflow_count': training_workflows, 'evaluation_workflow_count': evaluation_workflows,
        'serving_receipt': binding,
        'qualification': 'bounded-canary-not-production-or-economic-evidence',
        'host': {'platform': platform.platform(), 'machine': platform.machine(), 'python': sys.version},
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'source_sha256': source_hashes(Path(__file__).resolve().parents[1]),
        'endpoint': args.endpoint, 'requested_model': args.model,
        'task_ids': [task['id'] for task in tasks],
        'training_task_ids': [task['id'] for task in tasks if task['split'] == 'train'],
        'evaluation_task_ids': [task['id'] for task in tasks if task['split'] == 'test'],
        'task_seed': None if args.task_file else args.task_seed,
        'task_variants': None if args.task_file else args.task_variants,
        'train_episodes': args.train_episodes,
        'limits': {'calls': args.max_calls, 'rounds_per_stage': args.max_rounds,
                   'output_tokens': args.max_tokens, 'response_tokens': args.response_tokens,
                   'workflow_seconds': args.workflow_timeout},
        'service': 'explicit endpoint; cache and concurrent host load not controlled',
        'revenue': None, 'human_review_time_saved': None,
    }
    manifest_path = output / 'campaign.json'
    atomic_json(manifest_path, manifest)
    previous_handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        data = materialize_tasks(args.data_command, tasks, output / 'data', timeout=30)
        task_path = Path(data['tasks_path']).resolve()
        manifest['data'] = {key: value for key, value in data.items() if key != 'tasks'}
        manifest['task_file_digest'] = data['tasks_digest']
        command = [sys.executable, '-m', 'rlx.inference', '--tasks', str(task_path),
                   '--tasks-digest', data['tasks_digest'],
                   '--endpoint', args.endpoint, '--model', args.model,
                   '--output', str(output / 'inference'), '--horizon', 'all',
                   '--mode', args.mode, '--phase', args.phase, '--seed', '1',
                   '--prompt-style', args.prompt_style,
                   '--train-episodes', str(args.train_episodes), '--max-calls', str(args.max_calls),
                   '--max-rounds', str(args.max_rounds), '--max-tokens', str(args.max_tokens),
                   '--response-tokens', str(args.response_tokens), '--timeout', str(args.workflow_timeout)]
        manifest.update(status='running', command=command)
        atomic_json(manifest_path, manifest)
        # Every training pass and every held-out policy arm retain their wall budget.
        workflow_count = training_workflows + evaluation_workflows
        started = time.monotonic()
        with (output / 'inference.log').open('wb') as log:
            returncode = run_owned(command, log, workflow_count * args.workflow_timeout + 60)
        manifest.update(status='completed' if returncode == 0 else 'failed',
                        returncode=returncode, elapsed_seconds=time.monotonic() - started)
        atomic_json(manifest_path, manifest)
        print(json.dumps({'campaign': str(manifest_path), 'status': manifest['status']}), flush=True)
        return returncode
    except CampaignInterrupted as error:
        manifest.update(status='cancelled', signal=error.signum)
        atomic_json(manifest_path, manifest)
        return 128 + error.signum
    except Exception as error:
        manifest.update(status='failed', error_type=type(error).__name__, error=str(error))
        atomic_json(manifest_path, manifest)
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
