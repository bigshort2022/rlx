"""Command-line training and heldout comparison, without model/runtime imports."""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
from pathlib import Path
import sys

from .controller import Limits, ReceiptWriter, _summary, run_benchmark, run_task, validate_tasks
from .policy import TabularPolicy, atomic_json, canonical
from .prompts import PROMPT_STYLES, prompt_identity
from .transport import OpenAITransport, strict_json


def parser():
    result = argparse.ArgumentParser(description='Bounded synthetic recipe repair; never executes model code.')
    result.add_argument('--endpoint', default='http://127.0.0.1:8081/v1/planner')
    result.add_argument('--model', default='planner')
    result.add_argument('--output', type=Path, required=True, help='New output directory (must not exist)')
    result.add_argument('--tasks', type=Path, help='Recovered payload-validated JSON task list; sole task source when provided')
    result.add_argument('--tasks-digest', help='Required with --tasks: sha256:HEX from validated materialization')
    result.add_argument('--horizon', choices=('medium', 'long', 'all'), default='all')
    result.add_argument('--mode', choices=('single', 'fixed', 'learned', 'compare'), default='compare')
    result.add_argument('--phase', choices=('train', 'eval', 'train-eval'), default='train-eval')
    result.add_argument('--prompt-style', choices=PROMPT_STYLES, default='full')
    result.add_argument('--policy', type=Path, help='Previously trained frozen policy, for eval only')
    result.add_argument('--train-episodes', type=int, default=1)
    result.add_argument('--seed', type=int, default=0)
    result.add_argument('--task-seed', type=int, default=0, help='Builtin task generation seed, independent of policy exploration')
    result.add_argument('--task-variants', type=int, default=1, help='Builtin variants per split, domain and horizon (1..4)')
    for name in ('max_calls', 'max_rounds', 'max_tokens', 'response_tokens', 'max_response_bytes', 'max_context_bytes'):
        result.add_argument('--' + name.replace('_', '-'), type=int, default=getattr(Limits(), name))
    result.add_argument('--timeout', type=float, default=Limits().timeout, help='Wall-clock seconds per workflow')
    result.add_argument('--input-price-per-million', type=float)
    result.add_argument('--output-price-per-million', type=float)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        limits = Limits(**{name: getattr(args, name) for name in (
            'max_calls', 'max_rounds', 'max_tokens', 'response_tokens', 'max_response_bytes', 'max_context_bytes', 'timeout')})
        profile = prompt_identity(args.prompt_style)
        if args.train_episodes <= 0:
            raise ValueError('train-episodes must be positive')
        if not 0 <= args.task_seed < 2**64 or not 1 <= args.task_variants <= 4:
            raise ValueError('task-seed must be unsigned 64-bit and task-variants must be 1..4')
        if args.tasks and (args.task_seed != 0 or args.task_variants != 1):
            raise ValueError('--task-seed and --task-variants apply only to builtin tasks, not --tasks')
        if args.policy and args.phase != 'eval':
            raise ValueError('--policy is for frozen evaluation only; train from scratch without it')
        wants_learned = args.mode in ('learned', 'compare') or args.phase == 'train'
        if bool(args.tasks) != bool(args.tasks_digest):
            raise ValueError('--tasks and --tasks-digest must be supplied together')
        if args.tasks:
            if re.fullmatch(r'sha256:[0-9a-f]{64}', args.tasks_digest) is None:
                raise ValueError('Invalid tasks digest; expected sha256: plus 64 lowercase hex digits')
            descriptor = os.open(args.tasks, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            try:
                info = os.fstat(descriptor)
                if not stat.S_ISREG(info.st_mode) or info.st_size > 8 * 1024 * 1024:
                    raise ValueError('Task input must be a regular file no larger than 8 MiB')
                stream = os.fdopen(descriptor, 'rb')
                descriptor = None  # Ownership transferred only after fdopen succeeds.
                with stream:
                    raw = stream.read(8 * 1024 * 1024 + 1)
            finally:
                if descriptor is not None:
                    os.close(descriptor)
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError('Task file exceeds 8 MiB')
            if 'sha256:' + hashlib.sha256(raw).hexdigest() != args.tasks_digest:
                raise ValueError('Task input digest mismatch')
            tasks = strict_json(raw.decode('utf-8'))
            source = str(args.tasks.resolve())
        else:
            from .tasks import builtin_tasks
            tasks = builtin_tasks(seed=args.task_seed, variants=args.task_variants)
            raw = canonical(tasks).encode()
            source = 'builtin_tasks'
        validate_tasks(tasks)
        dataset_digest = 'sha256:' + hashlib.sha256(raw).hexdigest()
        all_train_ids = {task['id'] for task in tasks if task['split'] == 'train'}
        tasks = [task for task in tasks if args.horizon == 'all' or task['horizon'] == args.horizon]
        train_tasks = [task for task in tasks if task['split'] == 'train']
        test_tasks = [task for task in tasks if task['split'] == 'test']
        if not tasks or (args.phase != 'train' and not test_tasks):
            raise ValueError('No tasks for selected horizon/phase')
        if wants_learned and args.phase != 'eval' and not train_tasks:
            raise ValueError('Training requested without train tasks')
        policy = TabularPolicy.load(args.policy) if args.policy else None
        if policy is not None:
            policy.assert_prompt_compatible(args.prompt_style)
        if policy and not policy.training_task_ids.issubset(all_train_ids):
            raise ValueError('Policy training IDs are not exclusively train IDs in this dataset')
        if wants_learned and args.phase == 'eval' and policy is None:
            raise ValueError('Learned evaluation requires --policy; use --phase train-eval to train')
        # Validate optional prices before sending any requests.
        import math
        for price in (args.input_price_per_million, args.output_price_per_million):
            if price is not None and (not math.isfinite(price) or price < 0):
                raise ValueError('Prices must be finite and nonnegative')
        transport = OpenAITransport(args.endpoint, args.model)
        args.output.mkdir(parents=True, exist_ok=False)
        training_results = []
        initial_policy_hash = policy.digest if policy else None
        with ReceiptWriter(args.output / 'receipts.jsonl') as sink:
            if wants_learned and args.phase != 'eval':
                policy = TabularPolicy(seed=args.seed, prompt_style=args.prompt_style)
                initial_policy_hash = policy.digest
                for episode in range(args.train_episodes):
                    for task in train_tasks:
                        result = run_task(task, transport, limits, 'learned', policy, training=True,
                                          receipt_sink=sink, dataset_digest=dataset_digest,
                                          training_episode=episode, prompt_style=args.prompt_style)
                        result['episode'] = episode
                        training_results.append(result)
                if not policy.trained:
                    report = {'schema': 'rlx-inference-report/1', 'status': 'policy_untrained',
                              **profile, 'dataset_digest': dataset_digest, 'training_results': training_results,
                              'training': _summary(training_results), 'evaluation': None}
                    atomic_json(args.output / 'report.json', report)
                    raise ValueError('No training transitions collected; policy is untrained; evaluation not run')
                policy.freeze()
                policy.save(args.output / 'policy.json')
            if args.phase != 'train':
                modes = ['single', 'fixed', 'learned'] if args.mode == 'compare' else [args.mode]
                report = run_benchmark(test_tasks, transport, limits, modes, policy=policy, receipt_sink=sink,
                                       dataset_digest=dataset_digest, prompt_style=args.prompt_style,
                                       input_price=args.input_price_per_million, output_price=args.output_price_per_million)
            else:
                report = {'schema': 'rlx-inference-report/1', **profile, 'dataset_digest': dataset_digest,
                          'evaluation': None, 'results': [], 'policy_hash': policy.digest}
            report.update(task_source=source, task_source_bytes=len(raw),
                          task_generation=None if args.tasks else {'seed': args.task_seed, 'variants': args.task_variants},
                          training_provenance={
                              'source': 'loaded_frozen_policy' if args.policy else 'current_run' if training_results else None,
                              'episodes_requested': args.train_episodes if training_results else 0,
                              'policy_seed': policy.seed if policy else None,
                              'policy_hash_before': initial_policy_hash,
                              'policy_hash_after': policy.digest if policy else None,
                              'training_task_ids': sorted(policy.training_task_ids) if policy else [],
                              'coverage': policy.provenance() if policy else None},
                          training=_summary(training_results, args.input_price_per_million, args.output_price_per_million),
                          training_results=training_results,
                          policy=policy.as_dict() if policy else None,
                          prices={'input_per_million': args.input_price_per_million,
                                  'output_per_million': args.output_price_per_million})
            if policy is not None and not (args.output / 'policy.json').exists():
                policy.save(args.output / 'policy.json')
            atomic_json(args.output / 'report.json', report)
        print(str((args.output / 'report.json').resolve()))
        return 0
    except (ValueError, OSError) as exc:
        print(f'rlx.inference: {exc}', file=sys.stderr)
        return 2
