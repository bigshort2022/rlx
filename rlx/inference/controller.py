"""Bounded dependent-stage workflows and durable, denominator-preserving receipts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid

from .policy import TabularPolicy, canonical, digest
from .prompts import build_messages, prompt_identity
from .transport import TransportError
from .tasks import HORIZON_STAGE_COUNTS


@dataclass(frozen=True)
class Limits:
    max_calls: int = 24
    max_rounds: int = 3
    max_tokens: int = 6144
    response_tokens: int = 256
    timeout: float = 120.0
    max_response_bytes: int = 65536
    max_context_bytes: int = 65536
    no_progress_rounds: int = 3

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == 'timeout':
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError('timeout must be finite and positive')
            elif type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')


class ReceiptWriter:
    def __init__(self, path):
        self.stream = Path(path).open('x', encoding='utf-8')

    def __call__(self, event):
        self.stream.write(canonical(event) + '\n')
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()


def validate_tasks(tasks):
    if not isinstance(tasks, list) or not tasks or len(tasks) > 10000:
        raise ValueError('Expected 1..10000 tasks')
    task_ids, stage_ids = set(), set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {'id', 'split', 'horizon', 'stages'}:
            raise ValueError('Invalid task schema')
        task_id = task['id']
        if not isinstance(task_id, str) or not 1 <= len(task_id) <= 256 or task_id in task_ids:
            raise ValueError('Invalid or duplicate task id')
        task_ids.add(task_id)
        if task['split'] not in ('train', 'test') or task['horizon'] not in ('medium', 'long'):
            raise ValueError('Invalid task split/horizon')
        stages = task['stages']
        if not isinstance(stages, list) or len(stages) not in HORIZON_STAGE_COUNTS[task['horizon']]:
            raise ValueError('Incorrect dependent-stage count')
        for stage in stages:
            if not isinstance(stage, dict) or set(stage) != {'id', 'prompt', '_fixture'}:
                raise ValueError('Invalid stage schema')
            if (not isinstance(stage['id'], str) or not 1 <= len(stage['id']) <= 512
                    or stage['id'] in stage_ids):
                raise ValueError('Invalid or duplicate stage id')
            stage_ids.add(stage['id'])
            if (not isinstance(stage['prompt'], str) or not stage['prompt']
                    or len(stage['prompt'].encode()) > 262144 or not isinstance(stage['_fixture'], dict)):
                raise ValueError('Invalid stage prompt/fixture')
    if len(canonical(tasks).encode()) > 16 * 1024 * 1024:
        raise ValueError('Task data exceeds 16 MiB')
    return tasks


def _state(status, round_number, remaining_stages, calls, charged, limits):
    # Pool across task identities and positions. These are observations, never
    # fixture-derived operation labels or expected answers.
    return canonical({'status': status, 'rounds_left': min(limits.max_rounds - round_number, 3),
                      'calls_per_stage': min(max(0, limits.max_calls - calls) // remaining_stages, 3),
                      'token_caps_per_stage': min(max(0, limits.max_tokens - charged)
                                                 // limits.response_tokens // remaining_stages, 3)})


def _candidate_digest(candidate):
    from .verify import _parse

    try:
        return digest(_parse(candidate))
    except (ValueError, TypeError, RecursionError, OverflowError):
        # Invalid text stays byte-distinct: Unicode whitespace is not JSON whitespace.
        return hashlib.sha256(b'invalid\0' + candidate.encode('utf-8', errors='surrogatepass')).hexdigest()


def run_task(task, transport, limits, mode, policy=None, *, training=False, receipt_sink=None,
             dataset_digest=None, training_episode=None, prompt_style='full'):
    from .verify import verify_recipe

    validate_tasks([task])
    profile = prompt_identity(prompt_style)
    if not training and task['split'] != 'test':
        raise ValueError('Evaluation requires test split')
    if mode not in ('single', 'fixed', 'learned'):
        raise ValueError('Unknown policy mode')
    if training and (mode != 'learned' or task['split'] != 'train'):
        raise ValueError('Training requires learned mode and train split')
    if mode == 'learned':
        if policy is None or (training and policy.frozen) or (not training and (not policy.trained or not policy.frozen)):
            raise ValueError('Learned evaluation requires trained frozen policy')
        if not training and task['id'] in policy.training_task_ids:
            raise ValueError('Training task cannot be heldout evaluation')
        policy.assert_prompt_compatible(prompt_style)
    policy_task = {'id': task['id'], 'split': task['split']}
    run_id = uuid.uuid4().hex
    started = time.monotonic()
    deadline = started + limits.timeout
    identity = {'run_id': run_id, 'task_id': task['id'], 'task_digest': digest(task),
                'dataset_digest': dataset_digest, 'split': task['split'], 'horizon': task['horizon'],
                'mode': mode, 'phase': 'train' if training else 'eval', 'endpoint': transport.endpoint,
                'requested_model': transport.model, **profile,
                'policy_hash': policy.digest if mode == 'learned' else digest({'mode': mode}),
                'policy_trained': policy.trained if mode == 'learned' else None,
                'policy_updates': policy.updates if mode == 'learned' else None,
                'policy_kind': 'small_tabular_controller' if mode == 'learned' else mode,
                'unseen_state_action': 'revise' if mode == 'learned' else None,
                'policy_provenance': policy.provenance() if mode == 'learned' else None,
                'reward_definition': TabularPolicy.REWARD,
                'training_episode': training_episode if training else None,
                'limits': asdict(limits)}

    def emit(event, **fields):
        if receipt_sink is not None:
            receipt_sink(dict(identity, event=event, elapsed_seconds=time.monotonic() - started, **fields))

    emit('workflow_start')
    calls = charged = accepted = retries = prompt_tokens = completion_tokens = 0
    prompt_known = completion_known = True
    actual_models = set()
    model_identity_verified = True
    previous = None
    stop_reason = 'accepted'
    stage_results = []
    trajectory = []
    fallback_decisions = exploration_decisions = 0
    for stage_index, stage in enumerate(task['stages']):
        seen = set()
        previous_candidate = feedback = None
        last_progress = None
        no_progress = 0
        stage_accepted = False
        rounds = 1 if mode == 'single' else limits.max_rounds
        remaining_stages = len(task['stages']) - stage_index
        state = _state('initial', 0, remaining_stages, calls, charged, limits)
        for round_index in range(rounds):
            if time.monotonic() >= deadline:
                stop_reason = 'deadline'
                break
            if calls >= limits.max_calls:
                stop_reason = 'call_budget'
                break
            if charged >= limits.max_tokens:
                stop_reason = 'token_budget'
                break
            action, source = policy.choose(state, training=training) if mode == 'learned' else ('revise', mode)
            fallback_decisions += int(source in ('unseen_state_fallback', 'unobserved_action_prior', 'tie_revise_fallback'))
            exploration_decisions += int(source == 'epsilon_exploration')
            if training:
                trajectory.append([state, action, 0.0])
            decision = {'state': state, 'action': action,
                        'policy_hash': policy.digest if mode == 'learned' else identity['policy_hash'],
                        'policy_updates': policy.updates if mode == 'learned' else None,
                        'policy_trained': policy.trained if mode == 'learned' else None,
                        'decision_source': source}
            emit('policy_decision', stage_id=stage['id'], round=round_index + 1, **decision)
            if action == 'stop':
                emit('policy_stop', stage_id=stage['id'], **decision)
                stop_reason = 'policy_stop'
                break
            messages = build_messages(stage, previous, previous_candidate, feedback, style=prompt_style)
            context_bytes = len(canonical(messages).encode())
            if context_bytes > limits.max_context_bytes:
                stop_reason = 'context_budget'
                break
            cap = min(limits.response_tokens, limits.max_tokens - charged)
            calls += 1
            if training:
                trajectory[-1][2] = -TabularPolicy.REWARD['per_call_cost']
            retries += int(round_index > 0)
            charged += cap
            emit('request', stage_id=stage['id'], round=round_index + 1, call=calls,
                 request_hash=digest(messages), context_bytes=context_bytes, max_tokens=cap,
                 remaining_seconds=max(0, deadline - time.monotonic()), **decision)
            try:
                generated = transport.generate(messages, max_tokens=cap, deadline=deadline,
                                               max_response_bytes=limits.max_response_bytes)
            except TransportError as exc:
                generated = exc.generation
                if generated is not None and generated.model:
                    actual_models.add(generated.model)
                else:
                    model_identity_verified = False
                if generated is None or generated.prompt_tokens is None:
                    prompt_known = False
                else:
                    prompt_tokens += generated.prompt_tokens
                if generated is None or generated.completion_tokens is None:
                    completion_known = False
                else:
                    completion_tokens += generated.completion_tokens
                    charged += generated.completion_tokens - cap
                stop_reason = exc.reason
                emit('attempt', stage_id=stage['id'], round=round_index + 1, status='transport_failure',
                     stop_reason=stop_reason, detail=str(exc),
                     actual_model=generated.model if generated else None,
                     prompt_tokens=generated.prompt_tokens if generated else None,
                     cached_prompt_tokens=generated.cached_prompt_tokens if generated else None,
                     completion_tokens=generated.completion_tokens if generated else None,
                     finish_reason=generated.finish_reason if generated else None,
                     charged_output_tokens=generated.completion_tokens if generated and generated.completion_tokens is not None else cap,
                     **decision)
                break
            if generated.model:
                actual_models.add(generated.model)
            else:
                model_identity_verified = False
            if generated.prompt_tokens is None:
                prompt_known = False
            else:
                prompt_tokens += generated.prompt_tokens
            if generated.completion_tokens is None:
                completion_known = False
            else:
                completion_tokens += generated.completion_tokens
                charged += generated.completion_tokens - cap
            candidate_hash = _candidate_digest(generated.content)
            duplicate = candidate_hash in seen
            seen.add(candidate_hash)
            try:
                verdict = verify_recipe(stage, generated.content, previous)
            except (RecursionError, UnicodeError):
                verdict = {'accepted': False, 'status': 'invalid',
                           'feedback': 'Malformed or excessively nested recipe.',
                           'artifact': None, 'artifact_digest': None}
            is_late = time.monotonic() >= deadline
            success = verdict['accepted'] and not duplicate and not is_late
            progress = (verdict['status'], verdict['feedback'])
            no_progress = no_progress + 1 if progress == last_progress else 1
            last_progress = progress
            if is_late:
                stop_reason = 'deadline'
            elif duplicate:
                stop_reason = 'duplicate_candidate'
            elif success:
                stop_reason = 'accepted'
            elif calls >= limits.max_calls:
                stop_reason = 'call_budget'
            elif charged >= limits.max_tokens:
                stop_reason = 'token_budget'
            elif no_progress >= limits.no_progress_rounds:
                stop_reason = 'no_progress'
            elif round_index + 1 == rounds:
                stop_reason = 'single_attempt' if mode == 'single' else 'round_budget'
            else:
                stop_reason = 'revise'
            terminal = stop_reason != 'revise'
            next_state = _state(verdict['status'], round_index + 1, remaining_stages, calls, charged, limits)
            emit('attempt', stage_id=stage['id'], round=round_index + 1, status=verdict['status'],
                 accepted=success, feedback=verdict['feedback'], artifact_digest=verdict['artifact_digest'],
                 artifact=verdict['artifact'] if success else None, candidate=generated.content,
                 candidate_hash=candidate_hash, actual_model=generated.model,
                 prompt_tokens=generated.prompt_tokens, completion_tokens=generated.completion_tokens,
                 cached_prompt_tokens=generated.cached_prompt_tokens,
                 charged_output_tokens=generated.completion_tokens if generated.completion_tokens is not None else cap,
                 duration_seconds=generated.duration_seconds, response_bytes=generated.response_bytes,
                 finish_reason=generated.finish_reason, stop_reason=stop_reason, **decision)
            state = next_state
            if success:
                previous = verdict['artifact']
                accepted += 1
                stage_accepted = True
                break
            if terminal:
                break
            previous_candidate, feedback = generated.content, verdict['feedback']
        stage_results.append({'stage_id': stage['id'], 'accepted': stage_accepted, 'stop_reason': stop_reason})
        if not stage_accepted:
            break
    completed = accepted == len(task['stages'])
    terminal_reward = TabularPolicy.REWARD['completion' if completed else 'failure_or_abandonment']
    # Completion is a workflow outcome, not a reward for isolated easy stages.
    # Reverse backups propagate terminal failure (including budget exhaustion
    # between stages) without inventing an action or a bootstrap after termination.
    if training and calls:
        policy.record_training_models(policy_task, actual_models, not model_identity_verified)
    if training and trajectory:
        trajectory[-1][2] += terminal_reward
        next_state = None
        for state, action, reward in reversed(trajectory):
            policy.update(policy_task, state, action, reward, next_state)
            emit('policy_update', state=state, action=action, reward=reward, next_state=next_state,
                 updated_policy_hash=policy.digest, updated_policy_updates=policy.updates)
            next_state = state
    result = dict(identity, accepted=completed, accepted_stages=accepted,
                  stages=len(task['stages']), stage_results=stage_results, calls=calls, retries=retries,
                  prompt_tokens=prompt_tokens if prompt_known else None,
                  completion_tokens=completion_tokens if completion_known else None,
                  known_prompt_tokens=prompt_tokens, known_completion_tokens=completion_tokens,
                  charged_output_tokens=charged, actual_models=sorted(actual_models), stop_reason=stop_reason,
                  model_identity_verified=model_identity_verified and calls > 0,
                  duration_seconds=time.monotonic() - started,
                  reward=terminal_reward - calls * TabularPolicy.REWARD['per_call_cost'],
                  fallback_decisions=fallback_decisions,
                  exploration_decisions=exploration_decisions,
                  policy_hash_after=policy.digest if mode == 'learned' else identity['policy_hash'],
                  policy_provenance_after=policy.provenance() if mode == 'learned' else None,
                  training_model_comparison_status=policy.compare_training_models(
                      actual_models, not model_identity_verified or calls == 0)
                  if mode == 'learned' and not training else None)
    emit('workflow_end', **{key: value for key, value in result.items() if key not in identity})
    return result


def _summary(results, input_price=None, output_price=None):
    accepted = sum(item['accepted'] for item in results)
    artifacts = sum(item['accepted_stages'] for item in results)
    usage_known = all(item['prompt_tokens'] is not None and item['completion_tokens'] is not None for item in results)
    cost = None
    if input_price is not None and output_price is not None and usage_known:
        cost = sum(item['prompt_tokens'] * input_price + item['completion_tokens'] * output_price for item in results) / 1000000
    return {'workflows': len(results), 'accepted_workflows': accepted,
            'workflow_acceptance_rate': accepted / len(results) if results else None,
            'stages': sum(item['stages'] for item in results), 'accepted_stages': artifacts,
            'calls': sum(item['calls'] for item in results), 'retries': sum(item['retries'] for item in results),
            'prompt_tokens': sum(item['prompt_tokens'] for item in results) if all(item['prompt_tokens'] is not None for item in results) else None,
            'completion_tokens': sum(item['completion_tokens'] for item in results) if all(item['completion_tokens'] is not None for item in results) else None,
            'charged_output_tokens': sum(item['charged_output_tokens'] for item in results),
            'cost': cost, 'cost_per_accepted_artifact': cost / artifacts if cost is not None and artifacts else None,
            'reviewer_time_seconds': None, 'revenue': None}


def run_benchmark(tasks, transport, limits, modes, *, policy=None, receipt_sink=None,
                  dataset_digest=None, input_price=None, output_price=None, prompt_style='full'):
    validate_tasks(tasks)
    profile = prompt_identity(prompt_style)
    if not modes or len(set(modes)) != len(modes) or any(mode not in ('single', 'fixed', 'learned') for mode in modes):
        raise ValueError('Invalid comparison modes')
    if any(task['split'] != 'test' for task in tasks):
        raise ValueError('Evaluation benchmark accepts only test split')
    if 'learned' in modes and (policy is None or not policy.trained or not policy.frozen
                              or policy.training_task_ids.intersection(task['id'] for task in tasks)):
        raise ValueError('Learned evaluation requires disjoint trained frozen policy')
    if 'learned' in modes:
        policy.assert_prompt_compatible(prompt_style)
    for price in (input_price, output_price):
        if price is not None and (not math.isfinite(price) or price < 0):
            raise ValueError('Prices must be finite and nonnegative')
    dataset_digest = dataset_digest or digest(tasks)
    results = []
    for index, task in enumerate(tasks):
        # Rotate arms per task; no arm always gets the cold/warm position.
        offset = index % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            results.append(run_task(task, transport, limits, mode, policy, receipt_sink=receipt_sink,
                                    dataset_digest=dataset_digest, prompt_style=prompt_style))
    models_by_mode = {mode: sorted({model for result in results if result['mode'] == mode
                                   for model in result['actual_models']}) for mode in modes}
    observed_models = {model for models in models_by_mode.values() for model in models}
    training_model_status = policy.compare_training_models(
        observed_models, not all(r['model_identity_verified'] for r in results)
    ) if 'learned' in modes else None
    if len(observed_models) > 1 or training_model_status == 'unmatched_model':
        comparison_status = 'unmatched_model'
    elif (len(modes) > 1 and observed_models and all(r['model_identity_verified'] for r in results)
          and training_model_status != 'unverified'):
        comparison_status = 'matched'
    else:
        comparison_status = 'unverified'
    return {'schema': 'rlx-inference-report/1', 'dataset_digest': dataset_digest,
            **profile, 'limits': asdict(limits),
            'policy_hash': policy.digest if policy is not None else None,
            'evaluation_policy_provenance': dict(policy.provenance(), policy_hash=policy.digest) if policy else None,
            'reward_definition': TabularPolicy.REWARD,
            'comparison_status': comparison_status, 'actual_models_by_mode': models_by_mode,
            'training_model_comparison_status': training_model_status,
            'model_identity_basis': 'response_model_labels_only', 'model_identity_attested': False,
            'same_model_attribution': comparison_status == 'matched',
            'evaluation': _summary(results, input_price, output_price),
            'by_mode': {mode: _summary([r for r in results if r['mode'] == mode], input_price, output_price) for mode in modes},
            'results': results, 'limitations': [
                'Synthetic recipe workflows; not production acceptance or measured revenue.',
                'Learned policy is a small tabular stop/revise controller, not a trained LLM; unseen or tied states use bounded revise.',
                'State pools operation-agnostic observed status and remaining budgets, not task identity or private fixtures.',
                'All-success training does not establish retry behavior; per-decision fallback and retry coverage are disclosed.',
                'Matched model attribution compares observed response labels across training and evaluation; '
                'it does not attest loaded weights or snapshots. Drift or unknown labels prevent attribution.',
                'Resident endpoint service: prefix cache, warmup and concurrent host load uncontrolled.',
                'Arms interleaved and rotated by task, with identical configured ceilings; single-shot intrinsically spends less.',
                'Unknown usage remains null; requested output cap is charged conservatively for those calls.',
                'Byte-bounded request context; exact tokenizer context size is unavailable.',
                'No isolated speedup or monetary superiority claim.']}
