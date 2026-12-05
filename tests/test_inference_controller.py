import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from rlx.inference.cli import main
from rlx.inference.controller import Limits, ReceiptWriter, _candidate_digest, _state, run_benchmark, run_task, validate_tasks
from rlx.inference.policy import TabularPolicy
from rlx.inference.tasks import builtin_tasks
from rlx.inference.transport import Generation
from test_inference_transport import response, server


def task_for(split='test', horizon='medium'):
    return next(task for task in builtin_tasks() if task['split'] == split and task['horizon'] == horizon)


def good_replies(task):
    return [response(json.dumps(stage['_fixture']['reference_recipe'])) for stage in task['stages']]


class StubTransport:
    endpoint = 'http://fixture.invalid/v1/planner'
    model = 'planner'

    def __init__(self, candidates, actual_model='actual-model'):
        self.candidates = iter(candidates)
        self.calls = 0
        self.actual_model = actual_model

    def generate(self, messages, **kwargs):
        self.calls += 1
        return Generation(next(self.candidates), self.actual_model, 10, 1, 'stop', 100, 0.01)


class TrackingPolicy(TabularPolicy):
    def __init__(self, **kwargs):
        super().__init__(epsilon=0, **kwargs)
        self.decisions = []
        self.transitions = []

    def choose(self, state, *, training=False):
        action, source = super().choose(state, training=training)
        self.decisions.append((state, action, self.digest, self.updates))
        return action, source

    def update(self, task, state, action, reward, next_state):
        self.transitions.append((task, state, action, reward, next_state))
        super().update(task, state, action, reward, next_state)


class ControllerTests(unittest.TestCase):
    def test_dependent_stages_and_private_fixture_isolation(self):
        for horizon in ('medium', 'long'):
            task = task_for(horizon=horizon)
            with self.subTest(horizon=horizon), server(good_replies(task)) as (transport, requests):
                result = run_task(task, transport, Limits(max_calls=12, max_tokens=4096), 'fixed')
            self.assertTrue(result['accepted'])
            self.assertEqual(result['accepted_stages'], len(task['stages']))
            self.assertEqual(result['actual_models'], ['actual-model'])
            payload = json.dumps(requests)
            self.assertNotIn('private_', payload)
            self.assertNotIn('reference_recipe', payload)
            self.assertIn('rlx-recipe-artifact/1', requests[1][1]['messages'][1]['content'])
            self.assertIsNone(result['completion_tokens'])

    def test_duplicate_and_no_progress_stop_before_next_stage(self):
        for replies, reason, calls in [([response('[]')], 'duplicate_candidate', 2),
                ([response('[{"op":"sort","keys":["state"],"descending":false}]'),
                  response('[{"op":"sort","keys":["id"],"descending":false}]'),
                  response('[{"op":"sort","keys":["team"],"descending":false}]')], 'no_progress', 3)]:
            with self.subTest(reason=reason), server(replies) as (transport, requests):
                result = run_task(task_for(), transport, Limits(max_rounds=5), 'fixed')
            self.assertEqual(result['stop_reason'], reason)
            self.assertEqual(len(requests), calls)
            self.assertEqual(result['accepted_stages'], 0)

    def test_budgets_and_failed_denominators(self):
        task = task_for()
        with server([good_replies(task)[0]] * 2) as (transport, requests):
            report = run_benchmark([task], transport, Limits(max_calls=1), ['single', 'fixed'])
        self.assertEqual(report['evaluation']['workflows'], 2)
        self.assertEqual(report['evaluation']['accepted_workflows'], 0)
        self.assertEqual(report['evaluation']['stages'], 6)
        self.assertEqual(report['evaluation']['accepted_stages'], 2)
        self.assertEqual(report['results'][0]['stop_reason'], 'call_budget')
        with server(good_replies(task)) as (transport, requests):
            result = run_task(task, transport, Limits(max_tokens=1, response_tokens=1), 'fixed')
        self.assertEqual(result['stop_reason'], 'token_budget')
        self.assertEqual(len(requests), 1)

    def test_frozen_policy_and_training_split_enforced(self):
        with server([response()]) as (transport, requests):
            with self.assertRaises(ValueError):
                run_task(task_for(), transport, Limits(), 'learned', TabularPolicy(), training=True)
            self.assertEqual(requests, [])
        policy = TabularPolicy(seed=1, epsilon=0)
        task = task_for('train')
        with server(good_replies(task)) as (transport, _):
            run_task(task, transport, Limits(), 'learned', policy, training=True)
        policy.freeze()
        digest = policy.digest
        task = task_for()
        with server(good_replies(task)) as (transport, _):
            result = run_task(task, transport, Limits(), 'learned', policy)
        self.assertTrue(result['accepted'])
        self.assertEqual(policy.digest, digest)
        self.assertNotIn(task['id'], policy.training_task_ids)

    def test_receipts_persist_failure_and_report_unknown_cost(self):
        with tempfile.TemporaryDirectory() as directory, server([response(finish='length')]) as (transport, _):
            path = Path(directory) / 'receipts.jsonl'
            with ReceiptWriter(path) as sink:
                report = run_benchmark([task_for()], transport, Limits(), ['single'], receipt_sink=sink)
            events = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(events[-1]['event'], 'workflow_end')
            self.assertEqual(events[-1]['stop_reason'], 'truncated')
            self.assertEqual(report['evaluation']['workflows'], 1)
            self.assertIsNone(report['evaluation']['cost_per_accepted_artifact'])
            self.assertEqual(events[0]['event'], 'workflow_start')

    def test_context_bound_prevents_http_and_schema_rejects_alias_ids(self):
        with server([response()]) as (transport, requests):
            result = run_task(task_for(), transport, Limits(max_context_bytes=10), 'fixed')
            self.assertEqual(result['stop_reason'], 'context_budget')
            self.assertEqual(requests, [])
        task = task_for()
        with self.assertRaises(ValueError):
            validate_tasks([task, task])

    def test_cli_consumes_exact_task_file_and_freezes_train_only_policy(self):
        train, heldout = task_for('train'), task_for('test')
        replies = good_replies(train) + good_replies(heldout) * 3
        with tempfile.TemporaryDirectory() as directory, server(replies) as (transport, requests):
            root = Path(directory)
            raw = json.dumps([train, heldout], indent=2).encode()
            source = root / 'tasks.json'
            source.write_bytes(raw)
            output = root / 'campaign'
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(['--endpoint', transport.endpoint, '--tasks', str(source),
                             '--tasks-digest', 'sha256:' + hashlib.sha256(raw).hexdigest(),
                             '--output', str(output), '--mode', 'compare', '--phase', 'train-eval'])
            self.assertEqual(code, 0)
            report = json.loads((output / 'report.json').read_text())
            self.assertEqual(report['dataset_digest'], 'sha256:' + hashlib.sha256(raw).hexdigest())
            self.assertEqual(report['evaluation']['workflows'], 3)
            self.assertEqual(report['evaluation']['accepted_workflows'], 3)
            self.assertEqual(report['training']['workflows'], 1)
            self.assertEqual(report['policy']['training_task_ids'], [train['id']])
            self.assertTrue(report['policy']['frozen'])
            self.assertEqual({r['policy_hash'] for r in report['results'] if r['mode'] == 'learned'},
                             {TabularPolicy.load(output / 'policy.json').digest})
            self.assertNotIn('private_', json.dumps(requests))

    def test_compare_rotates_arms_and_all_failures_stay_in_denominator(self):
        tasks = [task for task in builtin_tasks() if task['split'] == 'test' and task['horizon'] == 'medium']
        with server([response(finish='length')]) as (transport, _):
            report = run_benchmark(tasks, transport, Limits(), ['single', 'fixed'])
        self.assertEqual([item['mode'] for item in report['results']], ['single', 'fixed', 'fixed', 'single'])
        self.assertEqual(report['evaluation']['workflows'], 4)
        self.assertEqual(report['evaluation']['stages'], 12)
        self.assertEqual(report['evaluation']['accepted_stages'], 0)

    def test_truncated_response_retains_observed_model_and_token_usage(self):
        reply = response(finish='length', usage={'prompt_tokens': 40, 'completion_tokens': 16})
        with server([reply]) as (transport, _):
            report = run_benchmark([task_for()], transport, Limits(), ['single'],
                                   input_price=1, output_price=2)
        result = report['results'][0]
        self.assertEqual(result['stop_reason'], 'truncated')
        self.assertEqual(result['actual_models'], ['actual-model'])
        self.assertEqual(result['completion_tokens'], 16)
        self.assertEqual(result['charged_output_tokens'], 16)
        self.assertEqual(report['evaluation']['accepted_workflows'], 0)
        self.assertAlmostEqual(report['evaluation']['cost'], 72 / 1000000)
        self.assertIsNone(report['evaluation']['cost_per_accepted_artifact'])

    def test_cli_rejects_tampering_symlinks_and_fifo_before_http(self):
        with tempfile.TemporaryDirectory() as directory, server([response()]) as (transport, requests):
            root = Path(directory)
            source = root / 'tasks.json'
            source.write_text(json.dumps([task_for()]))
            link = root / 'link.json'
            link.symlink_to(source)
            fifo = root / 'fifo'
            os.mkfifo(fifo)
            for path in (source, link, fifo):
                with self.subTest(path=path), contextlib.redirect_stderr(io.StringIO()):
                    code = main(['--endpoint', transport.endpoint, '--tasks', str(path),
                                 '--tasks-digest', 'sha256:' + '0' * 64, '--mode', 'single',
                                 '--phase', 'eval', '--output', str(root / 'never-created')])
                self.assertEqual(code, 2)
            self.assertFalse((root / 'never-created').exists())
            self.assertEqual(requests, [])

    def test_every_training_stage_chooses_and_receipts_capture_preupdate_policy(self):
        task = task_for('train')
        policy = TrackingPolicy()
        events = []
        result = run_task(task, StubTransport([json.dumps(s['_fixture']['reference_recipe'])
                                              for s in task['stages']]), Limits(), 'learned',
                          policy, training=True, receipt_sink=events.append)
        self.assertTrue(result['accepted'])
        self.assertEqual(len(policy.decisions), len(task['stages']))
        self.assertEqual(len(policy.transitions), len(policy.decisions))
        for decision, transition in zip(reversed(policy.decisions), policy.transitions):
            self.assertEqual(transition[0], {'id': task['id'], 'split': 'train'})
            self.assertEqual(transition[1:3], decision[:2])
        requests = [e for e in events if e['event'] == 'request']
        self.assertEqual([(e['state'], e['action'], e['policy_hash'], e['policy_updates'])
                          for e in requests], policy.decisions)

    def test_learned_initial_stop_never_requests_or_fabricates_revise_transition(self):
        task = task_for('train')
        policy = TrackingPolicy(alpha=1)
        state = _state('initial', 0, 3, 0, 0, Limits())
        policy.update({'id': 'prior', 'split': 'train'}, state, 'revise', -1.01, None)
        policy.transitions.clear()
        transport = StubTransport([])
        result = run_task(task, transport, Limits(), 'learned', policy, training=True)
        self.assertEqual(result['stop_reason'], 'policy_stop')
        self.assertEqual(transport.calls, 0)
        self.assertEqual(policy.transitions[0][2:], ('stop', -1, None))
        self.assertEqual(result['reward'], -1)

    def test_run_task_rejects_empty_stages_and_training_split_evaluation(self):
        train = task_for('train')
        policy = TabularPolicy()
        policy.update({'id': 'other-train', 'split': 'train'}, 'state', 'revise', 1, None)
        policy.freeze()
        transport = StubTransport([])
        for mode in ('single', 'fixed', 'learned'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                run_task(train, transport, Limits(), mode, policy)
        with self.assertRaises(ValueError):
            run_task(dict(task_for(), stages=[]), transport, Limits(), 'single')
        self.assertEqual(transport.calls, 0)

    def test_candidate_digest_matches_verifier_normalization_only(self):
        recipe = '[{"op":"sort","keys":["id"],"descending":false}]'
        normalized = '[ { "descending": false, "keys": ["id"], "op": "sort" } ]'
        for candidate in (normalized, ' \t\r\n' + recipe, '```json\n' + recipe + '\n```'):
            self.assertEqual(_candidate_digest(candidate), _candidate_digest(recipe))
        self.assertNotEqual(_candidate_digest('\u00a0' + recipe), _candidate_digest(recipe))
        transport = StubTransport(['[]', '```json\n[]\n```'])
        result = run_task(task_for(), transport, Limits(max_rounds=5), 'fixed')
        self.assertEqual(result['stop_reason'], 'duplicate_candidate')
        self.assertEqual(result['calls'], 2)

    def test_deep_and_surrogate_stub_candidates_are_retained_failures(self):
        for candidate in ('[' * 2000 + ']' * 2000, '\ud800', '[{"op":"filter","key":"id","cmp":"eq","value":"\\ud800"}]'):
            with self.subTest(candidate=candidate[:30]):
                events = []
                report = run_benchmark([task_for()], StubTransport([candidate]), Limits(),
                                       ['single'], receipt_sink=events.append)
                self.assertEqual(report['evaluation']['workflows'], 1)
                self.assertEqual(report['evaluation']['accepted_workflows'], 0)
                attempt = next(e for e in events if e['event'] == 'attempt')
                self.assertEqual(attempt['status'], 'invalid')
                self.assertEqual(attempt['candidate'], candidate)
                self.assertEqual(events[-1]['event'], 'workflow_end')
                self.assertIsNone(report['evaluation']['cost'])

    def test_rejected_last_call_and_last_token_do_not_bootstrap(self):
        for limits, reason in ((Limits(max_calls=1), 'call_budget'),
                               (Limits(max_tokens=1), 'token_budget')):
            with self.subTest(reason=reason):
                policy = TrackingPolicy(alpha=1)
                retry_state = _state('rejected', 1, 3, 1, 1, limits)
                policy._q[retry_state] = {'stop': -1, 'revise': 10}
                result = run_task(task_for('train'), StubTransport(['[]']), limits,
                                  'learned', policy, training=True)
                self.assertEqual(result['stop_reason'], reason)
                self.assertIsNone(policy.transitions[-1][-1])
                self.assertEqual(policy._q[policy.decisions[0][0]]['revise'], -1.01)

    def test_comparison_reports_serving_model_drift_without_discarding_cost(self):
        reply_a = response(finish='length', usage={'prompt_tokens': 10, 'completion_tokens': 2})
        reply_b = dict(reply_a, model='different-model')
        for replies, limits, status in (([reply_a, reply_b], Limits(), 'unmatched_model'),
                                       ([reply_a], Limits(), 'matched'),
                                       ([reply_a], Limits(max_context_bytes=1), 'unverified')):
            with self.subTest(status=status), server(replies) as (transport, _):
                report = run_benchmark([task_for()], transport, limits, ['single', 'fixed'],
                                       input_price=1, output_price=2)
            self.assertEqual(report['comparison_status'], status)
            self.assertEqual(report['same_model_attribution'], status == 'matched')
            self.assertEqual(report['evaluation']['workflows'], 2)
            self.assertEqual(report['evaluation']['accepted_workflows'], 0)
            if status != 'unverified':
                self.assertAlmostEqual(report['evaluation']['cost'], 28 / 1000000)

    def test_failure_then_valid_retry_is_preferred_to_abandonment(self):
        task = task_for('train')
        candidates = ['[]'] + [json.dumps(s['_fixture']['reference_recipe']) for s in task['stages']]
        policy = TrackingPolicy(alpha=1)
        result = run_task(task, StubTransport(candidates), Limits(), 'learned', policy, training=True)
        self.assertTrue(result['accepted'])
        self.assertAlmostEqual(result['reward'], 1 - 0.01 * 4)
        retry_state = policy.decisions[1][0]
        policy.freeze()
        self.assertEqual(policy.choose(retry_state), ('revise', 'trained_q'))
        self.assertGreater(policy._q[retry_state]['revise'], policy._q[retry_state]['stop'])
        before = policy.digest
        heldout = task_for()
        events = []
        result = run_task(heldout, StubTransport(['[]'] + [
            json.dumps(s['_fixture']['reference_recipe']) for s in heldout['stages']]),
            Limits(), 'learned', policy, receipt_sink=events.append)
        self.assertTrue(result['accepted'])
        self.assertEqual(policy.digest, before)
        self.assertNotIn(heldout['id'], policy.training_task_ids)
        self.assertTrue(result['policy_provenance']['retry_training_observed'])

    def test_success_only_training_discloses_unobserved_retry_fallback(self):
        task = task_for('train')
        policy = TrackingPolicy()
        run_task(task, StubTransport([json.dumps(s['_fixture']['reference_recipe'])
                                     for s in task['stages']]), Limits(), 'learned', policy, training=True)
        policy.freeze()
        self.assertFalse(policy.provenance()['retry_training_observed'])
        before = policy.digest
        events = []
        result = run_task(task_for(), StubTransport(['[]', '[]']), Limits(), 'learned',
                          policy, receipt_sink=events.append)
        self.assertEqual(result['stop_reason'], 'duplicate_candidate')
        self.assertEqual(result['calls'], 2)
        retry = [e for e in events if e['event'] == 'policy_decision'][1]
        self.assertEqual(retry['decision_source'], 'unseen_state_fallback')
        self.assertEqual(policy.digest, before)

    def test_impossible_task_stays_in_denominator_and_within_budgets(self):
        policy = TrackingPolicy()
        run_task(task_for('train'), StubTransport(['[]']), Limits(max_calls=1),
                 'learned', policy, training=True)
        policy.freeze()
        report = run_benchmark([task_for()], StubTransport(['[]', '[]']),
                               Limits(max_calls=2, max_rounds=2), ['learned'], policy=policy)
        self.assertEqual(report['evaluation']['workflows'], 1)
        self.assertEqual(report['evaluation']['accepted_workflows'], 0)
        self.assertLessEqual(report['evaluation']['calls'], 2)
        self.assertLessEqual(report['evaluation']['charged_output_tokens'], 6144)
        self.assertLessEqual(report['results'][0]['reward'], -1)

    def test_incomplete_workflow_does_not_earn_completion_reward(self):
        task = task_for('train')
        policy = TrackingPolicy(alpha=1)
        result = run_task(task, StubTransport([json.dumps(task['stages'][0]['_fixture']['reference_recipe'])]),
                          Limits(max_calls=1), 'learned', policy, training=True)
        self.assertEqual(result['accepted_stages'], 1)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reward'], -1.01)
        self.assertEqual(policy.transitions[-1][3:], (-1.01, None))

    def test_public_state_generalizes_without_ids_or_private_fixtures(self):
        policy = TrackingPolicy()
        task = task_for('train')
        run_task(task, StubTransport(['[]']), Limits(max_calls=1), 'learned', policy, training=True)
        state = json.loads(policy.decisions[0][0])
        self.assertEqual(set(state), {'status', 'rounds_left', 'calls_per_stage', 'token_caps_per_stage'})
        self.assertEqual(state['status'], 'initial')
        self.assertNotIn(task['id'], policy.decisions[0][0])

    def test_cli_builtin_task_seed_variants_and_episode_provenance(self):
        from unittest.mock import patch
        tasks = [task_for('train'), task_for()]
        with tempfile.TemporaryDirectory() as directory, server([response(finish='length')]) as (transport, _):
            with patch('rlx.inference.tasks.builtin_tasks', return_value=tasks) as generate:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(['--endpoint', transport.endpoint, '--output', directory + '/run',
                                 '--task-seed', '19', '--task-variants', '3', '--train-episodes', '2',
                                 '--mode', 'learned', '--phase', 'train-eval'])
                generate.assert_called_once_with(seed=19, variants=3)
            self.assertEqual(code, 0)
            report = json.loads(Path(directory, 'run/report.json').read_text())
            self.assertEqual(report['task_generation'], {'seed': 19, 'variants': 3})
            self.assertEqual(report['training_provenance']['episodes_requested'], 2)
            self.assertEqual(report['training']['workflows'], 2)
            self.assertEqual(report['evaluation_policy_provenance']['policy_hash'], report['policy_hash'])
            self.assertTrue(report['evaluation_policy_provenance']['frozen'])
            events = [json.loads(line) for line in Path(directory, 'run/receipts.jsonl').read_text().splitlines()]
            self.assertEqual({e['training_episode'] for e in events if e['phase'] == 'train'}, {0, 1})

    def test_loaded_policy_compares_training_and_evaluation_model_labels(self):
        train, heldout = task_for('train'), task_for()
        cases = [('model-a', 'model-a', 'matched'),
                 ('model-a', 'model-b', 'unmatched_model'),
                 (None, 'model-a', 'unverified'),
                 ('model-a', None, 'unverified')]
        for training_model, evaluation_model, status in cases:
            with self.subTest(training_model=training_model, evaluation_model=evaluation_model):
                policy = TabularPolicy(epsilon=0)
                run_task(train, StubTransport([
                    json.dumps(s['_fixture']['reference_recipe']) for s in train['stages']],
                    actual_model=training_model), Limits(), 'learned', policy, training=True)
                policy.freeze()
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'policy.json'
                    policy.save(path)
                    loaded = TabularPolicy.load(path)
                self.assertEqual(loaded.digest, policy.digest)
                self.assertEqual(loaded.provenance()['training_models'], [training_model] if training_model else [])
                self.assertEqual(loaded.provenance()['training_model_identity_unknown'], training_model is None)
                before = loaded.digest
                report = run_benchmark([heldout], StubTransport([
                    json.dumps(s['_fixture']['reference_recipe']) for s in heldout['stages']] * 3,
                    actual_model=evaluation_model), Limits(), ['single', 'fixed', 'learned'], policy=loaded)
                self.assertEqual(report['comparison_status'], status)
                self.assertEqual(report['training_model_comparison_status'], status)
                self.assertEqual(report['same_model_attribution'], status == 'matched')
                self.assertFalse(report['model_identity_attested'])
                self.assertEqual(report['evaluation']['workflows'], 3)
                self.assertEqual(report['evaluation']['accepted_workflows'], 3)
                learned = next(r for r in report['results'] if r['mode'] == 'learned')
                self.assertEqual(learned['training_model_comparison_status'], status)
                self.assertEqual(loaded.digest, before)

    def test_unknown_training_model_observation_survives_later_known_calls(self):
        task = task_for('train')
        policy = TabularPolicy(epsilon=0)
        for model in (None, 'model-a'):
            run_task(task, StubTransport([json.dumps(s['_fixture']['reference_recipe'])
                                         for s in task['stages']], actual_model=model),
                     Limits(), 'learned', policy, training=True)
        policy.freeze()
        self.assertEqual(policy.provenance()['training_models'], ['model-a'])
        self.assertTrue(policy.provenance()['training_model_identity_unknown'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'policy.json'
            policy.save(path)
            restored = TabularPolicy.load(path)
        self.assertEqual(restored.compare_training_models({'model-a'}, False), 'unverified')

    def test_policy_receipt_retains_exploration_branch_instead_of_q_inference(self):
        from unittest.mock import patch
        for revise_value in (1, -1):
            with self.subTest(revise_value=revise_value):
                policy = TabularPolicy(alpha=1, epsilon=1)
                task = task_for('train')
                state = _state('initial', 0, 3, 0, 0, Limits())
                provenance = {'id': task['id'], 'split': 'train'}
                policy.update(provenance, state, 'revise', revise_value, None)
                policy.update(provenance, state, 'stop', -1, None)
                events = []
                with patch.object(policy._rng, 'choice', return_value='stop'):
                    result = run_task(task, StubTransport([]), Limits(), 'learned', policy,
                                      training=True, receipt_sink=events.append)
                self.assertEqual(result['calls'], 0)
                decision = next(e for e in events if e['event'] == 'policy_decision')
                self.assertEqual(decision['action'], 'stop')
                self.assertEqual(decision['decision_source'], 'epsilon_exploration')
                self.assertEqual(result['exploration_decisions'], 1)
                self.assertEqual(result['fallback_decisions'], 0)

    def test_cli_rejects_unsupported_variant_count_before_requests(self):
        with tempfile.TemporaryDirectory() as directory, server([response()]) as (transport, requests):
            with contextlib.redirect_stderr(io.StringIO()):
                code = main(['--endpoint', transport.endpoint, '--output', directory + '/run',
                             '--task-variants', '5', '--mode', 'single', '--phase', 'eval'])
            self.assertEqual(code, 2)
            self.assertEqual(requests, [])
            self.assertFalse(Path(directory, 'run').exists())


if __name__ == '__main__':
    unittest.main()
