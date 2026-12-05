import json
import tempfile
import unittest
from pathlib import Path

from rlx.inference.policy import TabularPolicy


class PolicyTests(unittest.TestCase):
    def test_train_only_and_frozen_evaluation(self):
        policy = TabularPolicy(seed=7)
        with self.assertRaises(ValueError):
            policy.update({'id': 'heldout', 'split': 'test'}, 'state', 'revise', 1, None)
        self.assertFalse(policy.trained)
        policy.update({'id': 'training', 'split': 'train'}, 'state', 'revise', 1, None)
        self.assertTrue(policy.trained)
        policy.freeze()
        before = policy.digest
        self.assertEqual(policy.choose('state'), ('revise', 'trained_q'))
        self.assertEqual(before, policy.digest)
        with self.assertRaises(ValueError):
            policy.update({'id': 'training', 'split': 'train'}, 'state', 'stop', 0, None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'policy.json'
            policy.save(path)
            restored = TabularPolicy.load(path)
            self.assertTrue(restored.frozen)
            self.assertEqual(restored.digest, before)
            self.assertEqual(restored.training_task_ids, {'training'})

    def test_untrained_cannot_masquerade_as_learned(self):
        with self.assertRaises(ValueError):
            TabularPolicy().freeze()

    def test_q_learning_changes_action_values(self):
        policy = TabularPolicy(alpha=1, gamma=0, seed=1)
        task = {'id': 'train-one', 'split': 'train'}
        policy.update(task, 'failed', 'revise', -1, None)
        policy.update(task, 'failed', 'stop', 0, None)
        policy.freeze()
        self.assertEqual(policy.choose('failed'), ('stop', 'trained_q'))

    def test_training_ties_and_unseen_evaluation_use_disclosed_bounded_attempt(self):
        policy = TabularPolicy(epsilon=0)
        self.assertEqual(policy.choose('initial', training=True), ('revise', 'unseen_state_fallback'))
        policy.update({'id': 'train', 'split': 'train'}, 'initial', 'revise', 1, None)
        policy.freeze()
        before = policy.digest
        self.assertEqual(policy.choose('unseen'), ('revise', 'unseen_state_fallback'))
        self.assertEqual(policy.digest, before)
        self.assertEqual(policy.as_dict()['unseen_state_action'], 'revise')
        self.assertEqual(policy.as_dict()['policy_kind'], 'small_tabular_controller')

    def test_fixture_bearing_training_provenance_is_rejected(self):
        with self.assertRaises(ValueError):
            TabularPolicy().update({'id': 'train', 'split': 'train', 'stages': ['secret']},
                                   'initial', 'revise', 1, None)

    def test_first_visit_attempts_before_random_exploration(self):
        policy = TabularPolicy(epsilon=1, seed=1)
        self.assertEqual(policy.choose('initial', training=True), ('revise', 'unseen_state_fallback'))

    def test_failed_attempt_does_not_make_abandonment_free(self):
        policy = TabularPolicy(alpha=1, epsilon=0)
        task = {'id': 'train', 'split': 'train'}
        policy.update(task, 'initial', 'revise', -0.01, 'retry')
        self.assertEqual(policy.choose('initial', training=True), ('revise', 'trained_q'))
        self.assertEqual(policy.as_dict()['q']['initial']['stop'], -1)

    def test_policy_load_rejects_old_reward_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'policy.json'
            path.write_text(json.dumps({'schema': 'rlx-tabular-policy/1'}))
            with self.assertRaisesRegex(ValueError, 'Unsupported policy schema'):
                TabularPolicy.load(path)

    def test_exploration_reports_actual_branch_for_lower_value_and_tie(self):
        from unittest.mock import patch
        task = {'id': 'train', 'split': 'train'}
        for revise_reward in (1, -1):
            with self.subTest(revise_reward=revise_reward):
                policy = TabularPolicy(alpha=1, epsilon=1)
                policy.update(task, 'state', 'revise', revise_reward, None)
                policy.update(task, 'state', 'stop', -1, None)
                with patch.object(policy._rng, 'choice', return_value='stop'):
                    self.assertEqual(policy.choose('state', training=True), ('stop', 'epsilon_exploration'))
                policy.freeze()
                before = policy.digest
                expected_source = 'tie_revise_fallback' if revise_reward == -1 else 'trained_q'
                self.assertEqual(policy.choose('state'), ('revise', expected_source))
                self.assertEqual(policy.digest, before)

    def test_training_model_observations_require_train_and_unfrozen_policy(self):
        policy = TabularPolicy()
        with self.assertRaises(ValueError):
            policy.record_training_models({'id': 'heldout', 'split': 'test'}, {'model-a'}, False)
        policy.update({'id': 'train', 'split': 'train'}, 'state', 'revise', 1, None)
        policy.record_training_models({'id': 'train', 'split': 'train'}, {'model-a'}, True)
        policy.freeze()
        before = policy.digest
        with self.assertRaises(ValueError):
            policy.record_training_models({'id': 'train', 'split': 'train'}, {'model-b'}, False)
        self.assertEqual(policy.digest, before)
        self.assertEqual(policy.compare_training_models({'model-a'}, False), 'unverified')
        self.assertEqual(policy.compare_training_models({'model-b'}, False), 'unmatched_model')


if __name__ == '__main__':
    unittest.main()
