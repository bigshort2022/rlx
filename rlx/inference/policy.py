"""Small tabular Q learner, with explicit training provenance and immutable evaluation."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

from .transport import strict_json
from .prompts import prompt_identity


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(canonical(value) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class TabularPolicy:
    ACTIONS = ('stop', 'revise')
    SCHEMA = 'rlx-tabular-policy/4'
    STATE_SCHEMA = 'rlx-status-budget-state/2'
    REWARD = {'schema': 'rlx-workflow-reward/2', 'completion': 1.0,
              'failure_or_abandonment': -1.0, 'per_call_cost': 0.01}

    def __init__(self, *, alpha=0.3, gamma=1.0, epsilon=0.25, seed=0, prompt_style='full'):
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in (alpha, gamma, epsilon)) or alpha == 0:
            raise ValueError('Invalid learning parameters')
        self._prompt_identity = prompt_identity(prompt_style)
        self.alpha, self.gamma, self.epsilon, self.seed = alpha, gamma, epsilon, seed
        self._rng = random.Random(seed)
        self._q = {}
        self._counts = {}
        self.training_task_ids = set()
        self.training_models = set()
        self.training_model_identity_unknown = False
        self.updates = 0
        self.frozen = False

    @property
    def prompt_style(self):
        return self._prompt_identity['prompt_style']

    def assert_prompt_compatible(self, prompt_style):
        if self._prompt_identity != prompt_identity(prompt_style):
            raise ValueError('Policy prompt profile is incompatible with this evaluation')

    @property
    def trained(self):
        return self.updates > 0

    def choose(self, state, *, training=False):
        if training and self.frozen:
            raise ValueError('Frozen policy cannot train')
        if not training and (not self.trained or not self.frozen):
            raise ValueError('Evaluation requires trained frozen policy')
        # First visits try a bounded proposal, including the initial action.
        # Stop has a known terminal failure value, not an optimistic free skip.
        if not self._counts.get(state, {}).get('revise', 0):
            source = 'unseen_state_fallback' if state not in self._counts else 'unobserved_action_prior'
            return 'revise', source
        if training and self._rng.random() < self.epsilon:
            return self._rng.choice(self.ACTIONS), 'epsilon_exploration'
        values = self._q.get(state, self._initial_values())
        action = max(('revise', 'stop'), key=lambda action: values[action])
        if values['stop'] == values['revise']:
            return action, 'tie_revise_fallback'
        source = 'trained_q' if self._counts[state][action] else 'unobserved_action_prior'
        return action, source

    @classmethod
    def _initial_values(cls):
        return {'stop': cls.REWARD['failure_or_abandonment'], 'revise': 0.0}


    def provenance(self):
        retry_updates = 0
        for state, counts in self._counts.items():
            try:
                observation = json.loads(state)
            except ValueError:
                continue
            if isinstance(observation, dict) and observation.get('status') not in (None, 'initial'):
                retry_updates += counts['revise']
        return {'schema': self.SCHEMA, 'state_schema': self.STATE_SCHEMA,
                **self._prompt_identity,
                'updates': self.updates, 'states_observed': len(self._counts),
                'retry_revise_updates': retry_updates,
                'retry_training_observed': retry_updates > 0,
                'frozen': self.frozen, 'training_task_ids': sorted(self.training_task_ids),
                'training_models': sorted(self.training_models),
                'training_model_identity_unknown': self.training_model_identity_unknown,
                'model_identity_basis': 'response_model_labels_only',
                'model_identity_attested': False,
                'unseen_state_action': 'revise', 'tie_action': 'revise',
                'coverage_note': 'Observed retries are not evidence of successful retry generalization; '
                                 'unseen states use a bounded revise fallback.',
                'state_note': 'Operation-agnostic pooled status and public remaining budgets; no task IDs, '
                              'prompt parsing, private fixtures, or gold recipes.'}

    def update(self, task, state, action, reward, next_state):
        if not isinstance(task, dict) or set(task) != {'id', 'split'}:
            raise ValueError('Training provenance must contain only id and split')
        if self.frozen or task.get('split') != 'train':
            raise ValueError('Only train-split trajectories may update an unfrozen policy')
        if not isinstance(task.get('id'), str) or not task['id'] or action not in self.ACTIONS or not math.isfinite(reward):
            raise ValueError('Invalid transition')
        values = self._q.setdefault(state, self._initial_values())
        future = max(self._q.get(next_state, self._initial_values()).values()) if next_state is not None else 0.0
        values[action] += self.alpha * (reward + self.gamma * future - values[action])
        self.training_task_ids.add(task['id'])
        self.updates += 1
        counts = self._counts.setdefault(state, dict.fromkeys(self.ACTIONS, 0))
        counts[action] += 1

    def record_training_models(self, task, models, identity_unknown):
        if not isinstance(task, dict) or set(task) != {'id', 'split'}:
            raise ValueError('Training provenance must contain only id and split')
        if self.frozen or task.get('split') != 'train':
            raise ValueError('Only train-split trajectories may update an unfrozen policy')
        self.training_models.update(models)
        self.training_model_identity_unknown |= identity_unknown

    def compare_training_models(self, models, identity_unknown):
        # Serving labels can reveal drift, but cannot attest loaded weights.
        if len(self.training_models | models) > 1:
            return 'unmatched_model'
        if (not self.training_models or not models or self.training_model_identity_unknown
                or identity_unknown):
            return 'unverified'
        return 'matched'

    def freeze(self):
        if not self.trained:
            raise ValueError('Cannot label an untrained policy learned')
        self.frozen = True
        return self

    def as_dict(self):
        return {'schema': self.SCHEMA, 'state_schema': self.STATE_SCHEMA,
                **self._prompt_identity,
                'alpha': self.alpha, 'gamma': self.gamma,
                'epsilon': self.epsilon, 'seed': self.seed, 'q': self._q,
                'action_counts': self._counts,
                'training_task_ids': sorted(self.training_task_ids), 'updates': self.updates,
                'training_models': sorted(self.training_models),
                'training_model_identity_unknown': self.training_model_identity_unknown,
                'trained': self.trained, 'frozen': self.frozen,
                'policy_kind': 'small_tabular_controller', 'training_tie_action': 'revise',
                'evaluation_tie_action': 'revise', 'unseen_state_action': 'revise',
                'initial_action_values': self._initial_values(),
                'update_schedule': 'reverse_workflow_q_backups',
                'reward': self.REWARD, 'provenance': self.provenance()}

    @property
    def digest(self):
        return digest(self.as_dict())

    def save(self, path):
        atomic_json(path, self.as_dict())

    @classmethod
    def load(cls, path):
        path = Path(path)
        with path.open('rb') as stream:
            raw = stream.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError('Policy file too large')
        value = strict_json(raw.decode())
        if (not isinstance(value, dict) or value.get('schema') != cls.SCHEMA
                or value.get('state_schema') != cls.STATE_SCHEMA or value.get('reward') != cls.REWARD):
            raise ValueError('Unsupported policy schema')
        identity = {key: value.get(key) for key in ('prompt_style', 'prompt_version', 'prompt_hash')}
        if identity != prompt_identity(identity['prompt_style']):
            raise ValueError('Policy has stale or missing prompt provenance')
        provenance = value.get('provenance')
        if not isinstance(provenance, dict) or any(provenance.get(key) != val for key, val in identity.items()):
            raise ValueError('Policy training provenance contradicts its prompt identity')
        policy = cls(**{key: value[key] for key in ('alpha', 'gamma', 'epsilon', 'seed')},
                     prompt_style=identity['prompt_style'])
        q, ids, updates = value['q'], value['training_task_ids'], value['updates']
        counts = value.get('action_counts')
        models, unknown_identity = value.get('training_models'), value.get('training_model_identity_unknown')
        if (not isinstance(models, list) or any(not isinstance(model, str) or not model for model in models)
                or type(unknown_identity) is not bool):
            raise ValueError('Policy lacks training model provenance')
        if (not isinstance(q, dict) or type(updates) is not int or updates <= 0 or not ids
                or not isinstance(ids, list) or any(not isinstance(x, str) or not x for x in ids)
                or value.get('trained') is not True or value.get('frozen') is not True
                or not isinstance(counts, dict) or set(counts) != set(q)):
            raise ValueError('Policy lacks frozen training provenance')
        for state, actions in q.items():
            if (not isinstance(state, str) or not isinstance(actions, dict) or set(actions) != set(cls.ACTIONS)
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in actions.values())):
                raise ValueError('Invalid Q table')
            observed = counts[state]
            if (not isinstance(observed, dict) or set(observed) != set(cls.ACTIONS)
                    or any(type(x) is not int or x < 0 for x in observed.values())
                    or not sum(observed.values())):
                raise ValueError('Invalid action coverage')
        if not q or sum(sum(actions.values()) for actions in counts.values()) != updates:
            raise ValueError('Invalid training update coverage')
        policy._q, policy._counts = q, counts
        policy.training_task_ids, policy.updates = set(ids), updates
        policy.training_models, policy.training_model_identity_unknown = set(models), unknown_identity
        policy.freeze()
        return policy
