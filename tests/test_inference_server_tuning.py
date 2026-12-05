"""Bounded launcher tuning without importing MLX or loading weights."""
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmarks import serve_cached


@pytest.mark.parametrize('option,value', [
    ('--prefill-step-size', '0'), ('--prefill-step-size', '-1'),
    ('--prefill-step-size', '4097'), ('--prefill-step-size', '1.5'),
    ('--prompt-cache-size', '-1'), ('--prompt-cache-size', '17'),
])
def test_invalid_tuning_rejected_before_runtime_or_receipts(tmp_path, option, value):
    result = subprocess.run(
        [sys.executable, '-m', 'benchmarks.serve_cached', '--variant', '27b',
         '--run-dir', str(tmp_path), option, value],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=3,
    )
    assert result.returncode == 2
    assert option.removeprefix('--') in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('kwargs', [
    {'prefill_step_size': 0}, {'prefill_step_size': 4097},
    {'prefill_step_size': True}, {'prefill_step_size': 1.5},
    {'prompt_cache_size': -1}, {'prompt_cache_size': 17},
    {'prompt_cache_size': False}, {'prompt_cache_size': 1.5},
])
def test_programmatic_tuning_rejects_unsafe_values(kwargs):
    with pytest.raises(ValueError):
        serve_cached.server_arguments('/pinned/model', **kwargs)


def fake_runtime(tmp_path, monkeypatch, resolved=None):
    model = tmp_path / 'snapshot'
    model.mkdir()
    (model / 'config.json').write_text('{"model_type":"qwen3_5"}')
    (model / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {'layer': 'model.safetensors'},
    }))
    (model / 'model.safetensors').write_bytes(b'fixture-only')
    limits = {}
    mx = SimpleNamespace(
        set_memory_limit=lambda value: limits.update(memory=value),
        set_wired_limit=lambda value: limits.update(wired=value),
        set_cache_limit=lambda value: limits.update(cache=value),
    )

    class Provider:
        def __init__(self, args):
            self.args = args
            self.model_key = (args.model, None, None)

        def load_default(self):
            assert self.args.trust_remote_code is False
            assert self.args.draft_model is None

    def snapshot_download(repo, *, revision, local_files_only):
        assert (repo, revision) == serve_cached.MODELS['27b']
        assert local_files_only is True
        return str(model) if resolved is None else resolved

    def run(host, port, provider):
        assert (host, port) == ('127.0.0.1', 8098)
        logging.info('Prompt processing progress: 128/128')

    monkeypatch.setitem(sys.modules, 'mlx', SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, 'mlx.core', mx)
    monkeypatch.setitem(sys.modules, 'mlx_lm', SimpleNamespace(
        server=SimpleNamespace(ModelProvider=Provider, run=run),
    ))
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setattr(serve_cached.importlib.metadata, 'version', lambda name: 'fixture-version')
    return model, limits


@pytest.fixture
def isolated_root_logging(monkeypatch):
    # setLevel clears isEnabledFor caches; direct attribute replacement does not.
    original_level = logging.root.level
    monkeypatch.setattr(logging.root, 'handlers', [])
    logging.root.setLevel(logging.WARNING)
    try:
        yield
    finally:
        logging.root.setLevel(original_level)


@pytest.mark.parametrize('tuning', [
    {},
    {'prefill_step_size': 2048, 'prompt_cache_size': 4, 'log_progress': True},
    {'prefill_step_size': 1, 'prompt_cache_size': 0},
    {'prefill_step_size': 4096, 'prompt_cache_size': 16},
])
def test_ready_receipt_preserves_exact_runtime_identity_and_tuning(
    tmp_path, monkeypatch, capsys, tuning, isolated_root_logging
):
    model, limits = fake_runtime(tmp_path, monkeypatch)
    # Pytest installs call-phase capture handlers after fixture setup.
    monkeypatch.setattr(logging.root, 'handlers', [])
    serve_cached.serve(tmp_path, *serve_cached.MODELS['27b'], str(model), **tuning)
    ready = json.loads((tmp_path / 'ready.json').read_text())
    args = ready['server_args']
    assert args['prefill_step_size'] == tuning.get('prefill_step_size', 1024)
    assert args['prompt_cache_size'] == tuning.get('prompt_cache_size', 1)
    assert args['prompt_cache_bytes'] == serve_cached.GIB
    assert args['decode_concurrency'] == args['prompt_concurrency'] == 1
    assert ready['log_progress'] is tuning.get('log_progress', False)
    assert ready['config_sha256'] == hashlib.sha256((model / 'config.json').read_bytes()).hexdigest()
    assert ready['launcher_sha256'] == hashlib.sha256(Path(serve_cached.__file__).read_bytes()).hexdigest()
    assert ready['model_key'] == [str(model), None, None]
    assert ready['revision'] == serve_cached.MODELS['27b'][1]
    assert ready['shards'] == [{'name': 'model.safetensors', 'bytes': 12, 'cache_blob': 'model.safetensors'}]
    assert limits == {'memory': 24 * serve_cached.GIB, 'wired': 20 * serve_cached.GIB,
                      'cache': 256 * 1024 ** 2}
    assert ready['requested_memory_limit_bytes'] == limits['memory']
    assert ready['requested_wired_limit_bytes'] == limits['wired']
    assert ready['requested_allocator_cache_limit_bytes'] == limits['cache']
    stderr = capsys.readouterr().err
    assert ('Prompt processing progress: 128/128' in stderr) is tuning.get('log_progress', False)
    if tuning.get('log_progress'):
        assert ' - INFO - Prompt processing progress: 128/128' in stderr


def test_tuning_cannot_bypass_pinned_offline_snapshot(tmp_path, monkeypatch):
    model, limits = fake_runtime(tmp_path, monkeypatch, resolved='/different/snapshot')
    with pytest.raises(RuntimeError, match='Offline snapshot differs'):
        serve_cached.serve(tmp_path, *serve_cached.MODELS['27b'], str(model),
                           prefill_step_size=2048, prompt_cache_size=4, log_progress=True)
    assert not limits
    assert not (tmp_path / 'ready.json').exists()
