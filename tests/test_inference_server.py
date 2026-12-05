import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from benchmarks import serve_cached


def process_state(pid):
    return subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()


@pytest.mark.parametrize('leader_exits', [False, True])
def test_cleanup_reaps_owned_group_including_exited_launcher(tmp_path, leader_exits):
    pidfile = tmp_path / 'grandchild.pid'
    program = (
        'import pathlib,subprocess,sys,time; '
        "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'], "
        'stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); '
        f'pathlib.Path({str(pidfile)!r}).write_text(str(p.pid)); '
        + ('sys.exit(0)' if leader_exits else 'time.sleep(30)')
    )
    child = subprocess.Popen([sys.executable, '-c', program], start_new_session=True)
    try:
        deadline = time.monotonic() + 3
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pidfile.exists()
        grandchild = int(pidfile.read_text())
        if leader_exits:
            child.wait(timeout=2)
        serve_cached.terminate_group(child)
        assert child.poll() is not None
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            state = process_state(grandchild)
            if not state or state.startswith('Z'):
                break
            time.sleep(0.01)
        assert not state or state.startswith('Z')
    finally:
        serve_cached.terminate_group(child)


def fake_mini(monkeypatch, available):
    monkeypatch.setenv('RLX_MINI_HOSTNAME', 'fixture-mini')
    monkeypatch.setenv('RLX_MINI_ACCOUNT', 'fixture-account')
    outputs = {('hostname',): 'fixture-mini', ('whoami',): 'fixture-account',
               ('sysctl', '-n', 'hw.model'): 'Mac16,11'}
    monkeypatch.setattr(serve_cached.subprocess, 'check_output', lambda command, **kw: outputs[tuple(command)])
    monkeypatch.setattr(serve_cached, 'PORT', 0)
    monkeypatch.setitem(sys.modules, 'psutil', SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(available=available),
        Process=lambda pid: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1024)),
        NoSuchProcess=ProcessLookupError,
    ))


@pytest.mark.parametrize('hostname,error', [
    (None, 'RLX_MINI_HOSTNAME'),
    ('wrong-mini', 'Unexpected host/account/hardware identity'),
])
def test_unconfigured_or_wrong_host_refuses_launch(tmp_path, monkeypatch, hostname, error):
    fake_mini(monkeypatch, 64 * serve_cached.GIB)
    if hostname is None:
        monkeypatch.delenv('RLX_MINI_HOSTNAME')
    else:
        monkeypatch.setenv('RLX_MINI_HOSTNAME', hostname)
    with pytest.raises(RuntimeError, match=error):
        serve_cached.supervise(tmp_path, '9b', '/pinned/model', 1)
    assert not (tmp_path / 'server.log').exists()


@pytest.mark.parametrize('tuning', [{}, {'prefill_step_size': 2048, 'prompt_cache_size': 4, 'log_progress': True}])
def test_low_memory_refuses_model_launch(tmp_path, monkeypatch, tuning):
    fake_mini(monkeypatch, 23 * serve_cached.GIB)
    with pytest.raises(RuntimeError, match='24 GiB'):
        serve_cached.supervise(tmp_path, '9b', '/pinned/model', 1, **tuning)
    assert not (tmp_path / 'owner.json').exists()
    assert not (tmp_path / 'server.log').exists()


@pytest.mark.parametrize('tuning', [{}, {'prefill_step_size': 2048, 'prompt_cache_size': 4, 'log_progress': True}])
def test_lease_expiry_reaps_real_owned_child(tmp_path, monkeypatch, tuning):
    fake_mini(monkeypatch, 64 * serve_cached.GIB)
    popen = subprocess.Popen
    monkeypatch.setattr(serve_cached.subprocess, 'Popen', lambda command, **kw:
                        popen([sys.executable, '-c', 'import time;time.sleep(30)'], **kw))
    monkeypatch.setattr(serve_cached, 'is_ready', lambda directory, child: False)
    code = serve_cached.supervise(tmp_path, '9b', '/pinned/model', 0.02, **tuning)
    owner = json.loads((tmp_path / 'owner.json').read_text())
    result = json.loads((tmp_path / 'exit.json').read_text())
    assert code != 0 and result['reason'] == 'lease_expired'
    assert result['child_exit_code'] is not None
    with pytest.raises(ProcessLookupError):
        os.kill(owner['child_pid'], 0)


def test_invalid_lease_never_imports_model_runtime(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'benchmarks.serve_cached', '--variant', '9b',
                             '--run-dir', str(tmp_path), '--lease-seconds', '0'],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=3)
    assert result.returncode == 2 and 'lease must' in result.stderr
    assert not (tmp_path / 'ready.json').exists()


def test_readiness_error_reaps_child_and_records_actual_reason(tmp_path, monkeypatch):
    fake_mini(monkeypatch, 64 * serve_cached.GIB)
    popen = subprocess.Popen
    monkeypatch.setattr(serve_cached.subprocess, 'Popen', lambda command, **kw:
                        popen([sys.executable, '-c', 'import time;time.sleep(30)'], **kw))

    def fail_readiness(directory, child):
        raise RuntimeError('health response failed')

    monkeypatch.setattr(serve_cached, 'is_ready', fail_readiness)
    with pytest.raises(RuntimeError, match='health response'):
        serve_cached.supervise(tmp_path, '9b', '/pinned/model', 10)
    owner = json.loads((tmp_path / 'owner.json').read_text())
    result = json.loads((tmp_path / 'exit.json').read_text())
    assert result['reason'] == 'supervisor_error'
    assert result['error']['type'] == 'RuntimeError'
    with pytest.raises(ProcessLookupError):
        os.kill(owner['child_pid'], 0)
