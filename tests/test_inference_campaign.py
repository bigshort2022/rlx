import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import pytest

from benchmarks.run_inference import atomic_json


def test_atomic_campaign_metadata_is_private(tmp_path):
    path = tmp_path / 'campaign.json'
    atomic_json(path, {'status': 'cancelled'})
    assert path.stat().st_mode & 0o777 == 0o600


def test_campaign_sigterm_kills_and_reaps_owned_child(tmp_path):
    pidfile = tmp_path / 'child.pid'
    child = f'import os,time,pathlib; pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(30)'
    driver = f'''
import signal,sys
from benchmarks.run_inference import run_owned, interrupt, CampaignInterrupted
signal.signal(signal.SIGTERM, interrupt)
try:
    with open({str(tmp_path / 'child.log')!r}, 'wb') as log:
        run_owned([sys.executable, '-c', {child!r}], log, 10)
except CampaignInterrupted as error:
    raise SystemExit(128 + error.signum)
'''
    process = subprocess.Popen([sys.executable, '-c', driver], cwd=Path(__file__).resolve().parents[1])
    try:
        deadline = time.monotonic() + 3
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pidfile.exists()
        pid = int(pidfile.read_text())
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=3) == 143
        state = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
        assert not state or state.startswith('Z'), state
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("option,value", [
    ("--train-episodes", "0"), ("--train-episodes", "17"),
    ("--task-seed", "-1"), ("--task-variants", "0"), ("--task-variants", "17"),
])
def test_invalid_campaign_bounds_do_not_create_output(tmp_path, option, value):
    output = tmp_path / "campaign"
    result = subprocess.run(
        [sys.executable, "-m", "benchmarks.run_inference", "--data-command", "/no-such-cli",
         "--output", str(output), option, value],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=3,
    )
    assert result.returncode != 0
    assert not output.exists()


@pytest.mark.parametrize("options", [
    ["--phase", "eval"],
    ["--task-file", "/no-such-tasks", "--task-seed", "1"],
    ["--task-file", "/no-such-tasks", "--task-suite", "business"],
    ["--prompt-style", "unknown"],
])
def test_invalid_campaign_protocol_does_not_create_output(tmp_path, options):
    output = tmp_path / "campaign"
    result = subprocess.run(
        [sys.executable, "-m", "benchmarks.run_inference", "--data-command", "/no-such-cli",
         "--output", str(output), *options],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=3,
    )
    assert result.returncode != 0
    assert not output.exists()
