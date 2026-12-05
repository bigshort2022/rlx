import hashlib
import json
import os
from pathlib import Path
import sys
import signal
import subprocess
import time

import pytest

from rlx.inference.data import materialize_tasks, validate_task_artifact, _run
from rlx.inference.tasks import builtin_tasks


def cli_command():
    value = os.environ.get("MLX_DATA_AXI_COMMAND")
    if not value:
        pytest.skip("Set MLX_DATA_AXI_COMMAND to a real CLI argv JSON array; no emulated CLI")
    return json.loads(value)


def test_unavailable_executable_is_not_faked(tmp_path):
    with pytest.raises(FileNotFoundError, match="mlx-data-axi"):
        materialize_tasks([str(tmp_path / "missing-executable")], builtin_tasks(), tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timeout_rejected_before_execution(tmp_path, timeout):
    with pytest.raises(ValueError):
        materialize_tasks([sys.executable], builtin_tasks(), tmp_path / "out", timeout=timeout)


def test_subprocess_output_and_time_are_bounded(tmp_path):
    with pytest.raises(RuntimeError, match="output limit"):
        _run([sys.executable, "-c", "import sys; sys.stdout.write('x'*400000)"], tmp_path, 2)
    with pytest.raises(TimeoutError):
        _run([sys.executable, "-c", "import time; time.sleep(5)"], tmp_path, 0.1)


def test_symlink_output_parent_is_rejected(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        materialize_tasks([sys.executable], builtin_tasks(), tmp_path / "link" / "out")


def test_real_cli_roundtrip_and_payload_tampering(tmp_path):
    command = cli_command()
    tasks = builtin_tasks()
    result = materialize_tasks(command, tasks, tmp_path / "out", timeout=30)
    assert result["tasks"] == tasks
    recovered = Path(result["tasks_path"]).read_bytes()
    assert json.loads(recovered) == tasks
    assert result["tasks_digest"] == "sha256:" + hashlib.sha256(recovered).hexdigest()
    assert result["payload_checked"] is True
    assert result["artifact_digest"].startswith("sha256:")
    assert result["source_digest"].startswith("sha256:")
    assert result["source_full_digest"] == result["source_records_digest"]
    assert result["task_count"] == len(tasks)
    assert result["source_record_count"] > result["task_count"]
    assert result["source_receipt"]["validated"] == result["source_record_count"]
    assert Path(result["source_path"]).is_file()
    assert Path(result["artifact_source_path"]).is_file()
    assert result["validation_receipt"]["coverage"] == "full"
    assert result["validation_receipt"]["validated"] == result["source_record_count"]
    payload = Path(result["artifact_path"]) / "records.jsonl"
    content = payload.read_bytes()
    payload.write_bytes(content.replace(b"rlx-task-frame/1", b"rlx-task-frame/2", 1))
    with pytest.raises(RuntimeError):
        validate_task_artifact(command, Path(result["artifact_path"]), timeout=15)


def test_real_cli_source_tampering_detected(tmp_path):
    command = cli_command()
    result = materialize_tasks(command, builtin_tasks()[:1], tmp_path / "out", timeout=30)
    # An ordinary writer cannot silently substitute a new workload in provenance.
    source = Path(result["source_records_path"])
    source.write_text('{}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="source"):
        validate_task_artifact(command, Path(result["artifact_path"]), timeout=15,
                               provenance=result)


def test_exited_launcher_does_not_leave_pipe_holding_child(tmp_path):
    pidfile = tmp_path / "child.pid"
    code = ("import subprocess,sys,pathlib; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
            f"pathlib.Path({str(pidfile)!r}).write_text(str(p.pid))")
    try:
        with pytest.raises(TimeoutError):
            _run([sys.executable, "-c", code], tmp_path, 0.3)
        pid = int(pidfile.read_text())
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        assert not state or state.startswith("Z"), state
    finally:
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_serialization_rejects_oversize_and_expired_budget():
    from rlx.inference.data import _task_lines
    tasks = builtin_tasks()[:1]
    tasks[0]["stages"][0]["prompt"] = "x" * (256 * 1024 + 1)
    with pytest.raises(ValueError, match="budget"):
        _task_lines(tasks)
    with pytest.raises(TimeoutError):
        _task_lines(builtin_tasks(), time.monotonic() - 1)


def test_relative_node_entrypoint_survives_private_working_directory(tmp_path):
    command = cli_command()
    if len(command) < 2 or Path(command[0]).name not in {"node", "nodejs"}:
        pytest.skip("This entry-point case specifically exercises an explicit Node CLI")
    relative = [command[0], os.path.relpath(command[1]), *command[2:]]
    result = materialize_tasks(relative, builtin_tasks()[:1], tmp_path / "relative")
    assert result["payload_checked"]


def test_frames_preserve_exact_unicode_task_bytes_and_reject_reordering():
    from rlx.inference.data import _task_lines, _frame_lines, _decode_frames
    tasks = builtin_tasks()
    tasks[0]["stages"][0]["prompt"] += "\u20ac\u4e2d" * 100
    raw = _task_lines(tasks)
    deadline = time.monotonic() + 3
    framed, count = _frame_lines(raw, deadline)
    frames = framed.decode("ascii").splitlines()
    assert count == len(frames)
    assert all(len(frame) < 65536 for frame in frames)
    assert _task_lines(_decode_frames(frames, deadline)) == raw
    for damaged in (frames[1:], frames[:-1], [frames[1], frames[0], *frames[2:]],
                    [frames[0], *frames], [*frames, frames[-1]]):
        with pytest.raises(RuntimeError):
            _decode_frames(damaged, deadline)
    damaged = json.loads(frames[0])
    damaged["data"] = "not!base64"
    with pytest.raises(ValueError):
        _decode_frames([json.dumps(damaged), *frames[1:]], deadline)


def test_maximum_builtin_variants_materialize_with_real_native_cli(tmp_path):
    tasks = builtin_tasks(seed=617, variants=4)
    result = materialize_tasks(cli_command(), tasks, tmp_path / "maximum", timeout=30)
    assert result["tasks"] == tasks
    assert result["task_count"] == 32
    assert result["source_receipt"]["validated"] == result["source_record_count"]
    assert result["source_full_digest"] == result["source_records_digest"]
