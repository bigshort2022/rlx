"""Real mlx-data-axi lines/recipe/artifact integration, with bounded subprocess IO.

The companion's JSONL is typed interchange, not an LM training format. Flat UTF-8
fields carry ordered base64 task frames below the native array-axis limit.
Fixtures remain private; only individual stage prompts are sent to a model.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import signal
import stat
import subprocess
import time

from .verify import _canonical, _strict_json
from .tasks import HORIZON_STAGE_COUNTS

_MAX_OUTPUT = 256 * 1024
_MAX_FILE = 8 * 1024 * 1024
_MAX_LINE = 256 * 1024
_MAX_TASKS = 128
_CHUNK_BYTES = 24 * 1024
_MAX_FRAMES = 512
_VALIDATION_FIELDS = ["scanned", "validated", "invalid", "payload_checked", "coverage", "original_eof"]


def _timeout(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 300:
        raise ValueError("timeout must be finite, positive, and at most 300 seconds")


def _command(command):
    if not isinstance(command, list) or not command or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in command):
        raise ValueError("command must be a nonempty explicit argv list")
    executable = shutil.which(command[0])
    if executable is None:
        raise FileNotFoundError("mlx-data-axi executable unavailable; supply an installed binary or explicit node /path/to/dist/cli.js argv")
    # Freeze executable and supported Node script resolution before changing cwd.
    arguments = command[1:]
    if Path(command[0]).name in {"node", "nodejs"} and arguments and not arguments[0].startswith("-"):
        arguments = [str(Path(arguments[0]).absolute()), *arguments[1:]]
    return [str(Path(executable).absolute()), *arguments]


def _safe_path(path):
    path = Path(path).absolute()
    if ".." in path.parts:
        raise ValueError("Parent traversal is not allowed")
    for component in (path, *path.parents):
        if component.is_symlink():
            raise ValueError("Artifact paths cannot contain symlink components")
    return path


def _remaining(deadline):
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("mlx-data-axi workflow deadline exceeded")
    return value


def _run(command, cwd, timeout):
    """Drain both pipes with a combined byte cap; never use unbounded capture_output."""
    _timeout(timeout)
    deadline = time.monotonic() + timeout
    output = {"stdout": bytearray(), "stderr": bytearray()}
    process = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ, "stdout")
            selector.register(process.stderr, selectors.EVENT_READ, "stderr")
            retained = 0
            while selector.get_map():
                for key, _ in selector.select(_remaining(deadline)):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    retained += len(chunk)
                    if retained > _MAX_OUTPUT:
                        raise RuntimeError("mlx-data-axi subprocess output limit exceeded")
                    output[key.data].extend(chunk)
            code = process.wait(timeout=_remaining(deadline))
        stdout = output["stdout"].decode("utf-8", errors="strict")
        stderr = output["stderr"].decode("utf-8", errors="replace")
        if code != 0:
            raise RuntimeError(f"mlx-data-axi exited {code}: " + (stderr or stdout)[-2000:])
        return {"command": command, "returncode": code, "stdout": stdout, "stderr": stderr}
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("mlx-data-axi subprocess deadline exceeded") from exc
    finally:
        # The group can outlive a launcher that has already exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        process.stdout.close()
        process.stderr.close()


def _flags(deadline, count):
    # Leave a small part of the caller's total deadline for pipe drainage/parsing.
    milliseconds = int((_remaining(deadline) - 0.1) * 1000)
    if milliseconds <= 0:
        raise TimeoutError("Insufficient remaining CLI deadline")
    return ["--timeout-ms", str(milliseconds), "--max-input-records", str(count + 1),
            "--max-output-records", str(count + 1), "--max-input-bytes", str(_MAX_FILE),
            "--max-output-bytes", str(_MAX_FILE), "--max-buffer-bytes", str(64 * 1024 * 1024)]


def _hash(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _read(path, maximum=_MAX_FILE):
    path = _safe_path(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as file:
        before = os.fstat(file.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
            raise RuntimeError("Artifact input must be a bounded regular file")
        raw = file.read(maximum + 1)
        after = os.fstat(file.fileno())
    if len(raw) > maximum or (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError("Artifact input changed or exceeded its byte limit")
    return raw


def _write(path, raw):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as file:
        file.write(raw)


def _bounded_json(value, deadline):
    remaining = _MAX_LINE

    def preflight(item, depth=0):
        nonlocal remaining
        if deadline is not None:
            _remaining(deadline)
        if depth > 32:
            raise ValueError("Task nesting exceeds the bounded serialization depth")
        remaining -= 1
        if isinstance(item, str):
            remaining -= len(item)
        elif isinstance(item, dict):
            if len(item) > remaining:
                raise ValueError("Task object exceeds the serialization budget")
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ValueError("Task object keys must be strings")
                preflight(key, depth + 1)
                preflight(child, depth + 1)
        elif isinstance(item, list):
            if len(item) > remaining:
                raise ValueError("Task array exceeds the serialization budget")
            for child in item:
                preflight(child, depth + 1)
        elif type(item) is int and item.bit_length() > 4096:
            raise ValueError("Task number exceeds the serialization budget")
        if remaining < 0:
            raise ValueError("Task exceeds the serialization budget")

    preflight(value)
    raw = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    for chunk in encoder.iterencode(value):
        if deadline is not None:
            _remaining(deadline)
        encoded = chunk.encode("utf-8")
        if len(raw) + len(encoded) + 1 > _MAX_LINE:
            raise ValueError("Serialized task exceeds the companion's UTF-8 line bound")
        raw.extend(encoded)
    return raw


def _task_lines(tasks, deadline=None):
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= _MAX_TASKS:
        raise ValueError("Supply one to 128 complete task records")
    identifiers, raw = set(), bytearray()
    for task in tasks:
        if deadline is not None:
            _remaining(deadline)
        if not isinstance(task, dict) or not isinstance(task.get("id"), str) or not task["id"] or task["id"] in identifiers:
            raise ValueError("Task IDs must be nonempty and unique")
        identifiers.add(task["id"])
        if task.get("split") not in ("train", "test") or task.get("horizon") not in ("medium", "long"):
            raise ValueError("Tasks must declare disjoint train/test and medium/long scope")
        stages = task.get("stages")
        if not isinstance(stages, list) or len(stages) not in HORIZON_STAGE_COUNTS[task["horizon"]]:
            raise ValueError("Task horizon has an unsupported dependent-stage count")
        stage_ids = set()
        for stage in stages:
            if not isinstance(stage, dict) or not isinstance(stage.get("id"), str) or not stage["id"] or stage["id"] in stage_ids or not isinstance(stage.get("prompt"), str):
                raise ValueError("Stages need unique IDs and public prompt strings")
            stage_ids.add(stage["id"])
        line = _bounded_json(task, deadline)
        if len(raw) + len(line) + 1 > _MAX_FILE // 2:
            raise ValueError("Task source exceeds the bounded materialization budget")
        raw.extend(line)
        raw.append(10)
    return bytes(raw)


def _frame_lines(raw, deadline):
    framed = bytearray()
    count = 0
    for task_index, line in enumerate(raw.splitlines()):
        parts = (len(line) + _CHUNK_BYTES - 1) // _CHUNK_BYTES
        for part in range(parts):
            _remaining(deadline)
            chunk = line[part * _CHUNK_BYTES:(part + 1) * _CHUNK_BYTES]
            frame = {"schema": "rlx-task-frame/1", "task": task_index, "part": part,
                     "parts": parts, "data": base64.b64encode(chunk).decode("ascii")}
            encoded = _canonical(frame).encode("ascii")
            if count >= _MAX_FRAMES or len(framed) + len(encoded) + 1 > _MAX_FILE:
                raise ValueError("Framed source exceeds the bounded materialization budget")
            framed.extend(encoded)
            framed.append(10)
            count += 1
    return bytes(framed), count


def _decode_frames(frames, deadline):
    tasks, partial = [], bytearray()
    expected_part, expected_parts, decoded_bytes = 0, None, 0
    for count, text in enumerate(frames, 1):
        _remaining(deadline)
        if count > _MAX_FRAMES or len(text) > 65535:
            raise RuntimeError("Task frame count or text bound exceeded")
        frame = _strict_json(text)
        if (not isinstance(frame, dict) or set(frame) != {"schema", "task", "part", "parts", "data"}
                or frame["schema"] != "rlx-task-frame/1"
                or any(type(frame[key]) is not int for key in ("task", "part", "parts"))
                or frame["task"] != len(tasks) or frame["part"] != expected_part
                or not 1 <= frame["parts"] <= (_MAX_LINE + _CHUNK_BYTES - 1) // _CHUNK_BYTES
                or not isinstance(frame["data"], str)):
            raise RuntimeError("Invalid or out-of-order task frame")
        if expected_parts is None:
            expected_parts = frame["parts"]
        if frame["parts"] != expected_parts:
            raise RuntimeError("Inconsistent task frame count")
        chunk = base64.b64decode(frame["data"], validate=True)
        final = expected_part + 1 == expected_parts
        if not 1 <= len(chunk) <= _CHUNK_BYTES or (not final and len(chunk) != _CHUNK_BYTES):
            raise RuntimeError("Invalid task frame chunk size")
        if (len(partial) + len(chunk) >= _MAX_LINE
                or decoded_bytes + len(chunk) > _MAX_FILE // 2):
            raise RuntimeError("Decoded tasks exceed byte bounds")
        partial.extend(chunk)
        decoded_bytes += len(chunk)
        expected_part += 1
        if final:
            if len(tasks) >= _MAX_TASKS:
                raise RuntimeError("Too many reconstructed tasks")
            tasks.append(_strict_json(partial.decode("utf-8")))
            partial.clear()
            expected_part, expected_parts = 0, None
    if partial or not tasks:
        raise RuntimeError("Missing task frames")
    return tasks


def _validation_receipt(receipt):
    """Parse only the deliberately selected one-row scalar TOON projection."""
    lines = receipt["stdout"].splitlines()
    header = "rows[1]{" + ",".join(_VALIDATION_FIELDS) + "}:"
    if "schema: axi-mlx/2" not in lines or "status: success" not in lines or "exit_code: 0" not in lines or lines.count(header) != 1:
        raise RuntimeError("mlx-data-axi did not return a successful payload validation receipt")
    index = lines.index(header)
    if index + 1 >= len(lines):
        raise RuntimeError("Missing payload validation row")
    values = next(csv.reader([lines[index + 1].strip()]))
    if len(values) != len(_VALIDATION_FIELDS):
        raise RuntimeError("Malformed payload validation receipt")
    row = {}
    for key, value in zip(_VALIDATION_FIELDS, values):
        row[key] = _strict_json(value) if key in {"scanned", "validated", "invalid", "payload_checked", "original_eof"} else value
    if row["payload_checked"] is not True or row["coverage"] != "full" or row["original_eof"] is not True or type(row["invalid"]) is not int or row["invalid"] != 0:
        raise RuntimeError("mlx-data-axi did not certify full valid payload coverage")
    if type(row["scanned"]) is not int or type(row["validated"]) is not int or row["scanned"] != row["validated"]:
        raise RuntimeError("Payload validation counts are inconsistent")
    return {**row, **receipt}


def validate_task_artifact(command: list[str], artifact_dir: Path, timeout: float = 30,
                           *, provenance: dict | None = None) -> dict:
    """Revalidate a real companion artifact, decode task strings, and check hashes.

    Pass a saved materialize_tasks result as provenance to also bind the original
    descriptor, recipe, source bytes, and artifact identity against later tampering.
    """
    _timeout(timeout)
    deadline = time.monotonic() + timeout
    command = _command(command)
    artifact_dir = _safe_path(artifact_dir)
    try:
        manifest_raw = _read(artifact_dir / "manifest.json")
        envelope_raw = _read(artifact_dir / "artifact.json")
        descriptor_raw = _read(artifact_dir / "source.json")
        manifest = _strict_json(manifest_raw)
        envelope = _strict_json(envelope_raw)
        descriptor = _strict_json(descriptor_raw)
        if manifest["format"] != "jsonl" or manifest["state"] != "complete" or manifest["schema"] != "mlx-data-jsonl/1":
            raise RuntimeError("Not a complete companion JSONL artifact")
        if envelope["content_hash"] != _hash(manifest_raw) or envelope["completion"] != "complete" or envelope["publication"] != "committed" or envelope["artifact_id"] != manifest["artifact_id"]:
            raise RuntimeError("Artifact envelope digest, identity, or completion mismatch")
        if descriptor != {"schema": "mlx-data-source/1", "kind": "jsonl-artifact", "mode": "stream", "artifact": "manifest.json"}:
            raise RuntimeError("Unexpected generated artifact source descriptor")
        source_binding = manifest["source_descriptor"]
        if source_binding["path"] != "source.json" or source_binding["bytes"] != len(descriptor_raw) or source_binding["sha256"] != hashlib.sha256(descriptor_raw).hexdigest():
            raise RuntimeError("Artifact source descriptor digest mismatch")
        count = manifest["observed"]["output_records"]
        if type(count) is not int or not 1 <= count <= _MAX_FRAMES or manifest["coverage"]["scope"] != "full":
            raise RuntimeError("Artifact has partial coverage or an unsupported frame count")
        payloads = manifest["payloads"]
        if len(payloads) != 1 or payloads[0]["path"] != "records.jsonl":
            raise RuntimeError("Unexpected artifact payload inventory or path")
        if provenance is not None:
            for path_key, digest_key in (("source_path", "source_digest"), ("source_records_path", "source_records_digest"), ("recipe_path", "recipe_digest")):
                if _hash(_read(Path(provenance[path_key]))) != provenance[digest_key]:
                    raise RuntimeError("Original source or recipe bytes changed")
            if provenance["artifact_digest"] != _hash(manifest_raw):
                raise RuntimeError("Artifact identity changed from recorded provenance")
        receipt = _run(command + ["artifact", "validate", "--artifact", str(artifact_dir), "--check", "payload",
                                 "--fields", ",".join(_VALIDATION_FIELDS)] + _flags(deadline, count),
                       artifact_dir.parent, _remaining(deadline))
        validation = _validation_receipt(receipt)
        # The CLI's artifact_id refers to its new observation receipt, not the
        # input dataset. Bind the latter through the explicit command path and
        # locally verified envelope/descriptor/payload hashes instead.
        if validation["validated"] != count:
            raise RuntimeError("CLI receipt does not cover every artifact record")
        payload_raw = _read(artifact_dir / "records.jsonl")
        payload_binding = payloads[0]
        if payload_binding["bytes"] != len(payload_raw) or payload_binding["sha256"] != hashlib.sha256(payload_raw).hexdigest():
            raise RuntimeError("Artifact payload digest mismatch")
        def frames():
            observed = 0
            for line in payload_raw.splitlines():
                if len(line) > 2 * 65536:
                    raise RuntimeError("Artifact frame payload line is oversized")
                row = _strict_json(line)
                if not isinstance(row, dict) or set(row) != {"task"} or not isinstance(row["task"], str):
                    raise RuntimeError("Artifact payload must contain serialized task frames")
                observed += 1
                yield row["task"]
            if observed != count:
                raise RuntimeError("Artifact record count mismatch")
        tasks = _decode_frames(frames(), deadline)
        _task_lines(tasks, deadline)
        for name, before in (("manifest.json", manifest_raw), ("artifact.json", envelope_raw), ("source.json", descriptor_raw)):
            if _read(artifact_dir / name) != before:
                raise RuntimeError("Artifact metadata changed during validation")
        _remaining(deadline)
        return {"tasks": tasks, "artifact_path": str(artifact_dir), "artifact_source_path": str(artifact_dir / "source.json"),
                "artifact_digest": _hash(manifest_raw), "artifact_id": manifest["artifact_id"],
                "payload_digest": _hash(payload_raw), "artifact_source_digest": _hash(descriptor_raw),
                "payload_checked": True, "validation_receipt": validation,
                "source_record_count": count, "task_count": len(tasks),
                "source_digest": manifest["source_identity"]["descriptor_digest"],
                "source_full_digest": manifest["source_identity"]["full_digest"], "recipe_digest": manifest["recipe_identity"]}
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise RuntimeError("Malformed or inconsistent task artifact") from exc


def materialize_tasks(command: list[str], tasks: list[dict], output_dir: Path, timeout: float = 30) -> dict:
    """Run actual source validation, recipe validation, materialization and reload.

    output_dir must be new, under an existing nonsymlink parent. It owns private
    source/recipe files, CLI job receipts and the generated dataset directory.
    timeout is one total wall budget, not a fresh budget per CLI command.
    """
    _timeout(timeout)
    deadline = time.monotonic() + timeout
    command = _command(command)
    output_dir = _safe_path(output_dir)
    raw = _task_lines(tasks, deadline)
    framed_raw, count = _frame_lines(raw, deadline)
    if not output_dir.parent.is_dir():
        raise ValueError("output_dir parent must already exist")
    output_dir.mkdir(mode=0o700)
    source = {"schema": "mlx-data-source/1", "kind": "lines", "mode": "stream", "path": "tasks.txt",
              "key": "task", "encoding": "utf-8", "newline": "lf"}
    recipe = {"schema": "mlx-data-recipe/1", "operations": [{"op": "project", "version": 1, "keys": ["task"]}]}
    source_raw, recipe_raw = _canonical(source).encode(), _canonical(recipe).encode()
    paths = {"source_path": str(output_dir / "tasks.source.json"), "source_records_path": str(output_dir / "tasks.txt"),
             "recipe_path": str(output_dir / "tasks.recipe.json")}
    _write(Path(paths["source_records_path"]), framed_raw)
    _write(Path(paths["source_path"]), source_raw)
    _write(Path(paths["recipe_path"]), recipe_raw)
    source_receipt = _run(command + ["source", "validate", "--source", paths["source_path"], "--check", "payload",
                                     "--fields", ",".join(_VALIDATION_FIELDS)]
                          + _flags(deadline, count), output_dir, _remaining(deadline))
    source_validation = _validation_receipt(source_receipt)
    if source_validation["validated"] != count:
        raise RuntimeError("Source validation did not cover every requested frame")
    # Static validation admits only supported upstream recipe syntax; real work is
    # still required by the subsequent materialize and payload validate commands.
    recipe_receipt = _run(command + ["recipe", "validate", "--source", paths["source_path"], "--recipe", paths["recipe_path"]],
                          output_dir, _remaining(deadline))
    artifact_dir = output_dir / "dataset"
    materialize_receipt = _run(command + ["artifact", "materialize", "--source", paths["source_path"],
                                         "--recipe", paths["recipe_path"], "--format", "jsonl", "--output", str(artifact_dir)]
                               + _flags(deadline, count), output_dir, _remaining(deadline))
    result = validate_task_artifact(command, artifact_dir, _remaining(deadline))
    if (_task_lines(result["tasks"], deadline) != raw or result["source_digest"] != _hash(source_raw)
            or result["recipe_digest"] != _hash(recipe_raw) or result["source_full_digest"] != _hash(framed_raw)):
        raise RuntimeError("Materialized task payload or provenance differs from the requested source")
    if _read(Path(paths["source_records_path"])) != framed_raw or _read(Path(paths["source_path"])) != source_raw or _read(Path(paths["recipe_path"])) != recipe_raw:
        raise RuntimeError("Original source or recipe changed during materialization")
    tasks_path = output_dir / "tasks.json"
    tasks_raw = (_canonical(result["tasks"]) + "\n").encode("utf-8")
    _write(tasks_path, tasks_raw)
    result.update({"tasks_path": str(tasks_path), "tasks_digest": _hash(tasks_raw)})
    result.update(paths)
    result.update({"source_records_digest": _hash(framed_raw), "source_receipt": source_validation,
                   "recipe_receipt": recipe_receipt, "materialize_receipt": materialize_receipt,
                   "task_format": "rlx-task-frames/1", "elapsed_seconds": timeout - _remaining(deadline)})
    return result
