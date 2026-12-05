"""Finite, offline, PID-owned mini benchmark server; never touches resident services."""
import argparse
import hashlib
import http.client
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

MODELS = {
    '9b': ('mlx-community/Qwen3.5-9B-MLX-4bit', '938d8919941c6e7efd3c7150eff7fe9d12afa631'),
    '27b': ('mlx-community/Qwen3.8-27B-4bit', '10c35caafbb80f7dc6a7a432cdd11af10a6d4818'),
}
GIB = 1024 ** 3
PORT = 8098


def emit(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        os.chmod(temporary, 0o600)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def terminate_group(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def _validate_tuning(prefill_step_size, prompt_cache_size):
    if type(prefill_step_size) is not int or not 1 <= prefill_step_size <= 4096:
        raise ValueError('prefill-step-size must be an integer between 1 and 4096')
    if type(prompt_cache_size) is not int or not 0 <= prompt_cache_size <= 16:
        raise ValueError('prompt-cache-size must be an integer between 0 and 16')


def server_arguments(model, *, prefill_step_size=1024, prompt_cache_size=1):
    _validate_tuning(prefill_step_size, prompt_cache_size)
    return argparse.Namespace(
        model=model, adapter_path=None, host='127.0.0.1', port=PORT,
        allowed_origins=[], draft_model=None, num_draft_tokens=3,
        trust_remote_code=False, log_level='INFO', chat_template='',
        use_default_chat_template=False, temp=0.0, top_p=1.0,
        top_k=0, min_p=0.0, max_tokens=512,
        chat_template_args={'enable_thinking': False},
        decode_concurrency=1, prompt_concurrency=1, prefill_step_size=prefill_step_size,
        prompt_cache_size=prompt_cache_size, prompt_cache_bytes=GIB, pipeline=False,
    )


def serve(directory, repo, revision, model, *, prefill_step_size=1024, prompt_cache_size=1,
          log_progress=False):
    args = server_arguments(model, prefill_step_size=prefill_step_size, prompt_cache_size=prompt_cache_size)
    import mlx.core as mx
    from mlx_lm import server
    from huggingface_hub import snapshot_download

    resolved = snapshot_download(repo, revision=revision, local_files_only=True)
    if resolved != model:
        raise RuntimeError('Offline snapshot differs from the pinned path')
    snapshot = Path(model)
    index = json.loads((snapshot / 'model.safetensors.index.json').read_text())
    shards = [{'name': name, 'bytes': (snapshot / name).stat().st_size,
               'cache_blob': (snapshot / name).resolve().name}
              for name in sorted(set(index['weight_map'].values()))]
    mx.set_memory_limit(24 * GIB)
    mx.set_wired_limit(20 * GIB)
    mx.set_cache_limit(256 * 1024 ** 2)
    if log_progress:
        # server.run bypasses server.main's logging setup in mlx-lm 0.31.3.
        # INFO emits cache counts and prompt progress, without DEBUG prompt bodies.
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    provider = server.ModelProvider(args)
    provider.load_default()
    emit(directory / 'ready.json', {
        'event': 'model_loaded', 'pid': os.getpid(), 'pgid': os.getpgrp(),
        'model': model, 'model_key': provider.model_key, 'repo': repo, 'revision': revision,
        'shards': shards, 'config_sha256': hashlib.sha256((snapshot / 'config.json').read_bytes()).hexdigest(),
        'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions': {p: importlib.metadata.version(p) for p in
                     ('mlx-lm', 'mlx', 'mlx-metal', 'transformers', 'huggingface-hub')},
        'python': sys.version, 'server_args': vars(args),
        'log_progress': log_progress,
        'requested_memory_limit_bytes': 24 * GIB, 'requested_wired_limit_bytes': 20 * GIB,
        'requested_allocator_cache_limit_bytes': 256 * 1024 ** 2,
    })
    server.run(args.host, args.port, provider)


def is_ready(directory, child):
    if not (directory / 'ready.json').exists():
        return False
    receipt = json.loads((directory / 'ready.json').read_text())
    if receipt['pid'] != child.pid:
        raise RuntimeError('Readiness belongs to a different process')
    listeners = subprocess.run(['lsof', '-nP', f'-iTCP:{PORT}', '-sTCP:LISTEN', '-t'],
                               capture_output=True, text=True, timeout=3, check=False)
    if listeners.returncode not in (0, 1):
        raise RuntimeError('Unable to establish listener ownership')
    if listeners.stdout.split() != [str(child.pid)]:
        return False
    connection = http.client.HTTPConnection('127.0.0.1', PORT, timeout=2)
    try:
        connection.request('GET', '/health')
        response = connection.getresponse()
        return response.status == 200
    finally:
        connection.close()


def require_mini():
    hostname = os.environ.get('RLX_MINI_HOSTNAME', '').strip()
    account = os.environ.get('RLX_MINI_ACCOUNT', '').strip()
    if not hostname or not account:
        raise RuntimeError('Set RLX_MINI_HOSTNAME and RLX_MINI_ACCOUNT for the intended mini')
    actual = tuple(subprocess.check_output(command, text=True).strip() for command in
                   (['hostname'], ['whoami'], ['sysctl', '-n', 'hw.model']))
    if actual != (hostname, account, 'Mac16,11'):
        raise RuntimeError('Unexpected host/account/hardware identity')


def supervise(directory, variant, model, lease, *, prefill_step_size=1024, prompt_cache_size=1,
              log_progress=False):
    _validate_tuning(prefill_step_size, prompt_cache_size)
    require_mini()
    import psutil

    with socket.socket() as probe:
        probe.bind(('127.0.0.1', PORT))
    if psutil.virtual_memory().available < 24 * GIB:
        raise RuntimeError('Less than 24 GiB available; preserving resident workloads')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    started, reason, child, announced, peak_rss = time.monotonic(), 'child_exit', None, False, 0
    error = None
    try:
        with (directory / 'server.log').open('x') as log:
            child = subprocess.Popen(
                [sys.executable, '-B', str(Path(__file__).resolve()), '--serve', '--run-dir', str(directory),
                 '--variant', variant, '--lease-seconds', str(lease),
                 '--prefill-step-size', str(prefill_step_size), '--prompt-cache-size', str(prompt_cache_size)]
                + (['--log-progress'] if log_progress else []),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            )
            emit(directory / 'owner.json', {'owner_pid': os.getpid(), 'child_pid': child.pid,
                 'child_pgid': child.pid, 'lease_seconds': lease, 'started_at': time.time(),
                 'model': model, 'port': PORT})
            while child.poll() is None:
                if stopping:
                    reason = 'owner_signalled'
                    break
                if time.monotonic() - started >= lease:
                    reason = 'lease_expired'
                    break
                try:
                    rss = psutil.Process(child.pid).memory_info().rss
                except psutil.NoSuchProcess:
                    continue
                peak_rss = max(peak_rss, rss)
                if rss > 24 * GIB or psutil.virtual_memory().available < 8 * GIB:
                    reason = 'memory_guard'
                    break
                if not announced and is_ready(directory, child):
                    print('RLX_SERVER_READY ' + model, flush=True)
                    announced = True
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
    except BaseException as exc:
        reason = 'supervisor_error'
        error = {'type': type(exc).__name__, 'message': str(exc)[:512]}
        raise
    finally:
        if child is not None:
            terminate_group(child)
            emit(directory / 'exit.json', {'reason': reason, 'child_exit_code': child.returncode,
                 'elapsed_seconds': time.monotonic() - started, 'peak_child_rss_bytes': peak_rss,
                 'error': error})
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0 if reason == 'owner_signalled' else (child.returncode or 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--variant', choices=MODELS, required=True)
    parser.add_argument('--lease-seconds', type=int, default=3600)
    parser.add_argument('--prefill-step-size', type=int, default=1024,
                        help='Tokens per prefill chunk (1..4096; default: 1024)')
    parser.add_argument('--prompt-cache-size', type=int, default=1,
                        help='Retained cache entries (0..16; 0 disables retention; default: 1)')
    parser.add_argument('--log-progress', action='store_true',
                        help='Timestamp existing MLX INFO cache/prefill progress in server.log')
    parser.add_argument('--serve', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.lease_seconds <= 3600:
        parser.error('lease must be between 1 and 3600 seconds')
    try:
        _validate_tuning(args.prefill_step_size, args.prompt_cache_size)
    except ValueError as exc:
        parser.error(str(exc))
    tuning = {'prefill_step_size': args.prefill_step_size, 'prompt_cache_size': args.prompt_cache_size,
              'log_progress': args.log_progress}
    directory = args.run_dir.resolve(strict=True)
    if not directory.is_dir() or directory.stat().st_mode & 0o077:
        parser.error('run-dir must be an existing private directory (mode 0700)')
    repo, revision = MODELS[args.variant]
    from huggingface_hub.constants import HF_HUB_CACHE

    model = str(Path(HF_HUB_CACHE) / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision)
    if args.serve:
        require_mini()
        signal.alarm(args.lease_seconds)
        serve(directory, repo, revision, model, **tuning)
        return 0
    return supervise(directory, args.variant, model, args.lease_seconds, **tuning)


if __name__ == '__main__':
    raise SystemExit(main())
