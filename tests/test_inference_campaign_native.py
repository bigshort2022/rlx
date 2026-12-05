"""Real native payload roundtrip plus an intentionally rejecting HTTP model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rlx.inference.business_tasks import business_tasks
from rlx.inference.data import materialize_tasks


def native_command():
    value = os.environ.get('MLX_DATA_AXI_COMMAND')
    if not value:
        pytest.skip('MLX_DATA_AXI_COMMAND is required for native integration')
    return json.loads(value)


def test_maximum_business_payload_roundtrips_through_native_cli(tmp_path):
    tasks = business_tasks(seed=1947, variants=4)
    result = materialize_tasks(native_command(), tasks, tmp_path / 'native')
    assert result['payload_checked'] is True
    assert result['tasks'] == tasks
    assert result['source_full_digest'] == result['source_records_digest']


def test_eval_only_business_campaign_retains_failures_without_training(tmp_path):
    command = native_command()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            body = json.dumps({'model': 'campaign-test', 'choices': [
                {'message': {'content': '[]'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 2}}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    output = tmp_path / 'campaign'
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run([
                sys.executable, '-m', 'benchmarks.run_inference', '--data-command', *command,
                '--endpoint', f'http://127.0.0.1:{server.server_port}/v1', '--model', 'campaign-test',
                '--output', str(output), '--task-suite', 'business', '--task-seed', '41',
                '--prompt-style', 'compact',
                '--workflow-timeout', '5', '--max-calls', '2',
            ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=40)
        finally:
            server.shutdown()
            thread.join(timeout=2)
    assert result.returncode == 0, result.stdout + result.stderr
    campaign = json.loads((output / 'campaign.json').read_text())
    report = json.loads((output / 'inference/report.json').read_text())
    assert campaign['data']['payload_checked'] is True
    assert campaign['training_workflow_count'] == report['training']['workflows'] == 0
    assert campaign['evaluation_workflow_count'] == report['evaluation']['workflows'] == 2
    assert report['evaluation']['accepted_workflows'] == 0
    assert len(requests) == report['evaluation']['calls'] == 4
    assert all(row['split'] == 'test' and row['mode'] == 'fixed' for row in report['results'])
    assert all(not row['accepted'] for row in report['results'])
