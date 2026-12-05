"""Exercise the installed MLX HTTP handler without loading model weights."""
from http.server import ThreadingHTTPServer
import http.client
import json
import threading
from types import SimpleNamespace
import unittest

from benchmarks.serve_cached import server_arguments


class ServerHTTPTests(unittest.TestCase):
    def test_health_without_origin_and_disallowed_origin(self):
        try:
            from mlx_lm.server import APIHandler
        except ModuleNotFoundError as exc:
            if exc.name in ('mlx', 'mlx_lm'):
                self.skipTest('Run on mini serving environment with installed mlx-lm')
            raise
        # /health does not generate; the real handler still consumes server args.
        generator = SimpleNamespace(cli_args=server_arguments('/pinned/model'))
        def handler(*args, **kwargs):
            return APIHandler(generator, *args, **kwargs)

        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        try:
            for headers in ({}, {'Origin': 'https://untrusted.example.invalid'}):
                with self.subTest(headers=headers):
                    connection = http.client.HTTPConnection(*server.server_address, timeout=2)
                    try:
                        connection.request('GET', '/health', headers=headers)
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertEqual(json.loads(response.read()), {'status': 'ok'})
                        self.assertIsNone(response.getheader('Access-Control-Allow-Origin'))
                    finally:
                        connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_completion_exposes_cache_usage_and_stream_prefill_boundary(self):
        try:
            from mlx_lm.server import APIHandler, Response
        except ModuleNotFoundError as exc:
            if exc.name in ('mlx', 'mlx_lm'):
                self.skipTest('Run on mini serving environment with installed mlx-lm')
            raise

        def generate(request, args, progress_callback):
            context = SimpleNamespace(prompt=list(range(10)), prompt_cache_count=6,
                                      tool_parser=None, stop=lambda: None)

            def responses():
                progress_callback(4, 4)
                yield Response(text='{}', token=1, state='normal', match=None,
                               logprob=0.0, finish_reason='stop', top_tokens=())

            return context, responses()

        generator = SimpleNamespace(cli_args=server_arguments('/pinned/model'), generate=generate)
        server = ThreadingHTTPServer(('127.0.0.1', 0),
                                     lambda *args, **kwargs: APIHandler(generator, *args, **kwargs))
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        try:
            for stream in (False, True):
                with self.subTest(stream=stream):
                    connection = http.client.HTTPConnection(*server.server_address, timeout=2)
                    try:
                        body = {'model': 'default_model', 'messages': [{'role': 'user', 'content': 'fixture'}],
                                'max_tokens': 1, 'temperature': 0, 'stream': stream}
                        if stream:
                            body['stream_options'] = {'include_usage': True}
                        connection.request('POST', '/v1/chat/completions', json.dumps(body),
                                           {'Content-Type': 'application/json'})
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        if stream:
                            lines = []
                            while True:
                                line = response.readline().decode()
                                self.assertTrue(line, 'stream ended before DONE')
                                lines.append(line.strip())
                                if line.strip() == 'data: [DONE]':
                                    break
                            self.assertIn(': keepalive 4/4', lines)
                            chunks = [json.loads(line[6:]) for line in lines
                                      if line.startswith('data: ') and line != 'data: [DONE]']
                            usage = next(chunk['usage'] for chunk in chunks if 'usage' in chunk)
                            first_data = next(i for i, line in enumerate(lines) if line.startswith('data: '))
                            self.assertLess(lines.index(': keepalive 4/4'), first_data)
                        else:
                            payload = json.loads(response.read())
                            self.assertEqual(payload['choices'][0]['message']['content'], '{}')
                            usage = payload['usage']
                        self.assertEqual(usage, {
                            'prompt_tokens': 10, 'completion_tokens': 1, 'total_tokens': 11,
                            'prompt_tokens_details': {'cached_tokens': 6},
                        })
                    finally:
                        connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
