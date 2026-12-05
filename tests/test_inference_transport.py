import contextlib
import json
import io
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from rlx.inference import transport as transport_module
from rlx.inference.transport import OpenAITransport, TransportError, strict_json


def response(content='[]', finish='stop', usage=None):
    value = {'model': 'actual-model', 'choices': [{'message': {'content': content}, 'finish_reason': finish}]}
    if usage is not None:
        value['usage'] = usage
    return value


@contextlib.contextmanager
def server(replies):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            item = replies[min(len(requests) - 1, len(replies) - 1)]
            if callable(item):
                item(self)
                return
            code, body = item if isinstance(item, tuple) else (200, item)
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
    thread.start()
    try:
        yield OpenAITransport(f'http://127.0.0.1:{httpd.server_port}/v1/planner', 'planner'), requests
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


class TransportTests(unittest.TestCase):
    def generate(self, transport, **kwargs):
        return transport.generate([{'role': 'user', 'content': 'recipe'}], max_tokens=32,
                                  deadline=time.monotonic() + kwargs.pop('timeout', 1), **kwargs)

    def test_real_nonstreaming_and_unknown_usage(self):
        with server([response()]) as (transport, requests):
            result = self.generate(transport)
        self.assertIsNone(result.completion_tokens)
        self.assertIsNone(result.prompt_tokens)
        self.assertIsNone(result.cached_prompt_tokens)
        self.assertEqual(result.model, 'actual-model')
        self.assertEqual(requests[0][0], '/v1/planner/chat/completions')
        self.assertFalse(requests[0][1]['stream'])

    def test_cached_usage_is_preserved_in_success_and_truncation(self):
        usage = {'prompt_tokens': 100, 'completion_tokens': 2,
                 'prompt_tokens_details': {'cached_tokens': 80}}
        with server([response(usage=usage)]) as (transport, _):
            self.assertEqual(self.generate(transport).cached_prompt_tokens, 80)
        with server([response(finish='length', usage=usage)]) as (transport, _):
            with self.assertRaises(TransportError) as caught:
                self.generate(transport)
            self.assertEqual(caught.exception.generation.cached_prompt_tokens, 80)

    def test_invalid_cached_usage_is_not_fabricated_as_a_valid_measurement(self):
        for details in ([], {'cached_tokens': True}, {'cached_tokens': -1},
                        {'cached_tokens': 1.5}, {'cached_tokens': 11}):
            with self.subTest(details=details), server([
                response(usage={'prompt_tokens': 10, 'prompt_tokens_details': details})
            ]) as (transport, _):
                with self.assertRaises(TransportError) as caught:
                    self.generate(transport)
                self.assertEqual(caught.exception.reason, 'malformed_response')

    def test_rejects_truncation_http_malformed_and_oversize(self):
        cases = [(response(finish='length'), 'truncated'), ((503, b'busy'), 'http_error'),
                 (b'{bad', 'malformed_response'), (b'x' * 2000, 'response_too_large'),
                 (response(usage={'completion_tokens': -1}), 'malformed_response')]
        for reply, expected in cases:
            with self.subTest(expected=expected), server([reply]) as (transport, requests):
                with self.assertRaises(TransportError) as caught:
                    self.generate(transport, max_response_bytes=1024)
                self.assertEqual(caught.exception.reason, expected)
                self.assertEqual(len(requests), 1)

    def test_absolute_deadline_includes_dribbling_body(self):
        def drip(handler):
            handler.send_response(200)
            handler.send_header('Content-Length', '100')
            handler.end_headers()
            for _ in range(100):
                try:
                    handler.wfile.write(b' ')
                    handler.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
                time.sleep(0.02)
        with server([drip]) as (transport, _):
            started = time.monotonic()
            with self.assertRaises(TransportError) as caught:
                self.generate(transport, timeout=0.08)
            self.assertEqual(caught.exception.reason, 'deadline')
            self.assertLess(time.monotonic() - started, 0.5)

    def test_partial_http_body_is_not_accepted(self):
        def partial(handler):
            handler.send_response(200)
            handler.send_header('Content-Length', '200')
            handler.end_headers()
            handler.wfile.write(b'{"choices": []}')
        with server([partial]) as (transport, _):
            with self.assertRaises(TransportError) as caught:
                self.generate(transport)
            self.assertEqual(caught.exception.reason, 'truncated_http')

    def test_response_closed_on_success_and_all_http_failures(self):
        original = transport_module.http.client.HTTPConnection.response_class
        for reply in (response(), (503, b'busy'), b'{bad', b'x' * 2048):
            captured = []

            class CapturedResponse(original):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    captured.append(self)

            with self.subTest(reply=type(reply).__name__), server([reply]) as (transport, _):
                with mock.patch.object(transport_module.http.client.HTTPConnection,
                                       'response_class', CapturedResponse):
                    if isinstance(reply, dict):
                        self.assertEqual(self.generate(transport).content, '[]')
                    else:
                        with self.assertRaises(TransportError):
                            self.generate(transport, max_response_bytes=1024)
                self.assertEqual(len(captured), 1)
                self.assertTrue(captured[0].closed)

    def test_nested_overflow_surrogate_and_finish_type_are_malformed(self):
        overflowing = json.dumps(response()).encode()[:-1] + b', "extra": 1e400}'
        cases = [b'[' * 10000 + b'0' + b']' * 10000, overflowing,
                 response(content='\ud800'), response(content='\udfff'),
                 response(finish=None), response(finish=[]), response(finish={})]
        for reply in cases:
            with self.subTest(reply=type(reply).__name__), server([reply]) as (transport, _):
                with self.assertRaises(TransportError) as caught:
                    self.generate(transport)
                self.assertEqual(caught.exception.reason, 'malformed_response')
                self.assertIsNone(caught.exception.generation)

    def test_strict_json_rejects_overflow_and_excessive_nesting(self):
        for text in ('1e400', '-1e400', 'NaN', 'Infinity', '[' * 10000 + '0' + ']' * 10000):
            with self.subTest(text=text[:20]), self.assertRaises(ValueError):
                strict_json(text)
        self.assertEqual(strict_json('1.25'), 1.25)

    def test_eof_framing_and_exact_response_cap(self):
        body = json.dumps(response()).encode()

        def eof(handler):
            handler.send_response(200)
            handler.end_headers()
            handler.wfile.write(body)

        for reply in (response(), eof):
            with self.subTest(framing=type(reply).__name__), server([reply]) as (transport, _):
                result = self.generate(transport, max_response_bytes=len(body))
                self.assertEqual(result.content, '[]')
                self.assertEqual(result.response_bytes, len(body))
            with server([reply]) as (transport, _):
                with self.assertRaises(TransportError) as caught:
                    self.generate(transport, max_response_bytes=len(body) - 1)
                self.assertEqual(caught.exception.reason, 'response_too_large')

    def test_complete_json_with_incomplete_content_length_is_truncated(self):
        body = json.dumps(response()).encode()

        def partial(handler):
            handler.send_response(200)
            handler.send_header('Content-Length', str(len(body) + 1))
            handler.end_headers()
            handler.wfile.write(body)

        with server([partial]) as (transport, _):
            with self.assertRaises(TransportError) as caught:
                self.generate(transport)
            self.assertEqual(caught.exception.reason, 'truncated_http')

    def test_chunked_is_explicitly_unsupported_even_with_valid_json(self):
        body = json.dumps(response()).encode()
        for trailer in (b'\r\n', b''):
            def chunked(handler):
                handler.send_response(200)
                handler.send_header('Transfer-Encoding', 'chunked')
                handler.end_headers()
                try:
                    handler.wfile.write(f'{len(body):x}\r\n'.encode() + body + b'\r\n0\r\n' + trailer)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            with self.subTest(trailer=trailer), server([chunked]) as (transport, _):
                with self.assertRaises(TransportError) as caught:
                    self.generate(transport)
                self.assertEqual(caught.exception.reason, 'malformed_response')
                self.assertIn('unsupported', str(caught.exception))
                self.assertIn('chunked', str(caught.exception))

    def test_tiny_deadline_during_payload_never_resolves_or_sends(self):
        dumps = json.dumps

        def delayed_dumps(*args, **kwargs):
            time.sleep(0.02)
            return dumps(*args, **kwargs)

        with server([response()]) as (transport, requests):
            with mock.patch.object(transport_module.json, 'dumps', delayed_dumps):
                with mock.patch.object(transport_module, '_resolve') as resolve:
                    with self.assertRaises(TransportError) as caught:
                        self.generate(transport, timeout=0.005)
                    self.assertEqual(caught.exception.reason, 'deadline')
                    resolve.assert_not_called()
            self.assertEqual(requests, [])

    def test_watchdog_uses_remaining_deadline_after_payload(self):
        dumps = json.dumps
        timer = threading.Timer
        intervals = []

        def delayed_dumps(*args, **kwargs):
            time.sleep(0.04)
            return dumps(*args, **kwargs)

        def capture_timer(interval, callback):
            intervals.append(interval)
            return timer(interval, callback)

        with server([response()]) as (transport, _):
            with mock.patch.object(transport_module.json, 'dumps', delayed_dumps):
                with mock.patch.object(transport_module.threading, 'Timer', capture_timer):
                    self.assertEqual(self.generate(transport, timeout=0.3).content, '[]')
        self.assertEqual(len(intervals), 1)
        self.assertLess(intervals[0], 0.275)

    def test_ipv6_default_ports_and_explicit_port(self):
        for endpoint, port in (('http://[::1]/v1', 80), ('https://[::1]/v1', 443),
                               ('http://[::1]:8090/v1', 8090)):
            with self.subTest(endpoint=endpoint):
                transport = OpenAITransport(endpoint)
                with mock.patch.object(transport_module, '_resolve', side_effect=socket.gaierror) as resolve:
                    with self.assertRaises(TransportError) as caught:
                        self.generate(transport)
                self.assertEqual(caught.exception.reason, 'transport_error')
                self.assertEqual(resolve.call_args.args[:2], ('::1', port))

    def test_dns_exceptions_are_delivered_without_waiting_for_deadline(self):
        for error in (socket.gaierror('unavailable'), UnicodeError('invalid hostname'),
                      OverflowError('invalid service')):
            with self.subTest(error=type(error).__name__):
                with mock.patch.object(transport_module.socket, 'getaddrinfo', side_effect=error):
                    started = time.monotonic()
                    with self.assertRaises(TransportError) as caught:
                        self.generate(OpenAITransport('http://invalid.test/v1'))
                    self.assertEqual(caught.exception.reason, 'transport_error')
                    self.assertLess(time.monotonic() - started, 0.5)

    def test_timed_out_dns_threads_are_bounded_and_never_send_http(self):
        release = threading.Event()
        slots = threading.BoundedSemaphore(2)
        calls = []

        def stalled_resolver(*args, **kwargs):
            calls.append(args)
            release.wait(1)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('127.0.0.1', 1))]

        with mock.patch.object(transport_module, '_DNS_SLOTS', slots):
            with mock.patch.object(transport_module.socket, 'getaddrinfo', stalled_resolver):
                with mock.patch.object(transport_module.http.client.HTTPConnection, 'request') as request:
                    try:
                        for _ in range(5):
                            with self.assertRaises(TransportError) as caught:
                                self.generate(OpenAITransport('http://invalid.test/v1'), timeout=0.015)
                            self.assertEqual(caught.exception.reason, 'deadline')
                        self.assertEqual(len(calls), 2)
                    finally:
                        release.set()
                        # Both daemon resolvers must finish and return their slots.
                        for _ in range(2):
                            self.assertTrue(slots.acquire(timeout=0.5))
                    request.assert_not_called()

    def test_expired_dns_result_never_opens_socket(self):
        def delayed_resolve(*args):
            time.sleep(0.02)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('127.0.0.1', 1))]

        with mock.patch.object(transport_module, '_resolve', delayed_resolve):
            with mock.patch.object(transport_module.socket, 'socket') as create_socket:
                with self.assertRaises(TransportError) as caught:
                    self.generate(OpenAITransport(), timeout=0.005)
                self.assertEqual(caught.exception.reason, 'deadline')
                create_socket.assert_not_called()

    def test_cli_rejects_directory_and_closes_raw_descriptor(self):
        from rlx.inference import cli

        descriptors = []
        open_file = os.open

        def capture_open(*args, **kwargs):
            descriptor = open_file(*args, **kwargs)
            descriptors.append(descriptor)
            return descriptor

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(cli.os, 'open', capture_open), contextlib.redirect_stderr(io.StringIO()):
                code = cli.main(['--tasks', directory, '--tasks-digest', 'sha256:' + '0' * 64,
                                 '--output', str(Path(directory) / 'output')])
            self.assertEqual(code, 2)
            self.assertFalse((Path(directory) / 'output').exists())
            self.assertEqual(len(descriptors), 1)
            with self.assertRaises(OSError):
                os.fstat(descriptors[0])


if __name__ == '__main__':
    unittest.main()
