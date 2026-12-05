"""Bounded nonstreaming HTTP; chunked transfer encoding is explicitly unsupported."""
from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import math
import queue
import socket
import threading
import ssl
import time
from urllib.parse import urlsplit

# A stuck system resolver cannot be cancelled. Bound outstanding daemon calls
# across transports so repeated workflow deadlines cannot accumulate threads.
_DNS_SLOTS = threading.BoundedSemaphore(4)


class TransportError(RuntimeError):
    def __init__(self, reason: str, detail: str = '', *, generation=None):
        self.reason = reason
        self.generation = generation
        super().__init__(f'{reason}: {detail}' if detail else reason)


@dataclass(frozen=True)
class Generation:
    content: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str
    response_bytes: int
    duration_seconds: float
    cached_prompt_tokens: int | None = None


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError('nonfinite JSON number')

    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError('nonfinite JSON number')
        return parsed

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant,
                          parse_float=finite_float)
    except RecursionError as exc:
        raise ValueError('JSON nesting exceeds parser limit') from exc


def _resolve(host, port, deadline):
    # Socket timeouts do not bound DNS. Only the resolver may outlive the call;
    # its daemon cannot issue an HTTP request after this workflow has stopped.
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not _DNS_SLOTS.acquire(timeout=remaining):
        raise TransportError('deadline')
    # Retain this semaphore until the daemon finishes, even after its caller exits.
    slots = _DNS_SLOTS
    results = queue.Queue(maxsize=1)

    def resolve():
        try:
            results.put(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except (OSError, ValueError, OverflowError, TypeError) as exc:
            results.put(exc)
        finally:
            slots.release()

    try:
        if time.monotonic() >= deadline:
            raise TransportError('deadline')
        threading.Thread(target=resolve, daemon=True).start()
    except BaseException:
        slots.release()
        raise
    try:
        resolved = results.get(timeout=max(0, deadline - time.monotonic()))
    except queue.Empty as exc:
        raise TransportError('deadline') from exc
    if isinstance(resolved, Exception):
        raise resolved
    return resolved


class OpenAITransport:
    def __init__(self, endpoint: str = 'http://127.0.0.1:8081/v1/planner', model: str = 'planner'):
        parsed = urlsplit(endpoint)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment or not model):
            raise ValueError('Expected http(s) endpoint without credentials, query or fragment, and model')
        self.endpoint = endpoint.rstrip('/')
        self.model = model
        self._url = parsed
        self._path = parsed.path.rstrip('/')
        if not self._path.endswith('/chat/completions'):
            self._path += '/chat/completions'

    def generate(self, messages: list[dict], *, max_tokens: int, deadline: float,
                 max_response_bytes: int = 65536) -> Generation:
        if type(max_tokens) is not int or max_tokens <= 0 or type(max_response_bytes) is not int or max_response_bytes <= 0:
            raise ValueError('Positive token and response byte limits required')
        if not math.isfinite(deadline):
            raise ValueError('Finite deadline required')
        started = time.monotonic()
        if deadline <= started:
            raise TransportError('deadline')
        payload = json.dumps({'model': self.model, 'messages': messages, 'stream': False,
                              'max_tokens': max_tokens, 'temperature': 0}, allow_nan=False).encode()
        cls = http.client.HTTPSConnection if self._url.scheme == 'https' else http.client.HTTPConnection
        port = self._url.port
        if port is None:
            port = 443 if self._url.scheme == 'https' else 80
        connection = cls(self._url.hostname, port, timeout=deadline - started)
        active_socket = None
        response = None
        expired = threading.Event()

        def abort():
            expired.set()
            sock = active_socket or connection.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()

        def remaining_time():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or expired.is_set():
                raise TransportError('deadline')
            return remaining

        timer = None
        try:
            timer = threading.Timer(remaining_time(), abort)
            timer.daemon = True
            timer.start()
            addresses = _resolve(self._url.hostname, connection.port, deadline)
            for address_index, (family, kind, protocol, _, address) in enumerate(addresses):
                if expired.is_set() or time.monotonic() >= deadline:
                    raise TransportError('deadline')
                active_socket = socket.socket(family, kind, protocol)
                connection.sock = active_socket
                active_socket.settimeout(remaining_time())
                try:
                    active_socket.connect(address)
                except OSError:
                    active_socket.close()
                    if address_index + 1 == len(addresses):
                        raise
                    continue
                break
            if self._url.scheme == 'https':
                active_socket = ssl.create_default_context().wrap_socket(
                    active_socket, server_hostname=self._url.hostname, do_handshake_on_connect=False)
                connection.sock = active_socket
                active_socket.settimeout(remaining_time())
                active_socket.do_handshake()
            if expired.is_set() or time.monotonic() >= deadline:
                raise TransportError('deadline')
            connection.request('POST', self._path, body=payload,
                               headers={'Content-Type': 'application/json', 'Accept': 'application/json'})
            response = connection.getresponse()
            if response.status != 200:
                raise TransportError('http_error', str(response.status))
            if response.getheader('Content-Encoding', 'identity') != 'identity':
                raise TransportError('malformed_response', 'unsupported content encoding')
            if response.getheader('Transfer-Encoding') is not None:
                # http.client accepts EOF in chunked trailers; do not claim that
                # framing was validated by accepting such a response.
                raise TransportError('malformed_response',
                                     'unsupported transfer encoding (including chunked)')
            length_header = response.getheader('Content-Length')
            length = None
            if length_header is not None:
                try:
                    length = int(length_header)
                except ValueError as exc:
                    raise TransportError('malformed_response', 'invalid content length') from exc
                if length < 0:
                    raise TransportError('malformed_response', 'negative content length')
                if length > max_response_bytes:
                    raise TransportError('response_too_large')
            data = bytearray()
            while not response.isclosed():
                remaining = deadline - time.monotonic()
                if remaining <= 0 or expired.is_set():
                    raise TransportError('deadline')
                active_socket.settimeout(remaining)
                chunk = response.read1(min(8192, max_response_bytes + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > max_response_bytes:
                    raise TransportError('response_too_large')
            if expired.is_set() or time.monotonic() >= deadline:
                raise TransportError('deadline')
            if length is not None and len(data) != length:
                raise TransportError('truncated_http')
            try:
                decoded = strict_json(data.decode('utf-8'))
                if not isinstance(decoded, dict) or decoded.get('error'):
                    raise ValueError('error response')
                choices = decoded['choices']
                if not isinstance(choices, list) or len(choices) != 1:
                    raise ValueError('expected one choice')
                choice = choices[0]
                finish = choice['finish_reason']
                content = choice['message']['content']
                actual_model = decoded['model']
                if (not isinstance(content, str) or not isinstance(finish, str)
                        or (finish == 'stop' and not content.strip())
                        or not isinstance(actual_model, str) or not actual_model):
                    raise ValueError('invalid content/model identity/finish reason')
                content.encode('utf-8')
                actual_model.encode('utf-8')
                usage = decoded.get('usage')
                if usage is not None and not isinstance(usage, dict):
                    raise ValueError('invalid usage')
                counts = []
                for key in ('prompt_tokens', 'completion_tokens'):
                    value = usage.get(key) if usage is not None else None
                    if value is not None and (type(value) is not int or value < 0):
                        raise ValueError('invalid usage count')
                    counts.append(value)
                details = usage.get('prompt_tokens_details') if usage is not None else None
                if details is not None and not isinstance(details, dict):
                    raise ValueError('invalid prompt token details')
                cached = details.get('cached_tokens') if details is not None else None
                if cached is not None and (
                    type(cached) is not int or cached < 0 or (counts[0] is not None and cached > counts[0])
                ):
                    raise ValueError('invalid cached prompt token count')
                generated = Generation(content, actual_model, *counts, finish, len(data),
                                       time.monotonic() - started, cached)
                if finish == 'length':
                    raise TransportError('truncated', generation=generated)
                if finish != 'stop':
                    raise TransportError('incomplete_response', str(finish), generation=generated)
                if counts[1] is not None and counts[1] > max_tokens:
                    raise TransportError('token_limit_violation', generation=generated)
            except (ValueError, KeyError, TypeError, IndexError, UnicodeError) as exc:
                raise TransportError('malformed_response', str(exc)) from exc
            if time.monotonic() >= deadline:
                raise TransportError('deadline', generation=generated)
            return generated
        except (socket.timeout, TimeoutError) as exc:
            raise TransportError('deadline') from exc
        except (OSError, http.client.HTTPException, ValueError, OverflowError, TypeError) as exc:
            reason = 'deadline' if expired.is_set() or time.monotonic() >= deadline else 'transport_error'
            if isinstance(exc, http.client.IncompleteRead) and reason != 'deadline':
                reason = 'truncated_http'
            raise TransportError(reason, type(exc).__name__) from exc
        finally:
            if timer is not None:
                timer.cancel()
            try:
                if response is not None:
                    response.close()
            finally:
                connection.close()
