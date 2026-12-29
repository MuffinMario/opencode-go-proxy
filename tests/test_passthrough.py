"""Native passthrough: verbatim relay with the client's own auth."""

import base64
import email.message
import io
import json
import os
import socket
import threading
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar
from unittest import mock

import pytest

from opencode_go_proxy import passthrough
from opencode_go_proxy.app import ProxyConfig, ResponsesProxyHandler
from opencode_go_proxy.errors import ProxyError
from opencode_go_proxy.meter import state_dir, usage_events_path
from opencode_go_proxy.passthrough import relay_native_request


class _FakeChatGpt(BaseHTTPRequestHandler):
    """Fake chatgpt.com backend: records requests, serves json/sse/error."""

    mode = "json"
    status = 200
    captured: ClassVar[list[dict]] = []
    extra_headers: ClassVar[dict[str, str]] = {}

    def _emit(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        for name, value in type(self).extra_headers.items():
            self.send_header(name, value)
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        body = self.rfile.read(length)
        type(self).captured.append(
            {
                "path": self.path,
                "headers": {name.lower(): value for name, value in self.headers.items()},
                "body": body,
            }
        )
        if type(self).mode == "sse":
            payload = (
                b'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
                b"data: [DONE]\n\n"
            )
            self._emit(200, "text/event-stream", payload)
            return
        if type(self).mode == "sse-compaction":
            # The v2 remote-compaction turn: the backend answers with exactly
            # one compaction output item and a completed response.
            payload = (
                b'data: {"type":"response.output_item.done","output_index":0,'
                b'"item":{"type":"compaction","encrypted_content":"kcr1:c3VtbWFyeQ=="}}\n\n'
                b'data: {"type":"response.completed","response":{"id":"resp_compact",'
                b'"object":"response","status":"completed","output":[]}}\n\n'
                b"data: [DONE]\n\n"
            )
            self._emit(200, "text/event-stream", payload)
            return
        if type(self).mode == "sse-abort":
            # Advertise a body much larger than what is sent: the reader hits
            # EOF mid-body and raises IncompleteRead, like a real upstream
            # dying after the 200 head.
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", "999999")
            self.end_headers()
            self.wfile.write(b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n')
            self.wfile.flush()
            # Return mid-body: the handler closes the connection after us and
            # the client hits EOF with bytes still promised.
            self.close_connection = True
            return
        if type(self).status != 200:
            error_body = json.dumps({"error": {"message": "boom"}}).encode()
            self._emit(type(self).status, "application/json", error_body)
            return
        payload = json.dumps(
            {
                "id": "resp_native",
                "object": "response",
                "status": "completed",
                "model": "gpt-5.6-luna",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
            }
        ).encode()
        self._emit(200, "application/json", payload)


@pytest.fixture()
def native_upstream():
    _FakeChatGpt.captured = []
    _FakeChatGpt.mode = "json"
    _FakeChatGpt.status = 200
    _FakeChatGpt.extra_headers = {}
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _FakeChatGpt)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    httpd.server_close()


class _FakeHandler:
    """Minimal stand-in for ResponsesProxyHandler: headers in, wire out."""

    def __init__(self, headers: dict[str, str]) -> None:
        message = email.message.Message()
        for name, value in headers.items():
            message[name] = value
        self.headers = message
        self.status = None
        self.response_headers: dict[str, str] = {}
        self.wfile = io.BytesIO()

    def send_response(self, status: int) -> None:
        self.status = status

    def send_header(self, name: str, value: str) -> None:
        self.response_headers[name.lower()] = str(value)

    def end_headers(self) -> None:
        pass


def make_config() -> ProxyConfig:
    return ProxyConfig(
        bind="127.0.0.1",
        port=8787,
        chat_base_url="https://opencode.ai/zen/go/v1",
        api_key_env="OPENCODE_GO_API_KEY",
        timeout_sec=10,
        max_body_bytes=20 * 1024 * 1024,
    )


@pytest.fixture(autouse=True)
def _allow_insecure_native_backend():
    """All tests here talk to a local http fake backend — the escape hatch applies."""
    with mock.patch.dict(os.environ, {passthrough.NATIVE_INSECURE_ENV: "1"}):
        yield


def _opaque_token(tag: bytes) -> str:
    """A structurally valid Fernet token (HMAC content is not verified)."""
    tag = tag.ljust((len(tag) + 15) // 16 * 16, b" ")
    raw = (
        b"\x80"
        + (1798531141).to_bytes(8, "big")
        + b"\x00" * 16
        + tag
        + b"\x11" * 32
    )
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _meter_events() -> list[dict]:
    with open(usage_events_path()) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_relays_non_stream_with_client_auth(native_upstream) -> None:
    _FakeChatGpt.mode = "json"
    handler = _FakeHandler(
        {
            "authorization": "Bearer client-chatgpt-token",
            "content-type": "application/json",
            "accept": "application/json",
            "user-agent": "codex/1.0-test",
            "x-test-forward": "yes",
            "x-opencode-go-secret": "must-not-leak",
            "x-opencode-go-model": "whatever",
        }
    )
    payload = {"model": "gpt-5.6-luna", "input": "hi", "stream": False}
    with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
        relay_native_request(handler, payload, make_config(), "req-native")

    captured = _FakeChatGpt.captured[0]
    assert captured["path"] == "/responses"
    assert captured["headers"]["authorization"] == "Bearer client-chatgpt-token"
    assert captured["headers"]["x-test-forward"] == "yes"
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["headers"]["user-agent"] == "codex/1.0-test"
    assert "x-opencode-go-secret" not in captured["headers"]
    assert "x-opencode-go-model" not in captured["headers"]
    assert json.loads(captured["body"]) == payload

    assert handler.status == 200
    assert handler.response_headers["content-type"] == "application/json"
    assert json.loads(handler.wfile.getvalue())["model"] == "gpt-5.6-luna"


def test_codex_identity_headers_forwarded(native_upstream) -> None:
    """The identity headers real Codex sends must survive the hop.

    Captured from codex-cli 0.172.0: `version`, `chatgpt-account-id`,
    `originator`, hyphenated `session-id`/`thread-id` (older clients use the
    underscore aliases). `/backend-api/codex` masks a missing account or
    originator header as a 404, so dropping any of them breaks native turns.
    """
    identity = {
        "version": "0.172.0",
        "chatgpt-account-id": "acct-123",
        "openai-beta": "responses=experimental",
        "originator": "codex_exec",
        "session-id": "0192aaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "thread-id": "0192aaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "session_id": "0192aaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "conversation_id": "0192aaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    }
    handler = _FakeHandler(
        {"authorization": "Bearer client-token", "content-type": "application/json", **identity}
    )
    with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
        relay_native_request(
            handler, {"model": "gpt-5.6-luna", "input": "hi"}, make_config(), "req-identity"
        )
    captured = _FakeChatGpt.captured[0]
    for name, value in identity.items():
        assert captured["headers"][name] == value, name


def test_responses_path_is_overridable(native_upstream) -> None:
    handler = _FakeHandler({"authorization": "Bearer t", "content-type": "application/json"})
    with mock.patch.dict(
        os.environ,
        {
            passthrough.NATIVE_BASE_URL_ENV: native_upstream,
            passthrough.NATIVE_RESPONSES_PATH_ENV: "v1/responses",
        },
    ):
        relay_native_request(
            handler, {"model": "gpt-5.6-luna", "input": "hi"}, make_config(), "req-path"
        )
    assert _FakeChatGpt.captured[0]["path"] == "/v1/responses"


def test_native_dump_is_opt_in_and_redacts_authorization(native_upstream, tmp_path) -> None:
    handler = _FakeHandler(
        {"authorization": "Bearer secret-token", "content-type": "application/json"}
    )
    payload = {"model": "gpt-5.6-luna", "input": "hi"}
    with mock.patch.dict(
        os.environ,
        {
            passthrough.NATIVE_BASE_URL_ENV: native_upstream,
            passthrough.NATIVE_DUMP_DIR_ENV: str(tmp_path),
        },
    ):
        relay_native_request(handler, payload, make_config(), "req-dump")
    dumped = json.loads((tmp_path / "req-dump.json").read_text())
    assert dumped["url"].endswith("/responses")
    assert dumped["path"] is None
    assert dumped["headers"]["authorization"] == "***"
    assert dumped["body"] == payload


def test_sanitize_input_items_replaces_proxy_summaries_and_strips_ids() -> None:
    summary = "earlier work summary"
    encoded = "kcr1:" + base64.b64encode(summary.encode()).decode()
    sealed = _opaque_token(b"sealed")
    native_compaction = _opaque_token(b"native compaction")
    payload = {
        "model": "gpt-5.6-luna",
        "input": [
            {"type": "message", "role": "user", "id": "msg_deadbeef", "content": []},
            {
                "type": "reasoning",
                "id": "rs_deadbeef",
                "summary": [],
                "encrypted_content": sealed,
            },
            {
                "type": "function_call",
                "id": "fc_deadbeef",
                "call_id": "call_1",
                "name": "shell",
                "arguments": "{}",
            },
            {"type": "function_call_output", "id": "fco_deadbeef", "call_id": "call_1", "output": "ok"},
            {"type": "item_reference", "id": "ref_keep"},
            {"type": "compaction", "id": "cmp_proxy", "encrypted_content": encoded},
            {"type": "compaction", "id": "cmp_native", "encrypted_content": native_compaction},
            {"type": "context_compaction", "id": "ctx_no_summary"},
        ],
    }
    sanitized = passthrough._sanitize_input_items(payload)
    items = sanitized["input"]
    assert [item["type"] for item in items] == [
        "message",
        "reasoning",
        "function_call",
        "function_call_output",
        "item_reference",
        "message",
        "compaction",
    ]
    assert "id" not in items[0]
    assert "id" not in items[1]
    assert items[1]["encrypted_content"] == sealed
    assert items[2]["call_id"] == "call_1"
    assert items[3]["call_id"] == "call_1"
    assert items[4]["id"] == "ref_keep"
    assert items[5]["role"] == "user"
    assert summary in items[5]["content"][0]["text"]
    assert items[6]["encrypted_content"] == native_compaction
    assert "id" not in items[6]
    # The caller's payload is not mutated.
    assert payload["input"][0]["id"] == "msg_deadbeef"
    assert payload["input"][5]["encrypted_content"] == encoded


def test_sanitize_input_items_promotes_plaintext_encrypted_parts_for_native() -> None:
    payload = {
        "model": "gpt-5.6-luna",
        "input": [
            {
                "type": "agent_message",
                "id": "amsg_test",
                "content": [
                    {"type": "input_text", "text": "Message Header\nPayload:\n"},
                    {"type": "encrypted_content", "encrypted_content": "Inspect the parser."},
                ],
            },
            {
                "type": "message",
                "role": "user",
                "id": "msg_plain",
                "content": [],
                "encrypted_content": "Plain message body",
            },
            {
                "type": "function_call_output",
                "id": "fco_test",
                "call_id": "call_1",
                "output": [
                    {"type": "encrypted_content", "encrypted_content": "tool result"},
                    {"type": "encrypted_content", "encrypted_content": _opaque_token(b"opaque")},
                ],
            },
        ],
    }
    sanitized = passthrough._sanitize_input_items(payload)
    items = sanitized["input"]
    assert items[0]["content"][1] == {"type": "input_text", "text": "Inspect the parser."}
    assert items[1]["content"] == [{"type": "input_text", "text": "Plain message body"}]
    assert items[2]["output"][0] == {"type": "input_text", "text": "tool result"}
    assert "id" not in items[0]
    assert "id" not in items[1]
    assert "id" not in items[2]
    assert "Inspect the parser." in json.dumps(sanitized)
    # Both plaintext values were promoted; only the genuine token stays encrypted.
    serialized = json.dumps(sanitized)
    assert "Plain message body" in serialized
    assert "tool result" in serialized
    assert items[2]["output"][1]["type"] == "encrypted_content"
    assert payload["input"][0]["content"][1]["type"] == "encrypted_content"


def test_sanitize_native_payload_preserves_encrypted_tool_parameter_markers() -> None:
    payload = {
        "model": "gpt-5.6-luna",
        "tools": [
            {
                "type": "namespace",
                "name": "collaboration",
                "tools": [
                    {
                        "type": "function",
                        "name": "spawn_agent",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "message": {"type": "string", "encrypted": True}
                            },
                        },
                    }
                ],
            }
        ],
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "id": "at_test",
                "tools": [
                    {
                        "type": "function",
                        "name": "followup_task",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "message": {"type": "string", "encrypted": True}
                            },
                        },
                    }
                ],
            }
        ],
    }
    sanitized = passthrough._sanitize_native_payload(payload)
    assert (
        sanitized["tools"][0]["tools"][0]["parameters"]["properties"]["message"]["encrypted"]
        is True
    )
    assert (
        sanitized["input"][0]["tools"][0]["parameters"]["properties"]["message"]["encrypted"]
        is True
    )
    assert "id" not in sanitized["input"][0]
    # The caller's request is never mutated.
    assert (
        payload["tools"][0]["tools"][0]["parameters"]["properties"]["message"]["encrypted"]
        is True
    )
    assert (
        payload["input"][0]["tools"][0]["parameters"]["properties"]["message"]["encrypted"]
        is True
    )


def test_relay_native_preserves_tool_schemas_and_normalizes_encrypted_parts_before_post() -> None:
    captured = {}

    class FakeResponse:
        status = 200
        headers: ClassVar[dict[str, str]] = {"content-type": "application/json"}

        def read(self) -> bytes:
            return b'{"id":"resp_ok","status":"completed","output":[]}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    payload = {
        "model": "gpt-6.3-astra",
        "input": [
            {
                "type": "agent_message",
                "id": "amsg_test",
                "content": [
                    {"type": "input_text", "text": "Message Header\nPayload:\n"},
                    {"type": "encrypted_content", "encrypted_content": "Inspect the parser."},
                ],
            }
        ],
        "tools": [
            {
                "type": "namespace",
                "name": "collaboration",
                "tools": [
                    {
                        "type": "function",
                        "name": "spawn_agent",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "message": {"type": "string", "encrypted": True}
                            },
                        },
                    }
                ],
            }
        ],
    }
    handler = _FakeHandler({"authorization": "Bearer t", "content-type": "application/json"})
    with (
        mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: "https://native.example"}),
        mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
    ):
        relay_native_request(handler, payload, make_config(), "req-prep")

    assert captured["url"] == "https://native.example/responses"
    body = captured["body"]
    assert (
        body["tools"][0]["tools"][0]["parameters"]["properties"]["message"]["encrypted"]
        is True
    )
    assert body["input"][0]["content"][1] == {"type": "input_text", "text": "Inspect the parser."}
    assert "id" not in body["input"][0]
    assert handler.status == 200


def test_proxy_strips_foreign_item_ids_before_native_relay(native_upstream) -> None:
    """Go-translated history ids must not reach the stateless native backend.

    The backend answers 404 ("Item with id ... not found ... store is false")
    when an input item carries an id it did not issue.
    """
    _seed_native_capture()
    port, httpd = _proxy_server()
    payload = {
        "model": "gpt-5.6-luna",
        "input": [
            {
                "type": "message",
                "role": "user",
                "id": "msg_0123456789abcdef0123456789abcdef",
                "content": [{"type": "input_text", "text": "hi"}],
            },
            {
                "type": "reasoning",
                "id": "rs_0123456789abcdef0123456789abcdef",
                "summary": [{"type": "summary_text", "text": "thought"}],
            },
            {
                "type": "compaction",
                "id": "cmp_0123456789abcdef",
                "encrypted_content": "kcr1:" + base64.b64encode(b"go summary").decode(),
            },
        ],
        "stream": False,
    }
    try:
        with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/v1/responses",
                json.dumps(payload).encode(),
                {"content-type": "application/json", "authorization": "Bearer client-token"},
            )
            resp = conn.getresponse()
            resp.read()
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert resp.status == 200
    relayed = json.loads(_FakeChatGpt.captured[0]["body"])
    assert [item["type"] for item in relayed["input"]] == ["message", "reasoning", "message"]
    assert all("id" not in item for item in relayed["input"])
    assert relayed["input"][1]["summary"] == [{"type": "summary_text", "text": "thought"}]
    assert "go summary" in relayed["input"][2]["content"][0]["text"]
    assert "kcr1:" not in json.dumps(relayed)


def test_never_attaches_opencode_go_key(native_upstream) -> None:
    handler = _FakeHandler({"authorization": "Bearer client-token", "content-type": "application/json"})
    with mock.patch.dict(
        os.environ,
        {
            passthrough.NATIVE_BASE_URL_ENV: native_upstream,
            "OPENCODE_GO_API_KEY": "sk-opencode-go-secret",
        },
    ):
        relay_native_request(
            handler, {"model": "gpt-5.6-luna", "input": "hi"}, make_config(), "req"
        )
    captured = _FakeChatGpt.captured[0]
    assert "sk-opencode-go-secret" not in json.dumps(captured["headers"])


def test_native_turn_is_metered(native_upstream) -> None:
    handler = _FakeHandler({"authorization": "Bearer t", "content-type": "application/json"})
    with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
        relay_native_request(
            handler, {"model": "gpt-5.6-luna", "input": "hi"}, make_config(), "req"
        )
    events = _meter_events()
    assert len(events) == 1
    assert events[0]["model"] == "gpt-5.6-luna"
    assert events[0]["status"] == 200
    assert events[0]["provider"] == "native"


def test_stream_relays_sse_verbatim(native_upstream) -> None:
    _FakeChatGpt.mode = "sse"
    handler = _FakeHandler(
        {
            "authorization": "Bearer client-token",
            "content-type": "application/json",
            "accept": "text/event-stream",
        }
    )
    with mock.patch.dict(
        os.environ,
        {
            passthrough.NATIVE_BASE_URL_ENV: native_upstream,
            "OPENCODE_GO_PROXY_KEEPALIVE_SEC": "0.05",
        },
    ):
        relay_native_request(
            handler,
            {"model": "gpt-5.6-luna", "input": "hi", "stream": True},
            make_config(),
            "req-stream",
        )
    raw = handler.wfile.getvalue()
    assert raw.startswith(b'data: {"type":"response.output_text.delta"')
    assert b"data: [DONE]" in raw
    assert handler.status == 200
    assert handler.response_headers["content-type"] == "text/event-stream"
    events = _meter_events()
    assert events[-1]["provider"] == "native"
    assert events[-1]["model"] == "gpt-5.6-luna"


def test_upstream_error_relayed_verbatim(native_upstream) -> None:
    _FakeChatGpt.status = 429
    handler = _FakeHandler({"authorization": "Bearer t", "content-type": "application/json"})
    with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
        relay_native_request(
            handler, {"model": "gpt-5.6-luna", "input": "hi"}, make_config(), "req"
        )
    assert handler.status == 429
    assert json.loads(handler.wfile.getvalue())["error"]["message"] == "boom"
    events = _meter_events()
    assert events[0]["status"] == 429
    assert events[0]["provider"] == "native"

def test_plain_http_native_backend_is_rejected(native_upstream) -> None:
    handler = _FakeHandler({"authorization": "Bearer t", "content-type": "application/json"})
    with mock.patch.dict(
        os.environ,
        {passthrough.NATIVE_BASE_URL_ENV: native_upstream, passthrough.NATIVE_INSECURE_ENV: "0"},
    ):
        try:
            relay_native_request(
                handler, {"model": "gpt-5.6-luna", "input": "hi"}, make_config(), "req"
            )
        except ProxyError as exc:
            assert "must use https" in str(exc)
        else:
            pytest.fail("expected ProxyError for plain-http native backend")
    assert not _FakeChatGpt.captured


def test_upstream_response_headers_forwarded(native_upstream) -> None:
    _FakeChatGpt.extra_headers = {"x-request-id": "abc123", "retry-after": "7", "connection": "close"}
    handler = _FakeHandler({"authorization": "Bearer t", "content-type": "application/json"})
    with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
        relay_native_request(
            handler, {"model": "gpt-5.6-luna", "input": "hi"}, make_config(), "req"
        )
    assert handler.response_headers["x-request-id"] == "abc123"
    assert handler.response_headers["retry-after"] == "7"
    assert "connection" not in handler.response_headers


def test_stream_abort_meters_502_with_marker(native_upstream) -> None:
    _FakeChatGpt.mode = "sse-abort"
    handler = _FakeHandler(
        {"authorization": "Bearer t", "content-type": "application/json", "accept": "text/event-stream"}
    )
    with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
        relay_native_request(
            handler,
            {"model": "gpt-5.6-luna", "input": "hi", "stream": True},
            make_config(),
            "req-abort",
        )
    events = _meter_events()
    assert events[-1]["status"] == 502
    assert events[-1].get("streamAborted") is True
    assert events[-1]["provider"] == "native"


def _seed_native_capture() -> None:
    state = state_dir()
    os.makedirs(state, exist_ok=True)
    with open(os.path.join(state, "native-models.json"), "w") as handle:
        json.dump(
            {"captured_at": "2026-08-13T00:00:00Z", "models": [{"slug": "gpt-5.6-luna"}]},
            handle,
        )


def _proxy_server() -> tuple[int, ThreadingHTTPServer]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), ResponsesProxyHandler)
    httpd.config = make_config()  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return port, httpd


def test_proxy_dispatches_native_model_to_passthrough(native_upstream) -> None:
    _seed_native_capture()
    port, httpd = _proxy_server()
    try:
        with mock.patch.dict(
            os.environ,
            {
                passthrough.NATIVE_BASE_URL_ENV: native_upstream,
                "OPENCODE_GO_API_KEY": "sk-should-not-be-forwarded",
            },
        ):
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/v1/responses",
                json.dumps({"model": "gpt-5.6-luna", "input": "hi"}).encode(),
                {"content-type": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert resp.status == 200
    assert json.loads(raw)["model"] == "gpt-5.6-luna"
    captured = _FakeChatGpt.captured[0]
    assert captured["path"] == "/responses"
    assert "sk-should-not-be-forwarded" not in json.dumps(captured["headers"])


def test_proxy_dispatches_native_stream_to_passthrough(native_upstream) -> None:
    _seed_native_capture()
    _FakeChatGpt.mode = "sse"
    port, httpd = _proxy_server()
    try:
        with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/v1/responses",
                json.dumps({"model": "gpt-5.6-luna", "input": "hi", "stream": True}).encode(),
                {"content-type": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert resp.status == 200
    assert b"data: [DONE]" in raw
    assert b'data: {"type":"response.output_text.delta"' in raw
    events = _meter_events()
    assert events[-1]["provider"] == "native"


def test_proxy_relays_native_v2_compaction_turn(native_upstream) -> None:
    """A v2 compaction turn must reach the native backend and stream back.

    Codex marks the turn with a trailing compaction_trigger item; the proxy
    must not summarize it locally (that would use the OpenCode key) and must
    relay the single compaction item the app expects.
    """
    _seed_native_capture()
    _FakeChatGpt.mode = "sse-compaction"
    port, httpd = _proxy_server()
    payload = {
        "model": "gpt-5.6-luna",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "compaction_trigger"},
        ],
        "stream": True,
    }
    headers = {
        "content-type": "application/json",
        "authorization": "Bearer client-token",
        "chatgpt-account-id": "acct-123",
        "originator": "codex_exec",
        "version": "0.172.0",
        "session-id": "sess-1",
        "thread-id": "thread-1",
        "x-codex-beta-features": "remote_compaction_v2",
    }
    try:
        with mock.patch.dict(
            os.environ,
            {
                passthrough.NATIVE_BASE_URL_ENV: native_upstream,
                "OPENCODE_GO_API_KEY": "sk-must-not-be-used",
            },
        ):
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/responses", json.dumps(payload).encode(), headers)
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert resp.status == 200
    assert b'"type":"compaction"' in raw
    assert b'"type":"response.completed"' in raw
    captured = _FakeChatGpt.captured[0]
    assert captured["path"] == "/responses"
    assert json.loads(captured["body"]) == payload
    assert captured["headers"]["chatgpt-account-id"] == "acct-123"
    assert captured["headers"]["originator"] == "codex_exec"
    assert captured["headers"]["session-id"] == "sess-1"
    assert captured["headers"]["x-codex-beta-features"] == "remote_compaction_v2"
    assert "sk-must-not-be-used" not in json.dumps(captured["headers"])


def test_proxy_relays_native_v1_compact_path(native_upstream) -> None:
    """Native /responses/compact keeps its suffix and is never summarized locally."""
    _seed_native_capture()
    port, httpd = _proxy_server()
    payload = {"model": "gpt-5.6-luna", "input": "hi", "stream": False}
    try:
        with mock.patch.dict(os.environ, {passthrough.NATIVE_BASE_URL_ENV: native_upstream}):
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/v1/responses/compact",
                json.dumps(payload).encode(),
                {"content-type": "application/json", "authorization": "Bearer client-token"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert resp.status == 200
    captured = _FakeChatGpt.captured[0]
    assert captured["path"] == "/responses/compact"
    assert json.loads(captured["body"]) == payload
    # The relayed envelope is the backend's own response, not a synthesized
    # kcr1: compaction item from the local summarizer.
    assert json.loads(raw)["model"] == "gpt-5.6-luna"
    assert "kcr1:" not in raw.decode("utf-8")


def test_proxy_opencode_go_model_still_translates(native_upstream) -> None:
    """A non-native model must NOT be relayed to the native backend."""
    from opencode_go_proxy.secrets import clear_api_key_cache

    clear_api_key_cache()
    raw = json.dumps(
        {
            "id": "cmpl-x",
            "object": "chat.completion",
            "model": "deepseek-v4-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hi"},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode("utf-8")
    port, httpd = _proxy_server()
    try:
        with mock.patch.dict(
            os.environ,
            {
                passthrough.NATIVE_BASE_URL_ENV: native_upstream,
                "OPENCODE_GO_API_KEY": "test-key",
            },
        ), mock.patch(
            "urllib.request.urlopen",
            return_value=mock.Mock(
                status=200,
                headers={},
                read=lambda: raw,
                __enter__=lambda self: self,
                __exit__=lambda *args: False,
            ),
        ):
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/v1/responses",
                json.dumps({"model": "opencode-go/deepseek-v4-flash", "input": "hi"}).encode(),
                {"content-type": "application/json"},
            )
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert resp.status == 200
    assert json.loads(body)["output_text"] == "hi"
    # The native backend never saw an opencode-go request.
    assert _FakeChatGpt.captured == []
