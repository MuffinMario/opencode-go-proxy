"""Semantically unchanged relay of native-model requests to the ChatGPT Codex backend.

The JSON payload is parsed and re-serialized (whitespace and key order are
not preserved), the client's auth and request headers are forwarded, safe
upstream response headers are relayed back, and the backend base URL is
required to be https unless the local-development escape hatch is set.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from http import HTTPStatus
from typing import Any

from .codex_wire import (
    is_opaque_encrypted_content,
    normalize_encrypted_content_parts,
)
from .config import ProxyConfig
from .errors import ProxyError
from .meter import record_usage_event
from .streaming import keepalive_sec
from .trace import trace

Json = dict[str, Any]

NATIVE_BASE_URL_DEFAULT = "https://chatgpt.com/backend-api/codex"
NATIVE_BASE_URL_ENV = "OPENCODE_GO_PROXY_NATIVE_BASE_URL"
NATIVE_INSECURE_ENV = "OPENCODE_GO_PROXY_NATIVE_ALLOW_INSECURE"
# Codex appends `/responses` to the already-versioned base URL
# (`https://chatgpt.com/backend-api/codex` or `https://api.openai.com/v1`),
# so the default native path carries no `/v1` segment.
NATIVE_RESPONSES_PATH_DEFAULT = "/responses"
NATIVE_RESPONSES_PATH_ENV = "OPENCODE_GO_PROXY_NATIVE_RESPONSES_PATH"
# Opt-in local debugging: write each forwarded native request (headers with
# Authorization redacted, plus the JSON body) to this directory.
NATIVE_DUMP_DIR_ENV = "OPENCODE_GO_PROXY_NATIVE_DUMP_DIR"
NATIVE_PROVIDER = "native"

# codex-router's summary envelope (see compaction.py): "kcr1:" + base64.
PROXY_COMPACTION_PREFIX = "kcr1:"
PROXY_SUMMARY_MARKER = "[Compacted conversation summary]"

# Client headers the ChatGPT Codex backend uses to authenticate and route:
# the OAuth bearer, the account selector, the beta marker, the CLI identity
# (`originator`), the client version, and the conversation affinity ids.
# Codex 0.172 sends hyphenated `session-id`/`thread-id`; older clients and
# the desktop app use underscore aliases. `/backend-api/codex` answers 404
# when these are missing or inconsistent, masking what is really an auth
# failure, so they must survive the relay alongside content headers.
FORWARD_HEADERS = (
    "authorization",
    "chatgpt-account-id",
    "openai-beta",
    "originator",
    "version",
    "session-id",
    "thread-id",
    "session_id",
    "conversation_id",
    "content-type",
    "accept",
    "user-agent",
)

# Headers that must never be forwarded end-to-end (RFC 9110 hop-by-hop plus
# anything a relay owns itself).
HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)


def resolve_native_base_url(explicit: str | None = None) -> str:
    """Native backend base URL: explicit value, env override, then default."""
    if explicit:
        return explicit.rstrip("/")
    value = os.environ.get(NATIVE_BASE_URL_ENV)
    if value:
        return value.rstrip("/")
    return NATIVE_BASE_URL_DEFAULT


def resolve_native_responses_path(explicit: str | None = None) -> str:
    """Responses path appended to the base URL (operator-overridable)."""
    value = explicit or os.environ.get(NATIVE_RESPONSES_PATH_ENV) or NATIVE_RESPONSES_PATH_DEFAULT
    value = value.strip() or NATIVE_RESPONSES_PATH_DEFAULT
    return value if value.startswith("/") else "/" + value


def _forwarded_headers(handler: Any) -> dict[str, str]:
    headers: dict[str, str] = {}
    for name in FORWARD_HEADERS:
        value = handler.headers.get(name)
        if value:
            headers[name] = value
    for name, value in handler.headers.items():
        lowered = name.lower()
        if lowered.startswith("x-") and not lowered.startswith("x-opencode-go-"):
            headers[lowered] = value
    return headers


def _dump_native_request(
    request_id: str, url: str, headers: dict[str, str], payload: Json, path: str | None
) -> None:
    """Write one forwarded native request for local debugging (opt-in).

    Authorization values are redacted; everything else is written verbatim so
    a failing upstream request can be reproduced. Disabled unless
    ``OPENCODE_GO_PROXY_NATIVE_DUMP_DIR`` is set.
    """
    directory = os.environ.get(NATIVE_DUMP_DIR_ENV)
    if not directory:
        return
    safe_headers = {
        name: ("***" if name.lower() == "authorization" else value)
        for name, value in headers.items()
    }
    try:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"{request_id}.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {"url": url, "path": path, "headers": safe_headers, "body": payload},
                handle,
            )
    except OSError:  # pragma: no cover - debugging aid must never fail a turn
        pass


def _decode_proxy_summary(value: Any) -> str | None:
    """Decode this proxy's ``kcr1:`` compaction summaries (see compaction.py)."""
    if not isinstance(value, str) or not value.startswith(PROXY_COMPACTION_PREFIX):
        return None
    try:
        return base64.b64decode(
            value[len(PROXY_COMPACTION_PREFIX):], validate=True
        ).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None


def _sanitize_input_items(payload: Json) -> Json:
    """Make input history safe for the stateless native backend.

    1. ``kcr1:`` compaction items written by this proxy become a plain user
       message with the decoded summary: the backend cannot decrypt them and
       answers 400 ("encrypted content could not be verified").
    2. ``context_compaction`` items are the app's turn-item type, not a valid
       native input type; without a decodable summary they are dropped.
    3. Plaintext values in ``encrypted_content`` parts (from Go/Zen history)
       become normal text parts. The native backend treats that field as
       ciphertext and rejects plaintext with ``invalid_encrypted_content``;
       genuine opaque ciphertext is preserved.
    4. Remaining item ids are stripped. With ``store: false`` the backend
       404s on ids it did not issue; the Go translation synthesizes
       ``rs_<hex>`` / ``msg_<hex>`` ids, so a provider switch after a Go
       compaction would fail on those ids. ``call_id`` (tool pairing) and
       ``encrypted_content`` (native reasoning/compaction payloads) stay;
       ``item_reference`` keeps its id.
    """
    input_value = payload.get("input")
    if not isinstance(input_value, list):
        return payload
    sanitized: list[Any] = []
    for item in input_value:
        if isinstance(item, dict) and item.get("type") in {"compaction", "context_compaction"}:
            encrypted = item.get("encrypted_content")
            summary = _decode_proxy_summary(encrypted)
            if (
                summary is None
                and item.get("type") == "compaction"
                and isinstance(encrypted, str)
                and encrypted
                and not is_opaque_encrypted_content(encrypted)
            ):
                # A plaintext summary from a non-native model is still useful
                # context; do not pass it through as ciphertext.
                summary = encrypted
            if summary is not None:
                sanitized.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": f"{PROXY_SUMMARY_MARKER}\n{summary}",
                            }
                        ],
                    }
                )
                continue
            if item.get("type") == "context_compaction":
                continue
            if not is_opaque_encrypted_content(encrypted):
                # A compaction item without a usable native ciphertext cannot
                # be hydrated by the backend.
                continue

        if not isinstance(item, dict):
            sanitized.append(item)
            continue

        updated = item

        if isinstance(updated.get("content"), list):
            content = normalize_encrypted_content_parts(updated["content"], keep_opaque=True)
            if content is not updated["content"]:
                updated = {**updated, "content": content}

        if isinstance(updated.get("output"), list):
            output = normalize_encrypted_content_parts(updated["output"], keep_opaque=True)
            if output is not updated["output"]:
                updated = {**updated, "output": output}

        if "encrypted_content" in updated:
            encrypted = updated.get("encrypted_content")
            if encrypted is not None and not is_opaque_encrypted_content(encrypted):
                # Never relay a plaintext value as an encrypted payload. For a
                # plain message with no other content, surface the value as
                # text so the model can still use it.
                updated = {key: value for key, value in updated.items() if key != "encrypted_content"}
                if (
                    updated.get("type") == "message"
                    and not updated.get("content")
                    and isinstance(encrypted, str)
                    and encrypted
                ):
                    updated["content"] = [{"type": "input_text", "text": encrypted}]

        if "id" in updated and updated.get("type") != "item_reference":
            updated = {key: value for key, value in updated.items() if key != "id"}

        sanitized.append(updated)
    return {**payload, "input": sanitized}


def _sanitize_native_payload(payload: Json) -> Json:
    """Prepare a native Responses payload without exposing invalid ciphertext.

    Codex's ``encrypted: true`` tool-schema markers are backend-reserved
    metadata and must remain verbatim on the native path; the backend rejects
    reserved collaboration functions whose schemas do not match. Marker
    removal applies only to routed OpenCode Go and Zen requests.
    """
    return _sanitize_input_items(payload)


def _require_https(base_url: str) -> None:
    """Refuse to relay the client's Authorization header to a plain-http backend."""
    scheme = urllib.parse.urlsplit(base_url).scheme.lower()
    if scheme != "https" and os.environ.get(NATIVE_INSECURE_ENV) != "1":
        raise ProxyError(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            f"native backend must use https (got {base_url!r}); "
            f"set {NATIVE_INSECURE_ENV}=1 only for local testing",
        )


def _relay_response_headers(handler: Any, headers: Any, *, streaming: bool) -> None:
    """Forward safe upstream response headers; owned and hop-by-hop ones are skipped."""
    skip = HOP_BY_HOP_HEADERS | {"content-type"}
    if streaming:
        skip |= {"content-length", "cache-control"}
    for name, value in headers.items():
        if name.lower() not in skip:
            handler.send_header(name, value)


def _relay_status(handler: Any, status: int, content_type: str, body: bytes, headers: Any = None) -> None:
    handler.send_response(status)
    if headers is not None:
        _relay_response_headers(handler, headers, streaming=False)
    handler.send_header("content-type", content_type)
    handler.send_header("content-length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()

def _relay_stream(
    response: Any,
    handler: Any,
    request_id: str,
    transform_line: Callable[[bytes], bytes] | None = None,
) -> str:
    """Relay upstream SSE lines with a keepalive comment thread.

    Returns the outcome: "done" when the upstream stream reached its terminal
    marker ([DONE] or response.completed), "aborted" when it ended without
    one (upstream error or truncation), "gone" when the client disconnected.
    The 200 head is already committed by the caller in every case, so the
    meter must record the outcome rather than a naive 200.
    """
    keepalive_stop = threading.Event()
    write_lock = threading.Lock()
    interval = keepalive_sec()
    client_alive = True

    def keepalive() -> None:
        nonlocal client_alive
        while not keepalive_stop.wait(interval):
            if not client_alive:
                return
            try:
                with write_lock:
                    handler.wfile.write(b": keepalive\n\n")
                    handler.wfile.flush()
            except (BrokenPipeError, OSError):
                client_alive = False
                return

    ka_thread = threading.Thread(target=keepalive, daemon=True)
    ka_thread.start()
    outcome = "aborted"
    try:
        with response as resp:
            for line in resp:
                if not client_alive:
                    outcome = "gone"
                    break
                if transform_line is not None:
                    line = transform_line(line)
                try:
                    with write_lock:
                        handler.wfile.write(line)
                        handler.wfile.flush()
                except (BrokenPipeError, OSError):
                    client_alive = False
                    outcome = "gone"
                    trace(
                        "client.disconnected",
                        request_id=request_id,
                        message="client closed connection during stream",
                    )
                    break
                if b"[DONE]" in line or b'"type":"response.completed"' in line:
                    outcome = "done"
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
        outcome = "aborted"
        trace(
            "upstream.stream_aborted",
            request_id=request_id,
            status=getattr(exc, "code", None) or getattr(exc, "reason", str(exc)),
        )
    finally:
        keepalive_stop.set()
    return outcome


def relay_native_request(
    handler: Any,
    payload: Json,
    config: ProxyConfig,
    request_id: str,
    *,
    path: str | None = None,
) -> None:
    """POST the payload to {base}{responses-path} and relay the response.

    The JSON payload is semantically unchanged except that input items are
    sanitized for the stateless backend: proxy ``kcr1:`` summaries become text
    messages and item ids are dropped (the backend 404s on ids it did not
    issue). Non-stream: upstream status, safe headers, and raw body. Stream:
    the SSE head is committed only after the backend answers 200, then every
    line is relayed unchanged. A non-200 upstream answer is relayed with its
    own status and body before any SSE is committed. The backend base URL must
    be https unless the local-testing escape hatch is set. A v1 compaction
    request (``path`` ending in ``/compact``) keeps that suffix on the native
    leg.
    """
    started = time.time()
    model = payload.get("model") or "unknown"
    payload = _sanitize_native_payload(payload)
    base_url = resolve_native_base_url()
    _require_https(base_url)
    responses_path = resolve_native_responses_path()
    if path is not None and path.rstrip("/").endswith("/compact"):
        responses_path = responses_path.rstrip("/") + "/compact"
    url = f"{base_url}{responses_path}"
    raw_payload = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = _forwarded_headers(handler)
    _dump_native_request(request_id, url, headers, payload, path)
    request = urllib.request.Request(
        url,
        data=raw_payload,
        headers=headers,
        method="POST",
    )
    trace(
        "native.start",
        request_id=request_id,
        url=url,
        bytes=len(raw_payload),
        stream=payload.get("stream") is True,
    )
    try:
        response = urllib.request.urlopen(request, timeout=config.timeout_sec)
    except urllib.error.HTTPError as exc:
        body = exc.read()
        content_type = (exc.headers.get("content-type") if exc.headers else None) or "application/json"
        trace(
            "native.upstream_error",
            request_id=request_id,
            status=exc.code,
            url=url,
            body=body[:512].decode("utf-8", "replace"),
        )
        _relay_status(handler, exc.code, content_type, body, exc.headers)
        record_usage_event(
            model=model, status=exc.code,
            duration_ms=int((time.time() - started) * 1000), provider=NATIVE_PROVIDER,
        )
        return
    except (urllib.error.URLError, TimeoutError) as exc:
        status = HTTPStatus.GATEWAY_TIMEOUT if isinstance(exc, TimeoutError) else HTTPStatus.BAD_GATEWAY
        record_usage_event(
            model=model, status=int(status),
            duration_ms=int((time.time() - started) * 1000), provider=NATIVE_PROVIDER,
        )
        if isinstance(exc, TimeoutError):
            raise ProxyError(HTTPStatus.GATEWAY_TIMEOUT, "native backend timeout") from exc
        raise ProxyError(HTTPStatus.BAD_GATEWAY, f"native backend network error: {getattr(exc, 'reason', exc)}") from exc

    elapsed_ms = int((time.time() - started) * 1000)
    if payload.get("stream") is True:
        handler.send_response(HTTPStatus.OK)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("cache-control", "no-cache")
        _relay_response_headers(handler, response.headers, streaming=True)
        handler.end_headers()
        outcome = _relay_stream(response, handler, request_id)
        if outcome == "aborted":
            trace("native.done", request_id=request_id, status=502, outcome=outcome, elapsed_ms=elapsed_ms)
            record_usage_event(
                model=model, status=502, duration_ms=elapsed_ms,
                stream_aborted=True, provider=NATIVE_PROVIDER,
            )
            return
        if outcome == "gone":
            trace("native.done", request_id=request_id, status=0, outcome=outcome, elapsed_ms=elapsed_ms)
            record_usage_event(
                model=model, status=0, duration_ms=elapsed_ms,
                stream_aborted=True, provider=NATIVE_PROVIDER,
            )
            return
        trace("native.done", request_id=request_id, status=200, outcome=outcome, elapsed_ms=elapsed_ms)
        record_usage_event(
            model=model, status=200, duration_ms=elapsed_ms, provider=NATIVE_PROVIDER,
        )
        return

    body = response.read()
    content_type = response.headers.get("content-type") or "application/json"
    _relay_status(handler, response.status, content_type, body, response.headers)
    trace("native.done", request_id=request_id, status=response.status, elapsed_ms=elapsed_ms)
    record_usage_event(
        model=model, status=response.status,
        duration_ms=elapsed_ms, provider=NATIVE_PROVIDER,
    )
