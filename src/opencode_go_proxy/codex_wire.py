"""Compatibility helpers for Codex Responses wire annotations and payloads.

Current Codex builds mark sensitive function parameters with a non-standard
JSON Schema ``"encrypted": true`` annotation.  The native ChatGPT backend
replaces those parameter values with opaque Fernet tokens and relies on its
own backend to decrypt them during request hydration.  Routed providers
cannot decrypt those tokens, so the proxy has to:

* remove the annotation before sending tool schemas to a model provider;
* keep genuine ciphertext opaque (never show it to a model as plain text);
* promote plaintext values that Codex still stores in ``encrypted_content``
  parts (produced by a routed model) into ordinary text parts so the native
  backend does not reject them as malformed ciphertext.
"""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any

Json = dict[str, Any]

AGENT_PAYLOAD_UNAVAILABLE = (
    "[Encrypted subagent payload unavailable: this model provider cannot decrypt "
    "content emitted by the OpenAI backend. Ask the parent agent to resend the task "
    "in plaintext.]"
)

_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]+={0,2}$")
_FERNET_PREFIX = "gAAAAA"
_FERNET_MIN_BYTES = 73  # version(1) + timestamp(8) + IV(16) + one block(16) + HMAC(32)


def is_opaque_encrypted_content(value: Any) -> bool:
    """Return True for an opaque Fernet/encrypted-content token.

    Codex 0.179 emits urlsafe-base64 Fernet tokens.  The proxy never has the
    backend key, so anything that has this wire shape must stay opaque.  A
    short plaintext string (the shape produced by a Go/Zen model) is not an
    encrypted token and is safe to replay as text.
    """
    if not isinstance(value, str):
        return False
    text = value.strip()
    if len(text) < 64 or not _BASE64URL_RE.fullmatch(text):
        return False
    try:
        raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        return False
    if len(raw) < _FERNET_MIN_BYTES:
        return False
    if raw[0] == 0x80 and (len(raw) - 57) % 16 == 0:
        return True
    # Forward-compatible fallback for a future Fernet version while retaining
    # the unmistakable token prefix and minimum decoded size.
    return text.startswith(_FERNET_PREFIX) and len(raw) >= 64


def normalize_encrypted_content_parts(
    content: Any,
    *,
    keep_opaque: bool,
    opaque_placeholder: str | None = None,
) -> Any:
    """Normalize ``encrypted_content`` parts inside a Responses content list.

    ``keep_opaque=True`` is used on the native relay: genuine ciphertext stays
    untouched so the ChatGPT backend can hydrate it, while plaintext values
    (from a routed model) become ordinary ``input_text`` parts.

    ``keep_opaque=False`` is used on third-party routes: opaque values cannot
    be decrypted, so they are dropped or replaced with a human-readable
    placeholder; plaintext values are promoted to ``input_text``.

    The input list is never mutated.
    """
    if not isinstance(content, list):
        return content

    changed = False
    normalized: list[Any] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "encrypted_content":
            normalized.append(part)
            continue

        value = part.get("encrypted_content")
        if isinstance(value, str) and is_opaque_encrypted_content(value):
            if keep_opaque:
                normalized.append(part)
            else:
                changed = True
                if opaque_placeholder is not None:
                    normalized.append({"type": "input_text", "text": opaque_placeholder})
            continue

        changed = True
        if isinstance(value, str) and value:
            promoted = {key: item for key, item in part.items() if key != "encrypted_content"}
            promoted["type"] = "input_text"
            promoted["text"] = value
            normalized.append(promoted)
        # Empty/non-string values carry no usable text.

    return normalized if changed else content


def _strip_schema_markers(value: Any) -> Any:
    """Recursively remove ``"encrypted": true`` annotations from a schema."""
    if isinstance(value, list):
        changed = False
        result: list[Any] = []
        for item in value:
            normalized = _strip_schema_markers(item)
            if normalized is not item:
                changed = True
            result.append(normalized)
        return result if changed else value
    if isinstance(value, dict):
        changed = False
        result: Json = {}
        for key, item in value.items():
            if key == "encrypted" and item is True:
                changed = True
                continue
            normalized = _strip_schema_markers(item)
            if normalized is not item:
                changed = True
            result[key] = normalized
        return result if changed else value
    return value


def strip_encrypted_schema_markers(parameters: Any) -> Any:
    """Remove Codex's ``encrypted: true`` parameter marker from one schema."""
    return _strip_schema_markers(parameters)


def _strip_tool_tree(tool: Any) -> Any:
    if not isinstance(tool, dict):
        return tool
    changed = False
    result: Json = {}
    for key, value in tool.items():
        if key in {"parameters", "inputSchema"}:
            normalized = strip_encrypted_schema_markers(value)
        elif key == "tools" and isinstance(value, list):
            normalized = strip_tool_encryption_markers(value)
        elif key == "function" and isinstance(value, dict):
            normalized = _strip_tool_tree(value)
        else:
            normalized = value
        if normalized is not value:
            changed = True
        result[key] = normalized
    return result if changed else tool


def strip_tool_encryption_markers(tools: Any) -> Any:
    """Strip encrypted-parameter markers from Responses or Chat tool lists.

    Handles Codex namespace tools, flat Responses function/custom tools, and
    Chat Completions-style ``{"function": {...}}`` wrappers without mutating
    the caller's objects.
    """
    if not isinstance(tools, list):
        return tools
    changed = False
    result: list[Any] = []
    for tool in tools:
        normalized = _strip_tool_tree(tool)
        if normalized is not tool:
            changed = True
        result.append(normalized)
    return result if changed else tools
