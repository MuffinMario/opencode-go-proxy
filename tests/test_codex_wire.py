"""Codex encrypted-content compatibility helpers."""

import base64

from opencode_go_proxy.codex_wire import (
    is_opaque_encrypted_content,
    normalize_encrypted_content_parts,
    strip_encrypted_schema_markers,
    strip_tool_encryption_markers,
)


def opaque_token(ciphertext: bytes = b"x" * 16) -> str:
    """Build a Fernet-shaped token without needing a valid HMAC."""
    raw = (
        b"\x80"
        + (1798531141).to_bytes(8, "big")
        + b"\x00" * 16
        + ciphertext
        + b"\x11" * 32
    )
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def test_detects_opaque_tokens_but_not_plaintext() -> None:
    assert is_opaque_encrypted_content(opaque_token())
    assert not is_opaque_encrypted_content("Inspect the parser.")
    assert not is_opaque_encrypted_content("kcr1:c3VtbWFyeQ==")
    assert not is_opaque_encrypted_content(base64.urlsafe_b64encode(b"x" * 100).decode())


def test_normalizes_plaintext_parts_and_keeps_or_replaces_opaque_parts() -> None:
    opaque = opaque_token()
    content = [
        {"type": "input_text", "text": "Payload:"},
        {"type": "encrypted_content", "encrypted_content": "Verify the parser."},
        {"type": "encrypted_content", "encrypted_content": opaque},
    ]

    external = normalize_encrypted_content_parts(
        content, keep_opaque=False, opaque_placeholder="unavailable"
    )
    assert external == [
        {"type": "input_text", "text": "Payload:"},
        {"type": "input_text", "text": "Verify the parser."},
        {"type": "input_text", "text": "unavailable"},
    ]
    assert content[1]["type"] == "encrypted_content"
    assert content[2]["encrypted_content"] == opaque

    native = normalize_encrypted_content_parts(content, keep_opaque=True)
    assert native[1] == {"type": "input_text", "text": "Verify the parser."}
    assert native[2] == {"type": "encrypted_content", "encrypted_content": opaque}
    assert content[1]["type"] == "encrypted_content"


def test_strips_encrypted_schema_markers_without_touching_property_names() -> None:
    parameters = {
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "Task text", "encrypted": True},
            "encrypted": {"type": "boolean"},
            "nested": {
                "type": "array",
                "items": {"type": "object", "properties": {"value": {"type": "string", "encrypted": True}}},
            },
        },
    }
    stripped = strip_encrypted_schema_markers(parameters)
    assert stripped is not parameters
    assert "encrypted" not in stripped["properties"]["message"]
    assert stripped["properties"]["encrypted"] == {"type": "boolean"}
    assert "encrypted" not in stripped["properties"]["nested"]["items"]["properties"]["value"]
    assert parameters["properties"]["message"]["encrypted"] is True


def test_strips_markers_from_namespace_and_chat_wrapped_tools() -> None:
    tools = [
        {
            "type": "namespace",
            "name": "collaboration",
            "tools": [
                {
                    "type": "function",
                    "name": "spawn_agent",
                    "parameters": {
                        "type": "object",
                        "properties": {"message": {"type": "string", "encrypted": True}},
                    },
                }
            ],
        },
        {
            "type": "function",
            "function": {
                "name": "send_message",
                "parameters": {
                    "type": "object",
                    "properties": {"message": {"type": "string", "encrypted": True}},
                },
            },
        },
    ]
    stripped = strip_tool_encryption_markers(tools)
    assert "encrypted" not in stripped[0]["tools"][0]["parameters"]["properties"]["message"]
    assert "encrypted" not in stripped[1]["function"]["parameters"]["properties"]["message"]
    assert tools[0]["tools"][0]["parameters"]["properties"]["message"]["encrypted"] is True
