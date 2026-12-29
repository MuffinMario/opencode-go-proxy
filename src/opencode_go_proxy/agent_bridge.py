"""Opt-in MCP stdio front end for isolated OpenCode Go/Zen workers."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import shutil
import signal
import sys
from typing import Any

from . import __version__, config_manager, routing
from .bridge_worker import BridgeError, Worker

Json = dict[str, Any]
PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = (
    "Use these tools only for explicitly delegated OpenCode Go or Zen tasks, not native GPT agents. "
    "Workers receive only the text you send, not your workspace or chat. Do not send secrets. "
    "Use wait_agent for progress and final replies, then close_agent when done."
)
FIELDS = {
    "model": {"type": "string", "description": "Exact catalog ID: opencode-go/<id> or zen/<id>."},
    "message": {"type": "string", "minLength": 1, "maxLength": 65536},
    "target": {"type": "string", "description": "Bridge agent ID returned by spawn_agent."},
    "timeout_ms": {"type": "integer", "minimum": 0, "maximum": 60000, "default": 20000},
}
SPEC = {
    "spawn_agent": (
        "Start a read-only, text-only routed worker. Returns an agent ID immediately.",
        ("model", "message"),
    ),
    "list_agents": ("List agents managed by this bridge process.", ()),
    "wait_agent": (
        "Wait for a final answer or return partial output on timeout. Use 0 to poll.",
        ("target", "timeout_ms"),
    ),
    "send_message": ("Steer an active turn. For idle agents use followup_task.", ("target", "message")),
    "followup_task": ("Start another turn on an idle agent, preserving history.", ("target", "message")),
    "interrupt_agent": ("Request cancellation of the current turn. Wait to confirm.", ("target",)),
    "resume_agent": ("Reload a parked worker without starting another turn.", ("target",)),
    "close_agent": ("Stop this worker and delete its temporary conversation history.", ("target",)),
}
TOOLS = [
    {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {key: FIELDS[key] for key in fields},
            "required": [key for key in fields if key != "timeout_ms"],
            "additionalProperties": False,
        },
    }
    for name, (description, fields) in SPEC.items()
]


def validate(name: str, args: Json) -> None:
    if not isinstance(name, str) or name not in SPEC or not isinstance(args, dict):
        raise BridgeError("Unknown tool or invalid arguments")
    fields = SPEC[name][1]
    if args.keys() - set(fields):
        raise BridgeError("Unexpected argument")
    for key in fields:
        value = args.get(key)
        if key == "timeout_ms":
            if key in args and (type(value) is not int or not 0 <= value <= 60000):
                raise BridgeError("timeout_ms must be an integer from 0 to 60000")
        elif not isinstance(value, str) or not value.strip() or len(value) > 65536:
            raise BridgeError(f"Invalid or missing {key}")
    if name == "spawn_agent":
        model = args["model"]
        if not model.startswith(("opencode-go/", "zen/")) or not routing.is_known_model_slug(model):
            raise BridgeError("Expected a known opencode-go/<id> or zen/<id> model")


class Bridge:
    def __init__(self, binary: str, url: str, max_agents: int, idle_seconds: int):
        self.binary, self.url = binary, url
        self.max_agents, self.idle_seconds = max_agents, idle_seconds
        self.agents: dict[str, Worker] = {}

    async def call(self, name: str, args: Json) -> Json:
        validate(name, args)
        if name == "list_agents":
            return {
                "agents": [
                    {"target": key, "model": w.model, "status": w.status, "loaded": w.loaded}
                    for key, w in self.agents.items()
                ]
            }
        if name == "spawn_agent":
            if len(self.agents) >= self.max_agents:
                raise BridgeError("Agent limit reached; close_agent first")
            target = secrets.token_hex(12)
            worker = Worker(self.binary, self.url, args["model"], self.idle_seconds)
            self.agents[target] = worker
            try:
                await worker.command(name, args["message"])
            except BaseException:
                await worker.close()
                self.agents.pop(target, None)
                raise
        else:
            target = args["target"]
            worker = self.agents.get(target)
            if not worker:
                raise BridgeError("Unknown bridge agent ID")
            if name == "close_agent":
                await worker.close()
                self.agents.pop(target, None)
            elif name == "wait_agent":
                if not worker.done.is_set() and (ms := args.get("timeout_ms", 20000)):
                    try:
                        await asyncio.wait_for(worker.done.wait(), ms / 1000)
                    except TimeoutError:
                        pass
                return {"target": target, "timed_out": not worker.done.is_set(), **worker.snapshot()}
            else:
                await worker.command(name, args.get("message", ""))
        return {"target": target, **worker.snapshot()}

    async def close(self) -> None:
        await asyncio.gather(*(worker.close() for worker in self.agents.values()))
        self.agents.clear()


def emit(request_id: Any, *, result: Json | None = None, error: Json | None = None) -> None:
    response = {"jsonrpc": "2.0", "id": request_id}
    response.update({"error": error} if error else {"result": result})
    print(json.dumps(response, separators=(",", ":")), flush=True)


async def respond(bridge: Bridge, request: Json) -> None:
    rid, method = request["id"], request["method"]
    params = request.get("params", {})
    if not isinstance(params, dict):
        emit(rid, error={"code": -32602, "message": "Invalid parameters"})
    elif method == "initialize":
        version = params.get("protocolVersion")
        emit(
            rid,
            result={
                "protocolVersion": version if version in PROTOCOLS else PROTOCOLS[0],
                "capabilities": {"tools": {}},
                "instructions": INSTRUCTIONS,
                "serverInfo": {"name": config_manager.BRIDGE_NAME, "version": __version__},
            },
        )
    elif method == "ping":
        emit(rid, result={})
    elif method == "tools/list":
        emit(rid, result={"tools": TOOLS})
    elif method == "tools/call":
        try:
            result = await bridge.call(params.get("name"), params.get("arguments", {}))
        except (BridgeError, OSError) as exc:
            text = str(exc) if isinstance(exc, BridgeError) else "Local worker I/O failure"
            emit(rid, result={"isError": True, "content": [{"type": "text", "text": text}]})
        else:
            emit(
                rid,
                result={
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "structuredContent": result,
                },
            )
    else:
        emit(rid, error={"code": -32601, "message": "Method not found"})


async def serve(bridge: Bridge) -> None:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=1024 * 1024)
    transport, _ = await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer
    )
    tasks: dict[Any, asyncio.Task] = {}
    current = asyncio.current_task()
    if os.name == "posix":
        loop.add_signal_handler(signal.SIGTERM, current.cancel)
    try:
        while line := await reader.readline():
            try:
                request = json.loads(line)
            except (ValueError, RecursionError):
                emit(None, error={"code": -32700, "message": "Parse error"})
                continue
            if (
                not isinstance(request, dict)
                or request.get("jsonrpc") != "2.0"
                or not isinstance(request.get("method"), str)
            ):
                emit(None, error={"code": -32600, "message": "Invalid request"})
                continue
            if "id" not in request:
                if request["method"] == "notifications/cancelled":
                    params = request.get("params")
                    key = params.get("requestId") if isinstance(params, dict) else None
                    if isinstance(key, (int, str)) and key in tasks:
                        tasks[key].cancel()
                continue
            rid = request["id"]
            if type(rid) not in (int, str) or rid in tasks:
                emit(None, error={"code": -32600, "message": "Invalid or duplicate ID"})
                continue
            if len(tasks) >= 64:
                emit(rid, error={"code": -32000, "message": "Too many concurrent requests"})
                continue
            task = asyncio.create_task(respond(bridge, request))
            tasks[rid] = task
            task.add_done_callback(lambda _, key=rid: tasks.pop(key, None))
            # Dispatch even when several requests and EOF arrive in one pipe read.
            await asyncio.sleep(0)
    finally:
        transport.close()
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        await bridge.close()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="opencode-go-proxy agent-bridge",
        description="Optional local MCP stdio bridge for text-only routed agents.",
    )
    parser.add_argument(
        "action", nargs="?", choices=["serve", "enable", "disable", "status"], default="serve"
    )
    parser.add_argument("--json", action="store_true", help="Print configuration status as JSON")
    parser.add_argument("--max-agents", type=int, default=4, help="Session limit, 1–16 (default: 4)")
    parser.add_argument(
        "--idle-seconds", type=int, default=300, help="Unload idle workers after this many seconds"
    )
    parser.add_argument(
        "--base-url", default=config_manager.managed_base_url(), help="Loopback proxy /v1 URL"
    )
    parser.add_argument("--codex-bin", help="Path to the Codex CLI")
    args = parser.parse_args(argv)
    try:
        if args.action in ("disable", "status"):
            report = config_manager.configure_bridge(args.action)
        else:
            url = args.base_url.rstrip("/")
            match = re.fullmatch(r"http://(?:127\.0\.0\.1|localhost|\[::1\]):([0-9]{1,5})/v1", url)
            if not match:
                raise BridgeError("Expected a loopback proxy URL such as http://127.0.0.1:8787/v1")
            if not 1 <= int(match.group(1)) <= 65535:
                raise BridgeError("Invalid port")
            if not 1 <= args.max_agents <= 16 or not 1 <= args.idle_seconds <= 86400:
                raise BridgeError("Expected 1–16 agents and 1–86400 idle seconds")
            binary = shutil.which(args.codex_bin or config_manager.codex_bin_path() or "codex")
            if not binary:
                raise BridgeError("Codex CLI not found; supply --codex-bin")
            binary = os.path.abspath(binary)
            if args.action == "serve":
                asyncio.run(serve(Bridge(binary, url, args.max_agents, args.idle_seconds)))
                return 0
            command = [
                "-I",
                "-m",
                "opencode_go_proxy",
                "agent-bridge",
                "serve",
                "--codex-bin",
                binary,
                "--base-url",
                url,
                "--max-agents",
                str(args.max_agents),
                "--idle-seconds",
                str(args.idle_seconds),
            ]
            report = config_manager.configure_bridge("enable", command=sys.executable, args=command)
        print(
            json.dumps(report)
            if args.json
            else f"agent-bridge: {'enabled' if report['managed'] else 'disabled'} ({report['path']})"
        )
        return 0
    except (OSError, BridgeError, ValueError, config_manager.ConfigError) as exc:
        print(f"agent-bridge: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 0
