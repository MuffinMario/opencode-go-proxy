"""One isolated Codex App Server per routed conversation, over private stdio."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

Json = dict[str, Any]
RPC_TIMEOUT = 20
MAX_REPLY = 64 * 1024


class BridgeError(Exception):
    """An error safe to report to the MCP client (no prompts or upstream dumps)."""


class Worker:
    def __init__(self, binary: str, url: str, model: str, idle_seconds: int):
        self.binary = binary
        self.model = model
        self.provider = model.split("/", 1)[0]
        self.idle_seconds = idle_seconds
        self.directory = tempfile.TemporaryDirectory(prefix="opencode-agent-")
        root = Path(self.directory.name)
        self.cwd = root / "work"
        self.cwd.mkdir()
        home = root / "codex"
        home.mkdir()
        # Do not inherit auth, plugins, project configuration or our own MCP registration.
        self.env = {"HOME": str(root), "CODEX_HOME": str(home), "PATH": os.defpath, "LANG": "C.UTF-8"}
        (home / "config.toml").write_text(
            f'''model_provider = "{self.provider}"
model = {json.dumps(model)}
sandbox_mode = "read-only"
approval_policy = "never"
web_search = "disabled"
[features]
shell_tool = false
unified_exec = false
view_image = false
computer_use = false
plugins = false
hooks = false
multi_agent = false
multi_agent_v2 = false
[model_providers.{self.provider}]
name = "{self.provider}"
base_url = {json.dumps(url)}
wire_api = "responses"
request_max_retries = 0
stream_max_retries = 0
''',
            encoding="utf-8",
        )
        self.process: asyncio.subprocess.Process | None = None
        self.reader: asyncio.Task | None = None
        self.timer: asyncio.TimerHandle | None = None
        self.lock = asyncio.Lock()
        self.ready = asyncio.Event()
        self.done = asyncio.Event()
        self.pending: asyncio.Future | None = None
        self.sequence = 0
        self.thread_id = None
        self.turn_id = None
        self.status = "starting"
        self.reply = ""
        self.truncated = False
        self.error = None

    @property
    def loaded(self) -> bool:
        return self.process is not None and self.process.returncode is None

    def snapshot(self) -> Json:
        return {
            "model": self.model,
            "status": self.status,
            "loaded": self.loaded,
            "reply": self.reply,
            "truncated": self.truncated,
            "error": self.error,
        }

    def _finish(self, status: str, error: str | None = None) -> None:
        self.status, self.error = status, error
        self.ready.set()
        self.done.set()
        self._arm_timer()

    def _arm_timer(self) -> None:
        if self.timer:
            self.timer.cancel()
        if self.process and self.done.is_set():
            self.timer = asyncio.get_running_loop().call_later(
                self.idle_seconds, lambda: asyncio.create_task(self._unload(self.timer))
            )

    async def _unload(self, timer: asyncio.TimerHandle | None) -> None:
        async with self.lock:
            if self.timer is timer and self.done.is_set():
                await self._stop()

    async def _stop(self) -> None:
        if self.timer:
            self.timer.cancel()
            self.timer = None
        proc = self.process
        if not proc:
            return
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 2)
        except TimeoutError:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
        if self.reader:
            await self.reader
            self.reader = None
        self.process = None

    async def close(self) -> None:
        async with self.lock:
            self._finish("closed")
            await self._stop()
            self.directory.cleanup()

    def _write(self, body: Json) -> None:
        if not self.loaded:
            raise BridgeError("Codex App Server is not running")
        self.process.stdin.write((json.dumps({"jsonrpc": "2.0", **body}) + "\n").encode())

    async def _rpc(self, method: str, **params: Any) -> Json:
        # Commands are serialized by lock; notifications continue during each RPC.
        self.sequence += 1
        self.pending = asyncio.get_running_loop().create_future()
        try:
            self._write({"id": self.sequence, "method": method, "params": params})
            response = await asyncio.wait_for(self.pending, RPC_TIMEOUT)
        except (TimeoutError, OSError) as exc:
            raise BridgeError(f"Codex App Server did not answer {method}") from exc
        finally:
            self.pending = None
        if not isinstance(response.get("result"), dict):
            raise BridgeError(f"Codex rejected {method}; check CLI version, proxy and agent state")
        return response["result"]

    async def _read(self, proc: asyncio.subprocess.Process) -> None:
        try:
            while line := await proc.stdout.readline():
                if proc.stdin.is_closing():
                    continue  # drain until EOF on intentional shutdown
                event = json.loads(line)
                if "id" in event:
                    if "method" in event:
                        # Never grant a server-initiated permission, tool or credential request.
                        self._write({"id": event["id"], "error": {"code": -32601, "message": "Unsupported"}})
                    elif self.pending and not self.pending.done() and event["id"] == self.sequence:
                        self.pending.set_result(event)
                else:
                    self._notify(event.get("method"), event.get("params", {}))
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            if proc.returncode is None:
                proc.kill()
        finally:
            if self.process is proc:
                reason = "Lost Codex App Server connection"
                if self.pending and not self.pending.done():
                    self.pending.set_exception(BridgeError(reason))
                if not self.done.is_set():
                    self._finish("failed", reason)

    def _notify(self, method: str, data: Json) -> None:
        if self.status != "running" or data.get("threadId") != self.thread_id:
            return
        turn = data.get("turn", {})
        turn_id = data.get("turnId") or turn.get("id")
        if not turn_id or (self.turn_id and self.turn_id != turn_id):
            return
        if method == "turn/started":
            self.turn_id = turn_id
            self.ready.set()
        elif method == "item/agentMessage/delta":
            text = self.reply + data["delta"]
            self.reply = text[:MAX_REPLY]
            self.truncated |= len(text) > MAX_REPLY
        elif method == "item/completed" and data["item"]["type"] == "agentMessage":
            text = data["item"]["text"]
            self.reply, self.truncated = text[:MAX_REPLY], len(text) > MAX_REPLY
        elif method == "turn/completed":
            status = turn["status"]
            if status in ("completed", "interrupted"):
                self._finish(status)
            else:
                self._finish("failed", "Turn failed; check the proxy, model and provider quota")

    async def _load(self) -> None:
        if self.loaded:
            return
        await self._stop()
        self.process = await asyncio.create_subprocess_exec(
            self.binary,
            "app-server",
            "--listen",
            "stdio://",
            cwd=self.cwd,
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=8 * 1024 * 1024,
        )
        self.reader = asyncio.create_task(self._read(self.process))
        await self._rpc("initialize", clientInfo={"name": "opencode_agent_bridge", "version": "1.0"})
        self._write({"method": "initialized", "params": {}})
        params = {
            "model": self.model,
            "modelProvider": self.provider,
            "cwd": str(self.cwd),
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "developerInstructions": "Respond using supplied text only. Do not use tools or delegate.",
        }
        if self.thread_id:
            result = await self._rpc("thread/resume", threadId=self.thread_id, excludeTurns=True, **params)
        else:
            result = await self._rpc("thread/start", **params)
        sandbox = result.get("sandbox", {})
        if (
            result.get("model") != self.model
            or result.get("modelProvider") != self.provider
            or result.get("approvalPolicy") != "never"
            or sandbox.get("type") != "readOnly"
            or sandbox.get("networkAccess")
            or not result.get("thread", {}).get("id")
            or (self.thread_id and result["thread"]["id"] != self.thread_id)
        ):
            raise BridgeError("Codex returned an unexpected model, thread or permission policy")
        self.thread_id = result["thread"]["id"]

    async def command(self, name: str, message: str = "") -> None:
        async with self.lock:
            if self.status == "closed":
                raise BridgeError("Agent closed")
            active = name in ("send_message", "interrupt_agent")
            if active != (self.status == "running"):
                raise BridgeError("Expected an active turn" if active else "Agent is busy; use send_message")
            content = [{"type": "text", "text": message, "text_elements": []}]
            try:
                # turn/start can return an ID before Codex accepts an interrupt or steer.
                if active and not self.ready.is_set():
                    try:
                        await asyncio.wait_for(self.ready.wait(), RPC_TIMEOUT)
                    except TimeoutError as exc:
                        raise BridgeError("Codex did not confirm turn startup") from exc
                    if self.done.is_set():
                        raise BridgeError("Turn already ended; use wait_agent to check the result")
                if name == "interrupt_agent":
                    await self._rpc("turn/interrupt", threadId=self.thread_id, turnId=self.turn_id)
                elif name == "send_message":
                    result = await self._rpc(
                        "turn/steer", threadId=self.thread_id, expectedTurnId=self.turn_id, input=content
                    )
                    if result.get("turnId") != self.turn_id:
                        raise BridgeError("Steer did not target the active turn")
                else:
                    await self._load()
                    if name == "resume_agent":
                        self._arm_timer()
                        return
                    self.ready.clear()
                    self.done.clear()
                    self.status, self.turn_id, self.error = "running", None, None
                    self.reply, self.truncated = "", False
                    result = await self._rpc("turn/start", threadId=self.thread_id, input=content)
                    turn_id = result["turn"]["id"]
                    if not turn_id or (self.turn_id and self.turn_id != turn_id):
                        raise BridgeError("Codex returned an unexpected turn ID")
                    self.turn_id = turn_id
            except asyncio.CancelledError:
                if not active:
                    await self._stop()
                    self._finish("failed", "Command cancelled")
                raise
            except (OSError, KeyError, TypeError, AttributeError, BridgeError) as exc:
                if not active or not self.loaded:
                    await self._stop()
                    self._finish(
                        "failed", str(exc) if isinstance(exc, BridgeError) else "Worker startup failed"
                    )
                if isinstance(exc, BridgeError):
                    raise
                raise BridgeError("Cannot start worker; check the configured Codex CLI") from exc
