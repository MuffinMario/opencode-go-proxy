"""Exercise the MCP and App Server transports without a network or Codex account."""

import asyncio
import json
import os
import subprocess
import sys
import tomllib

import pytest

from opencode_go_proxy import agent_bridge
from opencode_go_proxy import config_manager as config
from opencode_go_proxy.bridge_worker import BridgeError

MODEL = "opencode-go/deepseek-v4-flash"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    monkeypatch.setenv(config.CONFIG_PATH_ENV, str(path))
    monkeypatch.setenv("OPENCODE_GO_PROXY_CODEX_BIN", sys.executable)
    monkeypatch.setattr(config, "multi_agent_v2_supported", lambda: False)
    monkeypatch.setattr("opencode_go_proxy.native_models.capture_native_models", lambda: None)
    return path


def test_bridge_opt_in_registration(cfg, capsys):
    cfg.write_text('model = "native"\n\n[mcp_servers.other]\ncommand = "existing"\n')
    config.enable()
    original = cfg.read_text()
    assert config.BRIDGE_NAME not in original
    assert agent_bridge.main(["enable", "--idle-seconds", "40", "--max-agents", "2"]) == 0
    enabled = cfg.read_text()
    servers = tomllib.loads(enabled)["mcp_servers"]
    assert servers["other"]["command"] == "existing"
    table = servers[config.BRIDGE_NAME]
    assert table["command"] == sys.executable
    assert table["args"][:5] == ["-I", "-m", "opencode_go_proxy", "agent-bridge", "serve"]
    assert table["args"][-4:] == ["--max-agents", "2", "--idle-seconds", "40"]
    assert table["default_tools_approval_mode"] == "prompt"
    assert cfg.stat().st_mode & 0o777 == 0o600
    assert original in [s.read_text() for s in cfg.parent.glob("config.toml.bak-*")]
    assert agent_bridge.main(["enable", "--idle-seconds", "40", "--max-agents", "2"]) == 0
    assert cfg.read_text() == enabled
    capsys.readouterr()
    assert agent_bridge.main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["managed"]
    assert agent_bridge.main(["disable"]) == 0
    assert cfg.read_text() == original
    assert not config.configure_bridge("disable")["changed"]


def test_bridge_first_and_full_disable(cfg):
    assert agent_bridge.main(["enable"]) == 0
    config.enable()
    assert not config.enable()["changed"]
    assert config.BRIDGE_NAME in tomllib.loads(cfg.read_text())["mcp_servers"]
    assert config.disable()["file_removed"]
    assert not cfg.exists()
    assert not config.configure_bridge("status")["managed"]


@pytest.mark.parametrize(
    "bad",
    [
        '[mcp_servers."opencode_agent_bridge"]\ncommand = "other"\n',
        config.BRIDGE_MARKERS[0] + "\n",
        config.BRIDGE_MARKERS[1] + "\n",
    ],
)
def test_refuse_collisions(cfg, bad):
    cfg.write_text(bad)
    assert agent_bridge.main(["enable"]) == 1
    assert cfg.read_text() == bad


@pytest.mark.parametrize(
    "url", ["http://example.org:8787/v1", "http://127.0.0.1:80000/v1", "http://127.0.0.1:1234@evil:8787/v1"]
)
def test_refuse_remote(cfg, url):
    assert agent_bridge.main(["enable", "--base-url", url]) == 1
    assert not cfg.exists()


@pytest.mark.parametrize(
    "args",
    [
        {"model": "gpt-6-luna"},
        {"model": "opencode-go/unknown"},
        {"model": MODEL, "cwd": "/home"},
        {"model": MODEL, "sandbox": "full"},
    ],
)
def test_validate_spawn(args):
    with pytest.raises(BridgeError):
        agent_bridge.validate("spawn_agent", {"message": "ok", **args})


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-inherit")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "do-not-inherit")
    script = tmp_path / "codex"
    script.write_text(
        f"#!{sys.executable}\n"
        + r"""
import json, os, sys, tomllib
from pathlib import Path
assert sys.argv[1:] == ['app-server', '--listen', 'stdio://']
assert not any(k in os.environ for k in ('OPENAI_API_KEY', 'OPENCODE_GO_API_KEY'))
home = Path(os.environ['CODEX_HOME'])
config = tomllib.loads((home / 'config.toml').read_text())
assert config['sandbox_mode'] == 'read-only' and config['approval_policy'] == 'never'
assert not config['features']['shell_tool'] and 'mcp_servers' not in config
assert config['model_providers'][config['model_provider']]['base_url'] == 'http://127.0.0.1:8787/v1'
assert not list(Path.cwd().iterdir())
state = home / 'state'
def send(**body):
    print(json.dumps({'jsonrpc':'2.0', **body}), flush=True)
def notify(method, **params):
    send(method=method, params={'threadId':'t','turnId':turn,**params})
def finish(text):
    notify('item/completed',item={'type':'agentMessage','text':text})
    notify('turn/completed',turn={'id':turn,'status':'completed'})
for line in sys.stdin:
    request = json.loads(line)
    method = request['method']; p = request['params']
    def respond(**result): send(id=request['id'],result=result)
    if method == 'initialize': respond()
    elif method == 'initialized': continue
    elif method in ('thread/start','thread/resume'):
        assert p['modelProvider'] == config['model_provider'] and p['model'] == config['model']
        assert p['approvalPolicy']=='never' and p['sandbox']=='read-only'
        if method == 'thread/resume': assert state.exists() and p['threadId']=='t'
        respond(thread={'id':'t'},model=p['model'],modelProvider=p['modelProvider'],
                sandbox={'type':'readOnly','networkAccess':False},approvalPolicy='never')
    elif method == 'turn/start':
        text = p['input'][0]['text']; assert p['threadId']=='t'
        turn = str(request['id'])
        if text == 'delayed-start':
            import select
            respond(turn={'id':turn})
            # The real CLI rejects interrupts submitted before turn/started.
            assert not select.select([sys.stdin], [], [], 0.1)[0]
            notify('turn/started',turn={'id':turn})
            continue
        notify('turn/started',turn={'id':turn})
        if text == 'exit': sys.exit(1)
        if text == 'reject':
            send(id=request['id'],error={'code':-1,'message':'sensitive raw data'}); continue
        if text == 'hang':
            notify('item/agentMessage/delta',delta='partial')
        elif text == 'recall': finish(state.read_text())
        else:
            state.write_text(text); finish(text)
        # Intentionally deliver notifications before the RPC response.
        respond(turn={'id':turn})
    elif method == 'turn/steer':
        assert p['expectedTurnId'] == turn
        notify('item/agentMessage/delta',turnId='wrong-turn',delta='unrelated')
        finish(p['input'][0]['text']); respond(turnId=turn)
    elif method == 'turn/interrupt':
        assert p['turnId']==turn
        notify('turn/completed',turn={'id':turn,'status':'interrupted'}); respond()
    else: raise AssertionError(method)
"""
    )
    script.chmod(0o700)
    return str(script)


def test_lifecycle_and_isolation(fake_codex, monkeypatch):
    monkeypatch.setattr(agent_bridge.routing, "zen_model_ids", lambda: {"fixture"})

    async def exercise():
        bridge = agent_bridge.Bridge(fake_codex, config.DEFAULT_BASE_URL, 2, 300)
        call = bridge.call

        async def spawn(text, model=MODEL):
            return await call("spawn_agent", {"model": model, "message": text})

        try:
            first, second = await asyncio.gather(spawn("hang"), spawn("other", "zen/fixture"))
            one = {"target": first["target"]}
            two = {"target": second["target"]}
            assert first["status"] == "running" and second["reply"] == "other"
            assert len((await call("list_agents", {}))["agents"]) == 2
            with pytest.raises(BridgeError, match="limit"):
                await spawn("extra")
            with pytest.raises(BridgeError, match="busy"):
                await call("followup_task", {**one, "message": "x"})
            with pytest.raises(BridgeError, match="active"):
                await call("send_message", {**two, "message": "x"})
            partial = await call("wait_agent", {**one, "timeout_ms": 5})
            assert partial["timed_out"] and partial["reply"] == "partial"
            waiter = asyncio.create_task(call("wait_agent", one))
            await call("send_message", {**one, "message": "steered"})
            answer = await waiter
            assert not answer["timed_out"] and answer["reply"] == "steered"
            assert (await call("wait_agent", two))["reply"] == "other"
            worker = bridge.agents[two["target"]]
            await worker._unload(worker.timer)
            assert worker.process is None
            assert (await call("resume_agent", two))["loaded"]
            assert (await call("followup_task", {**two, "message": "recall"}))["reply"] == "other"
            await call("followup_task", {**two, "message": "hang"})
            assert (await call("interrupt_agent", two))["status"] == "interrupted"
            await call("close_agent", two)
            assert not worker.cwd.exists()
            with pytest.raises(BridgeError, match="Unknown"):
                await call("resume_agent", two)
        finally:
            await bridge.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("command", ["interrupt_agent", "send_message"])
def test_immediate_command_waits_for_turn_started(fake_codex, command):
    async def exercise():
        bridge = agent_bridge.Bridge(fake_codex, config.DEFAULT_BASE_URL, 1, 300)
        try:
            worker = await bridge.call("spawn_agent", {"model": MODEL, "message": "initial"})
            target = {"target": worker["target"]}
            await bridge.call("followup_task", {**target, "message": "delayed-start"})
            if command == "interrupt_agent":
                assert (await bridge.call(command, target))["status"] == "interrupted"
            else:
                assert (await bridge.call(command, {**target, "message": "updated"}))["reply"] == "updated"
        finally:
            await bridge.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("message", ["exit", "reject"])
def test_failed_spawn_releases_slot(fake_codex, message):
    async def exercise():
        bridge = agent_bridge.Bridge(fake_codex, config.DEFAULT_BASE_URL, 1, 300)
        with pytest.raises(BridgeError) as err:
            await bridge.call("spawn_agent", {"model": MODEL, "message": message})
        assert "sensitive raw data" not in str(err.value)
        assert not bridge.agents

    asyncio.run(exercise())


def test_mcp_pipe(fake_codex, tmp_path):
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    with subprocess.Popen(
        [sys.executable, "-m", "opencode_go_proxy", "agent-bridge", "--codex-bin", fake_codex],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    ) as proc:

        def send(i, method="tools/call", **params):
            print(
                json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}),
                file=proc.stdin,
                flush=True,
            )

        def read():
            return json.loads(proc.stdout.readline())

        send(1, "initialize", protocolVersion="2025-06-18")
        assert read()["result"]["protocolVersion"] == "2025-06-18"
        print('{"jsonrpc":"2.0","method":"notifications/initialized"}', file=proc.stdin, flush=True)
        send(2, "tools/list")
        assert len(read()["result"]["tools"]) == 8
        send(3, name="wait_agent", arguments={"target": "anything", "timeout_ms": False})
        assert read()["result"]["isError"]
        send(4, name="spawn_agent", arguments={"model": MODEL, "message": "hang"})
        target = read()["result"]["structuredContent"]["target"]
        send(5, name="wait_agent", arguments={"target": target, "timeout_ms": 3000})
        send(6, name="interrupt_agent", arguments={"target": target})
        responses = [read(), read()]
        assert {r["id"] for r in responses} == {5, 6}
        assert all(r["result"]["structuredContent"]["status"] == "interrupted" for r in responses)
        proc.stdin.close()
        assert proc.wait(timeout=6) == 0
    assert not list(tmp_path.glob("opencode-agent-*"))
