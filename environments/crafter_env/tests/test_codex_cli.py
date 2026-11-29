"""crafter_env.codex_cli with a fake `codex` binary, and the CONNECT->SOCKS forwarder against a fake SOCKS server."""

import asyncio
import json
import socket
import stat
import struct
import subprocess
import sys
import time

import pytest
from pydantic import BaseModel

from crafter_env import codex_cli, socks_connect
from crafter_env.capi import CrafterJudgeConfig

FAKE = """#!/usr/bin/env python3
import json, os, sys
prompt = sys.stdin.read()
seen = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_HOME", "HTTPS_PROXY")}
open(os.environ["FAKE_LOG"], "w").write(json.dumps({"argv": sys.argv[1:], "env": seen, "prompt": prompt}))
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "limit":
    print(json.dumps({"type": "turn.failed", "error": {"message": "usage limit reached"}})); sys.exit(1)
print(json.dumps({"type": "thread.started", "thread_id": "t"}))
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": '{"score": 0.25}' if mode == "ok" else "nope"}}))
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 30, "output_tokens": 9, "reasoning_output_tokens": 4}}))
"""


class Verdict(BaseModel):
    score: float


@pytest.fixture
def fake(tmp_path, monkeypatch):
    exe = tmp_path / "codex"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    home = tmp_path / "codexhome"
    home.mkdir()
    (home / "auth.json").write_text("{}")
    log = tmp_path / "log.json"
    monkeypatch.setenv("CODEX_JUDGE_BIN", str(exe))
    monkeypatch.setenv("CODEX_JUDGE_HOME", str(home))
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setenv("CODEX_API_KEY", "must-not-leak")
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.setattr(codex_cli, "_sem", None)
    return log, home


def _call():
    cfg = CrafterJudgeConfig(backend="codex_cli", model="gpt-6-luna")
    return asyncio.run(codex_cli.codex_cli_complete(cfg, "judge", "grade this", schema=Verdict))


def test_ok_strips_keys_and_parses(fake):
    log, home = fake
    r = _call()
    assert r.parsed.score == 0.25
    assert (r.usage.prompt_tokens, r.usage.cached_input_tokens, r.usage.completion_tokens, r.usage.reasoning_tokens) == (70, 30, 9, 4)
    seen = json.loads(log.read_text())
    assert seen["env"]["OPENAI_API_KEY"] is None and seen["env"]["CODEX_API_KEY"] is None
    assert seen["env"]["CODEX_HOME"] == str(home)
    argv = seen["argv"]
    assert argv[0] == "exec" and "--ephemeral" in argv and "--ignore-user-config" in argv and argv[-1] == "-"
    assert argv[argv.index("-m") + 1] == "gpt-6-luna" and seen["prompt"].startswith("grade this")


@pytest.mark.parametrize("mode", ["limit", "bad"])
def test_failures_raise(fake, monkeypatch, mode):
    monkeypatch.setenv("FAKE_MODE", mode)
    with pytest.raises(codex_cli.CodexCLIError):
        _call()


def test_no_login(fake):
    _, home = fake
    (home / "auth.json").unlink()
    with pytest.raises(codex_cli.CodexCLIError, match="no Codex ChatGPT login"):
        _call()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_connect_forwarder_through_fake_socks(tmp_path):
    """CONNECT host:port through the forwarder reaches an echo server via a minimal SOCKS5 server."""
    echo_port, socks_port, fwd_port = _free_port(), _free_port(), _free_port()
    server = tmp_path / "servers.py"
    server.write_text(f"""
import asyncio, struct
async def echo(r, w):
    while d := await r.read(1024):
        w.write(d); await w.drain()
async def socks(r, w):
    await r.readexactly(3); w.write(b"\\x05\\x00"); await w.drain()
    head = await r.readexactly(4); n = (await r.readexactly(1))[0]; host = (await r.readexactly(n)).decode()
    port = struct.unpack(">H", await r.readexactly(2))[0]
    assert host == "echo.test", host
    er, ew = await asyncio.open_connection("127.0.0.1", {echo_port})
    w.write(b"\\x05\\x00\\x00\\x01" + bytes(4) + b"\\x00\\x00"); await w.drain()
    async def pipe(a, b):
        while d := await a.read(1024):
            b.write(d); await b.drain()
    await asyncio.gather(pipe(r, ew), pipe(er, w))
async def main():
    await asyncio.start_server(echo, "127.0.0.1", {echo_port})
    await asyncio.start_server(socks, "127.0.0.1", {socks_port})
    await asyncio.sleep(30)
asyncio.run(main())
""")
    procs = [subprocess.Popen([sys.executable, str(server)]),
             subprocess.Popen([sys.executable, "-m", "crafter_env.socks_connect", str(fwd_port), str(socks_port)])]
    try:
        for _ in range(600):
            try:
                socket.create_connection(("127.0.0.1", fwd_port), timeout=0.2).close()
                socket.create_connection(("127.0.0.1", socks_port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        with socket.create_connection(("127.0.0.1", fwd_port), timeout=5) as c:
            c.sendall(b"CONNECT echo.test:443 HTTP/1.1\r\nHost: echo.test:443\r\n\r\n")
            assert c.recv(1024).startswith(b"HTTP/1.1 200")
            c.sendall(b"ping")
            assert c.recv(1024) == b"ping"
    finally:
        for p in procs:
            p.kill()


def test_child_proxy_env_rewrites_socks(monkeypatch):
    monkeypatch.setattr(socks_connect, "_proxy_url", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "socks5h://127.0.0.1:1080")
    env = socks_connect.child_proxy_env({"HTTPS_PROXY": "socks5h://127.0.0.1:1080", "ALL_PROXY": "socks5h://x"})
    assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://127.0.0.1:1" and "ALL_PROXY" not in env
    monkeypatch.delenv("HTTPS_PROXY")
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.setattr(socks_connect, "_proxy_url", None)
    assert socks_connect.child_proxy_env({"A": "1"}) == {"A": "1"}
