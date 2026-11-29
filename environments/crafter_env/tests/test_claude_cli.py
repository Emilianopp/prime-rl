"""crafter_env.claude_cli with a fake `claude` binary (no network, no subscription quota)."""

import asyncio
import json
import os
import stat

import pytest
from pydantic import BaseModel

from crafter_env import claude_cli
from crafter_env.capi import CrafterJudgeConfig

FAKE = """#!/usr/bin/env python3
import json, os, sys
prompt = sys.stdin.read()
seen = {k: os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")}
open(os.environ["FAKE_LOG"], "w").write(json.dumps({"argv": sys.argv[1:], "env": seen, "prompt": prompt}))
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "crash":
    sys.stderr.write("boom\\n"); sys.exit(3)
result = {"ok": '```json\\n{"score": 0.5}\\n```', "bad": "not json"}.get(mode, "")
print(json.dumps({"type": "result", "subtype": "success", "is_error": mode == "limit", "result": result or "usage limit reached",
                  "api_error_status": 429 if mode == "limit" else None, "stop_reason": "end_turn",
                  "usage": {"input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 7,
                            "output_tokens": 9, "output_tokens_details": {"thinking_tokens": 4}}}))
"""


class Verdict(BaseModel):
    score: float


@pytest.fixture
def fake(tmp_path, monkeypatch):
    exe = tmp_path / "claude"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "log.json"
    monkeypatch.setenv("CLAUDE_JUDGE_BIN", str(exe))
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("CLAUDE_JUDGE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-abc\ndef")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "must-not-leak")
    monkeypatch.setattr(claude_cli, "_sem", None)
    return log


def _call(schema=Verdict):
    cfg = CrafterJudgeConfig(backend="claude_cli", model="haiku")
    return asyncio.run(claude_cli.claude_cli_complete(cfg, "judge", "grade this", schema=schema))


def test_ok_strips_api_keys_and_parses(fake):
    r = _call()
    assert r.parsed.score == 0.5
    assert (r.usage.prompt_tokens, r.usage.cached_input_tokens, r.usage.completion_tokens, r.usage.reasoning_tokens) == (102, 7, 9, 4)
    seen = json.loads(fake.read_text())
    assert seen["env"] == {"ANTHROPIC_API_KEY": None, "ANTHROPIC_AUTH_TOKEN": None, "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-abcdef"}
    argv = seen["argv"]
    assert argv[:3] == ["-p", "--model", "haiku"] and argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv and seen["prompt"].startswith("grade this")


@pytest.mark.parametrize("mode", ["limit", "crash", "bad"])
def test_failures_raise(fake, monkeypatch, mode):
    monkeypatch.setenv("FAKE_MODE", mode)
    with pytest.raises(claude_cli.ClaudeCLIError):
        _call()


def test_missing_token(fake, monkeypatch, tmp_path):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN")
    monkeypatch.setenv("CLAUDE_JUDGE_TOKEN_FILE", str(tmp_path / "none"))
    with pytest.raises(claude_cli.ClaudeCLIError, match="no Claude subscription token"):
        _call()
