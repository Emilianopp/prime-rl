"""Main judge -> fallback judge (claude_cli -> codex_cli) with the backends faked (no binaries, no quota)."""

import asyncio

import pytest
from verifiers.v1.judge import JudgeResponse

from crafter_env import judge as J
from crafter_env.capi import CrafterJudgeConfig


@pytest.fixture
def calls(monkeypatch):
    log, mode = [], {"claude": "ok"}

    async def claude(config, name, messages, **kw):
        log.append(("claude", config.model))
        if mode["claude"] == "limit":
            raise RuntimeError("claude -p failed (429): usage limit reached")
        if mode["claude"] == "bad":
            raise RuntimeError("Claude judge returned an invalid JSON verdict.")
        return JudgeResponse(text="claude")

    async def codex(config, name, messages, **kw):
        log.append(("codex", config.model))
        return JudgeResponse(text="codex")

    monkeypatch.setattr(J, "claude_cli_complete", claude)
    monkeypatch.setattr(J, "codex_cli_complete", codex)
    monkeypatch.setattr(J, "_down_until", {})
    return log, mode


def _judge(**kw):
    return J.CrafterJudge(CrafterJudgeConfig(backend="claude_cli", model="haiku", **kw))


def _run(judge):
    async def go():
        r = await judge.complete("grade")
        return r.text, J.JUDGE_BACKEND_USED.get()
    return asyncio.run(go())


def test_no_fallback_uses_main(calls):
    log, _ = calls
    assert _run(_judge()) == ("claude", "claude_cli:haiku")
    assert log == [("claude", "haiku")]


def test_limit_switches_for_the_cooldown(calls, monkeypatch):
    log, mode = calls
    j = _judge(fallback_backend="codex_cli", fallback_model="gpt-6-luna", fallback_cooldown_s=60)
    mode["claude"] = "limit"
    assert _run(j) == ("codex", "codex_cli:gpt-6-luna")
    mode["claude"] = "ok"  # back, but still inside the cooldown: the main judge is not tried
    assert _run(j) == ("codex", "codex_cli:gpt-6-luna")
    assert log == [("claude", "haiku"), ("codex", "gpt-6-luna"), ("codex", "gpt-6-luna")]
    t = J.time.time() + 61
    monkeypatch.setattr(J.time, "time", lambda: t)
    assert _run(j) == ("claude", "claude_cli:haiku")


def test_other_failure_falls_back_once(calls):
    log, mode = calls
    j = _judge(fallback_backend="codex_cli", fallback_model="gpt-6-luna")
    mode["claude"] = "bad"
    assert _run(j)[1] == "codex_cli:gpt-6-luna"
    mode["claude"] = "ok"
    assert _run(j)[1] == "claude_cli:haiku"  # no cooldown after a non-limit failure
