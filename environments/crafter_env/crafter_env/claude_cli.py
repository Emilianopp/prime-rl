"""Claude subscription transport for Crafter's judges: each call runs Claude Code headless.

Set env.judge.backend = "claude_cli" and env.judge.model to a Claude Code model alias or
id ("haiku", "sonnet", "claude-haiku-5-5"). No API key is used: the call runs
`claude -p` logged in with a Claude subscription's long-lived token from `claude
setup-token`, read from CLAUDE_CODE_OAUTH_TOKEN or the file CLAUDE_JUDGE_TOKEN_FILE
(default ~/.claude_judge_token). ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN /
ANTHROPIC_BASE_URL are removed from the child's environment so a stray key can never
take over. The child gets its own config dir (CLAUDE_JUDGE_CONFIG_DIR, default
~/.claude-judge) and an empty working dir, no tools, no saved session and no setting
sources, so nothing from the user's own Claude Code setup reaches the judge.

The subscription's usage limits apply (5-hour window and weekly cap); a call that hits
them fails like any other provider failure and the judge falls back. At most
CLAUDE_JUDGE_CONCURRENCY calls (default 4) run at once per process. Effort:
CLAUDE_JUDGE_EFFORT (default "medium"). Behind a SOCKS-only judge tunnel (trillium, rorqual) the child goes
through a local HTTP CONNECT forwarder (crafter_env.socks_connect), since Claude Code hangs on socks5h proxies.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import shutil
import tempfile
from typing import Any

import verifiers.v1 as vf
from pydantic import BaseModel, ValidationError
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.judge import JudgeResponse
from verifiers.v1.types import Usage

from crafter_env.socks_connect import child_proxy_env

SYSTEM = (
    "You grade logs of a game played by a language-model agent. Follow the grading "
    "instructions exactly and answer in the format they ask for."
)
_STRIP = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
          "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
_sem: asyncio.Semaphore | None = None
ACCOUNT: "contextvars.ContextVar[tuple[str, str] | None]" = contextvars.ContextVar("claude_cli_account", default=None)  # (token file, config dir)
_run_dir: str | None = None


class ClaudeCLIError(RuntimeError):
    """Sanitized failure of a headless Claude Code call, safe for judge logs."""


def _token() -> str:
    acct = ACCOUNT.get()
    token = None if acct else os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    if not token:
        path = os.path.expanduser(acct[0] if acct else os.environ.get("CLAUDE_JUDGE_TOKEN_FILE", "~/.claude_judge_token"))
        try:
            with open(path) as f:
                token = f.read()
        except OSError:
            raise ClaudeCLIError(f"no Claude subscription token: set CLAUDE_CODE_OAUTH_TOKEN or write {path}") from None
    return "".join(token.split())  # a pasted token can carry line breaks


def child_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _STRIP}
    env["CLAUDE_CODE_OAUTH_TOKEN"] = _token()
    acct = ACCOUNT.get()
    env["CLAUDE_CONFIG_DIR"] = os.path.expanduser(acct[1] if acct else os.environ.get("CLAUDE_JUDGE_CONFIG_DIR", "~/.claude-judge"))
    os.makedirs(env["CLAUDE_CONFIG_DIR"], mode=0o700, exist_ok=True)
    env.setdefault("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    return child_proxy_env(env)


def command(model: str, effort: str, system: str = SYSTEM) -> list[str]:
    exe = os.environ.get("CLAUDE_JUDGE_BIN") or shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")
    return [exe, "-p", "--model", model, "--effort", effort, "--tools", "", "--system-prompt", system,
            "--no-session-persistence", "--setting-sources", "", "--output-format", "json"]


def _prompt(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    parts = []
    for m in messages:
        wire = message_to_wire(m)
        content = wire.get("content")
        if isinstance(content, list):
            content = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
        parts.append(content if wire.get("role") == "user" else f"[{wire.get('role')}]\n{content}")
    return "\n\n".join(parts)


async def run_claude(prompt: str, model: str, *, effort: str | None = None, timeout: float = 900.0) -> dict[str, Any]:
    """One headless call; returns Claude Code's JSON result (raises ClaudeCLIError)."""
    global _sem, _run_dir
    if _sem is None:
        _sem = asyncio.Semaphore(int(os.environ.get("CLAUDE_JUDGE_CONCURRENCY", "4")))
    if _run_dir is None:
        _run_dir = tempfile.mkdtemp(prefix="claude-judge-")
    effort = effort or os.environ.get("CLAUDE_JUDGE_EFFORT", "medium")
    async with _sem:
        proc = await asyncio.create_subprocess_exec(
            *command(model, effort), cwd=_run_dir, env=child_env(), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise ClaudeCLIError(f"claude -p timed out after {timeout:.0f} s") from None
    try:
        data = json.loads(out)
    except ValueError:
        tail = (err or out).decode(errors="replace").strip().splitlines()[-1:] or ["no output"]
        raise ClaudeCLIError(f"claude -p exit {proc.returncode}: {tail[0][:200]}") from None
    if data.get("is_error") or data.get("subtype") not in (None, "success"):
        raise ClaudeCLIError(f"claude -p failed ({data.get('api_error_status') or data.get('subtype')}): "
                             f"{str(data.get('result'))[:200]}")
    return data


def _usage(data: dict[str, Any]) -> Usage:
    u = data.get("usage") or {}
    cached = int(u.get("cache_read_input_tokens") or 0)
    fresh = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
    return Usage(prompt_tokens=fresh, completion_tokens=int(u.get("output_tokens") or 0), cached_input_tokens=cached,
                 reasoning_tokens=int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0))


async def claude_cli_complete(
    config: vf.JudgeConfig,
    name: str,
    messages: Any,
    *,
    trace: Any = None,
    schema: type[BaseModel] | None = None,
    parse: Any = None,
    **sampling: Any,
) -> JudgeResponse:
    """The judge call through the subscription; mirrors capi_complete's contract (sampling is ignored)."""
    prompt = _prompt(messages)
    if schema is not None:
        prompt += ("\n\nReturn only a JSON object matching this schema, without Markdown:\n"
                   + json.dumps(schema.model_json_schema()))
    response = None
    try:
        data = await run_claude(prompt, config.model)
        text = data.get("result") or ""
        response = JudgeResponse(text=text, usage=_usage(data))
        if data.get("stop_reason") == "max_tokens":
            raise RuntimeError("judge output was truncated")
        if schema is not None:
            body = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                response.parsed = schema.model_validate_json(body)
            except ValidationError:
                raise ClaudeCLIError("Claude judge returned an invalid JSON verdict.") from None
        if parse is not None:
            response.parsed = parse(response)
        return response
    finally:
        if trace is not None and response is not None:
            trace.record_judge_call(name=name, request={"model": config.model, "messages": prompt}, response=response)
