"""ChatGPT-plan transport for Crafter's judges: each call runs the Codex CLI headless (`codex exec`).

Set env.judge.backend = "codex_cli" and env.judge.model to a Codex model (e.g. "gpt-6-luna"). No API key is
used: the call runs with the ChatGPT login saved in CODEX_JUDGE_HOME (default ~/.codex, written by `codex
login`); OPENAI_API_KEY / CODEX_API_KEY / OPENAI_BASE_URL are removed from the child's environment. The child
ignores the user's config and rules (--ignore-user-config --ignore-rules), keeps no session (--ephemeral),
runs read-only in an empty working dir with Codex's agent tools turned off and the judge's own short
instructions in place of Codex's base prompt.

The plan's usage limits apply (5-hour window and weekly cap; a plan without credits stops at the limit); a
call that fails raises and the judge falls back. At most CODEX_JUDGE_CONCURRENCY calls (default 4) run at once
per process. Effort: CODEX_JUDGE_EFFORT (default "medium"). Binary: CODEX_JUDGE_BIN or `codex` on PATH.
Behind a SOCKS-only judge tunnel the child goes through crafter_env.socks_connect like claude_cli.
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
from verifiers.v1.judge import JudgeResponse
from verifiers.v1.types import Usage

from crafter_env.claude_cli import _prompt
from crafter_env.socks_connect import child_proxy_env

INSTRUCTIONS = (
    "You grade logs of a game played by a language-model agent. Follow the grading instructions exactly and "
    "answer in the format they ask for.\n"
)
DISABLE = ("apps browser_use browser_use_external computer_use goals image_generation multi_agent plugins "
           "shell_tool skill_search sleep_tool tool_suggest unified_exec view_image hooks remote_plugin "
           "collaboration_modes").split()
_STRIP = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")
_sem: asyncio.Semaphore | None = None
_run_dir: str | None = None


class CodexCLIError(RuntimeError):
    """Sanitized failure of a headless Codex call, safe for judge logs."""


EFFORT: contextvars.ContextVar[str | None] = contextvars.ContextVar("codex_judge_effort", default=None)
"""Reasoning effort of the calls made in this context (a writer call that should think longer than the grading);
None: CODEX_JUDGE_EFFORT."""


def child_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _STRIP}
    home = os.path.expanduser(os.environ.get("CODEX_JUDGE_HOME", "~/.codex"))
    if not os.path.exists(os.path.join(home, "auth.json")):
        raise CodexCLIError(f"no Codex ChatGPT login in {home} (run `codex login` with CODEX_HOME={home})")
    env["CODEX_HOME"] = home
    return child_proxy_env(env)


def command(model: str, effort: str, run_dir: str) -> list[str]:
    home_bin = os.path.expanduser("~/.local/bin/codex")
    exe = os.environ.get("CODEX_JUDGE_BIN") or shutil.which("codex") or (home_bin if os.path.exists(home_bin) else "codex")
    cmd = [exe, "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
           "-s", "read-only", "-C", run_dir, "-m", model, "-c", f"model_reasoning_effort={effort}",
           "-c", f"model_instructions_file={os.path.join(run_dir, 'instructions.md')}", "--json"]
    for feature in DISABLE:
        cmd += ["--disable", feature]
    return cmd + ["-"]


def parse_events(out: bytes) -> tuple[str | None, dict[str, Any] | None, list[str]]:
    """The last agent message, the turn's usage and any error events from `codex exec --json` output."""
    text, usage, errors = None, None, []
    for line in out.decode(errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        kind = ev.get("type")
        if kind == "item.completed" and (ev.get("item") or {}).get("type") == "agent_message":
            text = ev["item"].get("text")
        elif kind == "turn.completed":
            usage = ev.get("usage")
        elif kind in ("error", "turn.failed"):
            errors.append(str(ev.get("message") or ev.get("error") or ev)[:200])
    return text, usage, errors


async def run_codex(prompt: str, model: str, *, effort: str | None = None, timeout: float = 900.0):
    global _sem, _run_dir
    if _sem is None:
        _sem = asyncio.Semaphore(int(os.environ.get("CODEX_JUDGE_CONCURRENCY", "4")))
    if _run_dir is None:
        _run_dir = tempfile.mkdtemp(prefix="codex-judge-")
        with open(os.path.join(_run_dir, "instructions.md"), "w") as f:
            f.write(INSTRUCTIONS)
    effort = effort or EFFORT.get() or os.environ.get("CODEX_JUDGE_EFFORT", "medium")
    async with _sem:
        proc = await asyncio.create_subprocess_exec(
            *command(model, effort, _run_dir), cwd=_run_dir, env=child_env(), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(prompt.encode()), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise CodexCLIError(f"codex exec timed out after {timeout:.0f} s") from None
    text, usage, errors = parse_events(out)
    if text is None:
        tail = errors[-1:] or (err or b"").decode(errors="replace").strip().splitlines()[-1:] or ["no output"]
        raise CodexCLIError(f"codex exec exit {proc.returncode}: {tail[0][:200]}")
    return text, usage or {}


def _usage(u: dict[str, Any]) -> Usage:
    cached = int(u.get("cached_input_tokens") or 0)
    return Usage(prompt_tokens=max(int(u.get("input_tokens") or 0) - cached, 0),
                 completion_tokens=int(u.get("output_tokens") or 0), cached_input_tokens=cached,
                 reasoning_tokens=int(u.get("reasoning_output_tokens") or 0))


async def codex_cli_complete(
    config: vf.JudgeConfig,
    name: str,
    messages: Any,
    *,
    trace: Any = None,
    schema: type[BaseModel] | None = None,
    parse: Any = None,
    **sampling: Any,
) -> JudgeResponse:
    """The judge call through the ChatGPT plan; mirrors capi_complete's contract (sampling is ignored)."""
    prompt = _prompt(messages)
    if schema is not None:
        prompt += ("\n\nReturn only a JSON object matching this schema, without Markdown:\n"
                   + json.dumps(schema.model_json_schema()))
    response = None
    try:
        text, usage = await run_codex(prompt, config.model)
        response = JudgeResponse(text=text, usage=_usage(usage))
        if schema is not None:
            body = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                response.parsed = schema.model_validate_json(body)
            except ValidationError:
                raise CodexCLIError("Codex judge returned an invalid JSON verdict.") from None
        if parse is not None:
            response.parsed = parse(response)
        return response
    finally:
        if trace is not None and response is not None:
            trace.record_judge_call(name=name, request={"model": config.model, "messages": prompt}, response=response)
