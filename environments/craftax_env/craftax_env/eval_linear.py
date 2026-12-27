"""Linear and sequential multi-try Craftax evaluator (no PUCT tree search).

Evaluates a frozen policy served by an OpenAI-compatible SGLang server (`--base-url`) using the
exact `CraftaxEnv.play_segment()` + `CraftaxEnv.finalize()` loop as training, with:
  - Single-try linear episodes (`--attempts 1`): chains 40-turn segments linearly (`PLAN+STATE` notes
    carried across segments) until death (`--on-death end`) or `--max-segments`.
  - Sequential multi-try (`--attempts 4` or `8`): runs `k` independent attempts from spawn on the
    SAME world seed with NO game-state cloning across attempts — only the world's shared
    `WORLD MEMORY` board (`<state_dir>/world_brief/<seed>.json`) persists across attempts when
    `--world-brief 1`.
  - Zero-judge autonomous board mode (`--world-board-judge 0`, default) or board-judge-only mode
    (`--world-board-judge 1 --judge-backend claude_cli --judge-model haiku`).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import math
import os
import sys
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import httpx

from craftax_env import brief, glyph, strategy
from craftax_env.taskset import CraftaxConfig, CraftaxEnv, CraftaxEnvConfig, CraftaxTaskset, child_task
from crafter_env.capi import CrafterJudgeConfig


@dataclasses.dataclass(frozen=True)
class _Sampling:
    max_tokens: int

    def model_copy(self, *, update: dict[str, Any]) -> "_Sampling":
        return dataclasses.replace(self, **update)


@dataclasses.dataclass(frozen=True)
class _Ctx:
    sampling: _Sampling


class _EvalTrace:
    """Minimal vf.Trace-compatible record for CraftaxEnv.play_segment() and finalize()."""

    def __init__(self, trace_id: str) -> None:
        self.id = trace_id
        self.rewards: dict[str, float] = {}
        self.weights: dict[str, float] = {}
        self.metrics: dict[str, float] = {}
        self.info: dict[str, Any] = {}
        self.num_total_tokens: int = 0
        self.num_input_tokens: int = 0
        self.ok: bool = True

    def record_reward(self, name: str, value: float, weight: float = 1.0) -> None:
        self.rewards[name] = float(value)
        self.weights[name] = float(weight)

    def record_metrics(self, metrics: dict[str, float]) -> None:
        self.metrics.update({k: float(v) for k, v in metrics.items()})

    @property
    def reward(self) -> float:
        return sum(v * self.weights[k] for k, v in self.rewards.items())


class OpenAIChatPlayer:
    """Async chat player backed by an OpenAI-compatible SGLang server with sliding-window turn eviction."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        window_turns: int = 20,
        enable_thinking: bool = False,
        timeout_s: float = 180.0,
        max_retries: int = 4,
    ) -> None:
        self.client = client
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.window_turns = window_turns
        self.enable_thinking = enable_thinking
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def interaction(self, task: Any, **_kwargs: Any):
        player = self

        @asynccontextmanager
        async def run():
            trace_id = str(((task.data.info or {}).get("node") or {}).get("id") or f"s{task.data.info['seed']}")
            trace = _EvalTrace(trace_id)
            session = SimpleNamespace(ctx=_Ctx(sampling=_Sampling(max_tokens=player.max_tokens)))
            history: list[tuple[str, str]] = []  # (user, assistant) pairs for sliding-window eviction
            system_msg = {"role": "system", "content": task.data.system_prompt}

            class _Interaction:
                def __init__(self) -> None:
                    self.trace = trace
                    self._run = SimpleNamespace(_session=session)

                async def turn(self, message: str) -> Any:
                    kept = history[-player.window_turns:] if player.window_turns > 0 else history
                    messages = [system_msg]
                    for u, a in kept:
                        messages.append({"role": "user", "content": u})
                        messages.append({"role": "assistant", "content": a})
                    messages.append({"role": "user", "content": message})

                    cap = int(session.ctx.sampling.max_tokens)
                    payload: dict[str, Any] = {
                        "model": player.model,
                        "messages": messages,
                        "temperature": player.temperature,
                        "max_tokens": cap,
                        "chat_template_kwargs": {"enable_thinking": player.enable_thinking},
                    }
                    last_err: Exception | None = None
                    for attempt in range(player.max_retries):
                        try:
                            resp = await player.client.post(player.url, json=payload, timeout=player.timeout_s)
                            if resp.status_code == 200:
                                data = resp.json()
                                choice = (data.get("choices") or [{}])[0]
                                msg = choice.get("message") or {}
                                reply = msg.get("content") or ""
                                usage = data.get("usage") or {}
                                # Track cumulative logical tokens (approx) for segment_tokens budget
                                p_tok = int(usage.get("prompt_tokens") or 0)
                                c_tok = int(usage.get("completion_tokens") or 0)
                                if not history:
                                    trace.num_input_tokens = p_tok
                                    trace.num_total_tokens = p_tok + c_tok
                                else:
                                    trace.num_total_tokens += max(1, len(message) // 4) + c_tok
                                history.append((message, reply))
                                return SimpleNamespace(last_reply=reply, terminated=False)
                            if resp.status_code in (400, 422):
                                return SimpleNamespace(last_reply="", terminated=True)
                            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                        except Exception as exc:
                            last_err = exc
                        await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))
                    trace.ok = False
                    print(f"[eval_linear] turn failed for {trace_id}: {last_err}", file=sys.stderr, flush=True)
                    return SimpleNamespace(last_reply="", terminated=True)

            yield _Interaction()

        return run()


def build_env(args: argparse.Namespace, out_dir: str) -> CraftaxEnv:
    state_dir = os.path.join(out_dir, "states")
    os.makedirs(state_dir, exist_ok=True)
    ep_log = os.path.join(out_dir, "episodes.jsonl")

    judge_cfg = None
    if args.world_brief and args.world_board_judge:
        jkw: dict[str, Any] = {
            "backend": args.judge_backend,
            "model": args.judge_model,
            "claude_effort": args.judge_effort,
            "claude_concurrency": args.judge_concurrency,
        }
        if args.judge_backend == "openai":
            jkw["base_url"] = "https://generativelanguage.googleapis.com/v1beta/openai/"
            jkw["api_key_var"] = "GEMINI_API_KEY"
        if args.judge_token_file:
            jkw["claude_token_file"] = args.judge_token_file
        if args.judge_config_dir:
            jkw["claude_config_dir"] = args.judge_config_dir
        if args.judge_bin:
            jkw["claude_bin"] = args.judge_bin
        if args.judge_fallback_backend:
            jkw["fallback_backend"] = args.judge_fallback_backend
            jkw["fallback_model"] = args.judge_fallback_model or args.judge_model
        if args.judge_fallback2_backend:
            jkw["fallback2_backend"] = args.judge_fallback2_backend
            jkw["fallback2_model"] = args.judge_fallback2_model or args.judge_model
        judge_cfg = CrafterJudgeConfig(**jkw)

    taskset_cfg = CraftaxConfig(
        id="craftax-env",
        split="train",
        seed=args.seed_start,
        num_examples=args.num_worlds,
        max_output_tokens=args.max_tokens,
        respawn=(args.on_death == "respawn"),
        action_example=True,
        max_actions_per_turn=4,
        visible_list=True,
        vitals_rule=True,
        enable_reasoning=True,
    )
    env_cfg = CraftaxEnvConfig(
        taskset=taskset_cfg,
        state_dir=state_dir,
        episode_log=ep_log,
        max_episode_steps=0,
        on_death=args.on_death,
        death_inventory="drop_all",
        reward="achievements",
        segment_turns=args.segment_turns,
        segment_tokens=args.segment_tokens,
        segment_tokens_play=True,
        summary_max_tokens=16384,
        tree_depth=0,
        judge_group_size=1,
        code_facts=True,
        code_rules=True,
        open_goals=True,
        action_feedback=True,
        dark_info=True,
        vitals_info=True,
        torch_feedback=True,
        torch_feedback_none=True,
        torch_retry=True,
        water_feedback=True,
        notes_findings=False,
        notes_state=True,
        plan_places=True,
        plan_no_default_direction=True,
        plan_next=True,
        plan_brief=bool(args.world_brief),
        notes_judge="code",
        missing_notes_penalty=1.0,
        state_weight=1.0,
        state_any_floor=True,
        death_weight=0.25,
        forfeit_penalty=1.0,
        valid_action_bonus=0.25,
        valid_action_bonus_effective=True,
        valid_action_bonus_useful_share=True,
        adherence_weight=0.0,
        adherence_mode="code",
        trajectory_weight=0.0,
        world_brief=bool(args.world_brief),
        world_brief_mode="board" if args.world_brief else "brief",
        world_board_min_score=2,
        world_board_max_landmarks=args.max_landmarks,
        world_board_max_lessons=args.max_lessons,
        world_board_judge=bool(args.world_board_judge),
        world_board_code_ml=bool(getattr(args, "world_board_code_ml", 0)),
        world_board_freeze_lessons=bool(getattr(args, "freeze_lessons", 0)) or bool(getattr(args, "strategy_reflect", 0)),
        strategy_reflect=bool(getattr(args, "strategy_reflect", 0)),
        strategy_scope=str(getattr(args, "strategy_scope", "world")),
        memory_writer="policy" if args.world_brief else "judge",
        write_weight=0.5 if args.world_brief else 0.0,
        write_penalty=0.25,
        write_repeat_penalty=0.10,
        judge=judge_cfg,
        judge_write_effort=args.judge_effort,
    )
    env = CraftaxEnv.__new__(CraftaxEnv)
    env.config = env_cfg
    return env


async def run_world(
    env: CraftaxEnv,
    base_task: Any,
    player: Any,
    args: argparse.Namespace,
    sem: asyncio.Semaphore,
    attempts_log: str,
) -> list[dict[str, Any]]:
    seed = int(base_task.data.info["seed"])
    rows: list[dict[str, Any]] = []
    async with sem:
        for attempt in range(1, args.attempts + 1):
            t0 = time.monotonic()
            parent_id: str | None = None
            state_path: str | None = None
            state_sha: str | None = None
            summary: str | None = None
            best_ach = 0
            best_score = 0.0
            max_floor = 0
            total_turns = 0
            total_deaths = 0
            ended_by = "max_segments"
            segs_done = 0
            unlocked: set[str] = set()
            attempt_digest_items: list[dict[str, Any]] = []

            for seg in range(1, args.max_segments + 1):
                node = {
                    "id": f"s{seed}-a{attempt}-d{seg}",
                    "parent": parent_id,
                    "depth": seg - 1,
                    "branch": 0,
                    "state_path": state_path,
                    "state_sha256": state_sha,
                    "summary": summary,
                }
                seg_task = child_task(base_task, node)
                out = await env.play_segment(seg_task, player)
                trace = out["trace"]
                await env.finalize(seg_task, SimpleNamespace(traces=[trace]))
                info = trace.info.get("craftax") or {}
                segs_done = seg
                achs = list(info.get("achievements") or [])
                unlocked.update(achs)
                best_ach = max(best_ach, len(achs))
                best_score = max(best_score, float(trace.metrics.get("achievement_score", 0.0)))
                max_floor = max(max_floor, int(info.get("max_floor", 0)))
                total_turns += int(info.get("turns", 0))
                total_deaths += len(info.get("deaths") or [])
                ended_by = str(info.get("ended_by") or "")
                if getattr(args, "strategy_reflect", 0):
                    attempt_digest_items.append(strategy.branch_digest_item(
                        node_id=str(info.get("node_id") or node["id"]),
                        start_floor=int(info.get("start_floor") or 0),
                        end_floor=int(info.get("floor") or 0),
                        max_floor=int(info.get("max_floor") or 0),
                        achievements_before=info.get("achievements_before") or [],
                        achievements_after=achs,
                        kills=int((info.get("depth_parts") or {}).get("kills") or 0),
                        died=bool(info.get("deaths")) or (ended_by == "died"),
                        turns_lost_total=int(info.get("turns_lost_total") or 0),
                        turns_lost=info.get("turns_lost") or {},
                        events=info.get("events") or [],
                        record_before=str(info.get("record_before") or ""),
                        record_end=str(info.get("record") or ""),
                    ))
                if not info.get("continues"):
                    break
                parent_id = info.get("node_id")
                state_path = info.get("state_path")
                state_sha = info.get("state_sha256")
                summary = info.get("summary")

            # Attempt-end zero-judge Strategy Guide Reflection (matches training Style A format 1:1)
            strat_rules_n = 0
            if getattr(args, "strategy_reflect", 0) and attempt_digest_items and not getattr(args, "freeze_strategy", 0):
                s_scope = str(getattr(args, "strategy_scope", "world"))
                s_store = strategy.open_strategy(env.config.state_dir, seed, scope=s_scope)
                cur_s = strategy.strategy_of(await asyncio.to_thread(s_store.read))
                a_digest = strategy.build_attempt_digest(attempt_digest_items)
                reflect_floor = int(attempt_digest_items[-1].get("max_floor", 0))
                r_prompt = strategy.strategy_reflect_prompt(cur_s, a_digest, floor=reflect_floor)
                try:
                    resp = await player.client.post(
                        player.url,
                        json={
                            "model": player.model,
                            "messages": [{"role": "user", "content": r_prompt}],
                            "temperature": 0.3,
                            "max_tokens": 200,
                            "chat_template_kwargs": {"enable_thinking": player.enable_thinking},
                        },
                        timeout=player.timeout_s,
                    )
                    if resp.status_code == 200:
                        raw_r = (((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                        parsed_r = strategy.parse_strategy_reply(raw_r, floor=reflect_floor)
                        ok_r, _, _ = strategy.code_only_strategy_check(parsed_r, cur_s, floor=reflect_floor)
                        if ok_r:
                            _, cur_s = await asyncio.to_thread(
                                strategy.apply_strategy_tip,
                                s_store,
                                category=str(parsed_r["category"]),
                                tip=str(parsed_r["tip"]),
                                node=f"s{seed}-a{attempt}",
                                floor=reflect_floor,
                            )
                except Exception as exc:
                    print(f"[eval_linear] strategy reflect failed for s{seed}-a{attempt}: {exc}", file=sys.stderr, flush=True)
                strat_rules_n = sum(len(v) for v in cur_s.values())
            elif getattr(args, "strategy_reflect", 0):
                s_store = strategy.open_strategy(env.config.state_dir, seed, scope=str(getattr(args, "strategy_scope", "world")))
                cur_s = strategy.strategy_of(await asyncio.to_thread(s_store.read))
                strat_rules_n = sum(len(v) for v in cur_s.values())

            board_doc = brief.open_briefs(env.config.state_dir, seed).read() if args.world_brief else {}
            board = brief.board_of(board_doc) if args.world_brief else {"landmarks": [], "lessons": [], "milestone": ""}
            row = {
                "seed": seed,
                "attempt": attempt,
                "segments": segs_done,
                "turns": total_turns,
                "deaths": total_deaths,
                "achievements": best_ach,
                "achievement_names": sorted(unlocked),
                "achievement_score": best_score,
                "max_floor": max_floor,
                "ended_by": ended_by,
                "elapsed_s": round(time.monotonic() - t0, 1),
                "board_version": int(board_doc.get("version", 0)) if args.world_brief else 0,
                "board_landmarks": len(board["landmarks"]),
                "board_lessons": len(board["lessons"]),
                **({"strategy_rules": strat_rules_n} if getattr(args, "strategy_reflect", 0) else {}),
            }
            rows.append(row)
            with open(attempts_log, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"[seed={seed} att={attempt}/{args.attempts}] segs={segs_done} ach={best_ach} "
                f"maxF={max_floor} deaths={total_deaths} end={ended_by} board=v{row['board_version']} "
                f"({row['board_landmarks']}L/{row['board_lessons']}S) {row['elapsed_s']}s",
                flush=True,
            )
    return rows


def summarize(all_rows: list[dict[str, Any]], attempts: int) -> dict[str, Any]:
    all_names = glyph.achievement_names()

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        n = len(sub)
        ach_counts = [r["achievements"] for r in sub]
        floors = [r["max_floor"] for r in sub]
        # Craftax geometric mean across all achievements (with +1% smoothing per Craftax convention)
        rates = [100.0 * sum(1 for r in sub if name in r["achievement_names"]) / n for name in all_names]
        geom = math.exp(sum(math.log(1.0 + p) for p in rates) / len(rates)) - 1.0
        return {
            "n": n,
            "mean_achievements": round(sum(ach_counts) / n, 3),
            "max_achievements": max(ach_counts),
            "mean_score": round(sum(r["achievement_score"] for r in sub) / n, 3),
            "craftax_geom_pct": round(geom, 3),
            "mean_max_floor": round(sum(floors) / n, 3),
            "floor_reach_pct": {
                f"F{f}": round(100.0 * sum(1 for x in floors if x >= f) / n, 1)
                for f in (1, 2, 3, 4)
            },
        }

    by_attempt = {str(a): _agg([r for r in all_rows if r["attempt"] == a]) for a in range(1, attempts + 1)}
    # Best-over-attempts per world
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_seed.setdefault(r["seed"], []).append(r)
    best_per_world = []
    for seed, srows in sorted(by_seed.items()):
        union_names = sorted({n for r in srows for n in r["achievement_names"]})
        best_per_world.append({
            "seed": seed,
            "achievements": max(r["achievements"] for r in srows),
            "achievement_score": max(r["achievement_score"] for r in srows),
            "achievement_names": union_names,
            "max_floor": max(r["max_floor"] for r in srows),
        })
    return {
        "by_attempt": by_attempt,
        "best_of_attempts": _agg(best_per_world),
    }


def seed_oracle_lessons(state_dir: str, seeds: list[int], lessons: list[str]) -> int:
    """Pre-seed every world's board with oracle `lessons` before attempt 1 (no-op if the board file already exists)."""
    seeded = [str(x).strip() for x in lessons if str(x).strip()]
    count = 0
    for seed in seeds:
        bf = brief.open_briefs(state_dir, int(seed))
        if not os.path.exists(bf.path):
            board = {"milestone": "", "landmarks": [], "lessons": list(seeded)}
            text = brief.render_board(board)

            def _init(doc: dict[str, Any], b: dict[str, Any] = board, t: str = text) -> tuple[bool, list[dict[str, Any]]]:
                doc.update(version=1, board=b, text=t, at=time.time())
                return True, [{"event": "seed_oracle", "lessons": len(b["lessons"]), "text": t}]

            bf.update(_init)
            count += 1
    return count


async def main_async(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    env = build_env(args, args.out_dir)
    tasks = list(CraftaxTaskset(env.config.taskset).load())
    if args.world_brief and getattr(args, "seed_lessons_file", ""):
        with open(args.seed_lessons_file) as f:
            seeded = json.load(f)
        n_seeded = seed_oracle_lessons(env.config.state_dir, [int(t.data.info["seed"]) for t in tasks], seeded)
        print(f"[eval_linear] pre-seeded {len(seeded)} oracle lessons for {n_seeded}/{len(tasks)} worlds from {args.seed_lessons_file}", flush=True)
    if getattr(args, "strategy_reflect", 0) and getattr(args, "seed_strategy_file", ""):
        with open(args.seed_strategy_file) as f:
            seeded_s = strategy.strategy_of(json.load(f))
        s_scope = str(getattr(args, "strategy_scope", "world"))
        targets = [int(tasks[0].data.info["seed"])] if s_scope == "global" else [int(t.data.info["seed"]) for t in tasks]
        seed_limits = strategy.StrategyLimits(
            max_general=max(6, len(seeded_s.get("GENERAL") or [])),
            max_per_floor=max(8, max((len(seeded_s.get(fk) or []) for fk in strategy.FLOOR_BUCKETS), default=8)),
        )
        for sd in targets:
            st = strategy.open_strategy(env.config.state_dir, sd, scope=s_scope)
            for bk, items in seeded_s.items():
                for tip in items:
                    strategy.apply_strategy_tip(st, category=bk, tip=tip, limits=seed_limits, node="seed_strategy")
        print(f"[eval_linear] pre-seeded strategy ({sum(len(v) for v in seeded_s.values())} rules, scope={s_scope}) from {args.seed_strategy_file}", flush=True)
    attempts_log = os.path.join(args.out_dir, "attempts.jsonl")
    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=max(64, args.concurrency * 2), max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        player = OpenAIChatPlayer(
            client,
            base_url=args.base_url,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            window_turns=args.window_turns,
        )
        per_world = await asyncio.gather(*(
            run_world(env, t, player, args, sem, attempts_log)
            for t in tasks
        ))
    all_rows = [r for sub in per_world for r in sub]
    summary = {
        "config": vars(args),
        **summarize(all_rows, args.attempts),
    }
    summary_path = os.path.join(args.out_dir, "linear_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== LINEAR EVAL SUMMARY ===")
    print(json.dumps(summary["by_attempt"], indent=2))
    print("BEST OVER ATTEMPTS:", json.dumps(summary["best_of_attempts"]))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Linear & sequential multi-try Craftax evaluator (no PUCT).")
    p.add_argument("--base-url", required=True, help="OpenAI-compatible SGLang URL, e.g. http://localhost:20000/v1")
    p.add_argument("--model", required=True, help="Served model path/name")
    p.add_argument("--out-dir", required=True, help="Output directory for logs, states, boards, summary")
    p.add_argument("--seed-start", type=int, default=10000, help="First world seed (10000=fresh, 42=train)")
    p.add_argument("--num-worlds", type=int, default=32, help="Number of worlds to evaluate")
    p.add_argument("--attempts", type=int, default=4, help="Sequential attempts per world from spawn")
    p.add_argument("--max-segments", type=int, default=10, help="Max 40-turn segments per attempt")
    p.add_argument("--on-death", choices=("end", "respawn"), default="end", help="end=single-life; respawn=continuous")
    p.add_argument("--world-brief", type=int, choices=(0, 1), default=1, help="1=WORLD MEMORY board, 0=notes only")
    p.add_argument("--world-board-judge", type=int, choices=(0, 1), default=0, help="0=code-only board, 1=LLM judge")
    p.add_argument("--world-board-code-ml", type=int, choices=(0, 1), default=0, help="1=code writes MILESTONE+LANDMARKS, policy writes LESSONS")
    p.add_argument("--freeze-lessons", type=int, choices=(0, 1), default=0, help="1=skip policy lesson writes and keep LESSONS frozen (with code-ml or oracle seed)")
    p.add_argument("--seed-lessons-file", default="", help="JSON list of oracle lesson strings pre-seeded on every world board before attempt 1")
    p.add_argument("--strategy-reflect", type=int, choices=(0, 1), default=0, help="1=Coordinated Contrastive Reflection (attempt-end Style A Strategy Guide)")
    p.add_argument("--strategy-scope", choices=("world", "global"), default="world", help="Strategy Guide scope: per-world or shared global")
    p.add_argument("--freeze-strategy", type=int, choices=(0, 1), default=0, help="1=freeze pre-seeded Strategy Guide during eval (transfer ceiling test)")
    p.add_argument("--seed-strategy-file", default="", help="JSON strategy file (e.g. trained global.json) to pre-seed before attempt 1")
    p.add_argument("--max-landmarks", type=int, default=16)
    p.add_argument("--max-lessons", type=int, default=12)
    p.add_argument("--segment-turns", type=int, default=40)
    p.add_argument("--segment-tokens", type=int, default=52000)
    p.add_argument("--window-turns", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--judge-backend", default="claude_cli")
    p.add_argument("--judge-model", default="haiku")
    p.add_argument("--judge-effort", default="medium")
    p.add_argument("--judge-concurrency", type=int, default=4)
    p.add_argument("--judge-token-file", default="")
    p.add_argument("--judge-config-dir", default="")
    p.add_argument("--judge-bin", default="")
    p.add_argument("--judge-fallback-backend", default="")
    p.add_argument("--judge-fallback-model", default="")
    p.add_argument("--judge-fallback2-backend", default="")
    p.add_argument("--judge-fallback2-model", default="")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
