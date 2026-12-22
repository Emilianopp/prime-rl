"""Tests for eval_linear.py judge/policy/code_ml board modes and per-segment GPU semaphore release."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

from craftax_env import eval_linear


def _make_args(tmp_path, **overrides):
    defaults = dict(
        base_url="http://127.0.0.1:20000/v1",
        model="dummy-model",
        out_dir=str(tmp_path),
        seed_start=10000,
        num_worlds=2,
        attempts=2,
        max_segments=2,
        on_death="end",
        world_brief=1,
        world_board_judge=0,
        world_board_code_ml=0,
        memory_writer="policy",
        max_landmarks=24,
        max_lessons=16,
        max_survival_lessons=3,
        segment_turns=40,
        segment_tokens=52000,
        window_turns=20,
        temperature=0.7,
        max_tokens=1024,
        concurrency=1,
        judge_backend="claude_cli",
        judge_model="haiku",
        judge_effort="medium",
        judge_concurrency=4,
        judge_token_file="",
        judge_config_dir="",
        judge_bin="",
        judge_fallback_backend="",
        judge_fallback_model="",
        judge_fallback2_backend="",
        judge_fallback2_model="",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_build_env_memory_writer_and_code_ml_modes(tmp_path):
    # 1. jboard + code_ml mode
    env_jb = eval_linear.build_env(
        _make_args(tmp_path / "jb", memory_writer="judge", world_board_judge=0, world_board_code_ml=1, max_survival_lessons=2),
        str(tmp_path / "jb"),
    )
    assert env_jb.config.memory_writer == "judge"
    assert env_jb.config.world_board_judge is True
    assert env_jb.config.world_board_code_ml is True
    assert env_jb.config.world_board_max_survival_lessons == 2
    assert env_jb.config.write_weight == 0.0
    assert env_jb.config.judge is not None
    assert env_jb.board_judge_curate_on() is True
    assert env_jb.board_writes_on() is False

    # 2. Fair control/shapley + code_ml mode with board judge
    env_pol_j = eval_linear.build_env(
        _make_args(tmp_path / "polj", memory_writer="policy", world_board_judge=1, world_board_code_ml=1),
        str(tmp_path / "polj"),
    )
    assert env_pol_j.config.memory_writer == "policy"
    assert env_pol_j.config.world_board_judge is True
    assert env_pol_j.config.world_board_code_ml is True
    assert env_pol_j.config.judge is not None
    assert env_pol_j.board_writes_on() is True
    assert env_pol_j.board_judge_curate_on() is False

    # 3. Autonomous mode: policy + world_board_judge=0 has no judge
    env_auto = eval_linear.build_env(
        _make_args(tmp_path / "auto", memory_writer="policy", world_board_judge=0, world_board_code_ml=1),
        str(tmp_path / "auto"),
    )
    assert env_auto.config.judge is None
    assert env_auto.config.world_board_code_ml is True
    assert env_auto.board_writes_on() is True


def test_run_world_releases_gpu_sem_during_finalize(tmp_path, monkeypatch):
    """GPU semaphore must be released before env.finalize() so judge calls overlap with GPU rollouts."""
    events: list[str] = []
    finalize_started = asyncio.Event()
    allow_finalize_finish = asyncio.Event()
    monkeypatch.setattr(eval_linear, "child_task", lambda base, node: base)

    class _FakeEnv:
        def __init__(self):
            self.config = SimpleNamespace(state_dir=str(tmp_path))

        async def play_segment(self, seg_task, player):
            seed = seg_task.data.info["seed"]
            events.append(f"play:{seed}")
            if seed == 10001:
                allow_finalize_finish.set()
            trace = SimpleNamespace(
                info={
                    "craftax": {
                        "achievements": ["collect_wood"],
                        "max_floor": 0,
                        "turns": 10,
                        "deaths": [],
                        "ended_by": "died",
                        "continues": False,
                        "node_id": f"s{seed}-a1-d1",
                    }
                },
                metrics={"achievement_score": 1.0},
            )
            return {"trace": trace}

        async def finalize(self, seg_task, group):
            seed = seg_task.data.info["seed"]
            events.append(f"fin_start:{seed}")
            if seed == 10000:
                finalize_started.set()
                await asyncio.wait_for(allow_finalize_finish.wait(), timeout=2.0)
            events.append(f"fin_end:{seed}")

    def _task(seed):
        return SimpleNamespace(data=SimpleNamespace(info={"seed": seed}, system_prompt="sys"))

    args = _make_args(tmp_path, attempts=1, max_segments=1, world_brief=0, concurrency=1)
    attempts_log = os.path.join(str(tmp_path), "attempts.jsonl")
    sem = asyncio.Semaphore(1)
    env = _FakeEnv()

    async def _run():
        t1 = asyncio.create_task(eval_linear.run_world(env, _task(10000), None, args, sem, attempts_log))
        await finalize_started.wait()
        t2 = asyncio.create_task(eval_linear.run_world(env, _task(10001), None, args, sem, attempts_log))
        return await asyncio.gather(t1, t2)

    res = asyncio.run(_run())
    assert len(res) == 2
    assert events.index("play:10001") < events.index("fin_end:10000")
    lines = [json.loads(l) for l in open(attempts_log)]
    assert {r["seed"] for r in lines} == {10000, 10001}
