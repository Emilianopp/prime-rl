"""env.trajectory_light: the judge is told how well each branch could see (lit share of its view, torches placed,
new cells seen lit) and its rules grade a branch that kept its view lit and saw more ground higher."""

import asyncio
from types import SimpleNamespace

import pytest

from craftax_env.trajectory import CraftaxTrajectoryJudge, LIGHT_RULES
from crafter_env.capi import CrafterJudgeConfig

from test_segments import PLAN_NOTES, SegmentPlayer
from test_trajectory import _beam, _stub


def _infos(lits):
    shared = {"turn_log": "t0 F2 (1,1) HP9 | MOVE_LEFT: moved", "record_end": "GAME RECORD end", "plan": "1. find the ladder",
              "survival": "1. drink", "places": "KNOWN PLACES", "next_step": "enter the sewers"}
    return [{"turns": 30, "trajectory": {**shared, "light": {"lit": lit, "dark_half": 1 - lit, "torches": i, "new_cells": 10 * i, "replies": 30}}}
            for i, lit in enumerate(lits)]


def _prompt(infos):
    judge = CraftaxTrajectoryJudge(CrafterJudgeConfig(model="stub"))
    return judge.build_messages(infos=infos)


def test_light_lines_and_rules_on_a_dark_floor():
    prompt = _prompt(_infos([0.3, 0.6, 0.9]))
    assert "Seeing (env.trajectory_light)" in prompt and LIGHT_RULES.strip()[:40] in prompt
    assert prompt.count("-- how well it could see, from the game:") == 3
    assert "its view was 30% lit on average (70% of its replies had more than half of the view dark); torches placed: 0; new cells it saw lit this segment: 0" in prompt
    assert "torches placed: 2; new cells it saw lit this segment: 20" in prompt
    assert "{" not in prompt.split("Answer with JSON only")[0]


def test_no_light_lines_when_every_branch_could_see():
    prompt = _prompt(_infos([1.0, 0.97, 1.0]))
    assert "Seeing (env.trajectory_light)" not in prompt and "how well it could see" not in prompt


def test_light_is_recorded_in_the_beam(tmp_path, monkeypatch):
    seen = _stub(monkeypatch)
    task, env = _beam(tmp_path, trajectory_light=True)
    played = []
    judged = env._judged
    env._judged = lambda result: (played.append(result["trace"]), judged(result))[1]
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    assert len(seen) == 1 and len(played) == 3
    for t in played:
        light = t.info["craftax"]["trajectory"]["light"]
        assert 0.0 <= light["lit"] <= 1.0 and light["replies"] == 3 and light["torches"] == 0 and light["new_cells"] >= 0


def test_light_needs_the_trajectory_term(tmp_path):
    from craftax_env.taskset import CraftaxEnvConfig
    with pytest.raises(Exception):
        CraftaxEnvConfig(trajectory_light=True, trajectory_weight=0.0)
