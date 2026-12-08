"""env.trajectory_condition (2026-12-03): a fourth trajectory grade made by the game, the state a branch hands on."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from craftax_env import glyph
from craftax_env.trajectory import condition_grade, condition_of, trajectory_score

from crafter_env.capi import CrafterJudgeConfig

from test_segments import PLAN_NOTES, SegmentPlayer, make
from test_trajectory import _beam, _stub

FULL = {"food": 9, "drink": 9, "energy": 9}


def test_the_grade_is_flat_above_safe_and_a_death_is_never_paid():
    assert condition_grade(9, FULL, 0) == 3 and condition_grade(7, {"food": 3, "drink": 3, "energy": 3}, 0) == 3
    assert condition_grade(6, FULL, 0) == 2 and condition_grade(9, FULL | {"drink": 2}, 0) == 2
    assert condition_grade(4, FULL, 0) == 1 and condition_grade(9, FULL | {"energy": 0}, 0) == 1
    assert condition_grade(2, FULL | {"food": 0}, 0) == 0 and condition_grade(2, FULL, 0) == 1
    assert condition_grade(9, FULL, 1) == 0  # full after the respawn: still the lowest grade


def test_the_term_keeps_the_judges_scale():
    assert trajectory_score([1, 3, 2]) == pytest.approx(6 / 9)
    assert trajectory_score([1, 3, 2], 3, 0.5) == pytest.approx(7.5 / 9) and trajectory_score([1, 3, 2], 0, 0.5) == pytest.approx(6 / 9)


def test_the_condition_is_read_from_the_game():
    game = glyph.CraftaxGame(1000042, None)
    game.state = game.state.replace(player_health=game.state.player_health * 0 + 2, player_drink=game.state.player_drink * 0)
    c = condition_of(game.snapshot(), 0)
    assert c["grade"] == 0 and c["line"] == "HP 2/9, food 9/9, drink 0/9, energy 9/9"
    assert condition_of(game.snapshot(), 2)["line"].endswith("; died 2 times in this segment (these are the values after the respawn)")


def test_the_judge_sees_the_condition_and_the_game_adds_its_grade(tmp_path, monkeypatch):
    seen = _stub(monkeypatch)
    step = glyph.CraftaxGame.step

    def thirsty(game, action):
        result = step(game, action)
        game.state = game.state.replace(player_drink=game.state.player_drink * 0)
        return result

    monkeypatch.setattr(glyph.CraftaxGame, "step", thirsty)
    task, env = _beam(tmp_path, trajectory_condition=0.5)
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    prompt = seen[0]
    assert prompt.count("-- condition at the end, graded by the game: 1 of 3 --\nHP 9/9, food 9/9, drink 0/9, energy 9/9") == 3
    assert "Do not grade health, food, drink or energy again in advance or waste" in prompt and "{" not in prompt.split("Answer with JSON only")[0]
    graded = sorted((json.loads(l) for l in open(tmp_path / "episodes.jsonl") if '"craftax-trajectory"' in l), key=lambda l: l["branch"])
    assert [g["condition"] for g in graded] == [1, 1, 1] and graded[0]["condition_state"] == {"health": 9, "food": 9, "drink": 0, "energy": 9, "deaths": 0}
    assert [g["grades_score"] for g in graded] == pytest.approx([5 / 9, 6 / 9, 7 / 9])
    assert [g["trajectory_score"] for g in graded] == pytest.approx([5.5 / 9, 6.5 / 9, 7.5 / 9])


def test_off_by_default_nothing_changes(tmp_path, monkeypatch):
    seen = _stub(monkeypatch)
    task, env = _beam(tmp_path)
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    assert "condition" not in seen[0].lower()
    graded = [json.loads(l) for l in open(tmp_path / "episodes.jsonl") if '"craftax-trajectory"' in l]
    assert all("condition" not in g for g in graded)
    with pytest.raises(ValueError, match="trajectory_condition > 0 needs trajectory_weight"):
        make(tmp_path / "bad", segment_turns=3, tree_depth=1, branches=3, keep=1, root_branches=3, code_facts=True, notes_judge="code",
             judge=CrafterJudgeConfig(model="stub"), judge_mode="group", trajectory_condition=0.5)
