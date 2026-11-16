"""The trajectory judge: the turn log the game writes, one comparative call per node, the
`trajectory` term from its three grades, and no term when the call fails."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from craftax_env.trajectory import CraftaxTrajectoryJudge, turn_log_text
from crafter_env.capi import CrafterJudgeConfig

from test_segments import PLAN_NOTES, SegmentPlayer, make


def test_turn_log_collapses_runs_at_one_place():
    rows = [(5, "F0 (3,4)", 9, "MOVE_LEFT: blocked by water"), (6, "F0 (3,4)", 9, "MOVE_LEFT: blocked by water"),
            (7, "F0 (3,4)", 8, "DO: used on tree: wood +1 (now 1); MOVE_UP: moved to F0 (2,4)"),
            (8, "F0 (2,4)", 8, "MOVE_LEFT: blocked by water")]
    assert turn_log_text(rows).splitlines() == [
        "t5-6 F0 (3,4) HP9 | MOVE_LEFT: blocked by water (x2)",
        "t7 F0 (3,4) HP8 | DO: used on tree: wood +1 (now 1); MOVE_UP: moved to F0 (2,4)",
        "t8 F0 (2,4) HP8 | MOVE_LEFT: blocked by water"]


def _stub(monkeypatch, fail=False):
    seen = []

    async def complete(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        seen.append(messages)
        if fail:
            raise RuntimeError("judge down")
        grades = [{"branch": label, "worked_on": "wood", "advance": i, "choice": 3, "waste": 2}
                  for i, label in enumerate("ABC")]
        text = "```json\n" + json.dumps({"verdicts": grades}) + "\n```"
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=text)), usage=None)

    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", complete)
    return seen


def _beam(tmp_path, **kw):
    return make(tmp_path, segment_turns=3, tree_depth=1, branches=3, keep=1, root_branches=3, code_facts=True,
                notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", trajectory_weight=0.5, **kw)


def test_trajectory_judge_in_the_beam(tmp_path, monkeypatch):
    seen = _stub(monkeypatch)
    task, env = _beam(tmp_path)
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    assert len(seen) == 1  # one call for the node, none for the notes (notes_judge = "code")
    prompt = seen[0]
    assert "comparing how 3 branches" in prompt and "== Branch C ==" in prompt and "KNOWN PLACES" in prompt
    assert "-- turn log (3 turns;" in prompt and "t0 F0 " in prompt and "{" not in prompt.split("Answer with JSON only")[0]
    assert "Going deeper" not in prompt and "depth at the" not in prompt.lower()
    lines = [json.loads(l) for l in open(tmp_path / "episodes.jsonl")]
    graded = sorted((l for l in lines if l["task"] == "craftax-trajectory"), key=lambda l: l["branch"])
    assert [g["advance"] for g in graded] == [0, 1, 2] and all(not g["judge_failed"] for g in graded)
    assert [g["trajectory_score"] for g in graded] == pytest.approx([5 / 9, 6 / 9, 7 / 9])
    notes = [l for l in lines if l["task"] == "craftax-judge"]
    assert len(notes) == 3 and all(n["mode"] == "code" for n in notes)


def test_failed_trajectory_call_leaves_no_term(tmp_path, monkeypatch):
    seen = _stub(monkeypatch, fail=True)
    task, env = _beam(tmp_path, trajectory_depth=True, state_any_floor=True, open_goals=True, search_depth_weight=1.0)
    played = []
    judged = env._judged
    env._judged = lambda result: (played.append(result["trace"]), judged(result))[1]
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    assert len(seen) == 3 and len(played) == 3  # the call and its two retries
    prompt = seen[0]  # trajectory_depth: the ladder's state at the start and per branch, and the depth anchors
    assert "F0 (Overworld); down-ladder open, at F0 (" in prompt.split("== Branch A ==")[0] and "Going deeper" in prompt
    assert prompt.count("deepest floor reached this segment: F0; new cells seen this segment:") == 3
    assert "{" not in prompt.split("Answer with JSON only")[0]
    # open_goals: the same three goals in the places the agent reads and in the judge's next step, no ladder step
    assert prompt.count("OPEN GOALS (written by the game") == 2 and "needed next" not in prompt.split("== Branch A ==")[0]
    assert "- collect_wood (DO facing a tree)" in prompt and "- enter_dungeon (go down): stand on this floor's down-ladder" in prompt
    assert all(t.info["craftax"]["depth_progress"] == 0.0 for t in played)
    assert all("trajectory" not in t.rewards and t.metrics["trajectory_failed"] == 1.0 for t in played)
