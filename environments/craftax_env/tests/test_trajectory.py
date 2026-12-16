"""The trajectory judge: the turn log the game writes, one comparative call per node, the
`trajectory` term from its three grades, and no term when the call fails."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from craftax_env.trajectory import CraftaxTrajectoryJudge, trajectory_score, turn_log_text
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
        grades = [{"branch": label, "worked_on": "wood", "advance": i, "choice": 3, "waste": 2, "safety": 1, "prospect": i + 2}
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


def test_trajectory_choice_weight(tmp_path, monkeypatch):
    """trajectory_choice_weight = 3: the choice grade counts three times, over 3 x (1 + 3 + 1)."""
    _stub(monkeypatch)
    task, env = _beam(tmp_path, trajectory_choice_weight=3.0)
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    lines = [json.loads(l) for l in open(tmp_path / "episodes.jsonl")]
    graded = sorted((l for l in lines if l["task"] == "craftax-trajectory"), key=lambda l: l["branch"])
    assert [g["trajectory_score"] for g in graded] == pytest.approx([(i + 3 * 3 + 2) / 15 for i in range(3)])
    assert all(g["choice_weight"] == 3.0 and g["choice"] == 3 for g in graded)
    assert trajectory_score([1, 3, 2, 0], weights=[1, 3, 1, 1]) == pytest.approx(12 / 18)
    with pytest.raises(ValueError, match="trajectory_choice_weight"):
        make(tmp_path / "off", trajectory_choice_weight=2.0)  # trajectory_weight is 0 by default


def test_trajectory_grade_weights_and_waste_cap(tmp_path, monkeypatch):
    """Explicit per-grade weights (with prospect, safety=0) and waste_cap=1 (anti-stuck guard only)."""
    from craftax_env.trajectory import weighted_trajectory_score

    gw = {"advance": 2.0, "choice": 1.0, "waste": 0.25, "safety": 0.0, "prospect": 1.0}
    # waste_cap=1: waste=1 and waste=3 score identically; waste=0 loses the 0.25 anti-stuck guard; safety is ignored
    v1 = {"advance": 2, "choice": 3, "waste": 1, "safety": 0, "prospect": 4}
    v2 = {"advance": 2, "choice": 3, "waste": 3, "safety": 3, "prospect": 4}
    v0 = {"advance": 2, "choice": 3, "waste": 0, "safety": 3, "prospect": 4}
    s1 = weighted_trajectory_score(v1, gw, waste_cap=1)
    assert s1 == pytest.approx(weighted_trajectory_score(v2, gw, waste_cap=1))
    assert s1 == pytest.approx((2.0 * (2 / 3) + 1.0 * (3 / 3) + 0.25 * 1.0 + 1.0 * (4 / 5)) / 4.25)
    assert weighted_trajectory_score(v0, gw, waste_cap=1) == pytest.approx(s1 - 0.25 / 4.25)

    _stub(monkeypatch)
    task, env = _beam(tmp_path, trajectory_full=True, trajectory_grade_weights=gw, trajectory_waste_cap=1)
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    lines = [json.loads(l) for l in open(tmp_path / "episodes.jsonl")]
    graded = sorted((l for l in lines if l["task"] == "craftax-trajectory"), key=lambda l: l["branch"])
    # stub emits advance=i, choice=3, waste=2, safety=1, prospect=i+2
    expected = [(2.0 * (i / 3) + 1.0 * (3 / 3) + 0.25 * 1.0 + 1.0 * ((i + 2) / 5)) / 4.25 for i in range(3)]
    assert [g["trajectory_score"] for g in graded] == pytest.approx(expected)
    assert all(g["grade_weights"] == gw and g["waste_cap"] == 1 for g in graded)

    with pytest.raises(ValueError, match="trajectory_full"):
        _beam(tmp_path / "nofull", trajectory_grade_weights={"advance": 1.0, "prospect": 1.0})
    with pytest.raises(ValueError, match="unknown grades"):
        _beam(tmp_path / "badkey", trajectory_grade_weights={"bogus": 1.0})
    with pytest.raises(ValueError, match="trajectory_waste_cap"):
        make(tmp_path / "nocap", trajectory_waste_cap=1)


def test_full_view_judge_grades_and_search_value(tmp_path, monkeypatch):
    seen = _stub(monkeypatch)
    task, env = _beam(tmp_path, trajectory_full=True, judge_search_weight=2.0, open_goals=True)
    played = []
    judged = env._judged
    env._judged = lambda result: (played.append(result["trace"]), judged(result))[1]
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    prompt = seen[0]
    start = prompt.split("== Branch A ==")[0]
    assert "ACHIEVEMENTS THIS LINEAGE LACKS: 67 of 67" in start and "- collect_wood [1]: 1 pieces away" in start
    assert "- F8 Graveyard: enter_graveyard [8], damage_necromancer [8], defeat_necromancer [8]" in start
    assert "orc soldier (9; 3)" in start and "- enter_dungeon [3]: F0 (Overworld); down-ladder open" in start
    assert "True nearest places on F0: " in start and "- make_wood_pickaxe [1]: 5 pieces away; first place_table; missing wood" in start
    assert prompt.count("true nearest on this floor:") == 3 and "hostile mobs or projectiles within 6 cells:" in prompt
    assert prompt.count("-- the way down, from the game's state --\nF0 down-ladder: ") == 3
    assert "; new cells of F0 seen lit this segment: " in prompt
    assert "- safety (0-3)" in prompt and "- prospect (0-5)" in prompt
    assert "health, energy and vitals management" in prompt and "raised this floor's kill count" in prompt
    assert '"advance": 0, "choice": 0, "waste": 0, "safety": 0, "prospect": 0' in prompt and "{" not in prompt.split("Answer with JSON only")[0]
    by_branch = sorted(played, key=lambda t: t.info["craftax"]["trajectory_judge"]["branch"])
    assert [t.rewards["trajectory"] for t in by_branch] == pytest.approx([6 / 12, 7 / 12, 8 / 12])  # advance + choice + waste + safety
    for i, t in enumerate(by_branch):
        info = t.info["craftax"]
        assert info["search_value"] == pytest.approx(info["search_value_code"] + 2.0 * (i + 2))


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


def test_lesson_is_written_once_per_group_of_a_saved_game_and_reaches_every_branch(tmp_path, monkeypatch):
    from crafter_env.judge import GroupRendezvous

    from craftax_env.trajectory import CraftaxLessonWriter, judge_trajectory_group

    _stub(monkeypatch)
    asked = []

    async def write(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        asked.append(messages)
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=" WHAT WENT WRONG: thirst.\nDO THIS: 1. drink at F0 (3,4) ")), usage=None)

    monkeypatch.setattr(CraftaxLessonWriter, "complete", write)

    class Trace:
        def __init__(self, info):
            self.info, self.rewards = {"craftax": info}, {}

        def record_reward(self, name, score, weight):
            self.rewards[name] = score

        def record_metrics(self, metrics):
            pass

    def group(parent, depth):
        shared = {"turn_log": "t0 F0 (1,1) h9 | MOVE_LEFT: moved", "record_end": "GAME RECORD end", "plan": "1. goal: collect_wood",
                  "survival": "1. drink", "places": "KNOWN PLACES", "next_step": "collect_wood"}
        return [Trace({"node_id": f"{parent}-{i}", "parent": parent, "group_key": parent, "depth": depth, "trajectory": dict(shared),
                       "record_before": "GAME RECORD start", "turns": 3, "lesson_before": "DO THIS: 1. sleep",
                       "attempt": {"outcome": "died on floor 1", "line": f"Died on floor 1, try {i}."}}) for i in range(3)]

    config = CrafterJudgeConfig(model="stub")
    rendezvous = GroupRendezvous(str(tmp_path / "groups"), size=3, timeout_s=30, poll_s=0.05)

    async def judge(traces):
        await asyncio.gather(*(judge_trajectory_group(
            rendezvous, CraftaxTrajectoryJudge(config), t, weight=1.0, gate=None, episode_log=str(tmp_path / "log.jsonl"),
            lesson=CraftaxLessonWriter(config)) for t in traces))
        return traces

    saved = asyncio.run(judge(group("save", 2)))
    assert len(asked) == 1 and all(t.info["craftax"]["lesson"] == "WHAT WENT WRONG: thirst.\nDO THIS: 1. drink at F0 (3,4)" for t in saved)
    assert all("trajectory" in t.rewards for t in saved)
    prompt = asked[0]
    assert "3 tries of one segment" in prompt and "== Try C ==" in prompt and "== Branch" not in prompt
    assert "-- how it ended --\nDied on floor 1, try 2." in prompt and "DO THIS: 1. sleep" in prompt and "{" not in prompt
    rows = [json.loads(l) for l in open(tmp_path / "log.jsonl")]
    assert sum("lesson" in r for r in rows) == 1  # logged once per group
    fresh = asyncio.run(judge(group("root", 1)))  # a new world's first branches: no saved game to keep a lesson on
    assert len(asked) == 1 and not any("lesson" in t.info["craftax"] for t in fresh)
