"""env.trajectory_guide: the judge reads the game guide and a floor guide check per branch, grades `guide`, and the
term becomes (advance + choice + waste + safety + guide) / 15; going down is an item of the guide, and only a return
below without a stone sword is capped."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from craftax_env import glyph, guide_check
from craftax_env.trajectory import (CF_GUIDE_TOLD, DEPTH_RULES, DEPTH_RULES_GUIDE, FULL_GUIDE, FULL_GUIDE_TOLD, GUIDE_RULES,
                                    GUIDE_RULES_STRICT, CraftaxTrajectoryJudge, judge_grades, reward_grades, trajectory_score)
from crafter_env.capi import CrafterJudgeConfig

from test_segments import PLAN_NOTES, SegmentPlayer
from test_trajectory import _beam


def _stub(monkeypatch):
    seen = []

    async def complete(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        seen.append(messages)
        grades = [{"branch": label, "worked_on": "wood", "advance": i, "choice": 3, "waste": 2, "safety": 1, "guide": 2 - i,
                   "prospect": i + 2} for i, label in enumerate("ABC")]
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps({"verdicts": grades}))), usage=None)

    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", complete)
    return seen


def _infos(guided: bool, depth: bool = True):
    shared = {"turn_log": "t0 F1 (1,1) HP9 | MOVE_LEFT: moved", "record_end": "GAME RECORD end", "plan": "1. find the ladder",
              "survival": "1. drink", "places": "KNOWN PLACES", "next_step": "enter the mines", "table": "ACHIEVEMENTS ...",
              **({"depth": "F1, ladder closed 3/8"} if depth else {})}
    if guided:
        shared["guide"] = guide_check.judge_guide(1)
    return [{"turns": 30, "trajectory": {**shared, **({"guide_check": f"- kills on F1 toward its down-ladder: 3 -> {3 + i}"}
                                                      if guided else {})}} for i in range(3)]


def _prompt(infos):
    return CraftaxTrajectoryJudge(CrafterJudgeConfig(model="stub")).build_messages(infos=infos)


def test_guided_prompt_has_the_guide_the_check_and_the_grade():
    prompt = _prompt(_infos(True))
    assert "== The game guide the agent read" in prompt and "## Deep-floor survival discipline" in prompt
    assert "## Floor 1: Dungeon\n" in prompt and "(Current Floor)" not in prompt and "## Combat Tips" in prompt
    assert "## Available Actions" not in prompt and "## Crafting Reference" not in prompt  # the judge has its own
    assert prompt.count("-- floor guide check, from the game's state") == 3 and "3 -> 5" in prompt
    assert GUIDE_RULES.strip()[:40] in prompt and DEPTH_RULES_GUIDE.strip()[:60] in prompt
    assert "The agent is not told this" not in prompt and "going back down from the Overworld without a stone sword" in prompt
    assert "going down to the next floor (the guide's main objective" in prompt
    assert "going down before what the floor guide says to have first is at most 2" not in prompt
    assert "the agent is told none of it" not in prompt and "Rules the agent is NOT told" not in prompt
    assert CF_GUIDE_TOLD[-60:] in prompt and FULL_GUIDE_TOLD.strip()[:60] in prompt
    assert '"advance": 0, "choice": 0, "waste": 0, "safety": 0, "guide": 0, "prospect": 0' in prompt
    assert "{" not in prompt.split("Answer with JSON only")[0]
    assert judge_grades(_infos(True)) == ("advance", "choice", "waste", "safety", "guide", "prospect")
    strict = _infos(True)
    for i in strict:
        i["trajectory"]["guide_strict"] = True
    strict_prompt = _prompt(strict)
    assert GUIDE_RULES_STRICT.strip()[-200:] in strict_prompt and "Only a prepared descent earns more than 1" in strict_prompt
    assert "Only a prepared descent" not in prompt and "A first descent is never capped" in prompt


def test_without_the_guide_the_prompt_is_as_before():
    prompt = _prompt(_infos(False))
    assert "game guide" not in prompt and "floor guide check" not in prompt and '"guide": 0' not in prompt
    assert DEPTH_RULES.strip()[:60] in prompt and "holds a pickaxe and a sword" in prompt
    assert FULL_GUIDE.strip()[:60] in prompt and "Rules the agent is NOT told" in prompt


def test_guide_grade_is_a_fifth_reward_grade():
    verdict = {"advance": 3, "choice": 3, "waste": 3, "safety": 3, "guide": 0, "prospect": 5}
    assert reward_grades(verdict) == ("advance", "choice", "waste", "safety", "guide")
    assert trajectory_score([verdict[g] for g in reward_grades(verdict)]) == pytest.approx(12 / 15)


def test_check_text_on_the_overworld():
    game = glyph.CraftaxGame(1000042, None)
    start = guide_check.state(game)
    for a in ("DO", "MOVE_LEFT", "DO", "MOVE_UP") * 4:
        game.step(glyph.ACTION_NAMES.index(a))
    end = guide_check.state(game)
    descent = guide_check.descent(20, 0, 1, {"items": {**end["items"], "pickaxe": 2, "sword": 1, "wood": 2}, "armour_slots": [0, 0, 0, 0],
                                             "vitals": end["vitals"], "max": end["max"]})
    probed = guide_check.sleep_probe(game)
    text = guide_check.check_text(game, 0, start, end, [descent], [guide_check.sleep(25, probed)], deaths=0)
    lines = text.splitlines()
    assert lines[0].startswith("- tools (wood pickaxe -> stone pickaxe and sword -> iron pickaxe and sword): pickaxe none")
    assert any(ln.startswith("- armour (one piece per MAKE_IRON_ARMOR") and "0 of 4 pieces" in ln for ln in lines)
    assert any(ln.startswith("- spare wood to take below (at least 4") and ln.endswith(", short of 4") for ln in lines)
    assert any("the F0 guide's kit for going down" in ln and "at the start no (lacks a stone pickaxe, a stone sword, spare wood (0 of 4))" in ln
               for ln in lines)
    assert "- went down at turn 20 to F1 with pickaxe stone, sword wood, wood 2, health" in text
    assert "its first time below; it lacked from the F0 guide's kit: a stone sword, spare wood (2 of 4)" in text
    back = guide_check.descent(20, 0, 1, {"items": {**end["items"], "pickaxe": 2, "sword": 1, "wood": 1}, "armour_slots": [0] * 4,
                                          "vitals": end["vitals"], "max": end["max"]}, first=False)
    assert ("a RETURN below (it had been there before) WITHOUT a stone sword; it lacked from the F0 guide's kit: a stone "
            "sword, spare wood (1 of 4)") in guide_check.check_text(game, 0, start, end, [back], [], deaths=0)
    assert guide_check.f0_cap(1, first=False) and not guide_check.f0_cap(1, first=True) and not guide_check.f0_cap(2, first=False)
    assert guide_check.first_time(["collect_wood", "enter_dungeon"]) and not guide_check.first_time(["collect_wood"])
    assert "- slept 1 time (the guide: only walled in, never exposed): in a closed pocket " in text
    assert "- XP to spend (LEVEL_UP_DEXTERITY / STRENGTH / INTELLIGENCE): 0; strength 1, dexterity 1, intelligence 1" in text
    assert "died" not in text


def test_check_text_below_names_armour_torches_and_the_bow():
    game = glyph.CraftaxGame(1000042, None)
    s = guide_check.state(game)
    end = {**s, "items": {**s["items"], "torches": 4, "arrows": 2, "bow": 1}, "kills": [0, 5, *s["kills"][2:]]}
    text = guide_check.check_text(game, 1, s, end, [], [], deaths=1)
    assert "- chests (the first on this floor gives the bow): opened this segment 0; bow no -> yes; unopened left on F1: " in text
    assert "- kills on F1 toward its down-ladder (8 open it; they stay after a death): 0 -> 5, ladder closed" in text
    assert "- torch reserve for the dark F2 (MAKE_TORCH, 1 wood + 1 coal at a table): 0 -> 4" in text
    assert "- armour (one piece per MAKE_IRON_ARMOR, 3 iron + 3 coal, table and furnace; a single piece is weak for F2)" in text
    assert "- went down: no" in text and "- slept: no" in text and "- died 1 time in this segment" in text
    assert "- it ends on F0 (Overworld)" in text
    dark = guide_check.check_text(game, 2, s, s, [], [], deaths=0)
    assert "- light (place torches ahead, a lit foothold before ranging out): torches standing on F2 0" in dark
    assert "- diamond sword (1 wood + 2 diamonds) first, then diamond pickaxe" in dark


def test_guide_check_in_the_beam(tmp_path, monkeypatch):
    seen = _stub(monkeypatch)
    task, env = _beam(tmp_path, trajectory_full=True, trajectory_guide=True, open_goals=True)
    played = []
    judged = env._judged
    env._judged = lambda result: (played.append(result["trace"]), judged(result))[1]
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    prompt = seen[0]
    assert "## Floor 0: Overworld\n" in prompt and prompt.count("-- floor guide check, from the game's state") == 3
    assert prompt.count("- went down: no") == 3 and "{" not in prompt.split("Answer with JSON only")[0]
    by_branch = sorted(played, key=lambda t: t.info["craftax"]["trajectory_judge"]["branch"])
    # advance i + choice 3 + waste 2 + safety 1 + guide (2 - i) = 8, over 15
    assert [t.rewards["trajectory"] for t in by_branch] == pytest.approx([8 / 15] * 3)
    lines = [json.loads(line) for line in open(tmp_path / "episodes.jsonl")]
    graded = sorted((r for r in lines if r["task"] == "craftax-trajectory"), key=lambda r: r["branch"])
    assert [g["guide"] for g in graded] == [2, 1, 0]
    assert all("tools (wood pickaxe" in t.info["craftax"]["trajectory"]["guide_check"] for t in played)


def test_guide_needs_the_full_view(tmp_path):
    from craftax_env.taskset import CraftaxEnvConfig
    with pytest.raises(Exception):
        CraftaxEnvConfig(trajectory_guide=True, trajectory_weight=0.5)
    with pytest.raises(Exception):
        CraftaxEnvConfig(trajectory_guide_strict=True, trajectory_full=True, trajectory_weight=0.5)
