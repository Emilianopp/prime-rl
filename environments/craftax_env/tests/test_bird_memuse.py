"""Unit tests for BIRD memory-utilization rewards (code landmark-use + LLM mem_use grade)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from crafter_env.capi import CrafterJudgeConfig
from crafter_env.judge import GroupRendezvous
from craftax_env.bird import (
    apply_bird_mem_caps,
    bird_code_facts,
    bird_mem_end_facts,
    bird_mem_facts_line,
    bird_mem_start_state,
)
from craftax_env.taskset import CraftaxEnvConfig
from craftax_env.trajectory import CraftaxBirdTrajectoryJudge, judge_trajectory_group


def _game(floor: int, pos: tuple[int, int]):
    return SimpleNamespace(floor=floor, position=pos)


def _board_doc(landmarks: list[str], lessons: list[str] | None = None, milestone: str = "enter_dungeon"):
    return {
        "version": 3,
        "text": "MILESTONE: " + milestone,
        "board": {"milestone": milestone, "landmarks": landmarks, "lessons": lessons or []},
    }


def test_bird_mem_code_scoring_and_filtering():
    exp0 = np.zeros((4, 48, 48), dtype=bool)
    # Already-seen iron at (10,10) must NOT count as memory-only; lava and ladder-up must be skipped
    exp0[0, 10, 10] = True
    doc = _board_doc(
        landmarks=[
            "F0 (10,10): iron vein",          # already seen -> excluded
            "F0 (30,30): lava pool",          # negative hazard -> excluded
            "F0 (12,12): ladder up",          # retreat -> excluded
            "F0 (35,35): down-ladder to F1",  # unseen high-tier (start dist 15 from (20,20))
            "F0 (20,32): iron vein",          # unseen useful-tier (start dist 12 from (20,20))
            "F1 (8,8): chest",                # different floor -> excluded on F0
        ],
        lessons=[
            "F0: craft stone sword before descending",
            "F1: kill 8 orcs to unlock ladder",
            "Drink before drink drops to 2",
        ],
    )
    ms = bird_mem_start_state(_game(0, (20, 20)), exp0, doc)
    assert ms is not None
    assert len(ms["unseen_landmarks"]) == 2
    assert len(ms["applicable_lessons"]) == 2  # F0 + general (F1 excluded)

    # Case 1: Reached memory-only down-ladder (uncovered cell) -> 1.0
    exp_reach_high = exp0.copy()
    exp_reach_high[0, 35, 35] = True
    f_high = bird_mem_end_facts(ms, _game(0, (34, 34)), exp_reach_high, died=False)
    assert f_high["code_score"] == 1.0
    assert len(f_high["reached_high"]) == 1

    # Case 2: Descended F0 -> F1 via memory-only down-ladder -> 1.0 (+descended)
    f_desc = bird_mem_end_facts(ms, _game(1, (24, 24)), exp0, died=False)
    assert f_desc["code_score"] == 1.0
    assert "(+descended)" in f_desc["reached_high"][0]

    # Case 3: Reached memory-only iron vein (useful-tier) -> 0.75
    exp_reach_useful = exp0.copy()
    exp_reach_useful[0, 20, 32] = True
    f_useful = bird_mem_end_facts(ms, _game(0, (20, 31)), exp_reach_useful, died=False)
    assert f_useful["code_score"] == 0.75
    assert len(f_useful["reached_useful"]) == 1

    # Case 4: Approached down-ladder by +8 tiles (dist 15 -> 7) without reaching yet -> 0.5 * 8/10 = 0.40
    f_app = bird_mem_end_facts(ms, _game(0, (28, 28)), exp0, died=False)
    assert f_app["code_score"] == pytest.approx(0.40)
    assert len(f_app["approached"]) == 1

    # Case 5: Moved only 3 tiles closer (< 5 threshold) -> 0.0
    f_small = bird_mem_end_facts(ms, _game(0, (23, 23)), exp0, died=False)
    assert f_small["code_score"] == 0.0

    # Case 6: Died -> 0.0 (even if end pos happened to be closer after respawn!)
    f_died = bird_mem_end_facts(ms, _game(0, (34, 34)), exp0, died=True)
    assert f_died["code_score"] == 0.0

    # Case 7: All landmarks already seen -> code_score is None (GRPO skips term cleanly)
    exp_all = np.ones((4, 48, 48), dtype=bool)
    ms_none = bird_mem_start_state(_game(0, (20, 20)), exp_all, doc)
    f_none = bird_mem_end_facts(ms_none, _game(0, (25, 25)), exp_all, died=False)
    assert f_none["code_score"] is None
    assert f_none["has_content"] is True
    assert "already seen" in bird_mem_facts_line(f_none)


def test_bird_mem_caps():
    s0 = {"floor": 1, "hp": 8, "food": 7, "drink": 7, "energy": 7, "pick": 2, "sword": 2, "torches": 3, "bow": 0, "arrows": 0, "armour": 0, "ladder_open": False, "ladder_kills": 0, "ladder_seen": False, "ladder_dist": 20, "explored_floor": 40, "explored_total": 200}
    f_alive = bird_code_facts(s0, {**s0, "explored_floor": 60}, ach_delta=0.0, kills_added=0, max_floor=1, deaths=0)
    f_died = bird_code_facts(s0, {**s0, "floor": 0, "hp": 9, "pick": 0, "sword": 0}, ach_delta=0.0, kills_added=0, max_floor=1, deaths=1)
    f_climb = bird_code_facts(s0, {**s0, "floor": 0}, ach_delta=0.0, kills_added=0, max_floor=1, deaths=0)

    # Reached high landmark floors mem_use >= 0.80
    v1, c1 = apply_bird_mem_caps({"mem_use": 0.45}, f_alive, {"reached_high": ["F1 (8,8): chest"], "reached_useful": []})
    assert v1["mem_use"] == 0.80 and "floor_mem_reached_high" in c1

    # Died with 0 kills and no reach caps mem_use <= 0.35
    v2, c2 = apply_bird_mem_caps({"mem_use": 0.72}, f_died, {"reached_high": [], "reached_useful": []})
    assert v2["mem_use"] == 0.35 and "cap_mem_died_nokill" in c2

    # Unexcused climb-up with 0 kills caps mem_use <= 0.30
    v3, c3 = apply_bird_mem_caps({"mem_use": 0.65}, f_climb, {"reached_high": [], "reached_useful": []})
    assert v3["mem_use"] == 0.30 and "cap_mem_unexc_climb" in c3


def test_bird_judge_mem_use_prompt_and_reward(tmp_path, monkeypatch):
    s0 = {"floor": 0, "hp": 9, "food": 9, "drink": 9, "energy": 9, "pick": 2, "sword": 2, "torches": 2, "bow": 0, "arrows": 0, "armour": 0, "ladder_open": True, "ladder_kills": 0, "ladder_seen": False, "ladder_dist": 18, "explored_floor": 40, "explored_total": 40}
    facts_a = bird_code_facts(s0, {**s0, "floor": 1}, ach_delta=3.0, kills_added=0, max_floor=1, deaths=0)
    facts_b = bird_code_facts(s0, {**s0, "explored_floor": 42}, ach_delta=0.0, kills_added=0, max_floor=0, deaths=0)
    mem_a = {"has_content": True, "floor_start": 0, "unseen_count": 1, "unseen_preview": ["F0 (35,35): down-ladder [start dist 18]"],
             "reached_high": ["F0 (35,35): down-ladder (+descended)"], "reached_useful": [], "approached": [], "applicable_lessons": ["F0: go straight to ladder"], "code_score": 1.0}
    mem_b = {"has_content": True, "floor_start": 0, "unseen_count": 1, "unseen_preview": ["F0 (35,35): down-ladder [start dist 18]"],
             "reached_high": [], "reached_useful": [], "approached": [], "applicable_lessons": ["F0: go straight to ladder"], "code_score": 0.0}

    def make_trace(nid, facts, mf, tlog):
        rewards, metrics = {}, {}
        return SimpleNamespace(
            info={"craftax": {
                "node_id": nid, "parent": "root", "group_key": "g-mem", "depth": 1, "seed": 9, "turns": 20,
                "events": [], "turns_lost": {}, "turns_lost_total": 0, "turns_lost_of": 20,
                "record_before": "At F0 (17,17)", "search_value_code": 5.0, "search_value": 5.0,
                "trajectory": {
                    "plan": "reach ladder", "survival": "stay fed", "places": "F0 (17,17)",
                    "next_step": "enter_dungeon", "turn_log": tlog, "record_end": "HP 9/9",
                    "brief": {"text": "MILESTONE: enter_dungeon\nLANDMARKS:\n- F0 (35,35): down-ladder", "version": 2, "mode": "board"},
                    "bird_mode": True, "bird_facts": facts, "bird_mask_leave": True, "bird_caps": True,
                    "bird_mem_use": True, "bird_mem_facts": mf,
                },
            }},
            rewards=rewards,
            metrics=metrics,
            record_reward=lambda k, sc, w: rewards.__setitem__(k, (sc, w)),
            record_metrics=lambda d: metrics.update(d),
        )

    ta = make_trace("A", facts_a, mem_a, "t1 F0 (17,17) HP9 | DESCEND: entered F1")
    tb = make_trace("B", facts_b, mem_b, "t1 F0 (17,17) HP9 | MOVE_LEFT: wandered")
    judge = CraftaxBirdTrajectoryJudge(CrafterJudgeConfig(model="stub"))
    prompt = judge.build_messages(infos=[ta.info["craftax"], tb.info["craftax"]])
    assert "-- memory utilization (code-checked) --" in prompt
    assert "REACHED: F0 (35,35): down-ladder (+descended)" in prompt
    assert '"mem_use": 0.50' in prompt

    reply = json.dumps({"verdicts": [
        {"branch": "A", "worked_on": "followed ladder landmark", "progress": 0.90, "tactical": 0.85, "prospect": 0.82, "mem_use": 0.60},
        {"branch": "B", "worked_on": "wandered", "progress": 0.20, "tactical": 0.30, "prospect": 0.40, "mem_use": 0.25},
    ]})

    async def fake_complete(self, messages, parse=None):
        resp = SimpleNamespace(text=reply, usage=None)
        resp.parsed = parse(resp) if parse else None
        return resp

    monkeypatch.setattr(CraftaxBirdTrajectoryJudge, "complete", fake_complete)
    rv = GroupRendezvous(str(tmp_path / "rv"), size=2, timeout_s=5.0, poll_s=0.05)

    async def run():
        return await asyncio.gather(
            judge_trajectory_group(rv, judge, ta, weight=1.0, gate=None, episode_log=str(tmp_path / "ep.jsonl"), mem_use_weight=0.5),
            judge_trajectory_group(rv, judge, tb, weight=1.0, gate=None, episode_log=str(tmp_path / "ep.jsonl"), mem_use_weight=0.5),
        )

    asyncio.run(run())
    # Branch A's mem_use (0.60) floored to 0.80 by floor_mem_reached_high!
    assert ta.rewards["mem_use"] == (0.80, 0.5)
    assert tb.rewards["mem_use"] == (0.25, 0.5)
    assert ta.metrics["trajectory_mem_use"] == 0.80
    assert ta.metrics["trajectory_mem_use_raw"] == 0.60


def test_bird_memuse_config_validation():
    cfg = CraftaxEnvConfig(
        segment_turns=40, state_dir="/tmp/st", world_brief=True, world_brief_mode="board",
        world_board_code_ml=True, bird_code_weight=1.0, bird_mem_use_weight=0.5,
        trajectory_weight=1.0, trajectory_bird=True, trajectory_bird_mem_use=True,
        trajectory_mem_use_weight=0.5, judge=CrafterJudgeConfig(model="stub"),
    )
    assert cfg.bird_mem_use_weight == 0.5 and cfg.trajectory_bird_mem_use is True
    with pytest.raises(ValueError, match="bird_mem_use_weight"):
        CraftaxEnvConfig(segment_turns=40, bird_mem_use_weight=0.5)
    with pytest.raises(ValueError, match="trajectory_bird_mem_use"):
        CraftaxEnvConfig(segment_turns=40, state_dir="/tmp/st", world_brief=True, trajectory_weight=1.0, trajectory_bird_mem_use=True, judge=CrafterJudgeConfig(model="stub"))


def test_notes_vital_topping_cap():
    from craftax_env.plan_check import notes_crisis_cap

    names = ["eat_cow", "collect_drink", "wake_up", "enter_dungeon", "make_iron_sword"]
    # Already unlocked eat_cow + food=6 + HP=8 -> capped at 1
    cap, warn = notes_crisis_cap(
        "PLAN:\n1. eat_cow at F0 (27,13) - done when Food:9\nSTATE:\nok",
        ["1. eat_cow at F0 (27,13) - done when Food:9"],
        {"health": 8, "food": 6, "drink": 7, "energy": 7},
        names,
        achievements={"eat_cow", "collect_drink"},
        cap_vital_topping=True,
    )
    assert cap == 1 and "vital-topping" in warn

    # eat_cow NOT unlocked yet -> allowed (still a valid achievement!)
    cap_new, _ = notes_crisis_cap(
        "PLAN:\n1. eat_cow at F0 (27,13)\nSTATE:\nok",
        ["1. eat_cow at F0 (27,13)"],
        {"health": 8, "food": 6, "drink": 7, "energy": 7},
        names,
        achievements=set(),
        cap_vital_topping=True,
    )
    assert cap_new is None

    # food=4 (<5) or HP=4 (<6) -> allowed
    assert notes_crisis_cap("PLAN:\n1. eat cow\nSTATE:\nok", ["1. eat cow"], {"health": 8, "food": 4, "drink": 7, "energy": 7}, names, achievements={"eat_cow"}, cap_vital_topping=True)[0] is None
    assert notes_crisis_cap("PLAN:\n1. eat cow\nSTATE:\nok", ["1. eat cow"], {"health": 4, "food": 6, "drink": 7, "energy": 7}, names, achievements={"eat_cow"}, cap_vital_topping=True)[0] is None

    # Real vital crisis ignored -> still hard-capped at 0
    cap0, warn0 = notes_crisis_cap(
        "PLAN:\n1. enter_dungeon\nSTATE:\nok",
        ["1. enter_dungeon"],
        {"health": 8, "food": 6, "drink": 1, "energy": 7},
        names,
        achievements={"eat_cow", "collect_drink"},
        cap_vital_topping=True,
    )
    assert cap0 == 0 and "URGENT" in warn0

    # Mixed progress + vital plans & deep-floor spell/mana/bat plans must NOT be falsely capped
    for mixed in (
        "1. Collect wood and eat cow",
        "1. Explore east and drink water",
        "1. Mine stone and rest",
        "1. Learn fireball from book and restore mana at fountain",
        "1. Defeat bat and explore cave",
    ):
        cap_m, _ = notes_crisis_cap(
            f"PLAN:\n{mixed}\nSTATE:\nok",
            [mixed],
            {"health": 8, "food": 6, "drink": 6, "energy": 6},
            names,
            achievements={"eat_cow", "collect_drink", "wake_up"},
            cap_vital_topping=True,
        )
        assert cap_m is None, f"Falsely capped mixed plan: {mixed}"


def test_f2_plus_floor_range_tags_and_diamond_kit_score():
    from craftax_env.bird import bird_kit_score, bird_mem_start_state

    exp = np.zeros((9, 48, 48), dtype=bool)
    rules = [
        "[FLOOR] Place torches on grass or sand on F2+.",
        "[COMBAT] Use fireball on F6-F8.",
        "[PROGRESSION] Collect wood on F0.",
    ]
    ms_f3 = bird_mem_start_state(SimpleNamespace(floor=3, position=(20, 20)), exp, None, strategy_rules=rules)
    assert ms_f3 is not None
    assert len(ms_f3["applicable_lessons"]) == 1 and "F2+" in ms_f3["applicable_lessons"][0]

    ms_f7 = bird_mem_start_state(SimpleNamespace(floor=7, position=(20, 20)), exp, None, strategy_rules=rules)
    assert ms_f7 is not None
    assert len(ms_f7["applicable_lessons"]) == 2  # both F2+ and F6-F8 apply on F7!

    # Diamond pick/sword (tier 4) must strictly outscore iron (tier 3) on deep floors
    assert bird_kit_score(4, 4, 2, 1, 5, 4, floor=5) > bird_kit_score(3, 3, 2, 1, 5, 4, floor=5)
    # Tiers 0-3 remain unchanged on F0-F3
    assert abs(bird_kit_score(3, 3, 1, 1, 1, 4, floor=1) - 1.0) < 1e-6


def test_judge_trajectory_group_preserves_code_board_obs(tmp_path, monkeypatch):
    """Regression: judge_trajectory_group must include `code_board_obs` in the GroupRendezvous payload
    so `world_board_code_ml=True` writes MILESTONE/LANDMARKS during live RL (`trajectory_weight > 0`)."""
    import asyncio
    from craftax_env.judge import GroupRendezvous
    from craftax_env.trajectory import judge_trajectory_group

    seen_obs = []

    async def _fake_verdicts(judge, infos, *, gate=None, price=None, costs=None, repeats=1):
        return (
            [
                {"branch": chr(65 + i), "worked_on": "ok", "progress": 0.6, "tactical": 0.6, "prospect": 0.6, "bird_mode": True}
                for i in range(len(infos))
            ],
            0.01,
            None,
        )

    monkeypatch.setattr("craftax_env.trajectory.group_trajectory_verdicts", _fake_verdicts)

    class _StubJudge:
        config = SimpleNamespace(model="stub")

    async def _written(infos, *, gate=None, price=None, costs=None):
        seen_obs.extend(i.get("code_board_obs") for i in infos)
        return [{"mode": "board", "slots": {}, "score": 0.0} for _ in infos]

    def _make_trace(nid: str, obs: dict):
        class _Trace:
            ok = True
            def __init__(self):
                self.rewards, self.weights, self.metrics = {}, {}, {}
                self.info = {
                    "craftax": {
                        "group_key": "gk1",
                        "node_id": nid,
                        "parent": "p0",
                        "depth": 1,
                        "seed": 42,
                        "record_before": "F0 (24,24)",
                        "turns": 40,
                        "events": [],
                        "turns_lost": {},
                        "turns_lost_total": 0,
                        "turns_lost_of": 40,
                        "trajectory": {
                            "plan": "1. collect_wood",
                            "survival": "",
                            "places": "",
                            "turn_log": "t1 F0 (24,24) HP9 | DO",
                            "record_end": "F0 (24,24)",
                            "bird_mode": True,
                        },
                        "code_board_obs": obs,
                    }
                }
            def record_reward(self, name, value, weight=1.0):
                self.rewards[name] = value
                self.weights[name] = weight
            def record_metrics(self, m):
                self.metrics.update(m)
        return _Trace()

    obs1 = {"landmarks": [[0, "iron", 10, 12]], "explored_b64": {}}
    obs2 = {"landmarks": [[0, "coal", 14, 18]], "explored_b64": {}}
    rv = GroupRendezvous(str(tmp_path / "rv"), size=2, timeout_s=5.0)
    async def _run():
        await asyncio.gather(
            judge_trajectory_group(rv, _StubJudge(), _make_trace("n1", obs1), weight=1.0, gate=None, episode_log=None, written=_written),
            judge_trajectory_group(rv, _StubJudge(), _make_trace("n2", obs2), weight=1.0, gate=None, episode_log=None, written=_written),
        )
    asyncio.run(_run())
    assert len(seen_obs) == 2 and obs1 in seen_obs and obs2 in seen_obs
