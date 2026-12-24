"""Unit tests for BIRD-adapted Craftax modular code scorer & focused continuous LLM judge."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from crafter_env.capi import CrafterJudgeConfig
from crafter_env.judge import GroupRendezvous
from craftax_env.bird import (
    apply_bird_cascade_caps,
    bird_climb_excuse,
    bird_code_facts,
    bird_code_score,
    bird_end_warning,
    bird_facts_line,
    bird_llm_score,
    classify_judge_failure,
    mask_post_leave_turn_log,
)
from craftax_env.taskset import CraftaxEnvConfig
from craftax_env.trajectory import (
    PROSPECT_MAX,
    CraftaxBirdTrajectoryJudge,
    apply_trajectory,
    group_trajectory_verdicts,
    judge_trajectory_group,
)


def _state(
    floor=1, hp=8, food=7, drink=7, energy=7, pick=2, sword=2, torches=4, bow=0, arrows=0, armour=0,
    ladder_open=False, ladder_kills=0, ladder_seen=False, ladder_dist=20, explored_floor=40, explored_total=200,
):
    return {
        "floor": floor, "hp": hp, "food": food, "drink": drink, "energy": energy,
        "pick": pick, "sword": sword, "torches": torches, "bow": bow, "arrows": arrows, "armour": armour,
        "ladder_open": ladder_open, "ladder_kills": ladder_kills, "ladder_seen": ladder_seen,
        "ladder_dist": ladder_dist, "explored_floor": explored_floor, "explored_total": explored_total,
    }


def test_bird_code_score_deep_floor_ordering():
    """Verify BIRD SPSA-aligned code scorer preserves the exact deep-floor dominance hierarchy."""
    s0 = _state(floor=1, hp=8, food=7, drink=7, energy=7, pick=2, sword=2, torches=3, ladder_kills=2)

    # 1. Descended F1 -> F2 alive
    f_down = bird_code_facts(s0, _state(floor=2, hp=7, food=6, drink=6, energy=6), ach_delta=9.0, kills_added=0, max_floor=2, deaths=0)
    # 2. Kill on F1 alive, even taking combat damage down to crisis HP=3
    f_kill_hurt = bird_code_facts(s0, _state(floor=1, hp=3, food=6, drink=6, energy=6, ladder_kills=3, explored_floor=45), ach_delta=0.0, kills_added=1, max_floor=1, deaths=0)
    # 3. Explored 35 new cells on F1 alive, no kill
    f_explore = bird_code_facts(s0, _state(floor=1, hp=8, food=6, drink=6, energy=6, explored_floor=75), ach_delta=0.0, kills_added=0, max_floor=1, deaths=0)
    # 4. Stayed idle on F1 alive, healthy
    f_idle = bird_code_facts(s0, _state(floor=1, hp=8, food=6, drink=6, energy=6, explored_floor=42), ach_delta=0.0, kills_added=0, max_floor=1, deaths=0)
    # 5. Killed 1 mob on F1, then died (respawned F0 with 9/9 vitals!)
    f_kill_died = bird_code_facts(s0, _state(floor=0, hp=9, food=9, drink=9, energy=9, pick=0, sword=0, torches=0, explored_total=260), ach_delta=0.0, kills_added=1, max_floor=1, deaths=1, explored_f0_end=45)
    # 6. Climbed up alive F1 -> F0 unexcused (started healthy with sword+pick!)
    f_climb_unexc = bird_code_facts(s0, _state(floor=0, hp=9, food=9, drink=9, energy=9, pick=2, sword=2, explored_total=280), ach_delta=0.0, kills_added=0, max_floor=1, deaths=0, explored_f0_end=40)
    # 7. Died on F1 with 0 kills (respawned F0 with 9/9 vitals and chopped trees on F0!)
    f_died_nokill = bird_code_facts(s0, _state(floor=0, hp=9, food=9, drink=9, energy=9, pick=1, sword=0, explored_total=280), ach_delta=0.0, kills_added=0, max_floor=1, deaths=1, explored_f0_end=40)

    scores = {k: bird_code_score(v)[0] for k, v in {
        "down": f_down, "kill_hurt": f_kill_hurt, "explore": f_explore, "idle": f_idle,
        "kill_died": f_kill_died, "climb_unexc": f_climb_unexc, "died_nokill": f_died_nokill,
    }.items()}

    assert scores["down"] > scores["kill_hurt"] > scores["explore"] > scores["idle"] > scores["climb_unexc"] > scores["died_nokill"]
    assert scores["kill_hurt"] > scores["kill_died"] > scores["died_nokill"]
    # Excused climb-up (started in vital crisis) beats unexcused climb-up and dying, but stays below staying alive healthy
    s0_crisis = _state(floor=1, hp=2, food=1, drink=5, energy=5, pick=2, sword=2)
    f_climb_exc = bird_code_facts(s0_crisis, _state(floor=0, hp=8, food=8, drink=8, energy=8), ach_delta=0.0, kills_added=0, max_floor=1, deaths=0, explored_f0_end=40)
    assert bird_climb_excuse(s0) is None
    assert bird_climb_excuse(s0_crisis) is not None
    sc_exc = bird_code_score(f_climb_exc)[0]
    assert scores["idle"] > sc_exc > scores["climb_unexc"] > scores["died_nokill"]


def test_mask_post_leave_turn_log_and_end_warning():
    tlog = "\n".join([
        "t10 F1 (20,20) HP6 | MOVE_RIGHT: moved to F1 (20,21)",
        "t11 F1 (20,21) HP3 | DO: hit by zombie",
        "t12 F1 (20,21) HP0 | died; respawned on F0",
        "t13 F0 (24,24) HP9 | MOVE_LEFT: moved to F0 (24,23)",
        "t14 F0 (24,23) HP9 | DO: chopped tree",
        "t15 F0 (24,23) HP9 | MAKE_WOOD_PICKAXE: crafted",
    ])
    masked = mask_post_leave_turn_log(tlog, floor_start=1, floor_end=0, died=True)
    assert "t12 F1 (20,21) HP0" in masked
    assert "chopped tree" not in masked
    assert "MAKE_WOOD_PICKAXE" not in masked
    assert "3 subsequent upper-floor log line(s) omitted" in masked

    # Alive on start floor -> completely untouched
    assert mask_post_leave_turn_log(tlog, floor_start=1, floor_end=1, died=False) == tlog
    # Started on F0 -> untouched
    assert mask_post_leave_turn_log(tlog, floor_start=0, floor_end=0, died=True) == tlog

    f_died = bird_code_facts(_state(floor=1), _state(floor=0, hp=9, food=9, drink=9, energy=9), ach_delta=0.0, kills_added=0, max_floor=1, deaths=1)
    assert "respawn reset" in bird_end_warning(f_died)
    assert "RESPAWN RESET" in bird_facts_line(f_died)


def test_bird_cascade_caps():
    s0 = _state(floor=1, hp=8, food=7, drink=7, energy=7, pick=2, sword=2)
    f_climb = bird_code_facts(s0, _state(floor=0, hp=9, food=9, drink=9, energy=9), ach_delta=0.0, kills_added=0, max_floor=1, deaths=0)
    raw = {"progress": 0.72, "tactical": 0.80, "prospect": 0.85}
    capped, tags = apply_bird_cascade_caps(raw, f_climb)
    assert capped["progress"] <= 0.15
    assert capped["tactical"] <= 0.30
    assert capped["prospect"] <= 0.25
    assert "cap_unexc_climb_prog" in tags

    f_died_kill = bird_code_facts(s0, _state(floor=0), ach_delta=0.0, kills_added=1, max_floor=1, deaths=1)
    capped2, tags2 = apply_bird_cascade_caps({"progress": 0.55, "tactical": 0.60, "prospect": 0.70}, f_died_kill)
    assert capped2["progress"] == 0.55  # permanent kill credit preserved!
    assert capped2["prospect"] <= 0.25  # respawned naked on F0 -> prospect capped
    assert "cap_died_kill_prosp" in tags2

    f_down = bird_code_facts(s0, _state(floor=2), ach_delta=9.0, kills_added=0, max_floor=2, deaths=0)
    capped3, tags3 = apply_bird_cascade_caps({"progress": 0.50, "tactical": 0.70, "prospect": 0.40}, f_down)
    assert capped3["progress"] >= 0.85
    assert capped3["prospect"] >= 0.65
    assert "floor_down_prog" in tags3


def test_bird_judge_prompt_repeats_and_apply(tmp_path, monkeypatch):
    s0 = _state(floor=1, hp=8, food=7, drink=7, energy=7, pick=2, sword=2)
    facts_a = bird_code_facts(s0, _state(floor=1, hp=7, food=6, drink=6, energy=6, ladder_kills=1, explored_floor=65), ach_delta=0.0, kills_added=1, max_floor=1, deaths=0)
    facts_b = bird_code_facts(s0, _state(floor=0, hp=9, food=9, drink=9, energy=9, pick=0, sword=0), ach_delta=0.0, kills_added=0, max_floor=1, deaths=1)

    def make_trace(nid, facts, tlog):
        rewards = {}
        metrics = {}
        return SimpleNamespace(
            info={"craftax": {
                "node_id": nid, "parent": "root", "group_key": "g1", "depth": 2, "seed": 7, "turns": 15,
                "events": [], "turns_lost": {}, "turns_lost_total": 0, "turns_lost_of": 15,
                "record_before": "At F1 (20,20) HP8",
                "search_value_code": 10.0, "search_value": 10.0,
                "trajectory": {
                    "plan": "kill mobs on F1", "survival": "keep HP>4", "places": "F1 (20,20)",
                    "next_step": "open F1 ladder", "turn_log": tlog,
                    "record_end": "HP 9/9 Food 9/9",
                    "bird_mode": True, "bird_facts": facts, "bird_mask_leave": True, "bird_caps": True,
                    "notes_end": "PLAN:\n1. kill zombie\nSTATE:\nHP 7",
                },
            }},
            rewards=rewards,
            metrics=metrics,
            record_reward=lambda k, sc, w: rewards.__setitem__(k, (sc, w)),
            record_metrics=lambda d: metrics.update(d),
        )

    ta = make_trace("A1", facts_a, "t1 F1 (20,20) HP8 | DO: killed zombie")
    tb = make_trace("B1", facts_b, "t1 F1 (20,20) HP8 | hit\nt2 F0 (10,10) HP9 | DO: chopped tree")

    # Verify prompt hides post-death F0 tree-chopping
    judge = CraftaxBirdTrajectoryJudge(CrafterJudgeConfig(model="stub"))
    prompt = judge.build_messages(infos=[ta.info["craftax"], tb.info["craftax"]])
    assert "chopped tree" not in prompt
    assert "RESPAWN RESET" in prompt
    assert "killed zombie" in prompt

    # Stub 2-pass repeat calls with slightly different continuous scores (ERA-U repeats=2)
    replies = [
        json.dumps({"verdicts": [
            {"branch": "A", "worked_on": "killed zombie on F1", "progress": 0.80, "tactical": 0.70, "prospect": 0.76, "notes": 3},
            {"branch": "B", "worked_on": "died on F1", "progress": 0.60, "tactical": 0.70, "prospect": 0.80, "notes": 1},
        ]}),
        json.dumps({"verdicts": [
            {"branch": "A", "worked_on": "killed zombie on F1", "progress": 0.84, "tactical": 0.74, "prospect": 0.80, "notes": 3},
            {"branch": "B", "worked_on": "died on F1", "progress": 0.50, "tactical": 0.60, "prospect": 0.70, "notes": 1},
        ]}),
    ]
    calls = {"n": 0}

    async def fake_complete(self, messages, parse=None):
        idx = calls["n"]
        calls["n"] += 1
        resp = SimpleNamespace(text=replies[idx % len(replies)], usage=None)
        resp.parsed = parse(resp) if parse else None
        return resp

    monkeypatch.setattr(CraftaxBirdTrajectoryJudge, "complete", fake_complete)
    rv = GroupRendezvous(str(tmp_path / "rv"), size=2, timeout_s=5.0, poll_s=0.05)
    log_path = str(tmp_path / "ep.jsonl")

    async def run():
        return await asyncio.gather(
            judge_trajectory_group(rv, judge, ta, weight=1.0, gate=None, episode_log=log_path, search_weight=1.0, notes_weight=0.25, repeats=2),
            judge_trajectory_group(rv, judge, tb, weight=1.0, gate=None, episode_log=log_path, search_weight=1.0, notes_weight=0.25, repeats=2),
        )

    sa, sb = asyncio.run(run())
    assert calls["n"] == 2  # 2 repeat passes ran for the group!
    # Branch A averaged (0.80+0.84)/2=0.82, (0.70+0.74)/2=0.72, (0.76+0.80)/2=0.78
    assert abs(sa - bird_llm_score({"progress": 0.82, "tactical": 0.72, "prospect": 0.78})) < 1e-4
    # Branch B died with 0 kills -> cascade caps clamped progress<=0.15, tactical<=0.35, prospect<=0.18!
    assert sb <= 0.25
    assert sa > sb + 0.5
    assert ta.info["craftax"]["search_value"] == pytest.approx(10.0 + PROSPECT_MAX * 0.78)
    assert tb.info["craftax"]["search_value"] <= 10.0 + PROSPECT_MAX * 0.18 + 1e-6
    assert ta.metrics["trajectory_repeats"] == 2.0
    assert tb.metrics["trajectory_bird_caps"] == 3.0


def test_config_validation_and_failure_classification():
    cfg = CraftaxEnvConfig(
        segment_turns=40, bird_code_weight=1.0, trajectory_weight=1.0,
        trajectory_bird=True, trajectory_repeats=2, judge_search_weight=0.5,
        judge=CrafterJudgeConfig(model="stub"),
    )
    assert cfg.trajectory_bird is True
    assert cfg.bird_code_weight == 1.0
    assert classify_judge_failure("json validation error") == "unparsed"
    assert classify_judge_failure("trajectory verdict covers branches ['A'], expected ['A', 'B']") == "missing_branch"
    assert classify_judge_failure("429 rate limit") == "backend_error"
