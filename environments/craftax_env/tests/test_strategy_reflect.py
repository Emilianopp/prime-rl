"""Unit tests for Coordinated Contrastive Reflection & BIRD Reflection Judge (`craftax_env.strategy`)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from craftax_env import bird, strategy
from craftax_env.taskset import CraftaxEnv, CraftaxEnvConfig
from crafter_env.capi import CrafterJudgeConfig


def test_strategy_storage_scopes_and_caps(tmp_path):
    # Per-world scope isolates seeds; global scope shares one file across seeds
    s_w1 = strategy.open_strategy(str(tmp_path), 101, scope="world")
    s_w2 = strategy.open_strategy(str(tmp_path), 202, scope="world")
    ok, _ = strategy.apply_strategy_tip(s_w1, category="PROGRESSION", tip="Craft a wood pickaxe before mining stone.")
    assert ok
    assert len(strategy.strategy_of(s_w1.read())["PROGRESSION"]) == 1
    assert len(strategy.strategy_of(s_w2.read())["PROGRESSION"]) == 0

    # Duplicate rejected (Jaccard >= 0.55), coord leak rejected, SURVIVAL capped at 2 (FIFO)
    ok_dup, _ = strategy.apply_strategy_tip(s_w1, category="PROGRESSION", tip="Craft a wood pickaxe before mining stone now.")
    assert not ok_dup
    ok_coord, _ = strategy.apply_strategy_tip(s_w1, category="FLOOR", tip="Go to F1 (24,18) for the chest.")
    assert not ok_coord

    for tip in (
        "Drink water from ponds when thirst drops low.",
        "Hunt cows or harvest plants to restore hunger.",
        "Enclose yourself with stone walls before sleeping underground.",
    ):
        added, _ = strategy.apply_strategy_tip(s_w1, category="SURVIVAL", tip=tip)
        assert added
    surv = strategy.strategy_of(s_w1.read())["SURVIVAL"]
    assert len(surv) == 2 and "cows" in surv[0] and "sleeping" in surv[1]

    # Global scope shared across seeds
    g1 = strategy.open_strategy(str(tmp_path), 101, scope="global")
    g2 = strategy.open_strategy(str(tmp_path), 202, scope="global")
    assert strategy.apply_strategy_tip(g1, category="COMBAT", tip="Use bow and arrows against ranged monsters.")[0]
    assert len(strategy.strategy_of(g2.read())["COMBAT"]) == 1


def test_contrastive_digest_zero_leak_and_attempt_digest():
    items = [
        strategy.branch_digest_item(
            node_id="b1", start_floor=1, end_floor=1, max_floor=1,
            achievements_before=["enter_dungeon"], achievements_after=["enter_dungeon", "find_bow", "fire_bow"],
            kills=2, died=False, turns_lost_total=5, turns_lost={"bump": {"blocked by wall": 5}},
            events=["turn 10: DO: used on chest at F1 (14,22): bow +1, arrows +4", "turn 12: SHOOT_ARROW: killed mob"],
            record_before="You are at F1 (10,10)\nHP: 9/9 Food: 8/9\n[Equipment] Stone Sword",
            record_end="You are at F1 (15,20)\nHP: 7/9 Food: 7/9\n[Equipment] Stone Sword | Bow",
        ),
        strategy.branch_digest_item(
            node_id="b2", start_floor=1, end_floor=0, max_floor=1,
            achievements_before=["enter_dungeon"], achievements_after=["enter_dungeon"],
            kills=0, died=True, turns_lost_total=18, turns_lost={"do": {"no effect on path": 12}},
            events=["turn 5: PLACE_TABLE: nothing placed at F1 (11,11): needs 2 wood (you have 1)", "turn 19: died on F1"],
            record_before="You are at F1 (10,10)\nHP: 9/9 Food: 8/9\n[Equipment] Stone Sword",
            record_end="You are at F0 (24,24)\nHP: 9/9\n[Equipment] No Sword",
        ),
    ]
    digest = strategy.build_contrastive_digest(items, k_best=1, k_worst=1)
    assert "HIGHER-OUTCOME" in digest and "LOWER-OUTCOME/FAILED" in digest
    assert "(14,22)" not in digest and "(10,10)" not in digest and "(11,11)" not in digest
    assert "used on chest" in digest and "needs 2 wood" in digest

    att_digest = strategy.build_attempt_digest(items, max_segs=2)
    assert "Completed Attempt Summary" in att_digest and "used on chest" in att_digest


def test_parse_and_bird_reflection_scoring_3level_accuracy():
    raw_good = "<memory>\nCATEGORY: COMBAT\nTIP: Use bow and arrows to kill knights safely from range.\n</memory>"
    raw_partial = "<memory>\nCATEGORY: PROGRESSION\nTIP: Read books before casting fireball, as unlearned spells waste turns and energy.\n</memory>"
    raw_halluc = "<memory>\nCATEGORY: COMBAT\nTIP: Potions revive allies who are still alive after defeat.\n</memory>"
    raw_wrong_cat = "<memory>\nCATEGORY: SURVIVAL\nTIP: Stand on the down-ladder tile before using DESCEND.\n</memory>"
    raw_dup_sib = "<memory>\nCATEGORY: COMBAT\nTIP: Shoot arrows with a bow to defeat knights safely from distance.\n</memory>"
    raw_none = "<memory>\nCATEGORY: NONE\nTIP: none\n</memory>"

    cands = [{"raw": r, "parsed": strategy.parse_strategy_reply(r)} for r in (raw_good, raw_partial, raw_halluc, raw_wrong_cat, raw_dup_sib, raw_none)]
    assert all(c["parsed"]["ok"] for c in cands)
    assert cands[-1]["parsed"]["is_none"]

    verdict_json = {
        "nothing_new_in_digest": False,
        "items": [
            {"id": "C1", "accuracy": 2, "novel": True, "category_ok": True, "value": 0.90, "duplicate_of": None, "why": "accurate"},
            {"id": "C2", "accuracy": 1, "novel": True, "category_ok": True, "value": 0.70, "duplicate_of": None, "why": "minor slip on energy"},
            {"id": "C3", "accuracy": 0, "novel": True, "category_ok": True, "value": 0.0, "duplicate_of": None, "why": "hallucinated"},
            {"id": "C4", "accuracy": 2, "novel": True, "category_ok": True, "value": 0.85, "duplicate_of": None, "why": "llm missed cat"},
            {"id": "C5", "accuracy": 2, "novel": False, "category_ok": True, "value": 0.80, "duplicate_of": "C1", "why": "sibling dup"},
            {"id": "C6", "accuracy": 2, "novel": False, "category_ok": True, "value": 0.0, "duplicate_of": None, "why": "none"},
        ],
    }
    scored, winner = strategy.score_bird_reflection_batch(cands, verdict_json, commit_threshold=0.78)
    assert winner == 0  # C1 wins and commits
    assert scored[0]["score"] > 0.90 and scored[0]["pass"] is True
    assert 0.40 <= scored[1]["score"] <= 0.55 and scored[1]["pass"] is False  # partial accuracy=1 gets GRPO credit, never commits!
    assert scored[2]["score"] == 0.0 and scored[2]["pass"] is False  # hallucination hard 0
    assert scored[3]["cap"] == "wrong_category" and scored[3]["pass"] is False  # deterministic SURVIVAL guard caught DESCEND!
    assert scored[4]["score"] == scored[0]["score"] and scored[4]["cap"] == "sibling_dup_inherited"  # order-invariant GRPO credit!
    assert scored[5]["score"] == 0.40 and scored[5]["is_none"] is True

    # Honest none when nothing_new_in_digest=True scores 0.65 (beats junk/dups)
    scored_empty, win_empty = strategy.score_bird_reflection_batch([cands[5], cands[2]], {"nothing_new_in_digest": True, "items": [{"id": "C2", "accuracy": 0, "novel": False, "category_ok": True, "value": 0.0}]})
    assert win_empty is None and scored_empty[0]["score"] == 0.65 and scored_empty[1]["score"] == 0.0


def test_config_validation_and_check_strategy_writes_code_only(tmp_path):
    with pytest.raises(ValueError, match="strategy_reflect"):
        CraftaxEnvConfig(segment_turns=40, state_dir=str(tmp_path), strategy_reflect=True)

    cfg = CraftaxEnvConfig(
        segment_turns=40,
        state_dir=str(tmp_path),
        world_brief=True,
        world_brief_mode="board",
        world_board_code_ml=True,
        world_board_judge=False,
        memory_writer="policy",
        strategy_reflect=True,
        strategy_scope="global",
        judge=CrafterJudgeConfig(model="stub"),
    )
    env = CraftaxEnv.__new__(CraftaxEnv)
    env.config = cfg

    raw1 = "<memory>\nCATEGORY: FLOOR\nTIP: Place torches only on walkable floor tiles such as grass, sand, or path.\n</memory>"
    raw2 = "<memory>\nCATEGORY: SURVIVAL\nTIP: Go to F1 (12,34) to find a fountain.\n</memory>"
    infos = [
        {"node_id": "n1", "trajectory": {"seed": 42}, "write": {"mode": "strategy_reflect", "raw": raw1, "parsed": strategy.parse_strategy_reply(raw1), "digest": "d"}},
        {"node_id": "n2", "trajectory": {"seed": 42}, "write": {"mode": "strategy_reflect", "raw": raw2, "parsed": strategy.parse_strategy_reply(raw2), "digest": "d"}},
    ]
    verdicts = asyncio.run(env._check_writes(infos, gate=None, price=None, costs=None))
    assert verdicts is not None and len(verdicts) == 2
    assert verdicts[0]["entered"] is True and verdicts[0]["score"] == 0.85
    assert verdicts[1]["entered"] is False and verdicts[1]["score"] == 0.0
    # Verify persisted to global.json
    g = strategy.strategy_of(strategy.open_strategy(str(tmp_path), 999, scope="global").read())
    assert len(g["FLOOR"]) == 1 and "walkable floor tiles" in g["FLOOR"][0]


def test_disguised_coords_and_category_smuggling_and_paraphrase_dedup():
    # 1. Disguised coordinates blocked deterministically
    board = strategy.empty_strategy()
    board["FLOOR"].append("Place torches only on grass, sand, or path tiles.")
    for bad in (
        "Navigate to F4 row 18 col 22 to find the vault chest safely.",
        "Walk to r=12 c=34 before fighting enemies.",
        "Move to x=5, y=9 to find the ladder.",
    ):
        parsed = {"ok": True, "is_none": False, "category": "FLOOR", "tip": bad}
        admitted, sc, why = strategy.code_only_strategy_check(parsed, board)
        assert not admitted and sc == 0.0 and why == "code_leak_or_filler"

    # 2. Pure torch/darkness lighting smuggled into COMBAT is blocked deterministically
    smuggled = {"ok": True, "is_none": False, "category": "COMBAT", "tip": "Place a torch on path before exploring dark caves to illuminate 64 cells."}
    admitted, sc, why = strategy.code_only_strategy_check(smuggled, strategy.empty_strategy())
    assert not admitted and why == "wrong_category"
    # Legitimate combat tip mentioning darkness/torches + enemies is still allowed
    legit_combat = {"ok": True, "is_none": False, "category": "COMBAT", "tip": "Place a torch before fighting orc mages in dark caves."}
    admitted2, _, _ = strategy.code_only_strategy_check(legit_combat, strategy.empty_strategy())
    assert admitted2

    # 3. Domain-agnostic paraphrase/containment dedup blocks torch paraphrases while keeping distinct illumination fact
    assert strategy.is_near_duplicate(
        "Place torches only on grass, sand, or path tiles.",
        "Torches can only be placed on walkable tiles like grass, sand, or path.",
    )
    assert not strategy.is_near_duplicate(
        "Place torches only on grass, sand, or path tiles.",
        "Placing a torch illuminates 64 surrounding cells on dark dungeon floors.",
    )
