"""Unit tests for Per-Floor Partitioned Coordinated Contrastive Reflection & BIRD Reflection Judge (`craftax_env.strategy`)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from craftax_env import brief, strategy
from craftax_env.taskset import CraftaxEnv, CraftaxEnvConfig
from crafter_env.capi import CrafterJudgeConfig


def test_strategy_storage_scopes_per_floor_caps_and_isolation(tmp_path):
    # Per-world scope isolates seeds; global scope shares one file across seeds
    s_w1 = strategy.open_strategy(str(tmp_path), 101, scope="world")
    s_w2 = strategy.open_strategy(str(tmp_path), 202, scope="world")
    ok, _ = strategy.apply_strategy_tip(s_w1, category="GENERAL", tip="Craft a wood pickaxe before mining stone.")
    assert ok
    assert len(strategy.strategy_of(s_w1.read())["GENERAL"]) == 1
    assert len(strategy.strategy_of(s_w2.read())["GENERAL"]) == 0

    # Duplicate rejected (Jaccard >= 0.55), coord leak rejected
    ok_dup, _ = strategy.apply_strategy_tip(s_w1, category="GENERAL", tip="Craft a wood pickaxe before mining stone now.")
    assert not ok_dup
    ok_coord, _ = strategy.apply_strategy_tip(s_w1, category="F1", tip="Go to F1 (24,18) for the chest.")
    assert not ok_coord

    # GENERAL FIFO cap = 6 (push 7 distinct rules -> oldest evicted)
    gen_tips = [
        "Drink water from ponds when thirst drops low.",
        "Hunt cows or harvest plants to restore hunger.",
        "Enclose yourself with stone walls before sleeping underground.",
        "Stand adjacent to a crafting table before making tools.",
        "Using DO directly on a crafting table destroys it.",
        "Arrows require one wood and one stone at a table.",
        "Sleeping multiplies incoming melee enemy damage significantly.",
    ]
    for tip in gen_tips:
        added, _ = strategy.apply_strategy_tip(s_w1, category="GENERAL", tip=tip)
        assert added
    gen = strategy.strategy_of(s_w1.read())["GENERAL"]
    assert len(gen) == 6
    assert not any("wood pickaxe" in x for x in gen)
    assert not any("Drink water" in x for x in gen)
    assert "Sleeping" in gen[-1]

    # Per-floor FIFO cap = 8 AND strict floor isolation (filling F0 NEVER evicts F1!)
    assert strategy.apply_strategy_tip(s_w1, category="F1", tip="Open dungeon chests on F1 to obtain a bow and arrows.")[0]
    f0_tips = [
        "Chop surface trees for wood before placing a crafting table.",
        "Mine surface stone outcrops to upgrade to a stone pickaxe.",
        "Smelt iron ore beside a furnace to craft an iron sword.",
        "Locate the overworld down ladder early to prepare descent.",
        "Harvest ripe grass plants to keep hunger topped up outdoors.",
        "Bridge shallow overworld rivers with stone blocks to cross safely.",
        "Avoid fighting zombies at night without a stone sword equipped.",
        "Collect coal veins outdoors to craft torches before descending deep.",
        "Craft iron armour outdoors to reduce melee damage in dungeons.",
    ]
    for tip in f0_tips:
        assert strategy.apply_strategy_tip(s_w1, category="F0", tip=tip)[0]
    board_w1 = strategy.strategy_of(s_w1.read())
    assert len(board_w1["F0"]) == 8
    assert "Chop surface trees" not in board_w1["F0"][0]
    assert "iron armour" in board_w1["F0"][-1]
    assert len(board_w1["F1"]) == 1 and "bow and arrows" in board_w1["F1"][0]

    # Floor-scoped rendering injects ONLY GENERAL + current floor F{f} (<= 14 rules)
    sec_f1 = strategy.strategy_prompt_section(board_w1, floor=1)
    assert "GENERAL:" in sec_f1 and "F1:" in sec_f1 and "F0:" not in sec_f1
    assert "bow and arrows" in sec_f1 and "iron armour" not in sec_f1
    assert len(strategy.visible_rules_for_floor(board_w1, floor=1)) == 7  # 6 GENERAL + 1 F1
    assert len(strategy.visible_rules_for_floor(board_w1, floor=2)) == 6  # 6 GENERAL + 0 F2

    # Global scope shared across seeds
    g1 = strategy.open_strategy(str(tmp_path), 101, scope="global")
    g2 = strategy.open_strategy(str(tmp_path), 202, scope="global")
    assert strategy.apply_strategy_tip(g1, category="F2", tip="Place torches on walkable tiles in dark F2 caves.")[0]
    assert len(strategy.strategy_of(g2.read())["F2"]) == 1


def test_legacy_four_bucket_backward_compatibility():
    legacy_doc = {
        "version": 5,
        "strategy": {
            "PROGRESSION": ["Craft a wood pickaxe before mining stone."],
            "COMBAT": ["On F1, open the dungeon chest for a bow and arrows."],
            "SURVIVAL": ["Drink water from ponds when thirst is low."],
            "FLOOR": [
                "On F1+, kill 8 enemies to unlock the down-ladder.",
                "Place torches on path tiles to illuminate dark F2 caves.",
            ],
        },
    }
    migrated = strategy.strategy_of(legacy_doc)
    assert "Craft a wood pickaxe before mining stone." in migrated["GENERAL"]
    assert "Drink water from ponds when thirst is low." in migrated["GENERAL"]
    assert "On F1+, kill 8 enemies to unlock the down-ladder." in migrated["GENERAL"]
    assert "On F1, open the dungeon chest for a bow and arrows." in migrated["F1"]
    assert "Place torches on path tiles to illuminate dark F2 caves." in migrated["F2"]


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


def test_parse_and_bird_reflection_scoring_3level_accuracy_and_none_missed():
    raw_good = "<memory>\nCATEGORY: F1\nTIP: Open chests on F1 to get a bow and shoot knights safely from range.\n</memory>"
    raw_partial = "<memory>\nCATEGORY: GENERAL\nTIP: Read books before casting fireball, as unlearned spells waste turns and energy.\n</memory>"
    raw_halluc = "<memory>\nCATEGORY: GENERAL\nTIP: Potions revive allies who are still alive after defeat.\n</memory>"
    raw_wrong_cat = "<memory>\nCATEGORY: GENERAL\nTIP: On F1, open the dungeon chest immediately for a bow.\n</memory>"
    raw_dup_sib = "<memory>\nCATEGORY: Floor 1\nTIP: Loot F1 chests for a bow to shoot knights from distance.\n</memory>"
    raw_none = "<memory>\nCATEGORY: NONE\nTIP: none\n</memory>"

    cands = [{"raw": r, "parsed": strategy.parse_strategy_reply(r, floor=1)} for r in (raw_good, raw_partial, raw_halluc, raw_wrong_cat, raw_dup_sib, raw_none)]
    assert all(c["parsed"]["ok"] for c in cands)
    assert cands[4]["parsed"]["category"] == "F1"  # "Floor 1" normalized cleanly to "F1"
    assert cands[-1]["parsed"]["is_none"]

    verdict_json = {
        "nothing_new_in_digest": False,
        "items": [
            {"id": "C1", "accuracy": 2, "novel": True, "category_ok": True, "value": 0.90, "duplicate_of": None, "why": "accurate"},
            {"id": "C2", "accuracy": 1, "novel": True, "category_ok": True, "value": 0.70, "duplicate_of": None, "why": "minor slip on energy"},
            {"id": "C3", "accuracy": 0, "novel": True, "category_ok": True, "value": 0.0, "duplicate_of": None, "why": "hallucinated"},
            {"id": "C4", "accuracy": 2, "novel": True, "category_ok": True, "value": 0.85, "duplicate_of": None, "why": "llm missed floor scope"},
            {"id": "C5", "accuracy": 2, "novel": False, "category_ok": True, "value": 0.80, "duplicate_of": "C1", "why": "sibling dup"},
            {"id": "C6", "accuracy": 2, "novel": False, "category_ok": True, "value": 0.0, "duplicate_of": None, "why": "none"},
        ],
    }
    scored, winner = strategy.score_bird_reflection_batch(cands, verdict_json, commit_threshold=0.78, floor=1)
    assert winner == 0  # C1 wins and commits
    assert scored[0]["score"] > 0.90 and scored[0]["pass"] is True
    assert 0.40 <= scored[1]["score"] <= 0.55 and scored[1]["pass"] is False  # partial accuracy=1 gets GRPO credit, never commits!
    assert scored[2]["score"] == 0.0 and scored[2]["pass"] is False  # hallucination hard 0
    assert scored[3]["cap"] == "wrong_category" and scored[3]["pass"] is False  # deterministic guard caught "On F1" in GENERAL!
    assert scored[4]["score"] == scored[0]["score"] and scored[4]["cap"] == "sibling_dup_inherited"  # order-invariant GRPO credit!
    # none_missed is lowered to 0.15 so partial_accuracy_1 (~0.49) & clean (~0.95) decisively beat lazy NONE!
    assert scored[5]["score"] == 0.15 and scored[5]["is_none"] is True and scored[5]["cap"] == "none_missed"

    # Honest none when nothing_new_in_digest=True STILL scores 0.65 (beats junk/dups)
    scored_empty, win_empty = strategy.score_bird_reflection_batch(
        [cands[5], cands[2]],
        {"nothing_new_in_digest": True, "items": [{"id": "C2", "accuracy": 0, "novel": False, "category_ok": True, "value": 0.0}]},
        floor=1,
    )
    assert win_empty is None and scored_empty[0]["score"] == 0.65 and scored_empty[0]["cap"] == "none_ok" and scored_empty[1]["score"] == 0.0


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

    raw1 = "<memory>\nCATEGORY: F2\nTIP: Place torches only on walkable floor tiles such as grass, sand, or path.\n</memory>"
    raw2 = "<memory>\nCATEGORY: F1\nTIP: Go to F1 (12,34) to find a fountain.\n</memory>"
    infos = [
        {"node_id": "n1", "start_floor": 2, "trajectory": {"seed": 42}, "write": {"mode": "strategy_reflect", "floor": 2, "raw": raw1, "parsed": strategy.parse_strategy_reply(raw1, floor=2), "digest": "d"}},
        {"node_id": "n2", "start_floor": 2, "trajectory": {"seed": 42}, "write": {"mode": "strategy_reflect", "floor": 2, "raw": raw2, "parsed": strategy.parse_strategy_reply(raw2, floor=2), "digest": "d"}},
    ]
    verdicts = asyncio.run(env._check_writes(infos, gate=None, price=None, costs=None))
    assert verdicts is not None and len(verdicts) == 2
    assert verdicts[0]["entered"] is True and verdicts[0]["score"] == 0.85
    assert verdicts[1]["entered"] is False and verdicts[1]["score"] == 0.0
    # Verify persisted to global.json under F2
    g = strategy.strategy_of(strategy.open_strategy(str(tmp_path), 999, scope="global").read())
    assert len(g["F2"]) == 1 and "walkable floor tiles" in g["F2"][0]


def test_disguised_coords_cross_floor_mislabelling_and_paraphrase_dedup():
    # 1. Disguised coordinates blocked deterministically
    board = strategy.empty_strategy()
    board["F2"].append("Place torches only on grass, sand, or path tiles.")
    for bad in (
        "Navigate to F4 row 18 col 22 to find the vault chest safely.",
        "Walk to r=12 c=34 before fighting enemies.",
        "Move to x=5, y=9 to find the ladder.",
    ):
        parsed = {"ok": True, "is_none": False, "category": "F2", "tip": bad}
        admitted, sc, why = strategy.code_only_strategy_check(parsed, board, floor=2)
        assert not admitted and sc == 0.0 and why == "code_leak_or_filler"

    # 2. Cross-floor mislabeling & single-floor rule smuggled into GENERAL blocked deterministically
    wrong_floor = {"ok": True, "is_none": False, "category": "F0", "tip": "On F2, place a torch on path before exploring dark caves."}
    admitted, _, why = strategy.code_only_strategy_check(wrong_floor, strategy.empty_strategy(), floor=0)
    assert not admitted and why == "wrong_category"

    smuggled_gen = {"ok": True, "is_none": False, "category": "GENERAL", "tip": "On F1, open chests to get a bow quickly."}
    admitted_g, _, why_g = strategy.code_only_strategy_check(smuggled_gen, strategy.empty_strategy(), floor=1)
    assert not admitted_g and why_g == "wrong_category"

    # Multi-floor F1+ rule in GENERAL is allowed
    multi_floor_gen = {"ok": True, "is_none": False, "category": "GENERAL", "tip": "On F1+, defeat eight enemies to unlock the down ladder."}
    assert strategy.code_only_strategy_check(multi_floor_gen, strategy.empty_strategy(), floor=1)[0]

    # 3. Dedup is floor-scoped: an F0 rule does NOT block an F1 rule, while GENERAL + F2 dedup catches paraphrases
    assert strategy.is_near_duplicate(
        "Place torches only on grass, sand, or path tiles.",
        "Torches can only be placed on walkable tiles like grass, sand, or path.",
    )
    assert not strategy.is_near_duplicate(
        "Place torches only on grass, sand, or path tiles.",
        "Placing a torch illuminates 64 surrounding cells on dark dungeon floors.",
    )
    dup_f2 = {"ok": True, "is_none": False, "category": "F2", "tip": "Torches can only be placed on walkable tiles like grass, sand, or path."}
    assert strategy.code_only_strategy_check(dup_f2, board, floor=2) == (False, 0.10, "dup_existing")
    same_in_f3 = {"ok": True, "is_none": False, "category": "F3", "tip": "Torches can only be placed on walkable tiles like grass, sand, or path."}
    assert strategy.code_only_strategy_check(same_in_f3, board, floor=3)[0] is True


def test_e2e_play_segment_and_finalize_strategy_reflect(tmp_path, monkeypatch):
    """Full end-to-end 2-branch play_segment() + finalize() with production birdreflect config.

    Exercises _reflect_rendezvous().meet(), floor-scoped reflection prompt (GENERAL | F0),
    shared Contrastive Digest generation, policy <memory> reflection turn, _trajectory_rendezvous(),
    CraftaxBirdTrajectoryJudge, _check_strategy_writes(), code_board_obs landmark writing,
    CraftaxMemoryWriter (BIRD Reflection Judge), strategy commit, and per-term write routing.
    """
    import json
    from contextlib import asynccontextmanager

    from test_segments import ACTIONS, FakeTrace, NOTES, make
    from craftax_env.taskset import child_task
    from craftax_env.trajectory import CraftaxBirdTrajectoryJudge, CraftaxMemoryWriter

    class ReflectPlayer:
        def __init__(self, trace_id: str, memory_reply: str, terminate_on_turn: int | None = None):
            self.trace_id = trace_id
            self.memory_reply = memory_reply
            self.terminate_on_turn = terminate_on_turn
            self.prompts: list[str] = []

        @asynccontextmanager
        async def interaction(self, task, **_kwargs):
            trace = FakeTrace(self.trace_id)
            trace.nodes = []
            player = self

            class Interaction:
                def __init__(self):
                    self.trace = trace
                    self.n = 0

                async def turn(self, message=None):
                    player.prompts.append(message or "")
                    self.n += 1
                    trace.nodes.append(SimpleNamespace(sampled=True))
                    if player.terminate_on_turn is not None and self.n >= player.terminate_on_turn:
                        return SimpleNamespace(last_reply="", terminated=True)
                    if (message or "").startswith("END OF SEGMENT"):
                        reply = NOTES
                    elif "STRATEGY GUIDE REFLECTION" in (message or ""):
                        reply = player.memory_reply
                    else:
                        reply = ACTIONS[(self.n - 1) % len(ACTIONS)]
                    return SimpleNamespace(last_reply=reply, terminated=False)

            yield Interaction()

    async def fake_bird_traj(self, messages, parse=None, **_kwargs):
        payload = json.dumps({
            "verdicts": [
                {"branch": "A", "worked_on": "progressed", "progress": 0.75, "tactical": 0.80, "prospect": 0.75, "notes": 2, "mem_use": 0.60},
                {"branch": "B", "worked_on": "slower", "progress": 0.45, "tactical": 0.55, "prospect": 0.50, "notes": 1, "mem_use": 0.40},
            ]
        })
        resp = SimpleNamespace(text=payload, usage=None)
        resp.parsed = parse(resp) if parse else None
        return resp

    captured_judge_prompts: list[str] = []

    async def fake_reflect_judge(self, messages, parse=None, **_kwargs):
        captured_judge_prompts.append(str(messages))
        payload = json.dumps({
            "nothing_new_in_digest": False,
            "items": [
                {"id": "C1", "accuracy": 2, "novel": True, "category_ok": True, "value": 0.92, "duplicate_of": None, "why": "verified"},
                {"id": "C2", "accuracy": 1, "novel": True, "category_ok": True, "value": 0.60, "duplicate_of": None, "why": "partial"},
            ],
        })
        resp = SimpleNamespace(text=payload, usage=None)
        resp.parsed = parse(resp) if parse else None
        return resp

    monkeypatch.setattr(CraftaxBirdTrajectoryJudge, "complete", fake_bird_traj)
    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_reflect_judge)

    task, env = make(
        tmp_path,
        segment_turns=2,
        tree_depth=0,
        judge_group_size=2,
        judge_group_timeout_s=15.0,
        judge=CrafterJudgeConfig(model="stub"),
        world_brief=True,
        world_brief_mode="board",
        world_board_code_ml=True,
        world_board_judge=True,
        memory_writer="policy",
        strategy_reflect=True,
        strategy_scope="global",
        write_weight=0.4,
        trajectory_weight=1.0,
        trajectory_bird=True,
        trajectory_bird_mem_use=True,
        bird_code_weight=1.0,
        bird_mem_use_weight=0.5,
        code_facts=True,
        notes_state=True,
        plan_places=True,
        plan_next=True,
        trajectory_notes_grade=True,
        train_on_notes=True,
    )
    # Give both siblings the same parent node so group_key(node) matches
    shared_task = child_task(task, {"id": "root-grp-1", "parent": None, "depth": 0, "state_path": None, "summary": None})

    p1 = ReflectPlayer("branch-1", "<memory>\nCATEGORY: GENERAL\nTIP: Craft a wood pickaxe before mining stone.\n</memory>")
    p2 = ReflectPlayer("branch-2", "<memory>\nCATEGORY: F0\nTIP: Drink from overworld water tiles before thirst drops low.\n</memory>")

    async def run_two():
        out1, out2 = await asyncio.gather(
            env.play_segment(shared_task, p1),
            env.play_segment(shared_task, p2),
        )
        await asyncio.gather(
            env.finalize(shared_task, SimpleNamespace(traces=[out1["trace"]])),
            env.finalize(shared_task, SimpleNamespace(traces=[out2["trace"]])),
        )
        return out1, out2

    out1, out2 = asyncio.run(run_two())

    # Both siblings must have received a floor-scoped (GENERAL + F0) Contrastive Digest prompt and recorded all rewards
    for p, out in ((p1, out1), (p2, out2)):
        refl_prompts = [pr for pr in p.prompts if "STRATEGY GUIDE REFLECTION" in pr]
        assert refl_prompts and "CATEGORY: GENERAL | F0" in refl_prompts[0], f"missing floor-scoped prompt: {refl_prompts}"
        tr = out["trace"]
        assert "write" in tr.rewards and tr.rewards["write"] > 0.0, f"missing/zero write reward: {tr.rewards}"
        assert "trajectory" in tr.rewards, f"missing trajectory reward: {tr.rewards}"
        assert "bird_code" in tr.rewards, f"missing bird_code reward: {tr.rewards}"
        assert "notes" in tr.rewards, f"missing notes reward: {tr.rewards}"
        assert tr.info.get("term_routing", {}).get("write"), f"missing write term_routing: {tr.info.get('term_routing')}"

    # Verify BIRD Reflection Judge received floor-scoped (GENERAL + F0) guide
    assert captured_judge_prompts and "GENERAL + F0" in captured_judge_prompts[0]

    # Winning tip must be persisted to world_strategy/global.json under GENERAL
    g = strategy.strategy_of(strategy.open_strategy(str(tmp_path / "state"), 999, scope="global").read())
    assert any("wood pickaxe" in t.lower() for t in g["GENERAL"]), f"strategy not persisted: {g}"

    # Verify code_board_obs survived trajectory rendezvous and updated world_brief/<seed>.json
    seed_val = int(shared_task.data.info["seed"])
    brief_doc = brief.open_briefs(str(tmp_path / "state"), seed_val).read()
    assert brief_doc.get("version", 0) >= 1 and brief.board_of(brief_doc)["milestone"], f"world_brief milestone not updated: {brief_doc}"

    # Also verify mark_gone path: 1 sibling terminates on turn 1, surviving sibling does NOT hang!
    gone_task = child_task(task, {"id": "root-grp-2", "parent": None, "depth": 0, "state_path": None, "summary": None})
    p_dead = ReflectPlayer("branch-dead", "", terminate_on_turn=1)
    p_alive = ReflectPlayer("branch-alive", "<memory>\nCATEGORY: NONE\nTIP: none\n</memory>")

    async def run_with_gone():
        return await asyncio.wait_for(
            asyncio.gather(env.play_segment(gone_task, p_dead), env.play_segment(gone_task, p_alive)),
            timeout=10.0,
        )

    out_dead, out_alive = asyncio.run(run_with_gone())
    assert not any("STRATEGY GUIDE REFLECTION" in pr for pr in p_dead.prompts)
    assert any("STRATEGY GUIDE REFLECTION" in pr for pr in p_alive.prompts)
