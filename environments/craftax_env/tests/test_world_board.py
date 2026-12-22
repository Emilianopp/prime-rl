"""Tests for craftax-4b-worldmem: additive single-world collaborative memory (`world_brief_mode = "board"`),
clean PLAN+STATE notes without rule_book, non-guided `plan_next`, and `trajectory_plan_choice`."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from craftax_env import brief, glyph, segments
from craftax_env.adherence import FLOOR_ENTRY
from craftax_env.plan_check import check_plan
from craftax_env.trajectory import CraftaxMemoryWriter, CraftaxTrajectoryJudge, judge_trajectory_group
from crafter_env.capi import CrafterJudgeConfig
from crafter_env.judge import GroupRendezvous

from test_segments import ACTIONS, FakeTrace, make

PLAN_STATE_NOTES = """\
<notes>
PLAN:
1. collect_wood from trees nearby - done when Wood:3
2. place_table on open grass - done when table placed
STATE:
west path blocked by water
</notes>"""


def test_board_write_parsing_and_deterministic_checks(tmp_path):
    # parsing: clean, markdown/plural, omitted slot -> "", keep/none -> "", unreadable -> None
    got = segments.read_board_write(
        "<memory>\n**MILESTONE:** enter_dungeon: find open ladder.\n"
        "LANDMARKS: - F0 (12,14): coal vein\n"
        "LESSON: none\n</memory>"
    )
    assert got == {"milestone": "enter_dungeon: find open ladder.", "landmark": "F0 (12,14): coal vein", "lesson": ""}
    assert segments.read_board_write("<memory>\nMILESTONE: keep\nLANDMARK: F1 (9,8): fountain\n</memory>") == {
        "milestone": "", "landmark": "F1 (9,8): fountain", "lesson": "",
    }
    assert segments.read_board_write("<memory>\nMILESTONE: keep\nLANDMARK: none\nLESSON: none\n</memory>") == {
        "milestone": "", "landmark": "", "lesson": "",
    }
    assert segments.read_board_write("I will walk east and look around.") is None
    assert segments.read_board_write("", "MILESTONE: keep\nLANDMARK: none\nLESSON: none") == {
        "milestone": "", "landmark": "", "lesson": "",
    }

    # board request has no guide-specific "4 spare wood"
    req_f0 = segments.board_write_request("", has_milestone=False, next_floor="enter_dungeon", open_tools=["make_stone_pickaxe"])
    assert "4 spare wood" not in req_f0 and "There is no milestone yet" in req_f0 and "(here: enter_dungeon)" in req_f0
    req_f1 = segments.board_write_request("MILESTONE: enter_gnomish_mines: kill 8.", has_milestone=True, next_floor="enter_gnomish_mines", open_tools=[])
    assert "Rewrite ONLY if" in req_f1 and "F1 (29,18): fountain" in req_f1

    # landmark checks: permanent features pass, player stations rejected, enchantment table passes, unseen -> -1, dup -> 0
    seen = "I stood at F0 (10,12) and F1 (20,22) and F3 (15,15)"
    game = "F1 (Dungeon); down-ladder closed, 0/8 kills, at F1 (22,22)\n- ladder up: F1 (19,20)"
    ok, sc, why = brief.check_board_landmark("F0 (11,13): iron vein", [], seen, game, default_floor=0)
    assert ok == "F0 (11,13): iron vein" and sc == 0 and why == ""
    # bare (r,c) gets normalized to default_floor
    ok_bare, _, _ = brief.check_board_landmark("(11,13): coal deposit", [], seen, game, default_floor=0)
    assert ok_bare == "F0 (11,13): coal deposit"
    # player-built station refused (0), enchantment table allowed, moving mobs & trivial terrain refused (0)
    assert brief.check_board_landmark("F0 (11,13): crafting table", [], seen, game)[0] is None
    assert brief.check_board_landmark("F0 (11,13): furnace next to stone", [], seen, game)[0] is None
    assert brief.check_board_landmark("F0 (11,13): zombie (hostile mob)", [], seen, game)[:2] == (None, 0)
    assert brief.check_board_landmark("F0 (11,13): cow for food", [], seen, game)[:2] == (None, 0)
    assert brief.check_board_landmark("F1 (20,22): stone vein", [], seen, game)[:2] == (None, 0)
    assert brief.check_board_landmark("F0 (11,13): tree", [], seen, game)[:2] == (None, 0)
    assert brief.check_board_landmark("F3 (15,15): ice enchantment table", [], seen, game)[0] == "F3 (15,15): ice enchantment table"
    # unseen coordinate -> score -1
    bad_lm, bad_sc, bad_why = brief.check_board_landmark("F0 (45,45): diamond vein", [], seen, game)
    assert bad_lm is None and bad_sc == -1 and "(45,45)" in bad_why
    # wrong ladder -> score -1
    wl, wl_sc, _ = brief.check_board_landmark("F1 (19,20): ladder down to F2", [], seen, game)
    assert wl is None and wl_sc == -1
    # duplicate landmark (exact or within 2 tiles + same feature) -> 0
    assert brief.check_board_landmark("F0 (12,14): iron vein", ["F0 (11,13): iron vein"], seen, game)[:2] == (None, 0)
    # different feature nearby passes
    assert brief.check_board_landmark("F0 (12,14): water lake", ["F0 (11,13): iron vein"], seen, game)[0] is not None

    # lesson checks: valid passes, dup refused, unseen coord -> -1, fake turn count -> 0, example copy -> 0
    ls_ok, _, _ = brief.check_board_lesson("Orcs on F1 hit hard; heal above 6 HP before engaging.", [], seen, game, played_turns=40)
    assert ls_ok is not None
    assert brief.check_board_lesson("Orcs on F1 hit hard; heal above 6 HP before fighting.", [ls_ok], seen, game, played_turns=40)[:2] == (None, 0)
    assert brief.check_board_lesson("Stuck for 88 turns near F0 (10,12) trying to mine.", [], seen, game, played_turns=40)[:2] == (None, 0)
    assert brief.check_board_lesson("Zombie ambushed me at F0 (45,45) at night.", [], seen, game, played_turns=40)[:2] == (None, -1)
    assert brief.check_board_lesson("Orcs on F1 hit hard; heal above 6 HP before engaging.", [], seen, game, played_turns=40,
                                    sample_texts=("Orcs on F1 hit hard; heal above 6 HP before fighting.",))[:2] == (None, 0)
    # milestone example text copy refused (0)
    names = glyph.achievement_names()
    floor_entries = tuple(a for a in ("enter_dungeon", "enter_gnomish_mines"))
    ms_copy, ms_sc, ms_why = brief.check_board_milestone(
        "enter_dungeon: find the open down-ladder on F0 and descend once armed.", "", seen, set(), floor_entries, game, names,
        sample_texts=("enter_dungeon: find the open down-ladder on F0 and descend once armed.",),
    )
    assert ms_copy is None and ms_sc == 0 and "example" in ms_why

    # apply_board_updates: additive merge, shallow-floor landmark evicted first, no milestone regression
    bf = brief.open_briefs(str(tmp_path), 7)
    limits = brief.BoardLimits(max_landmarks=2, max_lessons=2)
    r1 = brief.apply_board_updates(
        bf, milestone="enter_gnomish_mines: kill 8 on F1.",
        landmarks=["F0 (10,12): down-ladder", "F1 (20,22): fountain"],
        lessons=["Orcs hit hard on F1.", "Drink at fountains before fights."],
        reached={"enter_dungeon"}, names=names, limits=limits, node="n1",
    )
    assert r1["changed"] and r1["version"] == 1 and r1["landmarks"] == 2 and r1["lessons"] == 2
    # try regressing milestone back to enter_dungeon + add a 3rd landmark on F1 -> pinned F0 down-ladder stays, F1 fountain evicted
    r2 = brief.apply_board_updates(
        bf, milestone="enter_dungeon: go down from F0.",
        landmarks=["F1 (22,22): chest"],
        lessons=["Place torches before exploring dark rooms."],
        reached={"enter_dungeon"}, names=names, limits=limits, node="n2",
    )
    assert r2["changed"] and not r2["milestone"] and r2["landmarks"] == 1 and r2["lessons"] == 1
    board = brief.board_of(bf.read())
    assert board["milestone"].startswith("enter_gnomish_mines")
    assert board["landmarks"] == ["F0 (10,12): down-ladder", "F1 (22,22): chest"]
    assert len(board["lessons"]) == 2 and "torches" in board["lessons"][-1]
    rendered = bf.read()["text"]
    assert "MILESTONE:" in rendered and "LANDMARKS:" in rendered and "LESSONS:" in rendered


def test_nonguided_plan_next_and_clean_plan_state_notes():
    game = glyph.CraftaxGame(7, None)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    explored[0] |= game.visible()[1]
    # Make east half unexplored so directed search works
    explored[0, :, explored.shape[2] // 2:] = False

    # Guided=True blocks ladder search on F0 without F0_KIT (stone pickaxe + stone sword)
    guided_search = check_plan(game, explored, ["1. search for the down-ladder east - done when ladder seen"], next_check=True, guided=True)
    assert guided_search.next == 0.0 and "comes before the ladder" in guided_search.next_why

    # Guided=False does NOT force F0_KIT: both searching for ladder AND starting tool progression pass!
    ng_search = check_plan(game, explored, ["1. search for the down-ladder east - done when ladder seen"], next_check=True, guided=False)
    assert ng_search.next == 1.0 and ng_search.next_kind == "search"

    # Make sure a tree is seen so wood supply passes
    from craftax_env import world
    trees = np.argwhere(world._feature_mask(game, 0, "tree"))
    explored[0, trees[0][0], trees[0][1]] = True
    ng_wood = check_plan(game, explored, ["1. collect_wood from trees - done when Wood:3"], next_check=True, guided=False)
    assert ng_wood.next == 1.0 and ng_wood.next_kind == "supply"

    # Multi-thing subgoal 1 and ignored urgent vital still score 0 under guided=False
    assert check_plan(game, explored, ["1. collect_wood and make_wood_pickaxe - done when pickaxe"], next_check=True, guided=False).next == 0.0
    game.state = game.state.replace(player_energy=game.state.player_energy * 0 + 1)
    assert check_plan(game, explored, ["1. collect_wood from trees - done when Wood:3"], next_check=True, guided=False).next == 0.0
    assert check_plan(game, explored, ["1. sleep in a safe spot - done when Energy:9"], next_check=True, guided=False).next == 1.0

    # PLAN_PROMPT alignment + STATE without rule_book mention
    prompt = segments.notes_request_state(segments.plan_prompt_next(segments.PLAN_PROMPT_NO_FINDINGS), has_rule_book=False)
    assert "FINDINGS:" not in prompt and "SURVIVAL" not in prompt and "[Rule ...]" not in prompt
    assert "ONE single concrete step" in prompt and "lowest urgent vital" in prompt and "STATE:" in prompt


class BoardWritingPlayer:
    def __init__(self, memory):
        self.received, self.systems, self.memory = [], [], memory

    def interaction(self, task):
        from contextlib import asynccontextmanager

        player = self

        @asynccontextmanager
        async def run():
            player.systems.append(task.data.system_prompt)
            trace = FakeTrace(f"seg{len(player.systems)}")
            trace.num_input_tokens = 0

            class Interaction:
                def __init__(self):
                    self.trace, self.n = trace, 0

                async def turn(self, message=None):
                    player.received.append(message)
                    if message.startswith("MEMORY."):
                        reply = player.memory
                    elif message.startswith("MEMORY, still:"):
                        reply = "<memory>\nMILESTONE: keep\nLANDMARK: none\nLESSON: none\n</memory>"
                    elif message.startswith("END OF SEGMENT"):
                        reply = PLAN_STATE_NOTES
                    else:
                        reply = ACTIONS[self.n % len(ACTIONS)]
                        self.n += 1
                    return SimpleNamespace(last_reply=reply, terminated=False)

            yield Interaction()

        return run()


def test_board_end_to_end_every_segment_and_judge_filtering_and_plan_choice(tmp_path, monkeypatch):
    cfg = dict(
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group",
        trajectory_weight=1.0, trajectory_full=True, trajectory_plan_choice=True,
        world_brief=True, world_brief_mode="board", world_board_min_score=2,
        memory_writer="policy", write_weight=0.5, write_penalty=0.25,
        plan_brief=True, plan_next=True,
    )
    task, env = make(tmp_path, **cfg)
    seed = int(task.data.info["seed"])

    # Pre-seed an existing standing milestone (even with no ladder/milestone news, board mode MUST still ask at segment end!)
    bf = brief.open_briefs(env.config.state_dir, seed)
    brief.apply_board_updates(bf, milestone="enter_dungeon: find the open ladder on F0.", node="init")

    player = BoardWritingPlayer("<memory>\nMILESTONE: keep\nLANDMARK: F0 (20,20): coal vein\nLESSON: water blocks movement on F0.\n</memory>")
    out = asyncio.run(env.play_segment(task, player))

    # System prompt showed WORLD MEMORY at start; memory write asked at segment end; notes_format == 1.0 for PLAN+STATE
    assert "WORLD MEMORY (shared across all tries on this map)" in player.systems[0]
    assert "MILESTONE: enter_dungeon: find the open ladder on F0." in player.systems[0]
    assert player.received[-1].startswith("MEMORY.") and "LANDMARK:" in player.received[-1]
    assert out["write"]["mode"] == "board" and out["write"]["slots"]["landmark"]["state"] == "candidate"
    assert out["trace"].metrics["notes_format"] == 1.0

    # Verify unreadable reply triggers retry once and recovers
    retry_task, retry_env = make(tmp_path / "retry", **cfg)
    bad_player = BoardWritingPlayer("I forgot the headers completely.")
    out_r = asyncio.run(retry_env.play_segment(retry_task, bad_player))
    assert any(m.startswith("MEMORY, still:") for m in bad_player.received)
    assert out_r["write"]["board"]["state"] == "ok" and out_r["write"]["retried"]

    # Verify trajectory judge prompt carries plan_choice check and WORLD MEMORY header
    traj_msgs = []
    board_msgs = []

    async def fake_grade(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        traj_msgs.append(messages)
        grades = [{"branch": lbl, "worked_on": "wood", "advance": 2, "choice": 3, "waste": 2, "safety": 3, "prospect": 3}
                  for lbl in "ABC"]
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps({"verdicts": grades}))), usage=None)

    async def fake_board_judge(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        board_msgs.append(messages)
        # L1 (branch A): high-value score 3; S1 (branch A): good score 2;
        # L2 (branch B): duplicate of L1, still score 3 (order-invariant reward!); S2 (branch B): contradicted score 0
        answer = {
            "items": [
                {"id": "L1", "grounded": True, "new": True, "useful": True, "contradicted": False, "duplicate_of": None, "score": 3, "why": "real iron"},
                {"id": "S1", "grounded": True, "new": True, "useful": True, "contradicted": False, "duplicate_of": None, "score": 2, "why": "good hazard note"},
                # Simulate real LLM downgrading sibling duplicate to score=1, new=False while setting duplicate_of="L1":
                # check_board must still preserve order-invariant passing quality=3 for L2!
                {"id": "L2", "grounded": True, "new": False, "useful": True, "contradicted": False, "duplicate_of": "L1", "score": 1, "why": "same iron as L1"},
                {"id": "S2", "grounded": False, "new": True, "useful": False, "contradicted": True, "duplicate_of": None, "score": 0, "why": "no dragon here"},
            ],
            "best_milestone": None,
        }
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(answer))), usage=None)

    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", fake_grade)
    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_board_judge)

    class Trace:
        def __init__(self, info):
            self.info, self.rewards, self.weights, self.metrics, self.nodes = {"craftax": info}, {}, {}, {}, []

        def record_reward(self, name, score, weight):
            self.rewards[name], self.weights[name] = score, weight

        def record_metrics(self, metrics):
            self.metrics.update(metrics)

    shared = {
        "turn_log": "t0 F0 (10,12) HP9 | MOVE_RIGHT: moved", "record_end": "GAME RECORD end",
        "plan": "1. collect_wood from trees", "survival": "west blocked", "notes_state": True,
        "places": "KNOWN PLACES: iron F0 (12,12)", "next_step": "make_wood_pickaxe",
        "table": "open achievements table", "seed": seed,
        "brief": {"text": bf.read()["text"], "version": bf.read()["version"], "mode": "board"},
        "plan_choice": {"valid": True, "kind": "supply", "why": "", "line": "game check at segment start: subgoal 1 is VALID and actionable now (supply)"},
    }
    branch_writes = [
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0},
            "landmark": {"state": "candidate", "score": 0, "text": "F0 (12,12): iron deposit"},
            "lesson": {"state": "candidate", "score": 0, "text": "Water west of F0 (10,12) blocks movement; go north."},
        }, "achievements": [], "floor": 0, "places": "F0 (12,12)", "nodes": []},
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0},
            "landmark": {"state": "candidate", "score": 0, "text": "F0 (12,12): iron ore vein"},
            "lesson": {"state": "candidate", "score": 0, "text": "A fire dragon attacked me on the Overworld."},
        }, "achievements": [], "floor": 0, "places": "F0 (12,12)", "nodes": []},
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0},
            "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "none", "score": 0},
        }, "achievements": [], "floor": 0, "places": "F0 (12,12)", "nodes": []},
    ]
    traces = [Trace({"node_id": f"n-{i}", "parent": "p0", "group_key": "p0", "depth": 2, "record_before": "start",
                     "turns": 40, "turns_lost_of": 40, "trajectory": dict(shared), "write": w})
              for i, w in enumerate(branch_writes)]

    rendezvous = GroupRendezvous(str(tmp_path / "groups"), size=3, timeout_s=30, poll_s=0.05)

    async def run_group():
        async def one(t):
            await judge_trajectory_group(
                rendezvous, CraftaxTrajectoryJudge(CrafterJudgeConfig(model="stub")), t,
                weight=1.0, gate=None, episode_log=None, written=env._check_writes,
            )
            env._pay_write(t)
        await asyncio.gather(*(one(t) for t in traces))

    asyncio.run(run_group())

    # Trajectory judge saw PLAN_CHOICE_RULES + WORLD MEMORY header
    assert len(traj_msgs) == 1
    assert "Following the plan and world memory" in traj_msgs[0]
    assert "subgoal 1 is VALID and actionable now" in traj_msgs[0]
    assert "The WORLD MEMORY every branch read" in traj_msgs[0]

    # Board judge ran once; rewards are order-invariant & clipped; shared store merged only non-duplicate passing entries
    assert len(board_msgs) == 1
    # A: landmark (+1.0) + lesson (+0.5) -> clipped to +1.0
    assert traces[0].rewards["write"] == 1.0
    # B: duplicate landmark (+1.0) + contradicted lesson (-0.25) -> +0.75 (not penalized by sibling order!)
    assert traces[1].rewards["write"] == pytest.approx(0.75)
    # C: all keep/none -> 0.0
    assert traces[2].rewards["write"] == 0.0 and traces[2].metrics["write_board_keep"] == 1.0

    # Shared board persisted exactly 1 iron landmark + 1 valid lesson (contradicted lesson & duplicate landmark stayed out!)
    updated = brief.board_of(bf.read())
    assert len(updated["landmarks"]) == 1 and "iron" in updated["landmarks"][0]
    assert len(updated["lessons"]) == 1 and "Water west" in updated["lessons"][0]
    assert not any("dragon" in x for x in updated["lessons"])


def test_trajectory_notes_grade_and_crisis_cap_and_repeat_penalty(tmp_path, monkeypatch):
    from craftax_env.plan_check import notes_crisis_cap

    names = glyph.achievement_names()
    # Deterministic crisis cap checks
    assert notes_crisis_cap("", [], {"health": 9, "food": 9, "drink": 9, "energy": 9}, names)[0] == 0
    assert notes_crisis_cap("PLAN:\n1. mine coal", ["1. mine coal"], {"health": 9, "food": 9, "drink": 1, "energy": 9}, names)[0] == 0
    assert notes_crisis_cap("PLAN:\n1. drink water at fountain", ["1. drink water at fountain"], {"health": 9, "food": 9, "drink": 1, "energy": 9}, names)[0] is None
    assert notes_crisis_cap("PLAN:\n1. kill lizard", ["1. kill lizard"], {"health": 2, "food": 7, "drink": 7, "energy": 7}, names)[0] == 0
    assert notes_crisis_cap("PLAN:\n1. retreat and sleep safely to recover HP", ["1. retreat and sleep safely to recover HP"], {"health": 2, "food": 7, "drink": 7, "energy": 7}, names)[0] is None
    assert notes_crisis_cap("PLAN:\n1. kill 3/8 mobs on F3", ["1. kill 3/8 mobs on F3"], {"health": 7, "food": 5, "drink": 5, "energy": 5}, names)[0] is None

    # End-to-end test: trajectory_notes_grade=True + write_repeat_penalty=0.10
    cfg = dict(
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group",
        trajectory_weight=1.0, trajectory_full=True, trajectory_plan_choice=True,
        trajectory_notes_grade=True, notes_weight=0.5,
        world_brief=True, world_brief_mode="board", world_board_min_score=2,
        memory_writer="policy", write_weight=0.5, write_penalty=0.25, write_repeat_penalty=0.10,
        plan_brief=True, plan_next=True,
    )
    task, env = make(tmp_path, **cfg)
    seed = int(task.data.info["seed"])
    bf = brief.open_briefs(env.config.state_dir, seed)
    brief.apply_board_updates(
        bf, milestone="enter_gnomish_mines: kill 8 on F1 and descend.",
        landmarks=["F1 (12,14): fountain"],
        lessons=["Orcs hit for 3 HP; heal before engaging."],
        node="init",
    )

    # Play one segment to verify notes_end is populated on info["trajectory"]
    player = BoardWritingPlayer("<memory>\nMILESTONE: keep\nLANDMARK: none\nLESSON: none\n</memory>")
    out = asyncio.run(env.play_segment(task, player))
    assert "PLAN:" in out["trajectory"]["notes_end"]
    assert "notes_cap" not in out["trajectory"]

    # Now test group call with 4 branches covering:
    # A: good notes (3), code-refused duplicate landmark (-0.10) + keep/none -> write = -0.10
    # B: notes raw=3 BUT notes_cap=0 (ignored urgent crisis) -> effective notes=0.0, trajectory_notes_capped=1.0;
    #    judge-refused repeat/filler lesson (score=1, new=False, not contradicted) -> write = -0.10
    # C: collapsed notes (1), contradicted lesson (-0.25) -> write = -0.25
    # D: good notes (2), honest keep/none -> write = 0.0 (strictly beats repeat spam -0.10!)
    traj_msgs = []

    async def fake_grade(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        traj_msgs.append(messages)
        grades = [
            {"branch": "A", "worked_on": "killed 2 orcs", "advance": 2, "choice": 3, "waste": 2, "safety": 3, "prospect": 3, "notes": 3},
            {"branch": "B", "worked_on": "low hp fight", "advance": 2, "choice": 3, "waste": 2, "safety": 1, "prospect": 2, "notes": 3},
            {"branch": "C", "worked_on": "wandered", "advance": 0, "choice": 1, "waste": 1, "safety": 3, "prospect": 2, "notes": 1},
            {"branch": "D", "worked_on": "explored east", "advance": 1, "choice": 2, "waste": 3, "safety": 3, "prospect": 3, "notes": 2},
        ]
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps({"verdicts": grades}))), usage=None)

    async def fake_board_judge(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        answer = {
            "items": [
                # S1 (branch B): true-ish repeat/filler -> score=1, new=False, not contradicted -> -write_repeat_penalty (-0.10)
                {"id": "S1", "grounded": True, "new": False, "useful": False, "contradicted": False, "duplicate_of": None, "score": 1, "why": "repeats existing orc lesson"},
                # S2 (branch C): hallucinated/contradicted -> -write_penalty (-0.25)
                {"id": "S2", "grounded": False, "new": True, "useful": False, "contradicted": True, "duplicate_of": None, "score": 0, "why": "false"},
            ],
            "best_milestone": None,
        }
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(answer))), usage=None)

    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", fake_grade)
    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_board_judge)

    class Trace:
        def __init__(self, info):
            self.info, self.rewards, self.weights, self.metrics, self.nodes = {"craftax": info}, {}, {}, {}, []

        def record_reward(self, name, score, weight):
            self.rewards[name], self.weights[name] = score, weight

        def record_metrics(self, metrics):
            self.metrics.update(metrics)

    shared = {
        "turn_log": "t0 F1 (10,12) HP9 | MOVE_RIGHT: moved", "record_end": "GAME RECORD end",
        "plan": "1. kill remaining orcs (3/8)", "survival": "none", "notes_state": True,
        "places": "KNOWN PLACES: fountain F1 (12,14)", "next_step": "enter_gnomish_mines",
        "table": "open achievements table", "seed": seed,
        "brief": {"text": bf.read()["text"], "version": bf.read()["version"], "mode": "board"},
        "plan_choice": {"valid": True, "kind": "kills", "why": "", "line": "game check at segment start: subgoal 1 is VALID"},
    }
    branch_trajs = [
        {**shared, "notes_end": "PLAN:\n1. kill 3 more orcs (5/8) on F1\n2. descend ladder\nSTATE:\neast room cleared"},
        {**shared, "notes_end": "PLAN:\n1. kill orcs\nSTATE:\nnone", "notes_cap": 0, "notes_warn": "URGENT end-state critical health (HP 2/9) ignored by subgoal 1"},
        {**shared, "notes_end": "PLAN:\n1. enter_gnomish_mines go down ladder\nSTATE:\nnone"},
        {**shared, "notes_end": "PLAN:\n1. search north for mobs on F1\nSTATE:\nsouth corridor dead-ended"},
    ]
    branch_writes = [
        # A: code-refused duplicate landmark -> -0.10 (NOT 0.0!)
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0},
            "landmark": {"state": "candidate", "score": 0, "text": "F1 (12,14): fountain"},
            "lesson": {"state": "none", "score": 0},
        }, "achievements": ["enter_dungeon"], "floor": 1, "places": "F1 (12,14)", "nodes": []},
        # B: judge-refused repeat lesson -> -0.10
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0},
            "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "candidate", "score": 0, "text": "Always keep full health before fighting enemies on dungeon floor one."},
        }, "achievements": ["enter_dungeon"], "floor": 1, "places": "F1 (12,14)", "nodes": []},
        # C: judge-refused contradicted lesson -> -0.25
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0},
            "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "candidate", "score": 0, "text": "A dragon guards the stairs on F1."},
        }, "achievements": ["enter_dungeon"], "floor": 1, "places": "F1 (12,14)", "nodes": []},
        # D: honest keep/none -> 0.0
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0},
            "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "none", "score": 0},
        }, "achievements": ["enter_dungeon"], "floor": 1, "places": "F1 (12,14)", "nodes": []},
    ]
    traces = [Trace({"node_id": f"m-{i}", "parent": "p1", "group_key": "p1", "depth": 2, "record_before": "start",
                     "turns": 40, "turns_lost_of": 40, "trajectory": t, "write": w})
              for i, (t, w) in enumerate(zip(branch_trajs, branch_writes))]

    rv = GroupRendezvous(str(tmp_path / "groups_notes"), size=4, timeout_s=30, poll_s=0.05)

    async def run_group():
        async def one(t):
            await judge_trajectory_group(
                rv, CraftaxTrajectoryJudge(CrafterJudgeConfig(model="stub")), t,
                weight=1.0, gate=None, episode_log=None, written=env._check_writes,
                notes_weight=env.config.notes_weight,
            )
            env._pay_write(t)
        await asyncio.gather(*(one(t) for t in traces))

    asyncio.run(run_group())

    # Prompt included NOTES_GRADE_RULES, NOTES_END, and code warning
    assert len(traj_msgs) == 1
    assert "End-of-segment notes (env.trajectory_notes_grade)" in traj_msgs[0]
    assert "-- notes written at the end for the next segment --" in traj_msgs[0]
    assert "[code check: URGENT end-state critical health" in traj_msgs[0]

    # `notes` did NOT contaminate gameplay `trajectory` score:
    # A has advance=2, choice=3, waste=2, safety=3 -> (2+3+2+3)/12 = 10/12 (independent of notes=3!)
    assert traces[0].rewards["trajectory"] == pytest.approx(10.0 / 12.0)
    # Notes rewards routed separately with notes_weight=0.5
    assert traces[0].rewards["notes"] == pytest.approx(1.0) and traces[0].weights["notes"] == 0.5
    # B had raw notes=3 clamped to 0 by notes_cap=0!
    assert traces[1].rewards["notes"] == pytest.approx(0.0)
    assert traces[1].metrics["trajectory_notes"] == 0.0
    assert traces[1].metrics["trajectory_notes_raw"] == 3.0
    assert traces[1].metrics["trajectory_notes_capped"] == 1.0
    assert traces[2].rewards["notes"] == pytest.approx(1.0 / 3.0)
    assert traces[3].rewards["notes"] == pytest.approx(2.0 / 3.0)

    # Write rewards: honest keep/none (0.0) > repeat/filler (-0.10) > contradicted (-0.25)
    assert traces[0].rewards["write"] == pytest.approx(-0.10)
    assert traces[1].rewards["write"] == pytest.approx(-0.10)
    assert traces[2].rewards["write"] == pytest.approx(-0.25)
    assert traces[3].rewards["write"] == pytest.approx(0.0)


def test_board_pinning_resource_cap_cramming_and_lesson_eviction(tmp_path):
    seen = "F0 (10,10) F0 (25,11) F0 (25,16) F0 (24,12) F0 (30,30) F1 (10,10) F1 (20,20) F3 (15,15)"
    game = "F0 (Overworld)"

    # 1. Multi-coordinate semicolon cramming is rejected (score 0 -> -write_repeat_penalty)
    crammed = "F0 (25,11): iron ore; F0 (25,16): iron ore; F0 (24,12): coal ore"
    assert brief.check_board_landmark(crammed, [], seen, game)[:2] == (None, 0)
    crammed2 = "F0 (25,11): iron ore; F0 (24,12): coal ore"
    assert brief.check_board_landmark(crammed2, [], seen, game)[:2] == (None, 0)
    # Single coord without semicolon still passes
    assert brief.check_board_landmark("F0 (25,11): iron ore", [], seen, game)[0] is not None

    # 2. At most 1 plain water/coal/iron/lava landmark per floor; different floor or high-value feature passes
    existing = ["F0 (10,10): water pond", "F0 (25,11): iron vein"]
    assert brief.check_board_landmark("F0 (30,30): water lake", existing, seen, game)[:2] == (None, 0)
    assert brief.check_board_landmark("F0 (30,30): iron ore", existing, seen, game)[:2] == (None, 0)
    assert brief.check_board_landmark("F0 (30,30): coal vein", existing, seen, game)[0] is not None
    assert brief.check_board_landmark("F1 (10,10): water spring", existing, seen, game)[0] is not None
    assert brief.check_board_landmark("F0 (30,30): fountain by water", existing, seen, game)[0] is not None
    assert brief.check_board_landmark("F1 (20,20): chest", existing, seen, game)[0] is not None

    # 3. Same-batch sibling cap + pinned down-ladders & enchantment tables survive eviction
    bf = brief.open_briefs(str(tmp_path), 42)
    limits = brief.BoardLimits(max_landmarks=3, max_lessons=2)
    brief.apply_board_updates(
        bf,
        landmarks=[
            "F0 (10,10): down-ladder",
            "F3 (15,15): ice enchantment table",
            "F0 (25,11): water pond",
            "F0 (30,30): water lake",  # skipped: second F0 water in same batch
        ],
        lessons=[
            "Stone at F0 (10,10) blocks west.",
            "Always heal above 6 HP before fighting orcs.",
        ],
        limits=limits, node="n1",
    )
    b1 = brief.board_of(bf.read())
    assert b1["landmarks"] == [
        "F0 (10,10): down-ladder",
        "F3 (15,15): ice enchantment table",
        "F0 (25,11): water pond",
    ]
    # Add deeper unpinned landmarks -> only F0 water pond is evicted, both pinned landmarks stay
    brief.apply_board_updates(
        bf,
        landmarks=["F1 (20,20): diamond vein", "F1 (10,10): chest"],
        lessons=["F1 skeleton archers shoot across gaps."],
        limits=limits, node="n2",
    )
    b2 = brief.board_of(bf.read())
    assert "F0 (10,10): down-ladder" in b2["landmarks"]
    assert "F3 (15,15): ice enchantment table" in b2["landmarks"]
    assert "F1 (10,10): chest" in b2["landmarks"]
    assert len(b2["landmarks"]) == 3
    # F0 lesson was evicted before general (floorless) lesson and F1 lesson
    assert b2["lessons"] == [
        "Always heal above 6 HP before fighting orcs.",
        "F1 skeleton archers shoot across gaps.",
    ]


def test_board_eval_modes_code_only_and_board_judge_only(tmp_path, monkeypatch):
    # 1. Zero-judge autonomous eval mode (trajectory_weight=0, judge=None, world_board_judge=False)
    code_dir = tmp_path / "code_only"
    ep_log = str(code_dir / "episodes.jsonl")
    task1, env1 = make(
        code_dir,
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=None, judge_group_size=1,
        trajectory_weight=0.0, world_brief=True, world_brief_mode="board",
        world_board_judge=False, world_board_max_landmarks=16, world_board_max_lessons=12,
        memory_writer="policy", write_weight=0.5, write_penalty=0.25, write_repeat_penalty=0.10,
        plan_brief=True, plan_next=True,
    )
    seed = int(task1.data.info["seed"])
    # Attempt 1 writes a valid seen landmark + valid lesson (coords near spawn F0 (24,24))
    p1 = BoardWritingPlayer(
        "<memory>\nMILESTONE: enter_dungeon: find the open ladder on F0.\n"
        "LANDMARK: F0 (24,24): water pond\n"
        "LESSON: Keep food above 3 before mining underground.\n</memory>"
    )
    out1 = asyncio.run(env1.play_segment(task1, p1))
    asyncio.run(env1.finalize(task1, SimpleNamespace(traces=[out1["trace"]])))
    b_after1 = brief.board_of(brief.open_briefs(env1.config.state_dir, seed).read())
    assert b_after1["milestone"].startswith("enter_dungeon:")
    assert any("water pond" in x for x in b_after1["landmarks"])
    assert any("Keep food above 3" in x for x in b_after1["lessons"])
    assert out1["trace"].info["craftax"]["written"]["slots"]["landmark"]["state"] == "code_admitted"
    # Second attempt on SAME seed from fresh spawn (no state_path, no summary) reads Attempt 1's board,
    # and a duplicate F0 water landmark is still rejected by deterministic brief.py checks!
    from craftax_env.taskset import child_task
    task2 = child_task(task1, {"id": "att2-d0", "parent": None, "depth": 0, "branch": 0})
    p2 = BoardWritingPlayer(
        "<memory>\nMILESTONE: keep\nLANDMARK: F0 (24,24): water lake\n"
        "LESSON: none\n</memory>"
    )
    out2 = asyncio.run(env1.play_segment(task2, p2))
    assert "WORLD MEMORY (shared across all tries on this map)" in p2.systems[0]
    assert "water pond" in p2.systems[0]
    asyncio.run(env1.finalize(task2, SimpleNamespace(traces=[out2["trace"]])))
    assert out2["trace"].info["craftax"]["written"]["slots"]["landmark"]["state"] == "refused"
    assert out2["trace"].rewards["write"] == pytest.approx(-0.10)
    # board_write event logged to episode_log
    with open(ep_log) as f:
        kinds = [json.loads(line).get("kind") for line in f if line.strip()]
    assert "board_write" in kinds

    # 2. Board-judge-only mode (trajectory_weight=0, judge!=None, world_board_judge=True, group_size=2):
    #    must call check_board (CraftaxMemoryWriter) and NEVER call CraftaxTrajectoryJudge.
    traj_calls = []
    board_calls = []

    async def fail_traj(self, *a, **kw):
        traj_calls.append(1)
        raise AssertionError("CraftaxTrajectoryJudge must not be called when trajectory_weight == 0")

    async def fake_board(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        board_calls.append(messages)
        ans = {"items": [
            {"id": "L1", "grounded": True, "new": True, "useful": True, "contradicted": False, "duplicate_of": None, "score": 3, "why": "ok"},
        ], "best_milestone": None}
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(ans))), usage=None)

    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", fail_traj)
    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_board)

    t_base, env2 = make(
        tmp_path / "board_judge_only",
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", judge_group_size=2,
        trajectory_weight=0.0, world_brief=True, world_brief_mode="board",
        world_board_judge=True, memory_writer="policy", write_weight=0.5, write_penalty=0.25,
        plan_brief=True, plan_next=True,
    )
    ta = child_task(t_base, {"id": "root0", "parent": None, "depth": 0, "branch": 0})
    tb = child_task(t_base, {"id": "root0", "parent": None, "depth": 0, "branch": 1})
    pa = BoardWritingPlayer("<memory>\nMILESTONE: keep\nLANDMARK: F0 (24,24): coal vein\nLESSON: none\n</memory>")
    pb = BoardWritingPlayer("<memory>\nMILESTONE: keep\nLANDMARK: none\nLESSON: none\n</memory>")
    # Give distinct trace IDs (like real sibling rollouts) while sharing node["id"] == "root0"
    pb.systems.append("pad")  # so FakeTrace gets seg2 vs seg1

    async def run_pair():
        oa = await env2.play_segment(ta, pa)
        ob = await env2.play_segment(tb, pb)
        await asyncio.gather(
            env2.finalize(ta, SimpleNamespace(traces=[oa["trace"]])),
            env2.finalize(tb, SimpleNamespace(traces=[ob["trace"]])),
        )
        return oa, ob

    oa, ob = asyncio.run(run_pair())
    assert len(traj_calls) == 0 and len(board_calls) == 1
    assert oa["trace"].rewards["write"] == pytest.approx(1.0)
    assert ob["trace"].rewards["write"] == pytest.approx(0.0)
    b_after2 = brief.board_of(brief.open_briefs(env2.config.state_dir, int(t_base.data.info["seed"])).read())
    assert any("coal vein" in x for x in b_after2["landmarks"])

    # 3. End-to-end eval_linear.build_env + run_world + summarize (2 sequential attempts on 1 fresh seed, code-only board)
    from craftax_env import eval_linear
    from craftax_env.taskset import CraftaxTaskset
    lin_dir = str(tmp_path / "lin_eval")
    lin_args = eval_linear.parse_args.__globals__["argparse"].Namespace(
        base_url="http://unused/v1", model="stub", out_dir=lin_dir,
        seed_start=10000, num_worlds=1, attempts=2, max_segments=2, on_death="respawn",
        world_brief=1, world_board_judge=0, max_landmarks=16, max_lessons=12,
        segment_turns=2, segment_tokens=52000, window_turns=20, temperature=0.7,
        max_tokens=1024, concurrency=1, judge_backend="claude_cli", judge_model="haiku",
        judge_effort="medium", judge_concurrency=1, judge_token_file="", judge_config_dir="",
        judge_bin="", judge_fallback_backend="", judge_fallback_model="",
        judge_fallback2_backend="", judge_fallback2_model="",
    )
    lin_env = eval_linear.build_env(lin_args, lin_dir)
    lin_tasks = list(CraftaxTaskset(lin_env.config.taskset).load())
    assert len(lin_tasks) == 1 and lin_tasks[0].data.info["seed"] == 10000
    lin_player = BoardWritingPlayer(
        "<memory>\nMILESTONE: enter_dungeon: find open ladder.\n"
        "LANDMARK: F0 (24,24): coal vein\nLESSON: Keep food above 3.\n</memory>"
    )
    rows = asyncio.run(eval_linear.run_world(
        lin_env, lin_tasks[0], lin_player, lin_args, asyncio.Semaphore(1), str(tmp_path / "lin_attempts.jsonl"),
    ))
    assert len(rows) == 2 and rows[0]["attempt"] == 1 and rows[1]["attempt"] == 2
    assert rows[0]["board_landmarks"] >= 1 and rows[1]["board_version"] >= 1
    # Attempt 2 segment 1 started from fresh spawn and read Attempt 1's landmark from WORLD MEMORY
    assert any("coal vein" in s for s in lin_player.systems[2:])
    summ = eval_linear.summarize(rows, attempts=2)
    assert "1" in summ["by_attempt"] and "2" in summ["by_attempt"] and summ["best_of_attempts"]["n"] == 1


def test_judge_curated_board_ops_guardrails_zero_leak_and_eval_linear(tmp_path, monkeypatch):
    from craftax_env import eval_linear
    from craftax_env.taskset import CraftaxTaskset, child_task

    names = glyph.achievement_names()
    floor_entries = tuple(a for a in FLOOR_ENTRY if a)
    bf = brief.open_briefs(str(tmp_path / "ops"), 19)
    limits = brief.BoardLimits(max_landmarks=4, max_lessons=4)
    seen = "I stood at F0 (10,12), F0 (30,12), F1 (20,22), F1 (22,24)"
    game = "F0 (Overworld); down-ladder open, at F0 (30,12)\nF1 (Dungeon); down-ladder closed, 2/8 kills, at F1 (20,22)\n- ladder up: F1 (19,20)"

    # 1. Seed initial board with ADD + milestone + refusal of unseen coord / wrong ladder / station
    r1 = brief.apply_board_ops(
        bf,
        {
            "milestone": "enter_dungeon: down-ladder at F0 (30,12); bring stone tools.",
            "landmarks": [
                {"op": "add", "text": "F0 (30,12): down-ladder to F1 (open)"},
                {"op": "add", "text": "F0 (10,12): coal vein"},
                {"op": "add", "text": "F0 (45,45): secret diamond vein"},  # unseen -> refused (and > cap=2 anyway)
            ],
            "lessons": [
                {"op": "add", "text": "Zombies at night hurt unarmed players; craft a stone sword first."},
                {"op": "add", "text": "Water west of F0 (10,12) blocks movement until bridged with stone."},
            ],
        },
        seen_text=seen, game_text=game, reached=set(), floor_entries=floor_entries, names=names, limits=limits, node="n1",
    )
    assert r1["changed"] and r1["milestone"] and r1["lm_add"] == 2 and r1["ls_add"] == 2 and r1["refused"] == 1
    doc1 = bf.read()
    revs1 = brief.board_revs(doc1)
    assert revs1 == {"L1": 1, "L2": 1, "S1": 1, "S2": 1}
    rendered = brief.render_board_with_ids(doc1, limits)
    assert "[L1, PINNED]" in rendered and "[L2]" in rendered and "[S1]" in rendered and "(2/4)" in rendered
    # Player-facing render_board keeps clean format without IDs
    player_txt = brief.render_board(brief.board_of(doc1))
    assert "[L1" not in player_txt and "F0 (30,12): down-ladder" in player_txt

    # 2. Guardrails: unseen coord update refused, pinned drop refused without replacement, valid update + drop succeed
    r2 = brief.apply_board_ops(
        bf,
        {
            "milestone": None,
            "landmarks": [
                {"op": "drop", "id": "L1", "why": "try dropping pinned ladder"},  # refused!
                {"op": "drop", "id": "L2", "why": "F0 coal obsolete"},            # allowed!
                {"op": "update", "id": "L1", "text": "F0 (46,46): fake ladder"},  # unseen + wrong -> refused!
                {"op": "add", "text": "F1 (20,22): down-ladder to F2 (closed, 2/8 kills)"},
                {"op": "add", "text": "F1 (22,24): fountain for drinking"},
            ],
            "lessons": [
                {"op": "update", "id": "S1", "text": "Night zombies and F1 orcs hit hard; fight only with stone sword and HP>=6."},
                {"op": "drop", "id": "S2", "why": "no longer on F0"},
            ],
        },
        seen_text=seen, game_text=game, reached={"enter_dungeon"}, floor_entries=floor_entries, names=names,
        base_revs=revs1, limits=limits, node="n2",
    )
    assert r2["changed"] and r2["lm_drop"] == 1 and r2["lm_add"] == 2 and r2["ls_update"] == 1 and r2["ls_drop"] == 1
    assert r2["refused"] == 2  # pinned L1 drop + unseen L1 update
    st2 = brief.board_state_of(bf.read())
    assert [x["id"] for x in st2["landmark_items"]] == ["L1", "L3", "L4"]
    assert [x["id"] for x in st2["lesson_items"]] == ["S1"] and st2["lesson_items"][0]["rev"] == 2

    # 3. Stale rev concurrency safety: another group with old revs1 cannot clobber S1 (rev=2), while ADD still merges
    r3 = brief.apply_board_ops(
        bf,
        {
            "milestone": None,
            "landmarks": [],
            "lessons": [
                {"op": "update", "id": "S1", "text": "Stale overwrite of S1 from earlier snapshot."},
                {"op": "add", "text": "Place a torch before exploring unlit rooms on F1."},
            ],
        },
        seen_text=seen, game_text=game, reached={"enter_dungeon"}, floor_entries=floor_entries, names=names,
        base_revs=revs1, limits=limits, node="n3",
    )
    assert r3["ls_update"] == 0 and r3["ls_add"] == 1 and r3["refused"] == 1
    assert "F1 orcs" in brief.board_state_of(bf.read())["lesson_items"][0]["text"]

    # 4. Zero-leak check + end-to-end training group (`memory_writer="judge"`, `world_brief_mode="board"`)
    curate_prompts: list[str] = []
    traj_calls = 0

    async def fake_traj(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        nonlocal traj_calls
        traj_calls += 1
        ans = {"verdicts": [
            {"branch": "A", "worked_on": "explored east", "advance": 2, "choice": 3, "prospect": 2, "safety": 3, "waste": 3, "notes": 2},
            {"branch": "B", "worked_on": "died to zombie", "advance": 1, "choice": 1, "prospect": 1, "safety": 0, "waste": 2, "notes": 1},
        ]}
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(ans))), usage=None)

    async def fake_curate(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        curate_prompts.append(messages if isinstance(messages, str) else str(messages))
        ans = {
            "milestone": "enter_dungeon: explore F0 for open down-ladder.",
            "landmarks": [
                {"op": "add", "text": "F0 (12,12): iron vein"},
                {"op": "add", "text": "F0 (47,47): leaked secret ladder"},  # must be refused by deterministic check!
            ],
            "lessons": [
                {"op": "add", "text": "Branch A survived by avoiding night zombies; branch B died unarmed."},
            ],
        }
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(ans))), usage=None)

    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", fake_traj)
    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_curate)

    task, env = make(
        tmp_path / "train_jboard",
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", judge_group_size=2,
        trajectory_weight=1.0, trajectory_depth=True, trajectory_full=True,
        trajectory_plan_choice=True, trajectory_notes_grade=True,
        world_brief=True, world_brief_mode="board", memory_writer="judge", judge_write_share=1.0,
        write_weight=0.0, plan_brief=True, plan_next=True,
    )
    seed = int(task.data.info["seed"])

    class Trace:
        def __init__(self, info):
            self.info, self.rewards, self.weights, self.metrics, self.nodes = {"craftax": info}, {}, {}, {}, []
        def record_reward(self, name, score, weight):
            self.rewards[name], self.weights[name] = score, weight
        def record_metrics(self, metrics):
            self.metrics.update(metrics)

    shared_t = {
        "turn_log": "t0 F0 (10,12) HP9 | MOVE_RIGHT: moved", "record_end": "F0 (12,12) HP9",
        "plan": "1. collect_wood", "survival": "none", "notes_state": True,
        "places": "KNOWN PLACES: iron F0 (12,12)", "next_step": "make_wood_pickaxe",
        "table": "SECRET_TABLE_UNSEEN F0 (47,47)",
        "depth": "F0 (Overworld); down-ladder open, at F0 (47,47) (not seen by the agent yet)",
        "depth_end": "F0 (Overworld); down-ladder open, at F0 (47,47) (not seen by the agent yet)",
        "around_end": "SECRET_AROUND_UNSEEN F0 (47,47)",
        "way_down": "SECRET_WAY_DOWN F0 (47,47)",
        "board_meta": {"places": "KNOWN PLACES: iron F0 (12,12)", "achievements": [], "floor": 0, "max_floor": 0},
        "seed": seed,
        "brief": {"text": "", "version": 0, "mode": "board"},
    }
    traces = [
        Trace({"node_id": f"jb-{i}", "parent": "p0", "group_key": "p0", "depth": 1, "record_before": "start",
               "turns": 2, "turns_lost_of": 2, "trajectory": dict(shared_t)})
        for i in range(2)
    ]

    async def run_jboard_group():
        await asyncio.gather(*(env._grade_trajectory(t) for t in traces))

    asyncio.run(run_jboard_group())
    assert traj_calls == 1 and len(curate_prompts) == 1
    # Zero full-map leakage into curator prompt!
    assert "SECRET_TABLE_UNSEEN" not in curate_prompts[0]
    assert "SECRET_AROUND_UNSEEN" not in curate_prompts[0]
    assert "SECRET_WAY_DOWN" not in curate_prompts[0]
    assert "(47,47)" not in curate_prompts[0]
    # Metrics and board updates persisted cleanly; leaked (47,47) op refused!
    assert traces[0].metrics["judge_board_called"] == 1.0
    assert traces[0].metrics["judge_board_lm_add"] == 1.0
    assert traces[0].metrics["judge_board_ls_add"] == 1.0
    assert traces[0].metrics["judge_board_refused"] == 1.0
    assert "write" not in traces[0].rewards
    b_train = brief.board_of(brief.open_briefs(env.config.state_dir, seed).read())
    assert any("iron vein" in x for x in b_train["landmarks"])
    assert not any("47,47" in x for x in b_train["landmarks"])
    assert any("Branch A survived" in x for x in b_train["lessons"])

    # 5. End-to-end inference-time `eval_linear.py` with `--memory-writer judge` (no policy <memory> turn!)
    lin_prompts: list[str] = []

    class NoMemoryPlayer:
        def __init__(self):
            self.systems: list[str] = []
            self.got_memory_req = False
        def interaction(self, task, **_kw):
            from contextlib import asynccontextmanager
            self.systems.append(task.data.system_prompt or "")
            trace = eval_linear._EvalTrace(f"jb-lin-{len(self.systems)}")
            player = self
            class _I:
                def __init__(self):
                    self.trace = trace
                    self._run = SimpleNamespace(_session=SimpleNamespace(ctx=eval_linear._Ctx(sampling=eval_linear._Sampling(max_tokens=256))))
                async def turn(self, msg):
                    if "SHARED WORLD MEMORY" in msg and "<memory>" in msg:
                        player.got_memory_req = True
                    if "END OF SEGMENT" in msg:
                        return SimpleNamespace(last_reply=PLAN_STATE_NOTES, last_reasoning="", terminated=False)
                    return SimpleNamespace(last_reply="<action>MOVE_RIGHT</action>", last_reasoning="", terminated=False)
            @asynccontextmanager
            async def _cm():
                yield _I()
            return _cm()

    async def fake_curate_lin(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        lin_prompts.append(messages if isinstance(messages, str) else str(messages))
        ans = {
            "milestone": "enter_dungeon: find open ladder on F0.",
            "landmarks": [{"op": "add", "text": "F0 (24,24): coal vein"}],
            "lessons": [{"op": "add", "text": "Gather wood and stone before engaging mobs on F0."}],
        }
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(ans))), usage=None)

    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_curate_lin)

    lin_dir = str(tmp_path / "lin_jboard")
    lin_args = eval_linear.parse_args.__globals__["argparse"].Namespace(
        base_url="http://unused/v1", model="stub", out_dir=lin_dir,
        seed_start=10000, num_worlds=1, attempts=2, max_segments=1, on_death="respawn",
        world_brief=1, world_board_judge=1, memory_writer="judge", max_landmarks=24, max_lessons=16,
        segment_turns=2, segment_tokens=52000, window_turns=20, temperature=0.7,
        max_tokens=1024, concurrency=1, judge_backend="openai", judge_model="gemini-3.5-flash-lite",
        judge_effort="medium", judge_concurrency=1, judge_token_file="", judge_config_dir="",
        judge_bin="", judge_fallback_backend="", judge_fallback_model="",
        judge_fallback2_backend="", judge_fallback2_model="",
    )
    lin_env = eval_linear.build_env(lin_args, lin_dir)
    lin_tasks = list(CraftaxTaskset(lin_env.config.taskset).load())
    lin_player = NoMemoryPlayer()
    rows = asyncio.run(eval_linear.run_world(
        lin_env, lin_tasks[0], lin_player, lin_args, asyncio.Semaphore(1), str(tmp_path / "lin_jb_attempts.jsonl"),
    ))
    assert not lin_player.got_memory_req  # policy never asked for <memory> turn!
    assert len(lin_prompts) == 2
    assert rows[0]["board_landmarks"] == 1 and rows[1]["board_version"] >= 1
    assert any("coal vein" in s for s in lin_player.systems[1:])  # Attempt 2 read Attempt 1's judge-curated board!


def test_board_opsd_branch_filtering_turn_log_and_end_to_end(tmp_path, monkeypatch):
    names = glyph.achievement_names()
    floor_entries = tuple(a for a in FLOOR_ENTRY if a)

    # 1. play_segment with world_board_opsd=True + world_board_turn_log=True: verifies turn_log + timeline.lines()
    #    are wired cleanly into board_write_request without UnboundLocalError and records board_meta.floors_visited
    ps_task, ps_env = make(
        tmp_path / "opsd_play",
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", judge_group_size=2,
        trajectory_weight=1.0, trajectory_depth=True, trajectory_full=True,
        world_brief=True, world_brief_mode="board", memory_writer="policy",
        world_board_opsd=True, world_board_turn_log=True, judge_write_share=1.0,
        write_weight=0.0, plan_brief=True, plan_next=True,
    )
    ps_agent = BoardWritingPlayer("<memory>\nMILESTONE: keep\nLANDMARK: none\nLESSON: none\n</memory>")
    ps_out = asyncio.run(ps_env.play_segment(ps_task, ps_agent))
    assert ps_out["write"]["mode"] == "board"
    assert ps_out["write"]["board"]["state"] == "ok"
    assert ps_out["trajectory"]["board_meta"]["floors_visited"] == [0]
    assert any("THE TURN LOG of this segment" in p for p in ps_agent.received), "board_write_request must include turn log"

    # 1b. board_write_request turn_log opt-in (default unchanged; turn_log adds compact log block)
    req_plain = segments.board_write_request("", has_milestone=False, next_floor="enter_dungeon")
    req_log = segments.board_write_request(
        "", has_milestone=False, next_floor="enter_dungeon",
        turn_log="t1 F0 (10,12) HP9 | MOVE_RIGHT: moved", events=["died at F0 (10,12)"],
    )
    assert "THE TURN LOG of this segment" not in req_plain
    assert "THE TURN LOG of this segment" in req_log and "t1 F0 (10,12) HP9" in req_log and "died at F0 (10,12)" in req_log

    # 2. Branch-filtered OPSD demo: Branch A saw F1 fountain & F1 combat; Branch B stayed on F0 (zero hallucination!)
    summary = {
        "milestone_text": "enter_gnomish_mines: kill 8 creatures on F1 and descend at F1 (20,22).",
        "lm_texts": ["F1 (22,24): fountain for drinking"],
        "ls_texts": [
            "F1 orcs near (22,24) hit for 3 HP; heal above 6 HP before fighting.",
            "Standing on water with stone bridges it into walkable path.",
        ],
    }
    demo_a, meta_a = brief.build_branch_opsd_demo(
        summary,
        branch_seen_text="F1 (20,22), F1 (22,24)",
        branch_floors={0, 1},
        branch_reached={"enter_dungeon"},
        floor_entries=floor_entries,
        names=names,
    )
    assert meta_a == {"has_ms": True, "has_lm": True, "has_ls": True, "all_keep": False}
    assert "F1 (22,24): fountain" in demo_a and "F1 orcs near (22,24)" in demo_a

    demo_b, meta_b = brief.build_branch_opsd_demo(
        summary,
        branch_seen_text="F0 (10,12), F0 (11,12)",
        branch_floors={0},
        branch_reached=set(),
        floor_entries=floor_entries,
        names=names,
    )
    # Branch B never saw F1 or (22,24) -> gets keep/none for milestone & landmark, and ONLY the floorless general lesson!
    assert meta_b == {"has_ms": False, "has_lm": False, "has_ls": True, "all_keep": False}
    assert "MILESTONE: keep" in demo_b and "LANDMARK: none" in demo_b
    assert "(22,24)" not in demo_b and "Standing on water" in demo_b

    # Branch with no matching ops at all gets explicit keep/none/none abstinence demo
    demo_empty, meta_empty = brief.build_branch_opsd_demo(
        {"milestone_text": None, "lm_texts": ["F1 (22,24): fountain"], "ls_texts": ["F1 orcs near (22,24) hit hard."]},
        branch_seen_text="F0 (10,12)",
        branch_floors={0},
        branch_reached=set(),
        floor_entries=floor_entries,
        names=names,
    )
    assert meta_empty == {"has_ms": False, "has_lm": False, "has_ls": False, "all_keep": True}
    assert demo_empty == "<memory>\nMILESTONE: keep\nLANDMARK: none\nLESSON: none\n</memory>"

    # 3. End-to-end `_grade_trajectory` with `world_board_opsd=True`:
    #    1 curate_board call (NOT check_board), board updated, per-branch opsd_nodes + opsd_demo attached, no scalar write reward
    curate_calls = 0

    async def fake_traj(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        ans = {"verdicts": [
            {"branch": "A", "worked_on": "found fountain on F1", "advance": 3, "choice": 3, "prospect": 3, "safety": 3, "waste": 3, "notes": 3},
            {"branch": "B", "worked_on": "mined wood on F0", "advance": 1, "choice": 2, "prospect": 1, "safety": 3, "waste": 2, "notes": 2},
        ]}
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(ans))), usage=None)

    async def fake_curate(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        nonlocal curate_calls
        curate_calls += 1
        ans = {
            "milestone": None,
            "landmarks": [{"op": "add", "text": "F1 (22,24): fountain for drinking"}],
            "lessons": [{"op": "add", "text": "F1 fights near (22,24) are deadly at low HP; heal first."}],
        }
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(ans))), usage=None)

    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", fake_traj)
    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_curate)

    task, env = make(
        tmp_path / "opsd_e2e",
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", judge_group_size=2,
        trajectory_weight=1.0, trajectory_depth=True, trajectory_full=True,
        trajectory_plan_choice=True, trajectory_notes_grade=True,
        world_brief=True, world_brief_mode="board", memory_writer="policy",
        world_board_opsd=True, world_board_turn_log=True, judge_write_share=1.0,
        write_weight=0.0, plan_brief=True, plan_next=True,
    )
    seed = int(task.data.info["seed"])

    class Trace:
        def __init__(self, info):
            self.info, self.rewards, self.weights, self.metrics, self.nodes = {"craftax": info}, {}, {}, {}, []
        def record_reward(self, name, score, weight):
            self.rewards[name], self.weights[name] = score, weight
        def record_metrics(self, metrics):
            self.metrics.update(metrics)

    base_t = {
        "plan": "1. explore", "survival": "none", "notes_state": True,
        "places": "KNOWN PLACES: F0 (10,12)", "next_step": "enter_dungeon",
        "seed": seed, "brief": {"text": "", "version": 0, "mode": "board"},
    }
    t_a = Trace({
        "node_id": "op-a", "parent": "p0", "group_key": "p0", "depth": 1, "record_before": "start",
        "turns": 2, "turns_lost_of": 2,
        "trajectory": {
            **base_t, "turn_log": "t0 F1 (22,24) HP9 | MOVE_RIGHT: saw fountain", "record_end": "F1 (22,24) HP9",
            "board_meta": {"places": "KNOWN PLACES: fountain F1 (22,24)", "achievements": ["enter_dungeon"], "floor": 1, "max_floor": 1, "floors_visited": [0, 1]},
        },
        "write": {"mode": "board", "board": {"state": "ok"}, "slots": {"landmark": {"state": "candidate", "text": "F1 (22,24): fountain"}}, "nodes": [5]},
    })
    t_b = Trace({
        "node_id": "op-b", "parent": "p0", "group_key": "p0", "depth": 1, "record_before": "start",
        "turns": 2, "turns_lost_of": 2,
        "trajectory": {
            **base_t, "turn_log": "t0 F0 (10,12) HP9 | DO: collected wood", "record_end": "F0 (10,12) HP9",
            "board_meta": {"places": "KNOWN PLACES: tree F0 (10,12)", "achievements": [], "floor": 0, "max_floor": 0, "floors_visited": [0]},
        },
        # Unseen hallucinated coordinate (99,99) -> deterministic code check must flag opsd_mem_failed=True for DAgger!
        "write": {"mode": "board", "board": {"state": "ok"}, "slots": {"landmark": {"state": "candidate", "text": "F0 (99,99): diamond mine"}}, "nodes": [5]},
    })

    async def _run_group():
        await asyncio.gather(env._grade_trajectory(t_a), env._grade_trajectory(t_b))

    asyncio.run(_run_group())
    assert curate_calls == 1
    assert "write" not in t_a.rewards and "write" not in t_b.rewards
    assert t_a.info["opsd_nodes"] == [5] and t_b.info["opsd_nodes"] == [5]
    # Branch A had a valid grounded landmark -> opsd_mem_failed=False; Branch B hallucinated (99,99) -> opsd_mem_failed=True!
    assert t_a.info["opsd_mem_failed"] is False and t_a.metrics["opsd_4b_valid"] == 1.0 and t_a.metrics["opsd_4b_code_refused"] == 0.0
    assert t_b.info["opsd_mem_failed"] is True and t_b.metrics["opsd_4b_valid"] == 0.0 and t_b.metrics["opsd_4b_code_refused"] == 1.0
    # Branch A gets the F1 fountain + F1 lesson; Branch B gets keep/none/none (zero hallucination!)
    assert "F1 (22,24): fountain" in t_a.info["opsd_demo"]
    assert t_b.info["opsd_demo"] == "<memory>\nMILESTONE: keep\nLANDMARK: none\nLESSON: none\n</memory>"
    assert t_a.metrics["opsd_mem_active"] == 1.0 and t_a.metrics["opsd_demo_has_lm"] == 1.0 and t_a.metrics["opsd_demo_keep"] == 0.0
    assert t_b.metrics["opsd_mem_active"] == 1.0 and t_b.metrics["opsd_demo_keep"] == 1.0
    # Shared board received the curator's F1 fountain + lesson
    b_after = brief.board_of(brief.open_briefs(env.config.state_dir, seed).read())
    assert any("fountain" in x for x in b_after["landmarks"]) and any("low HP" in x for x in b_after["lessons"])
