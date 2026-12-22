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


def test_board_lessons_fifo_try_state_stripped_and_fountain_cap(tmp_path):
    """2026-12-19 (tr-mem40-v2 audit): lessons leave oldest first and never in the update that added them; kill counts
    and bracketed per-try remarks are stripped from shared lines; at most 2 fountains per floor."""
    from craftax_env import brief

    briefs = brief.open_briefs(str(tmp_path), 7)
    limits = brief.BoardLimits(max_landmarks=8, max_lessons=3)
    for ls in ("Arrows cannot be dodged by standing still", "Sleep only when enclosed by placed stone",
               "Drink before the HUD shows thirst 3"):
        brief.apply_board_updates(briefs, lessons=[ls], limits=limits, node="a")
    brief.apply_board_updates(briefs, lessons=["On F1 the orcs near (20,30) hit for 3: fight with a stone sword"],
                              limits=limits, node="b")
    lessons = brief.board_of(briefs.read())["lessons"]
    assert lessons[-1].startswith("On F1 the orcs") and len(lessons) == 3
    assert not any(x.startswith("Arrows cannot") for x in lessons)

    assert brief.strip_try_state("enter_gnomish_mines: need to kill 7 more mobs on F1 (currently 1/8) then DESCEND") == \
        "enter_gnomish_mines: need to kill the remaining mobs on F1 then DESCEND"
    assert brief.strip_try_state("enter_gnomish_mines: down-ladder on F1 - need 8 kills to open") == \
        "enter_gnomish_mines: down-ladder on F1 - need 8 kills to open"
    assert "8/8" not in brief.strip_try_state("enter_gnomish_mines: ladder on F1; still need 0 kills (already at 8/8, ladder is open) - DESCEND at F1 (24,15)")
    assert brief.strip_try_state("F0 (2,35): down-ladder to F1 (open)", landmark=True) == "F0 (2,35): down-ladder to F1"

    seen = "F1 (5,5) F1 (9,9) F1 (20,20) F0 (3,3)"
    have = ["F1 (5,5): fountain", "F1 (9,9): fountain"]
    clean, _, why = brief.check_board_landmark("F1 (20,20): fountain (just used)", have, seen, "", limits=limits)
    assert clean is None and "at most 2" in why
    clean, _, why = brief.check_board_landmark("F0 (3,3): young plant (just planted)", [], seen, "", limits=limits)
    assert clean is None and "planted" in why


def test_world_board_code_ml_multi_branch_and_lessons_only(tmp_path, monkeypatch):
    """world_board_code_ml=True: code deterministically maintains MILESTONE and LANDMARKS from the union of all
    branches' seen maps (including chests opened / ores mined during a segment, monotonic deepest floor, pinned
    ladders/enchantment tables, and migration from old policy boards), while the policy writes LESSONS only."""
    import craftax.craftax.constants as C

    # 1. Lessons-only prompt & parser (also backwards-compatible with resumed checkpoints emitting MILESTONE/LANDMARK)
    req = segments.board_write_request("", has_milestone=False, next_floor="enter_dungeon", code_ml=True)
    assert "MILESTONE and LANDMARKS are maintained automatically" in req
    assert "LESSON:" in req
    assert segments.read_board_write("<memory>\nLESSON: Watch for skeleton archers.\n</memory>", lessons_only=True) == {
        "milestone": "", "landmark": "", "lesson": "Watch for skeleton archers.",
    }
    assert segments.read_board_write(
        "<memory>\nMILESTONE: enter_dungeon: ignored\nLANDMARK: F0 (5,5): ignored\nLESSON: Orcs hit hard.\n</memory>",
        lessons_only=True,
    ) == {"milestone": "", "landmark": "", "lesson": "Orcs hit hard."}
    assert segments.read_board_write("<memory>\nLESSON: none\n</memory>", lessons_only=True) == {
        "milestone": "", "landmark": "", "lesson": "",
    }
    assert segments.read_board_write("<memory>\nLANDMARK: F0 (5,5): coal\n</memory>", lessons_only=True) is None

    # 2. Extract + merge across synthetic F0/F1/F2/F3 branches, including opened chest via map_before and migration
    game = glyph.CraftaxGame(7, None)
    bmap_start = np.array(game.state.map, copy=True)
    imap_start = np.array(game.state.item_map, copy=True)
    # Plant a chest on F1 at (10,12) at start, then simulate opening it before segment end
    bmap_start[1, 10, 12] = C.BlockType.CHEST.value
    bmap_start[1, 14, 14] = C.BlockType.FOUNTAIN.value
    bmap_start[2, 20, 22] = C.BlockType.DIAMOND.value
    bmap_start[3, 18, 19] = C.BlockType.ENCHANTMENT_TABLE_ICE.value
    # Clear procedural ladders on F1..F3 before planting deterministic test ladders
    imap_start[1:4] = C.ItemType.NONE.value
    imap_start[1, 5, 5] = C.ItemType.LADDER_UP.value
    imap_start[1, 25, 25] = C.ItemType.LADDER_DOWN_BLOCKED.value
    imap_start[2, 6, 6] = C.ItemType.LADDER_UP.value
    imap_start[2, 30, 30] = C.ItemType.LADDER_DOWN_BLOCKED.value
    imap_start[3, 8, 8] = C.ItemType.LADDER_UP.value

    bmap_end = np.array(bmap_start, copy=True)
    bmap_end[1, 10, 12] = C.BlockType.PATH.value  # chest opened during segment!
    game.state = game.state.replace(map=bmap_end, item_map=imap_start)

    exp_a = np.zeros(bmap_start.shape, dtype=bool)
    exp_a[0, :24, :24] = True
    exp_a[1, 4:16, 4:16] = True  # sees F1 up-ladder, opened chest, fountain (NOT F1 down-ladder yet)
    game.achievements = ["enter_dungeon"]
    obs_a = brief.extract_code_board_obs(game, exp_a, map_before=bmap_start, item_map_before=imap_start)

    # Pre-seed an old policy-written step_200 board with junk landmark + valid lesson -> migration must replace
    # milestone & landmarks cleanly while preserving existing lessons!
    bf = brief.open_briefs(str(tmp_path), 77)
    brief.apply_board_updates(
        bf,
        milestone="enter_gnomish_mines: old policy milestone",
        landmarks=["F0 (1,1): water fountain"],
        lessons=["Orcs hit hard; heal above 6 HP before fighting."],
        node="pre",
    )
    r1 = brief.apply_code_board_updates(bf, obs_list=[obs_a], limits=brief.BoardLimits(max_landmarks=16, max_lessons=8), node="n1")
    assert r1["changed"] and r1["milestone"]
    b1 = brief.board_of(bf.read())
    assert b1["milestone"].startswith("enter_gnomish_mines (F2 Gnomish Mines):")
    assert "F1's down-ladder" in b1["milestone"] and "most unseen in" in b1["milestone"]
    assert any("F1 (10,12): chest" in x for x in b1["landmarks"])  # opened chest captured via map_before!
    assert any("F1 (14,14): fountain" in x for x in b1["landmarks"])
    assert not any("water fountain" in x for x in b1["landmarks"])  # junk replaced
    assert b1["lessons"] == ["Orcs hit hard; heal above 6 HP before fighting."]  # existing lessons preserved

    # Branch B reaches F3 (sees F1/F2 down-ladders, F2 diamond, F3 ice enchant table, F3 up-ladder)
    exp_b = np.zeros(bmap_start.shape, dtype=bool)
    exp_b[1, 24:27, 24:27] = True
    exp_b[2, 5:32, 5:32] = True
    exp_b[3, 7:21, 7:21] = True
    game.achievements = ["enter_dungeon", "enter_gnomish_mines", "enter_sewers"]
    obs_b = brief.extract_code_board_obs(game, exp_b, map_before=bmap_start, item_map_before=imap_start)
    brief.apply_code_board_updates(bf, obs_list=[obs_b], limits=brief.BoardLimits(max_landmarks=8, max_lessons=8), node="n2")
    b2 = brief.board_of(bf.read())
    assert b2["milestone"].startswith("enter_vault (F4 Vaults):")
    assert "F1 (25,25)" in b2["milestone"] and "F2 (30,30)" in b2["milestone"]
    # Pinned ladders + F3 ice enchantment table survive tight max_landmarks=8
    assert any("F3 (18,19): ice enchantment table" in x for x in b2["landmarks"])
    assert any("F2 (30,30): down-ladder" in x for x in b2["landmarks"])
    assert len(b2["landmarks"]) <= 8

    # Later Branch C on F0 must NEVER regress deepest_floor / milestone back to enter_dungeon!
    exp_c = np.zeros(bmap_start.shape, dtype=bool)
    exp_c[0, 20:28, 20:28] = True
    game.achievements = []
    obs_c = brief.extract_code_board_obs(game, exp_c)
    brief.apply_code_board_updates(bf, obs_list=[obs_c], limits=brief.BoardLimits(max_landmarks=8, max_lessons=8), node="n3")
    b3 = brief.board_of(bf.read())
    assert b3["milestone"].startswith("enter_vault (F4 Vaults):")

    # 3. End-to-end CraftaxEnv: LESSON: none skips LLM board judge while STILL updating code milestone + landmarks!
    board_calls = []

    async def fail_board_judge(self, *a, **kw):
        board_calls.append(1)
        raise AssertionError("Board judge must not be called when all branches answer LESSON: none")

    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fail_board_judge)
    task, env = make(
        tmp_path / "env_cml",
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", judge_group_size=1,
        trajectory_weight=0.0, world_brief=True, world_brief_mode="board",
        world_board_judge=True, world_board_code_ml=True,
        world_board_max_landmarks=24, world_board_max_lessons=12,
        memory_writer="policy", write_weight=0.25, write_penalty=0.25, write_repeat_penalty=0.05,
        plan_brief=True, plan_next=True,
    )
    seed = int(task.data.info["seed"])
    p_none = BoardWritingPlayer("<memory>\nLESSON: none\n</memory>")
    out = asyncio.run(env.play_segment(task, p_none))
    assert "MILESTONE and LANDMARKS are maintained automatically" in p_none.received[-1]
    assert "code_board_obs" in out
    asyncio.run(env.finalize(task, SimpleNamespace(traces=[out["trace"]])))
    assert len(board_calls) == 0
    b_env = brief.board_of(brief.open_briefs(env.config.state_dir, seed).read())
    assert b_env["milestone"].startswith("enter_dungeon (F1 Dungeon):")
    assert out["trace"].rewards["write"] == 0.0


def test_lesson_durability_and_transient_f0_mob_guards():
    """Deterministic lesson checks reject single-try state and transient F0 mob sightings while keeping durable lessons."""
    seen = "F0 (10,12) F0 (22,18) F1 (14,16) F2 (20,20)"
    game = "F0 (Overworld)"

    # Single-try / ephemeral state rejected (score 0 -> -write_repeat_penalty)
    for bad in (
        "I am currently at F0 (10,12) with Wood:2 and Stone:1.",
        "Too far north from the crafting table right now.",
        "Stuck at F0 (10,12) trying to mine iron.",
        "My health is at 3 so I must retreat immediately.",
    ):
        clean, sc, why = brief.check_board_lesson(bad, [], seen, game, played_turns=40)
        assert clean is None and sc == 0, f"expected ephemeral reject for {bad!r}, got {(clean, sc, why)}"

    # Transient Overworld (F0) mob coordinate sightings rejected (blocks Shapley k=1 mob exploit)
    for bad_mob in (
        "Skeleton at F0 (10,12) deals ranged damage.",
        "Zombie near F0 (22,18) chased me at night.",
        "Spider patrolling F0 (10,12) in the woods.",
    ):
        clean, sc, why = brief.check_board_lesson(bad_mob, [], seen, game, played_turns=40)
        assert clean is None and sc == 0 and "transient F0 mob" in why, f"got {(clean, sc, why)}"

    # Durable lessons pass: F1+ combat/routing, F0 route/negative-space/choke, world-specific potions
    for good in (
        "F1 corridor east of (14,16) leads to the down-ladder; go north around lava.",
        "West edge of F0 is solid ocean; search east for the down-ladder.",
        "Red potion restored health on this seed; save blue potions for mana.",
        "Orcs on F1 near (14,16) hit for 3 HP; bring stone sword and heal first.",
        "Skeletons guard the F0 down-ladder choke at (10,12); approach from south.",
    ):
        clean, sc, why = brief.check_board_lesson(good, [], seen, game, played_turns=40)
        assert clean is not None and sc == 0, f"expected pass for {good!r}, got {(clean, sc, why)}"


def test_shapley_protect_deep_bonus_and_strict_repeat_penalty(tmp_path, monkeypatch):
    """Shapley splits duplicate F0 lessons, protects F1+ lessons from 1/k discounting, applies deep_bonus,
    and keeps code/judge-rejected repeats strictly negative (-write_repeat_penalty)."""
    cfg = dict(
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", judge_group_size=5,
        trajectory_weight=1.0, trajectory_full=True,
        world_brief=True, world_brief_mode="board", world_board_min_score=2,
        world_board_code_ml=True,
        world_board_shapley=True, world_board_shapley_beta=0.5,
        world_board_shapley_code_dup=True, world_board_shapley_prompt=True,
        world_board_shapley_protect_deep=True, world_board_deep_bonus=1.5,
        memory_writer="policy", write_weight=0.5, write_penalty=0.25, write_repeat_penalty=0.05,
        plan_brief=True, plan_next=True,
    )
    task, env = make(tmp_path, **cfg)
    seed = int(task.data.info["seed"])
    bf = brief.open_briefs(env.config.state_dir, seed)
    brief.apply_board_updates(
        bf,
        milestone="enter_gnomish_mines (F2): kill 8 on F1.",
        lessons=["West edge of F0 is solid ocean; search east for stone."],
        node="init",
    )

    # Shapley prompt reminder appears in lessons-only write request
    req = segments.board_write_request(bf.read()["text"], has_milestone=True, code_ml=True, shapley_prompt=True)
    assert "Other branches on this map are writing updates at the same time:" in req

    async def fake_board_judge(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        # S1 & S2: duplicate F0 durable lessons (quality 3, k=2)
        # S3 & S4: duplicate F1 deep lessons (quality 3, k=2, protected_deep=True + deep_bonus=1.5)
        ans = {
            "items": [
                {"id": "S1", "grounded": True, "new": True, "useful": True, "contradicted": False, "duplicate_of": None, "score": 3, "why": "ok"},
                {"id": "S2", "grounded": True, "new": True, "useful": True, "contradicted": False, "duplicate_of": "S1", "score": 3, "why": "dup of S1"},
                {"id": "S3", "grounded": True, "new": True, "useful": True, "contradicted": False, "duplicate_of": None, "score": 3, "why": "deep"},
                {"id": "S4", "grounded": True, "new": True, "useful": True, "contradicted": False, "duplicate_of": "S3", "score": 3, "why": "dup deep"},
            ],
            "best_milestone": None,
        }
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(ans))), usage=None)

    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_board_judge)

    shared = {
        "turn_log": "t0 F0 (10,12) HP9 | MOVE_RIGHT: moved", "record_end": "GAME RECORD end",
        "plan": "1. explore", "survival": "none", "notes_state": True,
        "places": "KNOWN PLACES: F0 (10,12), F1 (14,16)", "next_step": "enter_gnomish_mines",
        "table": "open achievements", "seed": seed,
        "brief": {"text": bf.read()["text"], "version": bf.read()["version"], "mode": "board"},
    }
    writes = [
        # Branch 0 & 1: duplicate F0 durable route lessons (k=2 -> mult=0.75)
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0}, "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "candidate", "score": 0, "text": "South edge of F0 ends in deep water; route northeast for coal."},
        }, "achievements": ["enter_dungeon"], "floor": 0, "places": "F0 (10,12)", "nodes": []},
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0}, "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "candidate", "score": 0, "text": "South side of F0 ends in deep water; route northeast for coal."},
        }, "achievements": ["enter_dungeon"], "floor": 0, "places": "F0 (10,12)", "nodes": []},
        # Branch 2 & 3: duplicate F1 deep lessons (protected -> mult=1.0, deep_bonus=1.5 -> score=1.5)
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0}, "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "candidate", "score": 0, "text": "F1 corridor east of (14,16) is a dead end; take north passage for ladder."},
        }, "achievements": ["enter_dungeon"], "floor": 1, "places": "F1 (14,16)", "nodes": []},
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0}, "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "candidate", "score": 0, "text": "F1 east corridor from (14,16) dead-ends; take north passage for ladder."},
        }, "achievements": ["enter_dungeon"], "floor": 1, "places": "F1 (14,16)", "nodes": []},
        # Branch 4: transient F0 mob sighting -> code-refused with strictly negative -write_repeat_penalty (-0.05)
        {"mode": "board", "board": {"state": "ok"}, "slots": {
            "milestone": {"state": "keep", "score": 0}, "landmark": {"state": "none", "score": 0},
            "lesson": {"state": "candidate", "score": 0, "text": "Skeleton at F0 (10,12) shoots arrows."},
        }, "achievements": ["enter_dungeon"], "floor": 0, "places": "F0 (10,12)", "nodes": []},
    ]
    infos = [{"node_id": f"s-{i}", "parent": "p0", "group_key": "p0", "depth": 2, "record_before": "start",
              "turns": 40, "turns_lost_of": 40, "trajectory": dict(shared), "write": w}
             for i, w in enumerate(writes)]
    res = asyncio.run(env._check_writes(infos, gate=None, price=None, costs=[]))
    assert res[0]["score"] == pytest.approx(0.75)
    assert res[1]["score"] == pytest.approx(0.75)
    assert res[0]["slots"]["lesson"]["cluster_size"] == 2 and res[0]["slots"]["lesson"]["protected_deep"] is False
    assert res[2]["score"] == pytest.approx(1.5)
    assert res[3]["score"] == pytest.approx(1.5)
    assert res[2]["slots"]["lesson"]["protected_deep"] is True and res[2]["slots"]["lesson"]["shapley_mult"] == 1.0
    assert res[4]["slots"]["lesson"]["state"] == "refused" and res[4]["score"] == pytest.approx(-0.05)


def test_jboard_code_ml_and_survival_lesson_cap(tmp_path, monkeypatch):
    """JBoard (`memory_writer='judge'`) with `world_board_code_ml=True`:
    - Code deterministically maintains MILESTONE + LANDMARKS from `code_board_obs`
    - Judge curator uses `BOARD_CURATE_LESSONS_ONLY` and curates LESSONS only (ADD/UPDATE/DROP)
    - Deterministic `max_survival_lessons` cap prevents survival/vitals lesson saturation
    - Code MILESTONE + LANDMARKS still update even if the curator call fails."""
    import craftax.craftax.constants as C

    # 1. Unit test apply_board_ops with code_obs + max_survival_lessons=2
    game = glyph.CraftaxGame(7, None)
    bmap = np.array(game.state.map, copy=True)
    imap = np.array(game.state.item_map, copy=True)
    bmap[1, 14, 14] = C.BlockType.FOUNTAIN.value
    imap[1] = C.ItemType.NONE.value
    imap[1, 5, 5] = C.ItemType.LADDER_UP.value
    imap[1, 22, 22] = C.ItemType.LADDER_DOWN_BLOCKED.value
    game.state = game.state.replace(map=bmap, item_map=imap)
    game.achievements = ["enter_dungeon"]
    exp = np.zeros(bmap.shape, dtype=bool)
    exp[1, 4:24, 4:24] = True
    obs = brief.extract_code_board_obs(game, exp, map_before=bmap, item_map_before=imap)

    bf = brief.open_briefs(str(tmp_path), 99)
    limits = brief.BoardLimits(max_landmarks=12, max_lessons=8, max_survival_lessons=2)
    seen = "F1 (5,5) F1 (14,14) F1 (22,22) F0 (24,24)"
    ops1 = {
        "milestone": "enter_dungeon: judge milestone should be ignored in code_ml",
        "landmarks": [{"op": "add", "text": "F0 (24,24): judge landmark should be ignored"}],
        "lessons": [
            {"op": "add", "text": "Drink water before thirst drops below 2 on F1."},
            {"op": "add", "text": "Sleep inside stone walls to avoid night ambush deaths."},
            {"op": "add", "text": "Eat food before hunger hits 1 or HP drains fast."},  # 3rd survival -> refused by cap!
            {"op": "add", "text": "North corridor from F1 (5,5) dead-ends; head southeast to ladder (22,22)."},
        ],
    }
    s1 = brief.apply_board_ops(
        bf, ops1, seen_text=seen, game_text="F1 (Dungeon)", reached={"enter_dungeon"},
        limits=limits, max_ops_per_kind=(4, 2, 2), code_obs=[obs], node="j1",
    )
    assert s1["code_ml"] is True and s1["changed"] is True
    assert s1["lm_add"] >= 1 and s1["ls_add"] == 3 and s1["refused"] == 1
    assert any("survival/vitals lesson cap (2)" in r["why"] for r in s1["refused_items"])
    doc1 = bf.read()
    b1 = brief.board_of(doc1)
    assert b1["milestone"].startswith("enter_gnomish_mines (F2 Gnomish Mines):")
    assert any("F1 (22,22): down-ladder" in x for x in b1["landmarks"])
    assert not any("judge landmark" in x for x in b1["landmarks"])
    assert len(b1["lessons"]) == 3
    rendered_ids = brief.render_board_with_ids(doc1, limits, code_ml=True)
    assert "AUTO-MAINTAINED BY CODE" in rendered_ids
    assert "survival/vitals: 2/2" in rendered_ids

    # Dropping S1 frees a survival slot so a new survival lesson can be added in the same call (drop -> update -> add)
    ops2 = {
        "milestone": None,
        "landmarks": [],
        "lessons": [
            {"op": "drop", "id": "S1", "why": "replaced"},
            {"op": "add", "text": "Eat food before hunger hits 1 or HP drains fast."},
        ],
    }
    s2 = brief.apply_board_ops(
        bf, ops2, seen_text=seen, game_text="F1 (Dungeon)", reached={"enter_dungeon"},
        limits=limits, code_obs=[obs], node="j2",
    )
    assert s2["ls_drop"] == 1 and s2["ls_add"] == 1 and s2["refused"] == 0

    # 2. End-to-end CraftaxEnv (memory_writer="judge", world_board_code_ml=True, trajectory_weight=0.0)
    curator_prompts = []

    async def fake_curator(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        curator_prompts.append(messages)
        ans = {
            "milestone": None,
            "landmarks": [],
            "lessons": [{"op": "add", "text": "West half of F0 is open grass; head east to find stone and coal."}],
        }
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(ans))), usage=None)

    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fake_curator)
    j_task, j_env = make(
        tmp_path / "jboard_cml",
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", judge_group_size=1,
        trajectory_weight=0.0, world_brief=True, world_brief_mode="board",
        world_board_code_ml=True, world_board_max_landmarks=16, world_board_max_lessons=8,
        world_board_max_survival_lessons=3,
        memory_writer="judge", judge_write_share=1.0,
        plan_brief=True, plan_next=True,
    )
    j_seed = int(j_task.data.info["seed"])
    assert j_env.board_judge_curate_on() is True and j_env.board_writes_on() is False
    # Policy is NOT asked for <memory> write in judge mode
    p_jb = BoardWritingPlayer("unused")
    out_j = asyncio.run(j_env.play_segment(j_task, p_jb))
    assert not any(m.startswith("MEMORY.") for m in p_jb.received)
    assert "code_board_obs" in out_j and "board_meta" in out_j["trajectory"]
    asyncio.run(j_env.finalize(j_task, SimpleNamespace(traces=[out_j["trace"]])))
    assert len(curator_prompts) == 1
    assert "MILESTONE and LANDMARKS are maintained automatically by the game" in curator_prompts[0]
    assert "survival/vitals: 0/3" in curator_prompts[0]
    jb_board = brief.board_of(brief.open_briefs(j_env.config.state_dir, j_seed).read())
    assert jb_board["milestone"].startswith("enter_dungeon (F1 Dungeon):")
    assert any("West half of F0" in x for x in jb_board["lessons"])

    # 3. Curator failure fallback: code MILESTONE + LANDMARKS still persist!
    async def fail_curator(self, *a, **kw):
        raise RuntimeError("judge timeout")

    monkeypatch.setattr(CraftaxMemoryWriter, "complete", fail_curator)
    j_task2, j_env2 = make(
        tmp_path / "jboard_cml_fail",
        segment_turns=2, code_facts=True, notes_findings=False, notes_state=True,
        notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group", judge_group_size=1,
        trajectory_weight=0.0, world_brief=True, world_brief_mode="board",
        world_board_code_ml=True, memory_writer="judge", judge_write_share=1.0,
        plan_brief=True, plan_next=True,
    )
    j_seed2 = int(j_task2.data.info["seed"])
    out_j2 = asyncio.run(j_env2.play_segment(j_task2, BoardWritingPlayer("unused")))
    asyncio.run(j_env2.finalize(j_task2, SimpleNamespace(traces=[out_j2["trace"]])))
    jb_board2 = brief.board_of(brief.open_briefs(j_env2.config.state_dir, j_seed2).read())
    assert jb_board2["milestone"].startswith("enter_dungeon (F1 Dungeon):")
    assert out_j2["trace"].info["craftax"]["trajectory_judge"]["board_curate"]["error"] == "curator call failed"
