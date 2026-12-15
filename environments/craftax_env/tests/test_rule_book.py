"""The rule book and the world brief (docs/craftax-judge-memory.md): the condition language the game can check,
a rule's life from trial to settled, the tracker through one segment, a played segment that shows a rule, and
the judge's rule and brief stored by the leader of a sibling-group call."""

import asyncio
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from craftax_env import brief, glyph, rulebook as rb
from crafter_env import codex_cli
from craftax_env.trajectory import CraftaxMemoryWriter, CraftaxTrajectoryJudge, judge_trajectory_group
from crafter_env.capi import CrafterJudgeConfig
from crafter_env.judge import GroupRendezvous

from test_segments import SegmentPlayer, make

TORCH = {"floor": 2, "when": "underground and dark and torches>=1 and no near enemy",
         "do": "PLACE_TORCH before exploring further.", "done": "seen up 8", "within": 6, "why": "A and C lit the room"}


def now(**kw):
    counts = {**dict.fromkeys(rb.COUNTS, 0), "health": 9, "food": 9, "drink": 9, "energy": 9, **kw.pop("counts", {})}
    return {"counts": counts, "near": set(), "enemy": None, "night": False, "asleep": False, "ladder_open": False,
            "ladder_seen": False, "on_ladder": False, **kw}


def test_conditions_parse_to_what_the_game_checks():
    cond = rb.parse("Underground and dark>=50, torches >= 1 and no near enemy")
    assert rb.text_of(cond) == "underground and dark>=50 and torches>=1 and no near enemy"
    assert rb.parse(rb.text_of(cond)) == cond  # what the book stores parses back to the same atoms
    dark = now(counts={"floor": 2, "dark": 70, "torches": 1})
    assert rb.holds(cond, dark) and not rb.holds(cond, {**dark, "enemy": 3})
    assert not rb.holds(cond, now(counts={"floor": 0, "dark": 70, "torches": 1}))
    assert rb.text_of(rb.parse("hp < 4 and near water and on F1 and ladder open")) == "HP<4 and near water and on F1 and ladder open"
    assert rb.holds(rb.parse("enemy within 2"), now(enemy=2)) and not rb.holds(rb.parse("enemy within 2"), now(enemy=3))
    for bad in ("facing a wall", "near the big lake", "luck>=3", "", "energy<=2 and feeling tired"):
        assert rb.parse(bad) is None  # one part the game cannot check refuses the whole condition
    assert rb.parse("seen up 8") is None and rb.parse("seen up 8", deltas=True) == [("delta", "seen", "up", 8)]
    base = now(counts={"seen": 100, "torches": 2})
    after = now(counts={"seen": 109, "torches": 1})
    assert rb.holds(rb.parse("seen up 8 and torches down 1", True), after, base)
    assert not rb.holds(rb.parse("seen up 10", True), after, base) and not rb.holds(rb.parse("seen up 1", True), after)


def test_facts_come_from_the_game():
    game = glyph.CraftaxGame(7, None)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    explored[0] |= game.visible()[1]
    f = rb.facts(game, explored)
    assert f["counts"]["floor"] == 0 and f["counts"]["dark"] == 0 and f["counts"]["seen"] == int(explored.sum())
    assert f["ladder_open"] and not f["on_ladder"] and f["enemy"] is None
    game.state = game.state.replace(light_map=game.state.light_map * 0)
    assert rb.facts(game, explored)["counts"]["dark"] == 100


def test_a_rule_must_parse_and_name_an_action():
    rule, why = rb.check_rule(TORCH)
    assert why == "" and rule["when"] == "underground and dark>=50 and torches>=1 and no near enemy" and rule["floor"] == 2
    assert rb.check_rule({**TORCH, "do": "be careful in the dark"}) == (None, "'do' names no action of the game")
    assert rb.check_rule({**TORCH, "when": "when it feels dark"})[1] == "the game cannot check 'when'"
    assert rb.check_rule({**TORCH, "done": "the room is lit"})[1] == "the game cannot check 'done'"
    assert rb.check_rule({**TORCH, "within": 99})[0]["within"] == 16 and rb.check_rule("PLACE_TORCH")[0] is None


def test_a_rule_goes_from_trial_to_settled():
    limits = rb.Limits(probation=4, verdict_n=6, settle_n=10, trials=1)
    book = {"next": 1, "rules": []}
    rule = rb.check_rule(TORCH)[0]
    assert rb.propose(book, rule, limits) == ("R1", "")
    assert rb.propose(book, rule, limits) == (None, "the book has it as R1 (trial)")
    other = rb.check_rule({**TORCH, "when": "on F2 and energy<=2", "do": "SLEEP", "done": "energy up 2"})[0]
    assert rb.propose(book, other, limits) == (None, "the trial list of that floor is full")
    assert rb.record(book, {"R1": {"turns": 50, "fired": 3, "hidden": 3, "hidden_done": 1}}, limits) == []  # still on trial
    rows = rb.record(book, {"R1": {"turns": 20, "fired": 1, "hidden": 1, "hidden_done": 0}}, limits)
    assert [(r["from"], r["to"]) for r in rows] == [("trial", "active")] and book["rules"][0]["status"] == "active"
    rows = rb.record(book, {"R1": {"shown": 6, "shown_done": 5, "hidden": 2, "hidden_done": 0}}, limits)
    assert rows == []  # shown 5/6 vs hidden 1/6: it helps, kept
    rows = rb.record(book, {"R1": {"shown": 4, "shown_done": 4, "hidden": 4, "hidden_done": 4, "turns": 100}}, limits)
    assert rows == []  # 9/10 vs 5/10
    learned = {"next": 2, "rules": [{**rule, "id": "R1", "status": "active", "stats": {**dict.fromkeys(rb._STATS, 0), "shown": 10, "shown_done": 8, "hidden": 10, "hidden_done": 8}}]}
    assert rb.record(learned, {}, limits)[0]["to"] == "learned"
    for stats, why in (({"shown": 6, "shown_done": 1, "hidden": 6, "hidden_done": 4}, "showing it does worse"),
                       ({"shown": 10, "shown_done": 3, "hidden": 10, "hidden_done": 3}, "showing it does not help"),
                       ({"turns": 300, "fired": 90}, "advice, not a rule"), ({"turns": 4000, "fired": 1}, "fired 1 times")):
        doc = {"next": 2, "rules": [{**rule, "id": "R1", "status": "active", "stats": {**dict.fromkeys(rb._STATS, 0), **stats}}]}
        row = rb.record(doc, {}, limits)[0]
        assert row["to"] == "retired" and why in row["why"]
    anyway = {"next": 2, "rules": [{**rule, "id": "R1", "status": "trial", "stats": {**dict.fromkeys(rb._STATS, 0), "hidden": 10, "hidden_done": 10}}]}
    assert "comes anyway" in rb.record(anyway, {}, limits)[0]["why"]
    assert rb.live(learned, 2) and not rb.live(learned, 1) and rb.live(learned)  # a floor tag, and no tag asked


def _rule(rid, status="active", **kw):
    return {**rb.check_rule({**TORCH, **kw})[0], "id": rid, "status": status, "stats": dict.fromkeys(rb._STATS, 0)}


def test_tracker_fires_on_the_edge_and_follows_the_consequence():
    dark = lambda seen, **kw: now(counts={"floor": 2, "dark": 80, "torches": 2, "seen": seen}, **kw)  # noqa: E731
    lit = lambda seen: now(counts={"floor": 2, "dark": 10, "torches": 1, "seen": seen})  # noqa: E731
    t = rb.Tracker([_rule("R1")], 1.0, random.Random(0))
    lines = t.observe(dark(100), 0)
    assert len(lines) == 1 and lines[0].startswith("[Rule R1, now that underground and dark>=50") and "PLACE_TORCH" in lines[0]
    assert t.observe(dark(101), 1) == []  # still true: no second line while the occasion is open
    assert t.observe(lit(110), 2) == []  # seen +10: the consequence came
    assert t.observe(dark(110), 3) != []  # it turned true again: a new occasion
    for turn in range(4, 10):
        t.observe(dark(110), turn)  # nothing new seen for 6 turns: closed without it
    assert t.observe(lit(111), 10) == [] and t.observe(dark(111), 11) != []
    t.died(12)
    out = t.finish()
    assert [(o["turn"], o["done"]) for o in out["occasions"]] == [(0, True), (3, False), (11, False)]
    assert out["occasions"][2]["why"] == "died" and out["score"] == pytest.approx(1 / 3) and out["shown"] == 3
    assert out["tally"]["R1"] == {**dict.fromkeys(rb._STATS, 0), "turns": 12, "fired": 3, "shown": 3, "shown_done": 1}
    assert "base" not in out["occasions"][0] and json.dumps(out)  # what the episode log and the judge get
    text = rb.fired_text(out["occasions"], {"R1": _rule("R1")})
    assert "R1 fired at reply 0 (shown to the agent)" in text and "consequence came by reply 2" in text and "died first" in text

    hidden = rb.Tracker([_rule("R1"), _rule("R2", status="trial", when="on F2 and energy<=2", do="SLEEP", done="energy up 2")],
                        0.0, random.Random(0))
    assert hidden.observe(now(counts={"floor": 2, "dark": 80, "torches": 2, "seen": 100, "energy": 1}), 0) == []
    hidden.observe(now(counts={"floor": 2, "dark": 80, "torches": 2, "seen": 120, "energy": 4}), 1)
    out = hidden.finish()
    assert [(o["rule"], o["shown"], o["done"]) for o in out["occasions"]] == [("R1", False, True), ("R2", False, True)]
    assert out["score"] == 1.0 and out["paid"] == 1  # the trial rule is counted for the book, not paid

    floors = rb.Tracker([_rule("R1")], 1.0, random.Random(0))
    assert floors.observe(now(counts={"floor": 1, "dark": 80, "torches": 2}), 0) == []  # another floor: not checked
    assert floors.finish()["tally"] == {}
    moot = rb.Tracker([_rule("R1", done="torches>=1")], 1.0, random.Random(0))
    assert moot.observe(dark(100), 0) == [] and moot.finish()["tally"]["R1"]["moot"] == 1  # already true when it fires

    both = rb.Tracker([_rule("R1"), _rule("R2", when="on F2 and energy<=2", do="SLEEP", done="energy up 2")], 1.0, random.Random(0))
    lines = both.observe(now(counts={"floor": 2, "dark": 80, "torches": 2, "energy": 1}), 0)
    assert len(lines) == 1 and "[Rule R2" in lines[0]  # one line per turn, the body before the rest
    assert sorted((o["rule"], o["shown"]) for o in both.open.values()) == [("R1", False), ("R2", True)]


def test_a_segment_shows_a_rule_and_pays_its_consequence(tmp_path):
    task, env = make(tmp_path, segment_turns=8, rule_book=True, rule_show_share=1.0, rule_weight=0.5)
    wood = {**rb.check_rule({"floor": 0, "when": "on F0 and wood<1", "do": "Face a tree and DO to collect wood.",
                             "done": "wood up 1", "within": 3})[0], "id": "R1", "status": "active", "stats": dict.fromkeys(rb._STATS, 0)}
    trial = {**rb.check_rule({"when": "on F0 and energy>=1", "do": "NOOP", "done": "floor up 1", "within": 2})[0],
             "id": "R2", "status": "trial", "stats": dict.fromkeys(rb._STATS, 0)}
    env._rule_book().update(lambda doc: (doc.update(next=3, rules=[wood, trial]), []))
    player = SegmentPlayer()
    out = asyncio.run(env.play_segment(task, player))
    assert rb.SYSTEM_NOTE in player.systems[0]
    assert "[Rule R1, now that on F0 and wood<1] Face a tree and DO to collect wood. Done when: wood up 1, within 3 turns." in player.received[0]
    assert "[Rule R2" not in "".join(player.received)  # a trial rule is checked, never shown
    occasions = out["rules"]["occasions"]
    first = min((o for o in occasions if o["rule"] == "R1"), key=lambda o: o["turn"])
    assert first["turn"] == 0 and first["shown"] and all(not o["shown"] for o in occasions if o["rule"] == "R2")
    trace = out["trace"]
    paid = [o for o in occasions if o["status"] == "active"]
    assert trace.rewards["rules"] == pytest.approx(sum(o["done"] for o in paid) / len(paid)) and trace.weights["rules"] == 0.5
    assert trace.metrics["rules_live"] == 2.0 and trace.metrics["rule_lines"] >= 1.0
    book = env._rule_book().read()
    r1, r2 = book["rules"]
    assert r1["stats"]["fired"] >= 1 and r1["stats"]["shown"] == len(paid) and r1["stats"]["turns"] == 9
    assert r2["stats"]["hidden"] >= 1 and r2["stats"]["hidden_done"] == 0 and r2["stats"]["shown"] == 0

    off_task, off = make(tmp_path / "off", segment_turns=4)
    quiet = SegmentPlayer()
    asyncio.run(off.play_segment(off_task, quiet))
    assert rb.SYSTEM_NOTE not in quiet.systems[0] and "[Rule" not in "".join(quiet.received)
    with pytest.raises(ValueError, match="rule_weight > 0 needs rule_book"):
        make(tmp_path / "bad", segment_turns=4, rule_weight=1.0)


def test_the_static_forms_list_the_active_rules_once_and_show_nothing_at_the_trigger(tmp_path):
    def played(**knobs):
        task, env = make(tmp_path / "-".join(map(str, knobs.values())), segment_turns=3, code_facts=True, notes_judge="code",
                         **{"rule_book": True, "rule_show_share": 1.0, **knobs})
        rule, _ = rb.check_rule({"when": "wood<=5", "do": "DO facing a tree.", "done": "wood up 1", "why": "A cut wood and built a table."})
        env._rule_book().update(lambda doc: (rb.propose(doc, rule, rb.Limits()), []))
        env._rule_book().update(lambda doc: (doc["rules"][0].update(status="active"), []))
        player = SegmentPlayer()
        out = asyncio.run(env.play_segment(task, player))
        return env, player, out

    env, player, out = played(rule_form="advice", rule_book_frozen=True)
    assert "ADVICE" in player.systems[0] and "- When wood<=5: DO facing a tree." in player.systems[0] and "[Rule" not in player.systems[0]
    assert out["rules"]["shown"] == 0 and out["rules"]["tally"]["R1"]["fired"] == 1 and out["trace"].metrics["rule_lines"] == 0.0
    assert env._rule_book().read()["rules"][0]["stats"]["fired"] == 0  # frozen: the book keeps its counts
    env, player, out = played(rule_form="outcome")
    assert "WHAT EARLIER GAMES SHOWED\n" in player.systems[0] and "- A cut wood and built a table." in player.systems[0]
    assert "DO facing a tree" not in player.systems[0] and env._rule_book().read()["rules"][0]["stats"]["fired"] == 1
    env, player, out = played(rule_show_share=0.0)
    assert "RULES" not in player.systems[0] and "ADVICE" not in player.systems[0] and out["rules"]["shown"] == 0
    env, player, out = played()
    assert "RULES\n" in player.systems[0] and out["trace"].metrics["rule_lines"] == 1.0  # the occasion is still open at the end
    assert rb.check_rule({"when": "health<=3", "do": "MOVE away from the enemy.", "done": "no near enemy"})[0] is not None


def test_the_brief_keeps_three_lines_and_only_given_places():
    seen = "ladder down F1 (12,30)\nt4 F1 (10,28) HP7 | MOVE_UP"
    text, why = brief.check_brief("Sure.\nMILESTONE: reach F2 by the ladder at F1 (12,30).\nBRING: 2 torches, energy 6+\n"
                                  "BLOCKERS: three branches died with energy 0 at F1 (10,28)", seen)
    assert why == "" and text.splitlines() == ["MILESTONE: reach F2 by the ladder at F1 (12,30).",
                                               "BLOCKERS: three branches died with energy 0 at F1 (10,28)", "BRING: 2 torches, energy 6+"]
    assert brief.check_brief("MILESTONE: the ladder at F1 (40,2)", seen) == (None, "names a place no branch was given: (40,2)")
    assert brief.check_brief("BRING: torches", seen)[1] == "no MILESTONE line"
    assert brief.check_brief("MILESTONE: " + "go " * 200, seen)[1] == "over 120 words" and brief.check_brief(None, seen)[0] is None


def test_the_judge_writes_a_rule_and_the_brief_once_per_group(tmp_path, monkeypatch):
    task, env = make(tmp_path, segment_turns=4, code_facts=True, notes_judge="code", judge=CrafterJudgeConfig(model="stub"),
                     judge_mode="group", trajectory_weight=0.5, rule_book=True, world_brief=True)
    asked = []
    reply = {"rule": dict(TORCH), "brief": "MILESTONE: open the ladder at F2 (5,6): 8 kills.\nBLOCKERS: energy 0.\nBRING: 2 torches."}

    async def complete(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        asked.append(messages)
        grades = [{"branch": label, "worked_on": "wood", "advance": i, "choice": 3, "waste": 2} for i, label in enumerate("ABC")]
        text = "```json\n" + json.dumps({"verdicts": grades}) + "\n```"
        # Codex's fault of 2026-12-14: the key of worked_on dropped from the second branch on
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=text.replace('"B", "worked_on": "wood"', '"B", "wood"'))), usage=None)

    async def write(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        wrote.append((messages, codex_cli.EFFORT.get()))
        return SimpleNamespace(parsed=parse(SimpleNamespace(text="Here it is: " + json.dumps(reply))), usage=None)

    wrote = []
    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", complete)
    monkeypatch.setattr(CraftaxMemoryWriter, "complete", write)

    class Trace:
        def __init__(self, info):
            self.info, self.rewards, self.metrics = {"craftax": info}, {}, {}

        def record_reward(self, name, score, weight):
            self.rewards[name] = score

        def record_metrics(self, metrics):
            self.metrics.update(metrics)

    def group(parent, version):
        shared = {"turn_log": "t0 F2 (5,6) HP9 | MOVE_LEFT: moved", "record_end": "GAME RECORD end", "plan": "1. goal: enter_sewers",
                  "survival": "1. drink", "places": "KNOWN PLACES", "next_step": "enter_sewers", "seed": 42,
                  "rules": "(none yet)", "brief": {"text": "", "version": version}}
        return [Trace({"node_id": f"{parent}-{i}", "parent": parent, "group_key": parent, "depth": 3,
                       "trajectory": {**shared, "rules_fired": "(no rule fired)"}, "record_before": "GAME RECORD start", "turns": 3})
                for i in range(3)]

    rendezvous = GroupRendezvous(str(tmp_path / "groups"), size=3, timeout_s=30, poll_s=0.05)

    async def judge(traces):
        await asyncio.gather(*(judge_trajectory_group(rendezvous, CraftaxTrajectoryJudge(CrafterJudgeConfig(model="stub")), t, weight=1.0,
                                                      gate=None, episode_log=None, writer=CraftaxMemoryWriter(CrafterJudgeConfig(model="stub")),
                                                      write_wanted=env._write_wanted, writes=env._judge_writes, writer_effort="high")
                               for t in traces))
        return traces

    first = asyncio.run(judge(group("a", 0)))
    prompt = asked[0]
    assert len(asked) == 1 and "== The rule book" in prompt and "-- rules that fired in this branch --" in prompt
    assert '"rule"' not in prompt and '"brief"' not in prompt and "dark = the percent" not in prompt  # the grading call writes nothing
    (ask, effort), = wrote  # one second call for the group, by its leader, at the writer's effort
    assert effort == "high" and codex_cli.EFFORT.get() is None
    assert "You do not grade" in ask and "write the first one (null is not an answer here)" in ask and "dark = the percent" in ask
    assert "advance 1, choice 3, waste 2 (wood)" in ask and "-- rules that fired in this branch --" in ask
    assert 'JSON only: {"rule": {"floor": 2' in ask and '"brief": "MILESTONE' in ask and "{" not in ask.split("Answer with JSON only")[0]
    book = env._rule_book().read()
    assert [(r["id"], r["status"], r["source"]["seed"]) for r in book["rules"]] == [("R1", "trial", 42)]
    assert brief.open_briefs(env.config.state_dir, 42).read()["text"].startswith("MILESTONE: open the ladder at F2 (5,6)")
    writes = first[0].info["craftax"]["trajectory_judge"]["writes"]
    assert writes["rule"]["id"] == "R1" and writes["brief"]["written"] and all("trajectory" in t.rewards for t in first)
    assert first[2].metrics["judge_rule_entered"] == 1.0 and first[2].metrics["judge_brief_written"] == 1.0
    assert first[1].metrics["judge_write_called"] == 1.0 and first[1].info["craftax"]["trajectory_judge"]["worked_on"] == "wood"

    reply["brief"] = "MILESTONE: the ladder at F2 (40,41)."  # a place no branch was given; the same rule again
    second = asyncio.run(judge(group("b", 1)))
    writes = second[0].info["craftax"]["trajectory_judge"]["writes"]
    assert writes["rule"]["id"] is None and "the book has it as R1" in writes["rule"]["refused"]
    assert not writes["brief"]["written"] and "names a place" in writes["brief"]["refused"]
    reply.update(rule=None, brief="MILESTONE: sleep before the ladder at F2 (5,6).")
    stale = asyncio.run(judge(group("c", 0)))  # read version 0, but version 1 is stored: dropped
    writes = stale[0].info["craftax"]["trajectory_judge"]["writes"]
    assert "rule" not in writes and not writes["brief"]["written"] and "newer brief" in writes["brief"]["refused"]
    assert brief.open_briefs(env.config.state_dir, 42).read()["version"] == 1

    # a world that has its brief: the writer is called for `judge_write_share` of the groups only
    told = {"trajectory": {"brief": {"text": "MILESTONE: x", "version": 1}}}
    picked = [env._write_wanted([{**told, "node_id": f"n{i}"}]) for i in range(400)]
    assert 60 < sum(picked) < 140 and picked == [env._write_wanted([{**told, "node_id": f"n{i}"}]) for i in range(400)]
    assert env._write_wanted([{"node_id": "n0", "trajectory": {"brief": {"text": "", "version": 0}}}])
    unseen = CraftaxMemoryWriter(CrafterJudgeConfig(model="stub")).build_messages(
        infos=[{**t.info["craftax"], "trajectory": {**t.info["craftax"]["trajectory"],
                                                    "depth": "F2; down-ladder closed, 0/8 kills, at F2 (31,12) (not seen by the agent yet)"}}
               for t in group("d", 1)], verdicts=[{"advance": 0}] * 3)
    assert "(31,12)" not in unseen and "its place not seen by the agent yet" in unseen

    shown_task, shown_env = make(tmp_path, segment_turns=3, code_facts=True, notes_judge="code", judge=CrafterJudgeConfig(model="stub"),
                                 judge_mode="group", trajectory_weight=0.5, world_brief=True)
    player = SegmentPlayer()
    out = asyncio.run(shown_env.play_segment(shown_task, player))
    seed = int(shown_task.data.info["seed"])
    assert out["trace"].metrics["world_brief_version"] == float(brief.open_briefs(shown_env.config.state_dir, seed).read()["version"])
    assert ("WORLD BRIEF" in player.systems[0]) == (seed == 42)
