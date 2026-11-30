"""Per-reply credits and the deaths term (2026-11-11): valid_action_bonus -> trace.info["node_bonuses"],
missing_notes_penalty -> node_penalties on refused notes replies, death_weight -> the `deaths` reward
term, the think_tag_in_reply forfeit kind, and the group judge's retry."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from craftax_env import judge
from craftax_env.forfeits import classify
from craftax_env.taskset import request_node_bonuses, request_node_penalties

from test_forfeit_penalty import run
from test_segments import ACTIONS, PLAN_NOTES, FakeTrace, make


def test_valid_action_bonus_names_the_replies_that_played(tmp_path):
    interaction, line = run(tmp_path, valid_action_bonus=0.25, forfeit_penalty=1.0)
    trace = interaction.trace
    bonuses, penalties = trace.info["node_bonuses"], trace.info["node_penalties"]
    assert len(bonuses) == line["turns"] - sum(line["forfeits"].values()) == trace.metrics["valid_action_rewarded"]
    assert not {i for i, _ in bonuses} & {i for i, _ in penalties}
    for index, bonus in bonuses:
        assert bonus == 0.25 and trace.nodes[index].text in ("<action>DO</action>", "<action>MOVE_LEFT</action>")


def test_bonus_off_by_default(tmp_path):
    interaction, _ = run(tmp_path)
    assert "node_bonuses" not in interaction.trace.info and interaction.trace.metrics["valid_action_rewarded"] == 0.0


def test_requests_add_to_what_is_listed():
    nodes = [SimpleNamespace(sampled=s) for s in (False, True, False, True, False, True)]
    trace = SimpleNamespace(info={}, nodes=nodes)
    assert request_node_penalties(trace, [1], 1.0) == 1 and request_node_penalties(trace, [3], 0.5) == 1
    assert trace.info["node_penalties"] == [[1, 1.0], [5, 0.5]]
    assert request_node_bonuses(trace, [2], 0.25) == 1 and trace.info["node_bonuses"] == [[3, 0.25]]
    assert request_node_bonuses(trace, [2], 0.0) == 0


def test_think_tag_in_reply_kind():
    assert classify("<action>DO</action>\n</think>", "", "stop", "no_action_tag") == "think_tag_in_reply"
    assert classify("<action>DO</action></think>\n<action>", "", "stop", "no_action_tag") == "malformed_tag"
    assert classify("</think>\nno tag", "", "stop", "no_action_tag") == "content_no_tag"


class NodePlayer:
    """Scripted segment player whose trace grows an observation node and a sampled reply node per turn;
    the first notes reply is `first`, the retry's is `second`."""

    def __init__(self, first, second):
        self.first, self.second, self.notes_turns, self.trace = first, second, 0, None

    @asynccontextmanager
    async def interaction(self, task):
        player = self
        trace = self.trace = FakeTrace("seg")
        trace.nodes = []

        class Interaction:
            def __init__(self):
                self.trace, self.n = trace, 0

            async def turn(self, message=None):
                if message.startswith("END OF SEGMENT") or player.notes_turns:
                    player.notes_turns += 1
                    reply = player.first if player.notes_turns == 1 else player.second
                else:
                    reply = ACTIONS[self.n % len(ACTIONS)]
                    self.n += 1
                trace.nodes.append(SimpleNamespace(sampled=False, text=message))
                trace.nodes.append(SimpleNamespace(sampled=True, text=reply))
                return SimpleNamespace(last_reply=reply, terminated=False)

        yield Interaction()


def test_missing_notes_penalty_names_the_refused_notes_replies(tmp_path):
    task, env = make(tmp_path, segment_turns=3, code_facts=True, missing_notes_penalty=1.0, valid_action_bonus=0.25)
    player = NodePlayer("I will keep going.", PLAN_NOTES)  # the first notes reply has no <notes>, the retry does
    out = asyncio.run(env.play_segment(task, player))
    trace = out["trace"]
    penalized = [trace.nodes[i].text for i, _ in trace.info["node_penalties"]]
    assert penalized == ["I will keep going."] and trace.metrics["notes_penalized"] == 1.0
    assert len(trace.info["node_bonuses"]) == 3  # the three game turns, not the notes replies

    task, env = make(tmp_path / "b", segment_turns=3, code_facts=True, missing_notes_penalty=1.0)
    player = NodePlayer(PLAN_NOTES, PLAN_NOTES)
    out = asyncio.run(env.play_segment(task, player))
    assert "node_penalties" not in out["trace"].info and out["trace"].metrics["notes_penalized"] == 0.0


def test_deaths_term(tmp_path):
    task, env = make(tmp_path, segment_turns=3, code_facts=True, death_weight=0.25)
    out = asyncio.run(env.play_segment(task, NodePlayer(PLAN_NOTES, PLAN_NOTES)))
    trace = out["trace"]
    assert trace.rewards["deaths"] == -trace.metrics["deaths"] == 0.0 and trace.weights["deaths"] == 0.25
    task, env = make(tmp_path / "b", segment_turns=3, code_facts=True)
    out = asyncio.run(env.play_segment(task, NodePlayer(PLAN_NOTES, PLAN_NOTES)))
    assert "deaths" not in out["trace"].rewards


def test_group_judge_retries_a_bad_verdict(monkeypatch):
    calls = []

    async def once(judge_, infos, **kw):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("CAPI judge returned an invalid JSON verdict.")
        return ["v"] * len(infos), 0.0, None

    async def no_sleep(_):
        return None

    monkeypatch.setattr(judge, "_group_verdicts_once", once)
    monkeypatch.setattr(judge.asyncio, "sleep", no_sleep)
    verdicts, _, error = asyncio.run(judge.group_verdicts(None, [{}, {}]))
    assert verdicts == ["v", "v"] and error is None and len(calls) == 3
    calls.clear()

    async def never(judge_, infos, **kw):
        calls.append(1)
        raise RuntimeError("bad")

    monkeypatch.setattr(judge, "_group_verdicts_once", never)
    verdicts, _, error = asyncio.run(judge.group_verdicts(None, [{}, {}]))
    assert verdicts is None and error == "bad" and len(calls) == judge.GROUP_JUDGE_RETRIES + 1


def test_effective_bonus_skips_replies_that_did_nothing(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    flat, line = run(tmp_path / "a", valid_action_bonus=0.25)
    interaction, _ = run(tmp_path / "b", valid_action_bonus=0.25, valid_action_bonus_effective=True)
    metrics = interaction.trace.metrics
    played = line["turns"] - sum(line["forfeits"].values())
    assert flat.trace.metrics["valid_action_rewarded"] == played and flat.trace.metrics["valid_action_unrewarded"] == 0
    assert metrics["valid_action_rewarded"] + metrics["valid_action_unrewarded"] == played
    assert metrics["valid_action_unrewarded"] >= 1  # a DO on grass, a move into a wall
    assert len(interaction.trace.info.get("node_bonuses") or []) == metrics["valid_action_rewarded"]


def test_turns_lost_names_the_reply():
    from craftax_env.segments import TurnsLost

    def snap(pos=(5, 5), facing=1):
        return {"pos": pos, "facing": facing, "floor": 0}

    t = TurnsLost()
    t.observe("MOVE_LEFT", "MOVE_LEFT: blocked by water; now facing left.", snap(), snap(), owner=0)  # bump
    t.observe("MOVE_UP", "MOVE_UP: blocked by tree; now facing up.", snap(), snap(facing=3), owner=1)  # a turn...
    t.observe("DO", "DO: used on tree: wood +1 (now 1).", snap(facing=3), snap(facing=3), owner=2)  # ...used
    t.observe("MOVE_DOWN", "MOVE_DOWN: blocked by stone; now facing down.", snap(), snap(facing=4), owner=3)  # a turn...
    t.observe("MOVE_RIGHT", "MOVE_RIGHT: moved.", snap(facing=4), snap(pos=(5, 6), facing=2), owner=4)  # ...not used
    t.observe("MOVE_LEFT", "MOVE_LEFT: moved.", snap(pos=(5, 6)), snap(pos=(5, 5)), owner=5)  # a revisit: still a move
    t.observe("DO", "DO: no effect on grass.", snap(), snap(), owner=6)
    t.observe("NOOP", "NOOP: no visible effect.", snap(), snap(), owner=6)
    assert t.lost_by == {0: 1, 3: 1, 6: 2}


def test_per_action_bonus_pays_useful_actions_not_replies():
    from craftax_env.taskset import valid_action_bonuses

    # replies 1-4: 4 played / 0 lost, 4 / 3 lost, 1 / 0, 1 / 1 (a lone bump); max 4 actions per reply
    played, lost = {1: 4, 2: 4, 3: 1, 4: 1}, {2: 3, 4: 1}
    flat = valid_action_bonuses([1, 2, 3, 4], played, lost, 0.25, 4, per_action=False)
    assert flat == {1: 0.25, 2: 0.25, 3: 0.25}  # effective: a reply is paid in full if one action did something
    per = valid_action_bonuses([1, 2, 3, 4], played, lost, 0.25, 4, per_action=True)
    assert per == {1: 0.25, 2: 0.0625, 3: 0.0625}  # per useful action: 0.25 / 4 each; the lone bump gets nothing
    # four useful actions earn the same in one reply or in four
    one = valid_action_bonuses([1], {1: 4}, {}, 0.25, 4, per_action=True)
    four = valid_action_bonuses([1, 2, 3, 4], {r: 1 for r in (1, 2, 3, 4)}, {}, 0.25, 4, per_action=True)
    assert sum(one.values()) == sum(four.values()) == 0.25
    assert all(v >= 0 for v in per.values())  # never a penalty


def test_per_action_bonus_in_a_rollout(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    eff, _ = run(tmp_path / "a", valid_action_bonus=0.25, valid_action_bonus_effective=True)
    per, _ = run(tmp_path / "b", valid_action_bonus=0.25, valid_action_bonus_per_action=True)
    me, mp = eff.trace.metrics, per.trace.metrics
    # one action per reply here: per useful action = the effective bonus
    assert mp["valid_action_rewarded"] == me["valid_action_rewarded"] and mp["valid_action_unrewarded"] == me["valid_action_unrewarded"]
    assert mp["valid_action_bonus_total"] == me["valid_action_bonus_total"] == 0.25 * me["valid_action_rewarded"]
    assert mp["valid_action_useful"] == mp["valid_action_rewarded"]
    assert sorted(b for _, b in per.trace.info["node_bonuses"]) == [0.25] * int(mp["valid_action_rewarded"])


def test_useful_share_bonus_has_the_same_maximum_for_one_or_four_actions():
    from craftax_env.taskset import valid_action_bonuses

    # replies 1-5: 1/1 useful, 4/4, 2 of 4 useful, a lone bump (0/1), 4 played all lost
    played, lost = {1: 1, 2: 4, 3: 4, 4: 1, 5: 4}, {3: 2, 4: 1, 5: 4}
    pay = valid_action_bonuses([1, 2, 3, 4, 5], played, lost, 0.5, 4, per_action=True, useful_share=True)
    assert pay == {1: 0.5, 2: 0.5, 3: 0.25}  # the most a reply earns does not depend on how many it played
    assert max(pay.values()) == 0.5 and all(v >= 0 for v in pay.values())
