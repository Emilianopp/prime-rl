"""env.code_rules (2026-11-15): the game writes CONFIRMED RULES from what the lineage did or was told,
saves them with the game for every child, and the memory then holds LESSONS only."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from craftax_env import glyph
from craftax_env.rules import EMPTY, HEADER, ConfirmedRules
from craftax_env.segments import MEMORY_NOTES_REQUEST_LESSONS, MEMORY_PROMPT_LESSONS, MEMORY_TURN_NOTE_LESSONS
from craftax_env.taskset import child_task
from verifiers.v1.memory import RESET, MemoryInteraction

from test_agent_memory import MEMORY_PLAYER, node_of
from test_segments import NOTES, FakeTrace, make

ITEMS = ("wood", "stone", "coal", "iron", "diamond", "sapphire", "ruby", "sapling", "arrows", "torches", "books",
         "pickaxe", "sword", "bow", "potions", "armour")


def snap(ahead="grass", table=False, furnace=False, mob=False, **items):
    return {"items": {k: items.get(k, 0) for k in ITEMS}, "ahead": ahead, "mob_ahead": mob,
            "near_table": table, "near_furnace": furnace}


def test_builds_are_written_from_what_happened():
    rules = ConfirmedRules()
    assert rules.text() == f"{HEADER}\n{EMPTY}"
    # a failure names only what was missing, and only when the player was told
    assert not rules.observe("MAKE_IRON_PICKAXE", snap(wood=1, stone=1, table=True), snap(wood=1, stone=1, table=True), 5, told=False)
    assert rules.observe("MAKE_IRON_PICKAXE", snap(wood=1, stone=1, table=True), snap(wood=1, stone=1, table=True), 6)
    assert rules.lines() == ["- MAKE_IRON_PICKAXE: has not worked yet. The game said it needs at least: 1 iron, 1 coal, a furnace within one step."]
    assert not rules.observe("MAKE_IRON_PICKAXE", snap(wood=1, stone=1, table=True), snap(wood=1, stone=1, table=True), 7)  # nothing new
    assert rules.observe("MAKE_IRON_PICKAXE", snap(iron=1, coal=1, furnace=True), snap(iron=1, coal=1, furnace=True), 8)  # the union
    assert rules.lines()[0].endswith("1 iron, 1 coal, a furnace within one step, 1 wood, 1 stone, a table within one step.")
    # a success replaces it with the cost the action used
    full = dict(wood=1, stone=1, iron=1, coal=1, table=True, furnace=True)
    assert rules.observe("MAKE_IRON_PICKAXE", snap(**full), snap(table=True, furnace=True, pickaxe=3), 9)
    assert rules.lines() == ["- MAKE_IRON_PICKAXE: worked at turn 9. Uses 1 wood, 1 stone, 1 iron, 1 coal, with a table and a furnace within one step."]
    assert not rules.observe("MAKE_IRON_PICKAXE", snap(**full), snap(**full), 10)  # a later failure changes nothing
    assert rules.observe("PLACE_TABLE", snap(wood=3), snap(wood=1), 11)
    assert rules.lines()[0] == f"- PLACE_TABLE: worked at turn 11. Uses 2 wood; {glyph.PLACE_CELLS['PLACE_TABLE']}."
    # an "equal or better" refusal has nothing missing: no line
    assert not rules.observe("MAKE_WOOD_PICKAXE", snap(wood=1, table=True, pickaxe=2), snap(wood=1, table=True, pickaxe=2), 12)
    assert "MAKE_WOOD_PICKAXE" not in rules.text()


def test_do_lines_and_save():
    rules = ConfirmedRules()
    assert rules.observe("DO", snap(ahead="tree"), snap(ahead="tree", wood=1), 1)
    assert rules.observe("DO", snap(ahead="iron", pickaxe=1), snap(ahead="iron", pickaxe=1), 2)  # too weak: the game named the tool
    assert not rules.observe("DO", snap(ahead="diamond", pickaxe=1), snap(ahead="diamond", pickaxe=1), 3, told=False)
    assert not rules.observe("DO", snap(ahead="grass"), snap(ahead="grass"), 4)  # nothing happened, nothing told
    assert not rules.observe("DO", snap(ahead="grass", mob=True), snap(ahead="grass", wood=1), 4)  # a creature, not the block
    assert rules.observe("DO", snap(ahead="stone", pickaxe=2), snap(ahead="path", pickaxe=2, stone=1), 5)
    assert rules.observe("DO", snap(ahead="stone", pickaxe=1), snap(ahead="path", pickaxe=1, stone=1), 6)  # a weaker pickaxe did it too
    assert rules.lines() == [
        "- DO on tree: gives wood.",
        "- DO on stone: gives stone (collected with a wood pickaxe).",
        "- DO on iron: nothing collected yet. The game said it needs a stone pickaxe.",
    ]
    assert rules.observe("DO", snap(ahead="iron", pickaxe=2), snap(ahead="path", pickaxe=2, iron=1), 7)
    assert rules.lines()[-1] == "- DO on iron: gives iron (collected with a stone pickaxe)." and not rules.blocked
    copy = ConfirmedRules(json.loads(json.dumps(rules.dump())))  # plain JSON, as the save holds it
    assert copy.lines() == rules.lines()
    copy.observe("PLACE_STONE", snap(stone=1), snap(), 8)
    assert len(rules.lines()) == 3  # the copy is its own


class Player:
    """Scripted segment player (with the real MemoryInteraction when the env passes a memory)."""

    def __init__(self, actions):
        self.actions, self.received = actions, []

    @asynccontextmanager
    async def interaction(self, task, memory=None):
        player, trace = self, FakeTrace(f"seg{id(self)}")

        class Interaction:
            def __init__(self):
                self.trace, self.n = trace, 0

            async def turn(self, message=None, max_tokens=None):
                player.received.append(message)
                if "END OF SEGMENT" in message:
                    return SimpleNamespace(last_reply=NOTES, terminated=False, messages=[])
                reply = f"<action>{player.actions[self.n % len(player.actions)]}</action>"
                self.n += 1
                return SimpleNamespace(last_reply=reply, terminated=False, messages=[])

        inner = Interaction()
        yield MemoryInteraction(inner, memory, RESET if memory.entries else None, "NOTE") if memory is not None else inner


def test_rules_reach_the_notes_turn_the_child_and_the_log(tmp_path):
    task, env = make(tmp_path, segment_turns=4, code_facts=True, code_rules=True, action_feedback=True)
    parent = Player(["PLACE_TABLE", "NOOP"])  # no wood at the start: the feedback names it
    first = asyncio.run(env.play_segment(task, parent))
    line = "- PLACE_TABLE: has not worked yet. The game said it needs at least: 2 wood."
    request = parent.received[-1]
    assert "END OF SEGMENT" in request and f"{HEADER}\n{line}" in request
    assert request.index("KNOWN PLACES") < request.index(HEADER) < request.index("EVENT LOG")
    assert f"{HEADER}\n{line}" in first["summary"]  # what the child's system prompt carries
    metrics = first["trace"].metrics
    assert (metrics["rules_lines"], metrics["rules_new"], metrics["rules_done"]) == (1.0, 1.0, 0.0)
    assert json.loads(open(tmp_path / "episodes.jsonl").readline())["rules"] == [line]

    child = Player(["NOOP"])  # does nothing: the parent's line is still there, and nothing is new
    second = asyncio.run(env.play_segment(child_task(task, node_of(first, 0)), child))
    assert line in child.received[-1] and line in second["summary"]
    assert (second["trace"].metrics["rules_lines"], second["trace"].metrics["rules_new"]) == (1.0, 0.0)


def test_off_by_default_and_needs_code_facts(tmp_path):
    task, env = make(tmp_path, segment_turns=4, code_facts=True, action_feedback=True)
    player = Player(["PLACE_TABLE", "NOOP"])
    first = asyncio.run(env.play_segment(task, player))
    assert HEADER not in player.received[-1] and "rules_lines" not in first["trace"].metrics
    assert "rules" not in json.loads(open(tmp_path / "episodes.jsonl").readline())
    with pytest.raises(ValueError, match="code_rules needs segments with code_facts"):
        make(tmp_path, segment_turns=4, code_rules=True)


def test_memory_holds_lessons_only(tmp_path):
    task, env = make(tmp_path, segment_turns=4, code_facts=True, code_rules=True, player=MEMORY_PLAYER)
    memory = env.config.player.memory
    assert memory.prompt == MEMORY_PROMPT_LESSONS and memory.turn_note == MEMORY_TURN_NOTE_LESSONS
    assert "RULES:" not in MEMORY_PROMPT_LESSONS and "LESSONS:" in MEMORY_PROMPT_LESSONS and "CONFIRMED RULES" in MEMORY_PROMPT_LESSONS
    assert "{max_key_tokens}" in MEMORY_PROMPT_LESSONS
    player = Player(["NOOP"])
    asyncio.run(env.play_segment(task, player))
    request = player.received[-1]
    assert request.endswith(f"{MEMORY_NOTES_REQUEST_LESSONS}\n\nNOTE") and 'key="RULES"' not in request
    assert HEADER in request and "FINDINGS" not in request
