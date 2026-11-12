"""player.memory in the tree (2026-11-12): the model's memory entries (verifiers.v1.memory) are saved
with the game at the cut, every child starts from its own copy, a read asked for in the notes turn
shows at the top of the child's first observation, and memory tags never end up in the notes."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

from craftax_env.taskset import child_task, strip_memory_tags
from verifiers.v1.memory import RESET, MemoryInteraction

from test_segments import ACTIONS, NOTES, FakeTrace, make

MEMORY_PLAYER = {"harness": {"id": "inline-chat"}, "memory": {"max_key_tokens": 64}}


class MemoryPlayer:
    """Scripted segment player behind the real MemoryInteraction: `edits[i]` is put before the
    action of reply i; the notes reply carries `notes_edit` outside and inside the <notes> block."""

    def __init__(self, edits=(), notes_edit=""):
        self.edits, self.notes_edit, self.received, self.memory = list(edits), notes_edit, [], None

    @asynccontextmanager
    async def interaction(self, task, memory=None):
        player = self
        self.memory = memory
        trace = FakeTrace(f"seg{id(self)}")  # one saved game per player
        memory.max_key_tokens = 64  # Agent.interaction sets the cap from player.memory

        class Interaction:
            def __init__(self):
                self.trace, self.n = trace, 0

            async def turn(self, message=None, max_tokens=None):
                player.received.append(message)
                if "END OF SEGMENT" in message:
                    reply = f"{player.notes_edit}\n{NOTES.replace('</notes>', player.notes_edit + '</notes>')}"
                else:
                    edit = player.edits[self.n] if self.n < len(player.edits) else ""
                    reply = edit + ACTIONS[self.n % len(ACTIONS)]
                    self.n += 1
                return SimpleNamespace(last_reply=reply, terminated=False, messages=[])

        yield MemoryInteraction(Interaction(), memory, RESET if memory.entries else None, "NOTE")


def node_of(result, branch):
    return {"id": result["node_id"], "parent": result["parent"], "depth": 1, "state_path": result["state_path"],
            "state_sha256": result["state_sha256"], "summary": result["summary"], "branch": branch}


def test_memory_is_saved_with_the_game_and_copied_per_child(tmp_path):
    task, env = make(tmp_path, segment_turns=4, player=MEMORY_PLAYER)
    parent = MemoryPlayer(['<write key="base">table at F0 (3,4)</write>', "", '<write key="base">' + "x" * 400 + "</write>"],
                          notes_edit='<read key="base"/>')
    first = asyncio.run(env.play_segment(task, parent))
    assert first["continues"] and parent.memory.entries == {"base": "table at F0 (3,4)"}  # the long write passed the cap
    assert parent.received[0].startswith("[Memory] no entries yet") and parent.received[0].endswith("NOTE")
    assert 'write "base": saved' in parent.received[1] and "is full" in parent.received[3]
    assert "<read" not in first["notes"] and "<read" not in first["summary"] and first["notes"].startswith("MAP:")
    metrics = first["trace"].metrics
    assert (metrics["memory_keys"], metrics["memory_edits"], metrics["memory_reads"], metrics["memory_failed"],
            metrics["memory_changed"]) == (1.0, 1.0, 1.0, 1.0, 1.0)

    one = MemoryPlayer(['<rewrite key="base">gone</rewrite><write key="ore">iron F1 (2,2)</write>'])
    asyncio.run(env.play_segment(child_task(task, node_of(first, 0)), one))
    opening = one.received[0]
    assert opening.startswith("[Memory] base (5 tok)\n" + RESET)  # a segment that opens on memory follows a reset
    assert '[Memory "base"]\ntable at F0 (3,4)\n[/Memory "base"]' in opening  # the read the notes turn asked for
    assert one.memory.entries == {"base": "gone", "ore": "iron F1 (2,2)"}

    two = MemoryPlayer()  # the sibling starts from the parent's entries, not from its sibling's
    second = asyncio.run(env.play_segment(child_task(task, node_of(first, 1)), two))
    assert two.memory.entries == {"base": "table at F0 (3,4)"} and '[Memory "base"]' in two.received[0]
    assert second["trace"].metrics["memory_changed"] == 0.0
    lines = [json.loads(l) for l in open(tmp_path / "episodes.jsonl")]
    assert lines[1]["memory"]["entries"] == one.memory.entries and lines[1]["memory"]["ops"]["rewrite ok"] == 1


def test_no_memory_without_the_config(tmp_path):
    task, env = make(tmp_path, segment_turns=4)

    class Plain(MemoryPlayer):
        @asynccontextmanager
        async def interaction(self, task):  # no memory keyword is passed
            async with MemoryPlayer.interaction(self, task, SimpleNamespace(entries={})) as wrapped:
                yield wrapped._inner

    player = Plain()
    first = asyncio.run(env.play_segment(task, player))
    assert not player.received[0].startswith("[Memory]") and "memory_keys" not in first["trace"].metrics
    assert "memory" not in json.loads(open(tmp_path / "episodes.jsonl").readline())


def test_strip_memory_tags():
    text = 'PLAN: go <write key="a">x</write> on <read key="a"/> <delete key="b"/>'
    assert strip_memory_tags(text) == "PLAN: go  on"


def test_tree_memory_prompt_and_notes_request(tmp_path):
    from craftax_env.segments import MEMORY_NOTES_REQUEST, MEMORY_PROMPT, MEMORY_TURN_NOTE

    task, env = make(tmp_path, segment_turns=4, code_facts=True, player=MEMORY_PLAYER)
    memory = env.config.player.memory  # the tree's prompt replaces verifiers' default
    assert memory.prompt == MEMORY_PROMPT and memory.turn_note == MEMORY_TURN_NOTE and memory.max_key_tokens == 64
    assert "RULES" in MEMORY_PROMPT and "LESSONS" in MEMORY_PROMPT and "{max_key_tokens}" in MEMORY_PROMPT
    player = MemoryPlayer()
    asyncio.run(env.play_segment(task, player))
    request = player.received[-1]
    assert "END OF SEGMENT" in request and request.endswith(f"{MEMORY_NOTES_REQUEST}\n\nNOTE")  # the memory update is asked last
    assert "FINDINGS" not in request and "Reply with <notes>...</notes> only" not in request  # RULES/LESSONS replace FINDINGS

    _, kept = make(tmp_path, segment_turns=4, player={**MEMORY_PLAYER, "memory": {"prompt": "mine"}})
    assert kept.config.player.memory.prompt == "mine"  # a prompt the config sets is kept
    _, plain = make(tmp_path, player=MEMORY_PLAYER)  # no segments: verifiers' default stays
    assert plain.config.player.memory.prompt != MEMORY_PROMPT
