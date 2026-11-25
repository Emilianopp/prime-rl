"""env.segment_tokens_play: the segment's token budget counts the play, not the first prompt."""
import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from test_segments import ACTIONS, NOTES, FakeTrace, make


class CountingPlayer:
    """Each call adds tokens to the trace: `prompt` for the first prompt, `per_turn` for every turn after it."""

    def __init__(self, prompt, per_turn=100):
        self.prompt, self.per_turn = prompt, per_turn

    @asynccontextmanager
    async def interaction(self, task):
        player, trace = self, FakeTrace("seg")
        trace.num_input_tokens = 0

        class Interaction:
            def __init__(self):
                self.trace, self.n = trace, 0

            async def turn(self, message=None):
                if message.startswith("END OF SEGMENT"):
                    return SimpleNamespace(last_reply=NOTES, terminated=False)
                if self.n == 0:
                    trace.num_input_tokens = trace.num_total_tokens = player.prompt
                else:
                    trace.num_total_tokens += player.per_turn
                reply = ACTIONS[self.n % len(ACTIONS)]
                self.n += 1
                return SimpleNamespace(last_reply=reply, terminated=False)

        yield Interaction()


@pytest.mark.parametrize("prompt", [200, 900])
def test_the_play_budget_does_not_shrink_with_the_prompt(tmp_path, prompt):
    task, env = make(tmp_path, segment_tokens=1000, segment_tokens_play=True)
    out = asyncio.run(env.play_segment(task, CountingPlayer(prompt)))
    assert out["ended_by"] == "segment_tokens" and out["turns"] == 11  # 1,000 play tokens at 100 a turn, whatever the prompt
    assert json.loads(open(tmp_path / "episodes.jsonl").readline())["prompt_tokens"] == prompt


def test_the_default_still_counts_the_prompt(tmp_path):
    task, env = make(tmp_path, segment_tokens=1000)
    out = asyncio.run(env.play_segment(task, CountingPlayer(900)))
    assert out["ended_by"] == "segment_tokens" and out["turns"] == 2
    assert json.loads(open(tmp_path / "episodes.jsonl").readline())["prompt_tokens"] == 0
