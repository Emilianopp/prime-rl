"""env.light_weight: a code `light` reward term, the cells below the Overworld first seen lit in the segment
(the code-side counterpart of env.trajectory_light)."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from test_segments import PLAN_NOTES, SegmentPlayer
from test_trajectory import _beam, _stub


def test_light_term_recorded_and_zero_on_the_overworld(tmp_path, monkeypatch):
    _stub(monkeypatch)
    task, env = _beam(tmp_path, light_weight=0.5)
    played = []
    judged = env._judged
    env._judged = lambda result: (played.append(result["trace"]), judged(result))[1]
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    assert len(played) == 3
    for t in played:
        assert t.rewards["light"] == 0.0 and t.weights["light"] == pytest.approx(0.5)  # the stub plays on floor 0 only
    rows = [json.loads(l) for l in open(tmp_path / "episodes.jsonl")]
    segs = [r for r in rows if r["task"] == "craftax" and "node_id" in r]
    assert segs and all(r["lit_new_below"] == 0 for r in segs)


def test_light_term_off_by_default(tmp_path, monkeypatch):
    _stub(monkeypatch)
    task, env = _beam(tmp_path)
    played = []
    judged = env._judged
    env._judged = lambda result: (played.append(result["trace"]), judged(result))[1]
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    assert played and all("light" not in t.rewards for t in played)


def test_light_term_needs_segments():
    from craftax_env.taskset import CraftaxEnvConfig
    with pytest.raises(Exception):
        CraftaxEnvConfig(light_weight=1.0)  # no segment_turns / segment_tokens
    CraftaxEnvConfig(light_weight=1.0, segment_tokens=32000)  # the runs' shape: segments by tokens, tree_depth 0 in the env
