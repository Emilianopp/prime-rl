"""env.depth_weight: a code `depth` reward term (kills toward a floor's down-ladder, ending or reaching a floor deeper),
and env.state_surface_only: the tools-held `state` term only for a segment that starts on floor 0."""

import asyncio
import json
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from craftax_env import glyph, world

from test_segments import PLAN_NOTES, SegmentPlayer
from test_trajectory import _beam, _stub


def test_depth_points_counts_kills_and_floors():
    # two kills on F1, still there
    assert world.depth_points([0, 3, 0], [0, 5, 0], 1, 1, 1) == (2.0, {"kills": 2.0, "ended_deeper": 0.0, "reached_deeper": 0.0})
    # went down from F0 and stays on F1: 4; one kill there on top
    assert world.depth_points([0, 0, 0], [0, 1, 0], 0, 1, 1)[0] == 5.0
    # went down, died, ends on F0: reached (2), not ended (4)
    assert world.depth_points([0, 0, 0], [0, 0, 0], 0, 0, 1) == (2.0, {"kills": 0.0, "ended_deeper": 0.0, "reached_deeper": 1.0})
    # a kill made before the death stays: kill and died on F1, back on F0 -> 1, and never negative for ending above
    assert world.depth_points([0, 3, 0], [0, 4, 0], 1, 0, 1)[0] == 1.0
    # two floors down in one segment, ends on the deeper one
    assert world.depth_points([0, 8, 0], [0, 8, 0], 0, 2, 2, descent_points=3.0)[0] == 6.0
    # reached F2 from F0, ends on F1
    assert world.depth_points([0, 8, 0], [0, 8, 0], 0, 1, 2)[0] == 4.0 + 2.0


def test_ladder_kills_caps_at_the_open_count_and_skips_the_overworld():
    g = glyph.CraftaxGame(7, None)
    st = g.state
    killed = jnp.zeros_like(st.monsters_killed).at[0].set(5).at[1].set(3).at[2].set(11)
    g.state = st.replace(monsters_killed=killed)
    k = world.ladder_kills(g)
    assert k[0] == 0 and k[1] == 3 and k[2] == 8 and all(x == 0 for x in k[3:])


def _play(tmp_path, monkeypatch, **cfg):
    _stub(monkeypatch)
    task, env = _beam(tmp_path, **cfg)
    played = []
    judged = env._judged
    env._judged = lambda result: (played.append(result["trace"]), judged(result))[1]
    asyncio.run(env.run(task, SimpleNamespace(player=SegmentPlayer(first_notes=PLAN_NOTES))))
    rows = [json.loads(l) for l in open(tmp_path / "episodes.jsonl")]
    return played, [r for r in rows if r["task"] == "craftax" and "node_id" in r]


def test_depth_term_recorded_and_logged(tmp_path, monkeypatch):
    played, segs = _play(tmp_path, monkeypatch, depth_weight=1.0)
    assert len(played) == 3
    for t in played:
        assert t.rewards["depth"] == 0.0 and t.weights["depth"] == pytest.approx(1.0)  # the stub plays on floor 0 only
    assert segs and all(r["depth_points"] == 0.0 and r["depth_parts"] == {"kills": 0.0, "ended_deeper": 0.0, "reached_deeper": 0.0} for r in segs)


def test_depth_term_off_by_default_and_state_kept_on_the_overworld(tmp_path, monkeypatch):
    played, segs = _play(tmp_path, monkeypatch, state_surface_only=True)
    assert played and all("depth" not in t.rewards for t in played)
    assert all("state" in t.rewards for t in played)  # starts on floor 0: the tools-held term stays
    assert all("depth_points" in r for r in segs)  # logged whatever the weight, so old and new rewards can be compared


def test_depth_term_needs_segments():
    from craftax_env.taskset import CraftaxEnvConfig
    with pytest.raises(Exception):
        CraftaxEnvConfig(depth_weight=1.0)
    CraftaxEnvConfig(depth_weight=1.0, segment_tokens=32000)
