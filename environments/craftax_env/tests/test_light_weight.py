"""env.light_weight: a code `light` reward term, the cells below the Overworld seen dark and later seen lit
(dark space turned into seen space; the code-side counterpart of env.trajectory_light)."""

import asyncio
import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from craftax_env import glyph
from craftax_env.taskset import _see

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
    assert segs and all(r["lit_new_below"] == 0 and r["dark_uncovered"] == 0 for r in segs)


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


def _on_floor(level, light):
    """A new game moved to floor `level` with that floor's light set to `light` everywhere."""
    g = glyph.CraftaxGame(7, None)
    st = g.state
    g.state = st.replace(player_level=level, light_map=st.light_map.at[level].set(jnp.full_like(st.light_map[level], light)))
    return g


def _masks(g):
    shape = (int(g.state.light_map.shape[0]), *g.state.light_map.shape[1:])
    return np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)


def test_dark_cells_lit_later_count_once():
    g = _on_floor(2, 0.0)
    explored, dark = _masks(g)
    assert _see(g, explored, dark) == 0 and dark[2].sum() == 99 and explored[2].sum() == 0  # all dark: nothing to pay yet
    r, c = g.position
    g.state = g.state.replace(light_map=g.state.light_map.at[2, r - 1:r + 2, c - 1:c + 2].set(1.0))  # a torch lights 3x3
    assert _see(g, explored, dark) == 9 and dark[2].sum() == 90 and explored[2].sum() == 9
    assert _see(g, explored, dark) == 0  # already seen lit: paid once


def test_a_bright_floor_and_the_overworld_pay_nothing():
    g = _on_floor(1, 1.0)
    explored, dark = _masks(g)
    assert _see(g, explored, dark) == 0 and dark[1].sum() == 0 and explored[1].sum() == 99  # F1 lit: walking is not light
    g0 = glyph.CraftaxGame(7, None)
    explored, dark = _masks(g0)
    g0.state = g0.state.replace(light_map=g0.state.light_map.at[0].set(jnp.zeros_like(g0.state.light_map[0])))
    _see(g0, explored, dark)
    g0.state = g0.state.replace(light_map=g0.state.light_map.at[0].set(jnp.ones_like(g0.state.light_map[0])))
    assert _see(g0, explored, dark) == 0  # dawn on the Overworld is not the player's light
