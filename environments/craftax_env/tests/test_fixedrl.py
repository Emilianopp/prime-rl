"""Unit tests for Fixed-RL env hooks (state_value_delta, depth_ladder_points) and oracle-board linear eval hooks
(world_board_freeze_lessons, seed_oracle_lessons)."""

import asyncio
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from craftax_env import brief, eval_linear, glyph, world

from test_segments import PLAN_NOTES, SegmentPlayer
from test_trajectory import _beam, _stub


def test_depth_points_ladder_approach():
    # Default ladder_points=0 keeps original parts dict unchanged
    pts, parts = world.depth_points([0, 0], [0, 0], 0, 0, 0)
    assert pts == 0.0 and parts == {"kills": 0.0, "ended_deeper": 0.0, "reached_deeper": 0.0}

    # Moving 5 tiles closer on same floor with ladder_points=1.0 -> +0.5
    pts, parts = world.depth_points([0, 0], [0, 0], 0, 0, 0, ladder_delta=5.0, ladder_points=1.0)
    assert pts == pytest.approx(0.5) and parts["ladder_approach"] == pytest.approx(0.5)

    # Moving 20 tiles closer caps at ladder_points
    pts, parts = world.depth_points([0, 0], [0, 0], 0, 0, 0, ladder_delta=20.0, ladder_points=1.0)
    assert pts == pytest.approx(1.0) and parts["ladder_approach"] == pytest.approx(1.0)

    # Descending does not double-count ladder_approach
    pts, parts = world.depth_points([0, 0], [0, 0], 0, 1, 1, ladder_delta=10.0, ladder_points=1.0)
    assert pts == pytest.approx(4.0) and parts["ladder_approach"] == 0.0


def test_open_seen_ladder_dist():
    import craftax.craftax.constants as C

    g = glyph.CraftaxGame(7, None)
    items = np.asarray(g.state.item_map[0])
    pts = np.argwhere(items == C.ItemType.LADDER_DOWN.value)
    assert len(pts) >= 1
    lr, lc = int(pts[0][0]), int(pts[0][1])
    explored = np.zeros(np.asarray(g.state.map).shape, dtype=bool)
    # Unseen -> None
    assert world.open_seen_ladder_dist(g, explored, 0) is None
    # Seen on F0 (always open) -> exact Manhattan distance
    explored[0, lr, lc] = True
    pr, pc = map(int, g.position)
    assert world.open_seen_ladder_dist(g, explored, 0) == abs(lr - pr) + abs(lc - pc)


def test_seed_oracle_lessons_preserved_across_code_board_updates(tmp_path):
    lessons = ["Kill 8 monsters on F1 to unlock the down-ladder.", "Never SLEEP exposed; seal with PLACE_STONE first."]
    n = eval_linear.seed_oracle_lessons(str(tmp_path), [10000, 10001], lessons)
    assert n == 2
    # Idempotent on second call
    assert eval_linear.seed_oracle_lessons(str(tmp_path), [10000], ["other"]) == 0

    bf = brief.open_briefs(str(tmp_path), 10000)
    doc = bf.read()
    assert doc["version"] == 1
    assert doc["board"]["lessons"] == lessons
    assert "Kill 8 monsters" in doc["text"]

    # Code landmarks update preserves oracle lessons untouched
    obs = {
        "shape": [48, 48],
        "deepest_floor": 0,
        "explored_b64": {},
        "landmarks": [[0, "ladder_down", 10, 12], [0, "iron", 5, 7]],
    }
    res = brief.apply_code_board_updates(bf, obs_list=[obs], lessons=(), limits=brief.BoardLimits(24, 16), node="n1")
    assert res["changed"] and res["landmarks"] == 2
    doc2 = bf.read()
    assert doc2["version"] == 2
    assert doc2["board"]["lessons"] == lessons
    assert any("ladder" in x.lower() for x in doc2["board"]["landmarks"])
    assert "Kill 8 monsters" in doc2["text"]


def test_freeze_lessons_skips_policy_write_and_keeps_code_landmarks(tmp_path, monkeypatch):
    _stub(monkeypatch)
    task, env = _beam(
        tmp_path,
        world_brief=True,
        world_brief_mode="board",
        world_board_code_ml=True,
        world_board_freeze_lessons=True,
        world_board_judge=False,
        memory_writer="policy",
        state_value_delta=True,
        depth_weight=1.0,
        depth_ladder_points=1.0,
    )
    seed = int(task.data.info["seed"])
    eval_linear.seed_oracle_lessons(env.config.state_dir, [seed], ["Oracle test lesson."])
    prompts_seen = []

    class RecordingPlayer(SegmentPlayer):
        def interaction(self, t, **kw):
            prompts_seen.append(t.data.system_prompt)
            return super().interaction(t, **kw)

    played = []
    judged = env._judged
    env._judged = lambda r: (played.append(r["trace"]), judged(r))[1]
    asyncio.run(env.run(task, SimpleNamespace(player=RecordingPlayer(first_notes=PLAN_NOTES))))

    assert played
    # Oracle lesson was shown in the system prompt
    assert any("Oracle test lesson." in p for p in prompts_seen)
    # Policy was never asked for a board write
    for t in played:
        assert t.info["craftax"].get("write") is None
        assert t.rewards["state"] >= 0.0
    # Board kept oracle lesson and code_ml updated landmarks/milestone
    doc = brief.open_briefs(env.config.state_dir, seed).read()
    assert doc["board"]["lessons"] == ["Oracle test lesson."]
