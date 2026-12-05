"""env.dark_info (2026-11-25): GlyphBench's [Grid] shows an unlit cell blank and its legend never names the
blank; the game says, outside the grid, how many cells of the view have no light, and what a placed torch lit."""

import jax.numpy as jnp
import numpy as np

from craftax_env import glyph, world
from craftax_env.rules import ConfirmedRules


def dark_game(torches=2):
    """A new game whose floor has no light (as the Gnomish Mines), holding torches."""
    g = glyph.CraftaxGame(7, None)
    st = g.state
    g.state = st.replace(light_map=st.light_map.at[g.floor].set(jnp.zeros_like(st.light_map[g.floor])),
                         inventory=st.inventory.replace(torches=torches))
    return g


def place_torch(g):
    index = glyph.ACTION_NAMES.index("PLACE_TORCH")
    before = g.snapshot()
    g.step(index)
    return index, before, g.snapshot()


def test_a_lit_floor_says_nothing():
    g = glyph.CraftaxGame(7, None)
    g.dark_info = True
    assert g.unlit() == [] and glyph.unlit_line(g) is None and g.snapshot()["unlit"] == 0
    assert "unlit" not in glyph.user_turn(g, True, visible_list=True)


def test_the_grid_stays_and_the_line_counts_the_blank_cells():
    g = dark_game()
    grid = g.render()[1]
    plain = glyph.user_turn(g, True, visible_list=True)
    assert "unlit" not in plain  # off by default
    g.dark_info = True
    shown = glyph.user_turn(g, True, visible_list=True)
    assert g.render()[1] == grid and f"[Grid]\n{grid.rstrip()}" in shown  # GlyphBench's grid is untouched
    n = len(g.unlit())
    assert n == 99 and f"unlit: {n} cells of your view have no light (on every side)" in shown
    assert "torch" not in glyph.unlit_line(g).lower()  # the line states what is there, it does not name the answer
    explored = np.zeros((int(g.state.light_map.shape[0]), *g.state.light_map.shape[1:]), dtype=bool)
    assert "- unlit: 99 cells" in world.known_places(g, explored)
    g.dark_info = False
    assert "unlit" not in world.known_places(g, explored)


def test_a_placed_torch_reports_what_it_lit_and_becomes_a_rule():
    g = dark_game()
    index, before, after = place_torch(g)
    lit = before["unlit"] - after["unlit"]
    assert after["items"]["torches"] == 1 and lit > 0
    assert "now lit" not in g.feedback(index, before, after)  # off by default
    g.dark_info = True
    assert f"{lit} cells of your view that had no light are now lit" in g.feedback(index, before, after)
    assert len(g.unlit()) == after["unlit"] and "most to the" in glyph.unlit_line(g) or "every side" in glyph.unlit_line(g)
    rules = ConfirmedRules()
    assert rules.observe("PLACE_TORCH", before, after, 5, dark=True)
    assert f"It lit up to {lit} cells around it that had no light." in rules.text()
    assert ConfirmedRules(rules.dump()).lit == lit  # saved with the game
    off = ConfirmedRules()
    off.observe("PLACE_TORCH", before, after, 5)
    assert "lit" not in off.text() and "lit" not in off.dump()


def test_torch_hint_names_the_torches_only_on_a_mostly_dark_view_while_holding_some():
    g = dark_game(torches=3)
    g.dark_info = True
    assert "torch" not in glyph.unlit_line(g).lower()  # off by default
    g.torch_hint = True
    assert "you carry 3 torches: PLACE_TORCH puts one on the cell you face" in glyph.user_turn(g, True, visible_list=True)
    assert glyph.torch_hint(g, glyph.TORCH_HINT_UNLIT - 1) == ""  # half lit or better: no hint
    g.state = g.state.replace(inventory=g.state.inventory.replace(torches=0))
    assert "torch" not in glyph.unlit_line(g).lower()  # nothing to place: no hint
