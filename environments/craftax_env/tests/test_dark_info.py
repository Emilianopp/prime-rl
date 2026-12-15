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


def test_torch_note_fires_on_entering_the_dark_and_on_a_fully_dark_view():
    g = dark_game(torches=3)
    now = g.snapshot()
    cells = glyph._view_cells(g, now["pos"])
    half, all_dark = {**now, "unlit": glyph.TORCH_HINT_UNLIT}, {**now, "unlit": cells}
    lit = {**now, "unlit": glyph.TORCH_HINT_UNLIT - 1}
    entered = glyph.torch_note(g, lit, half)
    assert "It is dark here and you have 3 torches: you can use PLACE_TORCH to light the unlit area." in entered
    assert "cell you face, which must be grass, sand or path with nothing on it." in entered
    assert glyph.torch_note(g, lit, {**half, "ahead": "stalagmite"}) == entered  # nothing about the cell it faces
    assert glyph.torch_note(g, None, half) == entered  # a segment that starts in the dark
    assert glyph.torch_note(g, half, half) == ""  # once per entry
    assert glyph.torch_note(g, {**half, "floor": now["floor"] - 1}, half) == entered  # arriving on a dark floor
    assert "Every cell you can see is dark and you have 3 torches" in glyph.torch_note(g, half, all_dark)
    assert glyph.torch_note(g, all_dark, all_dark) == ""
    assert glyph.torch_note(g, lit, {**half, "items": {**now["items"], "torches": 0}}) == ""  # nothing to place


def test_torch_note_for_a_player_without_torches():
    g = dark_game(torches=3)
    now = g.snapshot()
    none = {**now, "items": {**now["items"], "torches": 0}}
    cells = glyph._view_cells(g, now["pos"])
    lit, half, all_dark = {**none, "unlit": glyph.TORCH_HINT_UNLIT - 1}, {**none, "unlit": glyph.TORCH_HINT_UNLIT}, {**none, "unlit": cells}
    assert glyph.torch_note(g, lit, half) == ""  # torch_feedback alone: nothing for a player without torches
    told = glyph.torch_note(g, lit, half, none=True)
    assert told == (" It is dark here and you have no torch: a torch placed with PLACE_TORCH lights the unlit area. Torches are "
                    "made with MAKE_TORCH at a table with 1 wood and 1 coal, or found in chests.")
    assert glyph.torch_note(g, None, half, none=True) == told and glyph.torch_note(g, half, half, none=True) == ""  # same events
    assert "Every cell you can see is dark and you have no torch" in glyph.torch_note(g, half, all_dark, none=True)
    assert glyph.torch_note(g, lit, {**half, "ahead": "stalagmite"}, none=True) == told  # nothing about the cells around
    held = {**now, "unlit": glyph.TORCH_HINT_UNLIT}
    assert glyph.torch_note(g, {**now, "unlit": 0}, held, none=True) == glyph.torch_note(g, {**now, "unlit": 0}, held)  # with torches: as before


def test_torch_need_says_how_torches_are_got():
    g = dark_game(torches=0)
    before = g.snapshot()
    text = g.feedback(glyph.ACTION_NAMES.index("PLACE_TORCH"), before, before)
    assert glyph.NO_TORCH in text  # the game's own reason
    told = glyph.torch_need(text)
    assert ("nothing placed: needs 1 torch (you have 0; MAKE_TORCH at a table with 1 wood and 1 coal, or find torches "
            "in chests)") in told
    assert glyph.torch_need("PLACE_TORCH: placed a torch.") == "PLACE_TORCH: placed a torch."
    assert glyph.torch_need("PLACE_STONE: nothing placed: needs 1 stone (you have 0).") == "PLACE_STONE: nothing placed: needs 1 stone (you have 0)."


def test_torch_retry_says_why_and_to_try_another_cell():
    fail = "PLACE_TORCH: nothing placed: a torch only goes on grass, sand or path, the cell ahead is stalagmite"
    assert glyph.torch_retry(fail + ".") == ("PLACE_TORCH: nothing placed: you cannot place a torch on stalagmite, only on "
                                             "grass, sand or path. Try another cell.")
    assert glyph.torch_retry(fail + "; health 5→4 (1 lost because drink is at 0).") == (
        "PLACE_TORCH: nothing placed: you cannot place a torch on stalagmite, only on grass, sand or path; health 5→4 "
        "(1 lost because drink is at 0). Try another cell.")
    taken = ("PLACE_TORCH: nothing placed: the cell ahead (path) has a torch on it; the cell you face must be grass, "
             "sand or path with nothing on it.")
    assert glyph.torch_retry(taken) == taken + " Try another cell."
    g = dark_game(torches=0)  # no torch held: nothing to retry
    before = g.snapshot()
    none = glyph.torch_need(g.feedback(glyph.ACTION_NAMES.index("PLACE_TORCH"), before, before))
    assert glyph.torch_retry(none) == none
    for other in ("PLACE_TORCH: placed a torch in front of you at F2 (39,17): torches -1 (now 4).",
                  "PLACE_STONE: nothing placed: needs 1 stone (you have 0).",
                  "PLACE_PLANT: nothing placed: a sapling only goes on grass, the cell ahead is path."):
        assert glyph.torch_retry(other) == other



def test_water_cross_tells_a_stone_holder_how_to_cross():
    bump = "MOVE_RIGHT: blocked by water; now facing right."
    assert glyph.water_cross(bump, 3) == bump + " Water can be crossed: PLACE_STONE on it, then mine the stone."
    drank = "MOVE_LEFT: blocked by water; now facing left; drink 9→8."
    assert glyph.water_cross(drank, 1) == drank + " " + glyph.WATER_CROSS
    assert glyph.water_cross(bump, 0) == bump  # no stone: the game's text
    for other in ("MOVE_UP: blocked by lava; now facing up.", "MOVE_UP: blocked by wall; now facing up.",
                  "MOVE_UP: moved to F3 (4,5).", "DO: drank from water."):
        assert glyph.water_cross(other, 9) == other
