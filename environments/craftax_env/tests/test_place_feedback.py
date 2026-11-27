"""Placement feedback names what was placed and where, and the real reason a placement failed (an item on
the cell, the cell types a torch or sapling needs, a creature does not block), from Craftax's place_block."""
from craftax.craftax.constants import BlockType, ItemType

from craftax_env import glyph


def _game():
    game = glyph.CraftaxGame(seed=3)
    st = game.state
    game.state = st.replace(inventory=st.inventory.replace(stone=5, torches=3, sapling=2, wood=4))
    return game


def _set_ahead(game, block=None, item=None):
    snap = game.snapshot()
    r, c = snap["cell_ahead"]
    st = game.state
    if block is not None:
        st = st.replace(map=st.map.at[game.floor, r, c].set(block.value))
    if item is not None:
        st = st.replace(item_map=st.item_map.at[game.floor, r, c].set(item.value))
    game.state = st
    return r, c


def _try(game, name):
    index = glyph.ACTION_NAMES.index(name)
    before = game.snapshot()
    game.step(index)
    return game.feedback(index, before, game.snapshot())


def test_placed_says_what_and_where():
    game = _game()
    r, c = _set_ahead(game, BlockType.GRASS, ItemType.NONE)
    assert _try(game, "PLACE_STONE") == f"PLACE_STONE: placed stone in front of you at F0 ({r},{c}): stone -1 (now 4)."
    _set_ahead(game, BlockType.WATER, ItemType.NONE)
    assert _try(game, "PLACE_STONE") == f"PLACE_STONE: placed stone in front of you at F0 ({r},{c}) (on water): stone -1 (now 3)."


def test_failed_placement_reasons():
    game = _game()
    _set_ahead(game, BlockType.PATH, ItemType.TORCH)
    text = _try(game, "PLACE_TORCH")
    assert text.startswith("PLACE_TORCH: nothing placed: the cell ahead (path) has a torch on it; "), text
    _set_ahead(game, BlockType.PATH, ItemType.NONE)
    assert _try(game, "PLACE_PLANT") == "PLACE_PLANT: nothing placed: a sapling only goes on grass, the cell ahead is path."
    _set_ahead(game, BlockType.WATER, ItemType.NONE)
    assert _try(game, "PLACE_TORCH") == "PLACE_TORCH: nothing placed: a torch only goes on grass, sand or path, the cell ahead is water."
    _set_ahead(game, BlockType.CRAFTING_TABLE, ItemType.NONE)
    text = _try(game, "PLACE_FURNACE")
    assert text.startswith("PLACE_FURNACE: nothing placed: the cell ahead (crafting table) is solid; the cell you face must be free"), text
    _set_ahead(game, BlockType.PATH, ItemType.LADDER_DOWN)
    assert "has the ladder down on it" in _try(game, "PLACE_STONE")


def test_rule_text_names_the_cells():
    assert "water and lava take it too" in glyph.RECIPES_PROMPT
    from craftax_env.rules import ConfirmedRules
    rules = ConfirmedRules()
    rules.done["PLACE_TORCH"] = 3
    assert "- PLACE_TORCH: worked at turn 3. Uses 1 torches; the cell you face must be grass, sand or path with nothing on it." in rules.lines()
