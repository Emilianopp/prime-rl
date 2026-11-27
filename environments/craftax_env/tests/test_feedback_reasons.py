"""Action feedback for the actions the 2026-11-27 review found wrong or silent: each message is checked against
what Craftax did (state edited to set up the case, then a real step)."""
import jax.numpy as jnp
from craftax.craftax.constants import BlockType, ItemType

from craftax_env import glyph


def _game(**inv):
    game = glyph.CraftaxGame(seed=3)
    st = game.state
    game.state = st.replace(inventory=st.inventory.replace(**{k: (jnp.asarray(v) if isinstance(v, list) else v)
                                                              for k, v in inv.items()}))
    return game


def _set(game, **fields):
    game.state = game.state.replace(**{k: (jnp.asarray(v) if isinstance(v, list) else v) for k, v in fields.items()})


def _ahead(game, block):
    r, c = game.snapshot()["cell_ahead"]
    st = game.state
    game.state = st.replace(map=st.map.at[game.floor, r, c].set(block.value),
                            item_map=st.item_map.at[game.floor, r, c].set(ItemType.NONE.value))


def _try(game, name):
    index = glyph.ACTION_NAMES.index(name)
    before = game.snapshot()
    game.step(index)
    return game.feedback(index, before, game.snapshot())


def test_do_on_a_station_breaks_it():
    game = _game()
    _ahead(game, BlockType.CRAFTING_TABLE)
    assert _try(game, "DO").startswith("DO: broke the crafting table: DO on a table or furnace removes it (the cell is path now)")


def test_stalagmite_needs_a_pickaxe():
    game = _game(pickaxe=0)
    _ahead(game, BlockType.STALAGMITE)
    assert _try(game, "DO").startswith("DO: nothing collected: stalagmite needs a wood pickaxe")


def test_crafts():
    game = _game(pickaxe=2, wood=0)
    assert _try(game, "MAKE_WOOD_PICKAXE").startswith("MAKE_WOOD_PICKAXE: nothing made: you already have an equal or better pickaxe")
    text = _try(game, "MAKE_IRON_ARMOR")  # the recipe is found under the game's own action name
    assert text.startswith("MAKE_IRON_ARMOR: nothing made: needs 3 iron (you have 0), 3 coal (you have 0), a table"), text


def test_sleep_and_rest():
    game = _game()
    _set(game, player_energy=9)
    assert _try(game, "SLEEP").startswith("SLEEP: no effect: energy is already full (9/9)")
    _set(game, player_energy=3)
    assert _try(game, "SLEEP").startswith("SLEEP: slept")
    _set(game, player_health=9.0)
    assert _try(game, "REST").startswith("REST: no effect: health is already full (9/9)")


def test_level_up():
    game = _game()
    _set(game, player_xp=0)
    assert _try(game, "LEVEL_UP_STRENGTH").startswith("LEVEL_UP_STRENGTH: no effect: needs 1 XP (you have 0)")
    _set(game, player_xp=1)
    assert _try(game, "LEVEL_UP_STRENGTH").startswith("LEVEL_UP_STRENGTH: strength 1→2, XP 1→0")


def test_spells_book_potions_arrows():
    game = _game(books=0, bow=0, arrows=0, potions=[0, 0, 0, 0, 0, 0])
    assert _try(game, "CAST_FIREBALL").startswith("CAST_FIREBALL: no effect: you have not learned fireball")
    assert _try(game, "READ_BOOK").startswith("READ_BOOK: no effect: needs a book (you have 0)")
    assert _try(game, "DRINK_POTION_RED").startswith("DRINK_POTION_RED: no effect: you have no red potion")
    assert _try(game, "SHOOT_ARROW").startswith("SHOOT_ARROW: no effect: needs a bow")
    game = _game(books=1, bow=1, arrows=2, potions=[1, 0, 0, 0, 0, 0])
    _set(game, player_mana=9, learned_spells=[False, True])
    assert _try(game, "READ_BOOK").startswith("READ_BOOK: read a book and learned fireball")
    assert _try(game, "CAST_FIREBALL").startswith("CAST_FIREBALL: cast a fireball in the direction you face; mana 9→7")
    assert _try(game, "DRINK_POTION_RED").startswith("DRINK_POTION_RED: drank a red potion (0 red left)")
    assert _try(game, "SHOOT_ARROW").startswith("SHOOT_ARROW: shot an arrow in the direction you face: arrows -1 (now 1)")


def test_enchant_names_what_is_missing():
    game = _game(sword=1)
    _ahead(game, BlockType.GRASS)
    assert _try(game, "ENCHANT_SWORD").startswith("ENCHANT_SWORD: no effect: needs to face an enchantment table")


def test_move_blocked_by_a_creature_that_left():
    game = _game()
    snap = game.snapshot()
    before = {**snap, "mobs_near": {1: True, 2: False, 3: False, 4: False}}
    after = {**snap, "facing": 1, "ahead": "grass", "mob_ahead": False}
    assert game.feedback(glyph.ACTION_NAMES.index("MOVE_LEFT"), before, after) == "MOVE_LEFT: blocked by a creature; now facing left."


def test_kills_by_floor():
    assert glyph.kills_note(0, 12, 8) == ""  # the Overworld's ladder is open from the start
    assert glyph.kills_note(1, 5, 8) == " (kills on this floor: 5/8)"
    assert glyph.kills_note(2, 8, 8) == " (kills on this floor: 8/8, its ladder down is open)"
    assert glyph.kills_note(glyph.LAST_FLOOR, 9, 8) == ""  # the Graveyard has no ladder down
    game = _game()
    snap = game.snapshot()
    do, move = glyph.ACTION_NAMES.index("DO"), glyph.ACTION_NAMES.index("MOVE_LEFT")
    before = {**snap, "floor": 1, "mob_ahead": True, "kills": 4}
    assert game.feedback(do, before, {**before, "kills": 5}) == "DO: killed the creature in front of you (kills on this floor: 5/8)."
    before = {**snap, "floor": 3, "kills": 7}
    text = game.feedback(move, before, {**before, "pos": (0, 0), "kills": 8})
    assert text.endswith("; your projectile killed a monster (kills on this floor: 8/8, its ladder down is open)."), text
    last = {**snap, "floor": glyph.LAST_FLOOR}
    assert "this is the last floor (Graveyard): it has no ladder down" in game.feedback(glyph.ACTION_NAMES.index("DESCEND"), last, last)


def test_goal_names_every_ladder_on_the_way_down():
    import numpy as np
    from craftax_env import world
    game = _game()
    _set(game, monsters_killed=game.state.monsters_killed.at[1].set(8))
    explored = np.zeros((len(glyph.FLOOR_NAMES), *game.state.map.shape[1:]), dtype=bool)
    line = world._goal_line(game, explored, "enter_gnomish_mines", [])
    assert line.startswith("- enter_gnomish_mines (go down 2 floors, to F2): F0's down-ladder (open; not seen yet), "
                           "then F1's down-ladder (open; not seen yet)"), line
    _set(game, monsters_killed=game.state.monsters_killed.at[1].set(3))
    assert "F1's down-ladder (closed, 3/8 kills there; not seen yet)" in world._goal_line(game, explored, "enter_gnomish_mines", [])
    # one floor to go keeps the old wording
    assert world._goal_line(game, explored, "enter_dungeon", []).startswith("- enter_dungeon (go down): stand on this floor's down-ladder")
