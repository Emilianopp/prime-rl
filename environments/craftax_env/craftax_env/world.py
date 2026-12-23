"""What the judge knows about the world: privileged, judge-only facts (docs/craftax-segments-judge.md).

- ``ascii_map``: a whole floor, one letter per cell (upper case: a cell the agent saw;
  lower case: never seen), ladders ``>``/``<``, the player ``@``, with row and col index
  headers that are the same numbers as ``glyph.place``.
- ``nearest``: the nearest cell of each feature on the current floor, seen or not.
- ``next_step``: the first unmet step of the tech ladder and what it still needs.
- ``check_map_claims``: the policy's MAP lines checked against the real map.

Every place the env writes uses ``glyph.place`` (``F<floor> (row,col)``), as the record and
the timeline do. The notes write places in the view frame instead: (row,col) in the 9x11
[Grid] of the observation the notes turn shows, the player at ``VIEW_CENTER``.
``parse_places(..., view=...)`` turns those into map places.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from craftax_env.glyph import PLACEMENTS, RECIPES, place, unlit_line

# Craftax BlockType names -> one map letter. Several blocks share a letter (realm grass
# folds into grass, realm trees into trees); `_FEATURES` below names what the judge looks up.
LETTERS = {
    "invalid": "?", "out of bounds": "#", "grass": "G", "water": "W", "stone": "S", "tree": "T",
    "wood": "T", "path": "P", "coal": "C", "iron": "I", "diamond": "D", "crafting table": "B",
    "furnace": "F", "sand": "A", "lava": "L", "plant": "Q", "ripe plant": "Q", "wall": "X",
    "darkness": "K", "wall moss": "X", "stalagmite": "Y", "sapphire": "Z", "ruby": "R",
    "chest": "H", "fountain": "O", "fire grass": "G", "ice grass": "G", "gravel": "V",
    "fire tree": "T", "ice shrub": "T", "enchantment table fire": "E", "enchantment table ice": "E",
    "necromancer": "N", "grave": "M", "grave2": "M", "grave3": "M", "necromancer vulnerable": "N",
}
LEGEND = (
    "G grass, W water, S stone, T tree, P path, C coal, I iron, D diamond, Z sapphire, R ruby, "
    "A sand, L lava, Q plant, X wall, Y stalagmite, K darkness, V gravel, B crafting table, "
    "F furnace, E enchantment table, H chest, O fountain, N necromancer, M grave, "
    "> ladder down, < ladder up, @ the player, # map edge"
)

# Feature -> the block names (or ladder items) that count as it, for `nearest` and the claims.
_FEATURES: dict[str, tuple[str, ...]] = {
    "water": ("water",), "tree": ("tree", "fire tree", "ice shrub", "wood"), "stone": ("stone",),
    "coal": ("coal",), "iron": ("iron",), "diamond": ("diamond",), "sapphire": ("sapphire",), "ruby": ("ruby",),
    "lava": ("lava",), "table": ("crafting table",), "furnace": ("furnace",), "chest": ("chest",),
    "fountain": ("fountain",), "enchantment table": ("enchantment table fire", "enchantment table ice"),
    "plant": ("plant", "ripe plant"), "sand": ("sand",), "path": ("path",), "grass": ("grass", "fire grass", "ice grass"),
    "ladder down": ("@ladder_down",), "ladder up": ("@ladder_up",), "ladder": ("@ladder_down", "@ladder_up"),
}
_NEAREST_ORDER = ("water", "tree", "stone", "coal", "iron", "diamond", "sapphire", "ruby", "table", "furnace",
                  "ladder down", "ladder up", "chest", "fountain", "enchantment table", "lava")
# Words in a MAP line -> the feature it claims (first match wins: specific before generic).
_SYNONYMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("ladder down", "down ladder", "downward ladder", "descend", "ladder (down)", "ladder_down"), "ladder down"),
    (("ladder up", "up ladder", "upward ladder", "ascend", "ladder (up)", "ladder_up"), "ladder up"),
    (("ladder",), "ladder"),
    (("enchant",), "enchantment table"),
    (("crafting table", "table", "workbench"), "table"),
    (("furnace",), "furnace"),
    (("diamond",), "diamond"), (("sapphire",), "sapphire"), (("ruby",), "ruby"),
    (("coal",), "coal"), (("iron",), "iron"),
    (("lava",), "lava"), (("chest",), "chest"), (("fountain",), "fountain"),
    (("water", "lake", "river", "pond", "drink"), "water"),
    (("tree", "wood", "forest"), "tree"),
    (("stone", "rock", "mountain", "cave wall"), "stone"),
    (("sapling", "plant"), "plant"), (("sand", "beach"), "sand"), (("path", "tunnel"), "path"), (("grass",), "grass"),
)
_CREATURES = ("zombie", "cow", "skeleton", "enemy", "enemies", "mob", "monster", "creature", "gnome", "orc",
              "lizard", "kobold", "troll", "knight", "archer", "pigman", "elemental", "bat", "snail", "spider")
# F0 (19,29) / F0 (19, 29) / floor 0 (19,29) / (19,29) on F0 / (19,29) floor 0; a range "(24,24-25)" takes its start.
_PLACE = re.compile(r"(?:\bF\s*(\d+)|\bfloor\s*(\d+))?[^()\d]{0,12}\(\s*(\d+)\s*,\s*(\d+)(?:\s*-\s*\d+)?\s*\)(?:\s*(?:on|at|in)?\s*(?:F\s*(\d+)|floor\s*(\d+)))?", re.IGNORECASE)


VIEW_ROWS, VIEW_COLS = 9, 11
VIEW_CENTER = (4, 5)  # the player's arrow in the [Grid]


def view_to_map(view: tuple[int, int, int], r: int, c: int) -> tuple[int, int, int]:
    """A view-frame cell (r, c) seen with the player at `view` = (floor, row, col)."""
    floor, pr, pc = view
    return floor, pr + r - VIEW_CENTER[0], pc + c - VIEW_CENTER[1]


def view_note(view: tuple[int, int, int]) -> str:
    """How to read the notes' places, for the judges and the next segment."""
    return (f"places in the notes are (row,col) in the agent's 9x11 view at the end of the segment, the agent "
            f"at view (4,5) = {place(view[0], view[1:])}: view (r,c) is F{view[0]} (R,C) with "
            f"R = {view[1]} + r - 4, C = {view[2]} + c - 5")


def _rt_names(game: Any) -> dict[int, str]:
    return game._rt["block_names"]


def _feature_mask(game: Any, floor: int, feature: str) -> np.ndarray:
    """Cells of `floor` that are the feature (blocks, or ladder items)."""
    import craftax.craftax.constants as C

    names = _FEATURES[feature]
    blocks = np.asarray(game.state.map[floor])
    mask = np.zeros(blocks.shape, dtype=bool)
    block_ids = [i for i, n in _rt_names(game).items() if n in names]
    if block_ids:
        mask |= np.isin(blocks, block_ids)
    items = np.asarray(game.state.item_map[floor])
    if "@ladder_down" in names:
        mask |= np.isin(items, [C.ItemType.LADDER_DOWN.value, C.ItemType.LADDER_DOWN_BLOCKED.value])
    if "@ladder_up" in names:
        mask |= items == C.ItemType.LADDER_UP.value
    return mask


def ascii_map(game: Any, explored: np.ndarray, floor: int | None = None) -> str:
    """One floor as letters, with col index headers (tens, units) and row numbers."""
    import craftax.craftax.constants as C

    floor = game.floor if floor is None else floor
    blocks = np.asarray(game.state.map[floor])
    items = np.asarray(game.state.item_map[floor])
    seen = explored[floor]
    names = _rt_names(game)
    rows, cols = blocks.shape
    down = (C.ItemType.LADDER_DOWN.value, C.ItemType.LADDER_DOWN_BLOCKED.value)
    pr, pc = game.position if floor == game.floor else (-1, -1)
    out = ["    " + "".join(str(c // 10) for c in range(cols)), "    " + "".join(str(c % 10) for c in range(cols))]
    for r in range(rows):
        line = []
        for c in range(cols):
            if (r, c) == (pr, pc):
                ch = "@"
            elif items[r, c] in down:
                ch = ">"
            elif items[r, c] == C.ItemType.LADDER_UP.value:
                ch = "<"
            else:
                ch = LETTERS.get(names.get(int(blocks[r, c]), "invalid"), "?")
                if ch.isalpha() and not seen[r, c]:
                    ch = ch.lower()
            line.append(ch)
        out.append(f"{r:>3} " + "".join(line))
    return "\n".join(out)


def nearest(game: Any, explored: np.ndarray, radius: int = 24) -> str:
    """The nearest cell of each feature within `radius` tiles (Chebyshev) on the current floor."""
    floor = game.floor
    pr, pc = game.position
    out = []
    for feature in _NEAREST_ORDER:
        mask = _feature_mask(game, floor, feature)
        cells = np.argwhere(mask)
        if not len(cells):
            continue
        d = np.maximum(np.abs(cells[:, 0] - pr), np.abs(cells[:, 1] - pc))
        i = int(np.argmin(d))
        if d[i] > radius:
            continue
        r, c = (int(v) for v in cells[i])
        out.append(f"{feature} {place(floor, (r, c))} dist {int(d[i])} {'seen' if explored[floor][r, c] else 'unseen'}")
    return "; ".join(out) or "none within range"


# --- the tech ladder ------------------------------------------------------------------

_TOOL_FOR = {"stone": 1, "coal": 1, "iron": 2, "diamond": 3, "sapphire": 4, "ruby": 4}
_PICKAXE = {1: "a wood pickaxe", 2: "a stone pickaxe", 3: "an iron pickaxe", 4: "a diamond pickaxe"}
LADDER = (
    ("collect_wood", None), ("place_table", "PLACE_TABLE"), ("make_wood_pickaxe", "MAKE_WOOD_PICKAXE"),
    ("collect_stone", "stone"), ("make_stone_pickaxe", "MAKE_STONE_PICKAXE"), ("place_furnace", "PLACE_FURNACE"),
    ("collect_coal", "coal"), ("collect_iron", "iron"), ("make_iron_pickaxe", "MAKE_IRON_PICKAXE"),
    ("make_iron_sword", "MAKE_IRON_SWORD"), ("collect_diamond", "diamond"), ("enter_dungeon", "DESCEND"),
)


def _nearest_station(game: Any, kind: str, stations: list[dict[str, Any]]) -> str:
    floor = game.floor
    pr, pc = game.position
    mask = _feature_mask(game, floor, "table" if kind == "table" else "furnace")
    cells = np.argwhere(mask)
    if not len(cells):
        return f"no {kind} on this floor"
    d = np.maximum(np.abs(cells[:, 0] - pr), np.abs(cells[:, 1] - pc))
    i = int(np.argmin(d))
    return f"nearest {kind} {place(floor, cells[i])}, dist {int(d[i])}"


def next_step(game: Any, stations: list[dict[str, Any]] | None = None, explored: np.ndarray | None = None) -> str:
    """The first unmet step of the ladder (wood -> ... -> diamond -> the Dungeon -> deeper) and
    what it still needs, from the game's own recipes and the inventory. With `game.goal_lanes` (and
    `explored`): the open goals, one line each."""
    import craftax.craftax.constants as C

    stations = stations or []
    if game.goal_lanes and explored is not None:
        return "\n".join(goal_lines(game, explored, stations))
    have = set(game.achievements)
    snap = game.snapshot()
    items = snap["items"]
    for name, how in LADDER:
        if name in have:
            continue
        needs: list[str] = []
        if how is None:
            return f"{name} (DO facing a tree): requirements met"
        if how in RECIPES:
            cost, stations_needed, _ = RECIPES[how]
            needs += [f"{n} {k} (has {items[k]})" for k, n in cost.items() if items[k] < n]
            for s in stations_needed:
                if not snap[f"near_{s}"]:
                    needs.append(f"a {s} within one step ({_nearest_station(game, s, stations)})")
            label = f"{name} ({how})"
        elif how in PLACEMENTS:
            # Craftax places a furnace anywhere (place_block checks only the stone): no table needed.
            needs += [f"{n} {k} (has {items[k]})" for k, n in PLACEMENTS[how].items() if items[k] < n]
            label = f"{name} ({how})"
        elif how == "DESCEND":
            mask = _feature_mask(game, 0, "ladder down")
            cells = np.argwhere(mask)
            where = place(0, cells[0]) if len(cells) else "unknown"
            label = f"{name} (stand on the Overworld's down-ladder and DESCEND; it is open)"
            needs.append(f"reach the ladder at {where}")
        else:  # collect a material
            tool = _TOOL_FOR[how]
            if items["pickaxe"] < tool:
                needs.append(f"{_PICKAXE[tool]} (has pickaxe level {items['pickaxe']})")
            label = f"{name} (DO facing {how})"
        return f"{label}: " + ("needs " + ", ".join(needs) if needs else "requirements met right now")
    floor = game.floor
    killed = int(np.asarray(game.state.monsters_killed[floor]))
    from craftax_env.glyph import LAST_FLOOR

    if floor >= LAST_FLOOR:
        return f"on floor {floor}: the last floor, it has no ladder down"
    if floor >= 1 and killed < C.MONSTERS_KILLED_TO_CLEAR_LEVEL:
        return f"on floor {floor}: kill monsters until the down-ladder opens ({killed}/{C.MONSTERS_KILLED_TO_CLEAR_LEVEL}), then DESCEND"
    return f"on floor {floor}: the down-ladder is open; find it and DESCEND (diamond tools and armour once diamonds allow)"


def depth_status(game: Any, explored: np.ndarray) -> str:
    """Where the player stands on the way down, from the game's state: the floor, whether its down-ladder
    is open (the kills still owed below the Overworld), where the ladder is and whether the agent saw it."""
    import craftax.craftax.constants as C
    from craftax_env.glyph import FLOOR_NAMES

    floor = game.floor
    need = int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL)
    killed = int(np.asarray(game.state.monsters_killed[floor]))
    cells = np.argwhere(_feature_mask(game, floor, "ladder down"))
    if not len(cells):
        ladder = "no down-ladder on this floor"
    else:
        seen = any(bool(explored[floor][r, c]) for r, c in cells)
        ladder = ("down-ladder open" if floor == 0 or killed >= need else f"down-ladder closed, {killed}/{need} kills on this floor") + \
                 f", at {place(floor, cells[0])} ({'seen by the agent' if seen else 'not seen by the agent yet'})"
    return f"F{floor} ({FLOOR_NAMES[floor] if floor < len(FLOOR_NAMES) else floor}); {ladder}"


# --- open goals -----------------------------------------------------------------------
# env.open_goals (2026-11-16). The ladder above is one line through a game that has none: it put the
# Dungeon after the diamond, the rarest find on the surface (ore chance 0.001 there, 0.005 in the
# Gnomish Mines, and chests drop gems), and in fir 4103011 / 4142736 no segment reached floor 2. With
# `game.goal_lanes` the game names up to three goals at once and no order between them.

ENTER = ("enter_dungeon", "enter_gnomish_mines", "enter_sewers", "enter_vault", "enter_troll_mines",
         "enter_fire_realm", "enter_ice_realm", "enter_graveyard")
"""The achievement of arriving on floor 1, 2, ..."""
_OTHER_GOALS = ("make_wood_sword", "make_stone_sword", "make_torch", "make_arrow", "place_stone", "make_iron_armour",
                "make_diamond_pickaxe", "make_diamond_sword", "collect_sapphire", "collect_ruby")


def open_goals(game: Any, explored: np.ndarray) -> list[str]:
    """Up to three goals open now, one per lane: the next unmet step of the tool ladder (a pickaxe lost
    at a death counts as unmet), the next floor this lineage has not entered, and the nearest other
    craft or gem it lacks (`requirement_units`)."""
    caps, have = capabilities(game, explored), set(game.achievements)
    goals = []
    for name, _ in LADDER[:-1]:
        if name not in have or (name in PROVIDES and PROVIDES[name].startswith("pick") and PROVIDES[name] not in caps):
            goals.append(name)
            break
    goals += [a for a in ENTER if a not in have][:1]
    other = [a for a in _OTHER_GOALS if a not in have and a not in goals]
    if other:
        goals.append(min(other, key=lambda a: requirement_units(game, explored, a)))
    return goals


def _goal_line(game: Any, explored: np.ndarray, name: str, stations: list[dict[str, Any]]) -> str:
    import craftax.craftax.constants as C

    snap = game.snapshot()
    items, floor = snap["items"], game.floor
    if name in ENTER:
        need = int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL)
        killed = int(np.asarray(game.state.monsters_killed[floor]))
        cells = np.argwhere(_feature_mask(game, floor, "ladder down") & explored[floor])  # only what the agent saw
        where = f"it is at {place(floor, cells[0])}" if len(cells) else "not seen yet: search unexplored ground"
        target = ENTER.index(name) + 1
        if target - floor > 1:  # e.g. back on the Overworld after a death: every ladder on the way, with its state
            steps = []
            for f in range(floor, target):
                k = int(np.asarray(game.state.monsters_killed[f]))
                seen = np.argwhere(_feature_mask(game, f, "ladder down") & explored[f])
                state = "open" if f == 0 or k >= need else f"closed, {k}/{need} kills there"
                steps.append(f"F{f}'s down-ladder ({state}; " + (f"at {place(f, seen[0])})" if len(seen) else "not seen yet)"))
            return f"- {name} (go down {target - floor} floors, to F{target}): " + ", then ".join(steps)
        if floor >= 1 and killed < need:
            return (f"- {name} (go down): this floor's down-ladder opens after {need} kills here ({killed}/{need}, the "
                    f"HUD's Ladder line); then stand on it and DESCEND; {where}")
        return f"- {name} (go down): stand on this floor's down-ladder and DESCEND, it is open; {where}"
    how = _COST.get(name)
    needs: list[str] = []
    if how in RECIPES:
        cost, stations_needed, _ = RECIPES[how]
        needs += [f"{n} {k} (has {items[k]})" for k, n in cost.items() if items[k] < n]
        needs += [f"a {s} within one step ({_nearest_station(game, s, stations)})" for s in stations_needed if not snap[f"near_{s}"]]
        label = f"{name} ({how})"
    elif how in PLACEMENTS:
        needs += [f"{n} {k} (has {items[k]})" for k, n in PLACEMENTS[how].items() if items[k] < n]
        label = f"{name} ({how})"
    else:  # collect a material
        material = name.removeprefix("collect_")
        tool = _TOOL_FOR.get(material, 0)
        if items["pickaxe"] < tool:
            needs.append(f"{_PICKAXE[tool]} (has pickaxe level {items['pickaxe']})")
        label = f"{name} (DO facing {'a tree' if material == 'wood' else material})"
    return f"- {label}: " + ("needs " + ", ".join(needs) if needs else "requirements met right now")


def goal_lines(game: Any, explored: np.ndarray, stations: list[dict[str, Any]] | None = None) -> list[str]:
    """OPEN GOALS as the agent reads them: a head line and one line per goal, from the inventory, the
    recipes and the cells it has seen."""
    return ["OPEN GOALS (written by the game; there is no order between them, any of them is progress):",
            *(_goal_line(game, explored, name, stations or []) for name in open_goals(game, explored))]


def depth_progress(game: Any, explored: np.ndarray) -> float:
    """How far down this saved game is: the deepest floor it has seen, plus under one for the kills
    toward that floor's ladder (they stay in the world after a death). The search's depth measure."""
    import craftax.craftax.constants as C

    deepest = max((f for f in range(len(explored)) if explored[f].any()), default=0)
    need = int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL)
    killed = int(np.asarray(game.state.monsters_killed[deepest])) if deepest >= 1 else 0
    return deepest + min(killed, need) / (need + 1)


def ladder_kills(game: Any) -> list[int]:
    """Per floor, the kills that count toward its down-ladder: the game's count capped at the 8 that open it, and 0
    for the Overworld (its ladder is open from the start). They stay in the world after a death."""
    import craftax.craftax.constants as C

    need = int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL)
    killed = [int(k) for k in np.asarray(game.state.monsters_killed)]
    return [0] + [min(k, need) for k in killed[1:]]


def open_seen_ladder_dist(game: Any, explored: np.ndarray, floor: int) -> int | None:
    """Manhattan distance from the player to an OPEN, SEEN down-ladder on `floor` (None if on another floor,
    locked, or unseen). Used by `depth_ladder_points` so moving toward an open ladder is paid deterministically."""
    import craftax.craftax.constants as C

    if int(game.floor) != int(floor) or floor < 0 or floor >= len(explored) - 1:
        return None
    if floor >= 1 and int(np.asarray(game.state.monsters_killed[floor])) < int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL):
        return None
    items = np.asarray(game.state.item_map[floor])
    mask = (items == C.ItemType.LADDER_DOWN.value) & np.asarray(explored[floor], dtype=bool)
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return None
    pr, pc = map(int, game.position)
    return int(min(abs(int(r) - pr) + abs(int(c) - pc) for r, c in pts))


def depth_points(kills_start: list[int], kills_end: list[int], floor_start: int, floor_end: int, max_floor: int,
                 descent_points: float = 4.0, reach_points: float = 2.0,
                 ladder_delta: float = 0.0, ladder_points: float = 0.0) -> tuple[float, dict[str, float]]:
    """(points, parts) of one segment's steps toward the next floor, from the game's state (the `depth` term):
    `kills` = the rise of every floor's ladder count (ladder_kills), `ended_deeper` = floors it ends below where it
    started, `reached_deeper` = floors it reached below its start but does not end on (it died or climbed back),
    plus optional `ladder_approach` (when `ladder_points > 0` and still on the same floor)."""
    kills = sum(max(b - a, 0) for a, b in zip(kills_start, kills_end))
    ended = max(int(floor_end) - int(floor_start), 0)
    reached = max(int(max_floor) - int(floor_start), 0) - ended
    parts = {"kills": float(kills), "ended_deeper": float(ended), "reached_deeper": float(max(reached, 0))}
    total = parts["kills"] + descent_points * parts["ended_deeper"] + reach_points * parts["reached_deeper"]
    if ladder_points > 0.0:
        approach = min(1.0, max(0.0, float(ladder_delta) / 10.0)) if (ended == 0 and reached == 0 and int(floor_end) == int(floor_start)) else 0.0
        parts["ladder_approach"] = round(approach, 4)
        total += ladder_points * approach
    return total, parts


def standing_depth(game: Any) -> float:
    """How far down the game stands now: the floor it is on, plus under one for the kills toward that
    floor's ladder. A game that died and came back on floor 0 has none, whatever it had seen
    (`depth_progress` keeps the deepest floor seen)."""
    import craftax.craftax.constants as C

    floor, need = int(game.floor), int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL)
    killed = int(np.asarray(game.state.monsters_killed[floor])) if floor >= 1 else 0
    return floor + min(killed, need) / (need + 1)


# --- what the judge is told (privileged) ----------------------------------------------
# env.trajectory_full (2026-11-23). The trajectory judge graded with the three OPEN GOALS and a short rule
# guide, so past iron tools and the second floor it had nothing to grade against. With it the judge reads
# every achievement the lineage lacks with what it still takes, and the true places on the floor (seen by
# the agent or not). The agent is shown none of it.

ACHIEVEMENT_FLOOR = {
    "enter_dungeon": 1, "defeat_orc_solider": 1, "defeat_orc_mage": 1, "eat_snail": 1, "find_bow": 1, "fire_bow": 1,
    "open_chest": 1, "drink_potion": 1,
    "enter_gnomish_mines": 2, "defeat_gnome_warrior": 2, "defeat_gnome_archer": 2, "eat_bat": 2, "collect_sapphire": 2,
    "collect_ruby": 2,
    "enter_sewers": 3, "defeat_lizard": 3, "defeat_kobold": 3, "learn_fireball": 3, "cast_fireball": 3,
    "learn_iceball": 3, "cast_iceball": 3, "enchant_sword": 3, "enchant_armour": 3,
    "enter_vault": 4, "defeat_knight": 4, "defeat_archer": 4,
    "enter_troll_mines": 5, "defeat_troll": 5, "defeat_deep_thing": 5,
    "enter_fire_realm": 6, "defeat_pigman": 6, "defeat_fire_elemental": 6,
    "enter_ice_realm": 7, "defeat_frost_troll": 7, "defeat_ice_elemental": 7,
    "enter_graveyard": 8, "damage_necromancer": 8, "defeat_necromancer": 8,
}
"""The first floor an achievement can be had on (0, the Overworld, when not listed)."""
ACHIEVEMENT_HOW = {
    "eat_cow": "hit a cow (DO) until it is eaten", "collect_sapling": "DO facing grass, 10% each try",
    "collect_drink": "DO facing water", "place_plant": "PLACE_PLANT a sapling on grass",
    "eat_plant": "DO on a placed sapling once it is ripe (many hundred turns; cows and zombies eat it)",
    "defeat_zombie": "zombies walk the grass, more at night; 5 health", "wake_up": "SLEEP until energy is full",
    "defeat_skeleton": "skeletons live in the dark tunnels inside the mountains; 3 health, they shoot",
    "place_torch": "PLACE_TORCH with a torch held (MAKE_TORCH, or chests)",
    "make_diamond_armour": "3 diamonds at a table", "open_chest": "DO facing a chest (Dungeon rooms; also F3, F4)",
    "find_bow": "the first chest opened in the Dungeon holds the bow",
    "fire_bow": "SHOOT_ARROW with the bow and an arrow (MAKE_ARROW: 1 wood 1 stone at a table; chests)",
    "drink_potion": "a potion from a chest", "eat_snail": "snails in the Dungeon (F1), Sewers, Vaults",
    "eat_bat": "bats in the Gnomish Mines (F2) and below",
    "learn_fireball": "READ_BOOK; the first chest opened in the Sewers and in the Vaults each hold a book",
    "learn_iceball": "READ_BOOK; the first chest opened in the Sewers and in the Vaults each hold a book",
    "cast_fireball": "2 mana, once learned", "cast_iceball": "2 mana, once learned",
    "enchant_sword": "at an enchantment table with 9 mana and a gem: ice table (Sewers) takes a sapphire, fire table (Vaults) a ruby",
    "enchant_armour": "at an enchantment table with 9 mana and a gem, armour worn",
}


def _open_line(game: Any, explored: np.ndarray, name: str, points: int) -> str:
    if name in ENTER:
        return f"- {name} [{points}]: {depth_status(game, explored)}"
    if name in _COST or name in _COLLECT_FEATURE:
        achs, mats, _ = requirements(game, explored, [name])
        first = [a for a in achs if a != name]
        parts = [f"{requirement_units(game, explored, name)} pieces away"]
        if first:
            parts.append("first " + ", ".join(first))
        if mats:
            parts.append("missing " + ", ".join(sorted(mats)))
        return f"- {name} [{points}]: " + "; ".join(parts)
    return f"- {name} [{points}]: {ACHIEVEMENT_HOW.get(name, 'on this floor')}"


def goal_table(game: Any, explored: np.ndarray) -> str:
    """Every achievement this lineage lacks, with its points: the ones it can get on the floors it has
    entered, each with what it still takes, the true nearest places on the player's floor, then the
    ones behind floors not entered yet. For the judge only."""
    import craftax.craftax.constants as C
    from craftax_env.glyph import FLOOR_NAMES

    have = set(game.achievements)
    points = {a.name.lower(): int(C.ACHIEVEMENT_REWARD_MAP[a.value]) for a in C.Achievement}
    entered = sum(1 for a in ENTER if a in have)
    missing = [a for a in points if a not in have]
    floor_of = lambda a: ACHIEVEMENT_FLOOR.get(a, 0)
    next_floor = [a for a in ENTER if a not in have][:1]
    here = [a for a in missing if floor_of(a) <= entered and a not in ENTER] + next_floor
    out = [f"ACHIEVEMENTS THIS LINEAGE LACKS: {len(missing)} of {len(points)}, points in brackets (the game's state; "
           f"the agent is shown only its goals and the places it saw). Floors entered so far: 0-{entered}; the "
           f"player stands on F{game.floor}.",
           f"True nearest places on F{game.floor}: {nearest(game, explored, radius=48)}",
           "Open on the floors entered:"]
    out += [_open_line(game, explored, a, points[a]) + (f" (on F{floor_of(a)})" if 0 < floor_of(a) != game.floor and a not in ENTER else "")
            for a in here]
    behind: dict[int, list[str]] = {}
    for a in missing:
        if a not in here:
            behind.setdefault(floor_of(a), []).append(f"{a} [{points[a]}]")
    if behind:
        out.append("Behind floors not entered yet:")
        out += [f"- F{f} {FLOOR_NAMES[f] if f < len(FLOOR_NAMES) else ''}: " + ", ".join(names) for f, names in sorted(behind.items())]
    return "\n".join(out)


def surroundings(game: Any, explored: np.ndarray) -> str:
    """Where the player stands at the end, from the game's state: the vitals, what is held to fight with,
    the hostile mobs close by, and the true nearest cell of every feature on the floor."""
    snap = game.snapshot()
    items, vitals = snap["items"], snap["vitals"]
    pr, pc = game.position
    near = sorted(max(abs(r - pr), abs(c - pc)) for r, c in game.hostiles(game.floor))
    close = [d for d in near if d <= 6]
    return (f"vitals " + ", ".join(f"{k} {v}" for k, v in vitals.items())
            + f"; sword level {items['sword']}, pickaxe level {items['pickaxe']}, armour pieces {items['armour']}, bow {items['bow']}, "
              f"arrows {items['arrows']}, torches {items['torches']}, potions {items['potions']}"
            + f"; hostile mobs or projectiles within 6 cells: {len(close)}" + (f" (nearest {close[0]} away)" if close else "")
            + f"\ntrue nearest on this floor: {nearest(game, explored, radius=48)}")


def ladder_distance(game: Any) -> int | None:
    """Cells (Chebyshev) from the player to the down-ladder of the floor it stands on; None when the floor has none."""
    cells = np.argwhere(_feature_mask(game, game.floor, "ladder down"))
    if not len(cells):
        return None
    pr, pc = game.position
    return int(np.maximum(np.abs(cells[:, 0] - pr), np.abs(cells[:, 1] - pc)).min())


def way_down(game: Any, explored: np.ndarray, start_floor: int, start_distance: int | None, start_cells: int) -> str:
    """One line for the judge on a branch's end: how far it stands from the down-ladder of the floor it started on
    against the start, and the new cells of that floor it saw lit. `start_distance`, `start_cells`:
    `ladder_distance` and `explored[start_floor].sum()` at the start of the segment."""
    new = f"new cells of F{start_floor} seen lit this segment: {int(explored[start_floor].sum()) - start_cells}"
    if game.floor > start_floor:
        return f"it went down: it started on F{start_floor} and ends on F{game.floor}; {new}"
    if game.floor < start_floor:
        return f"it ends on F{game.floor}, above F{start_floor} where it started; {new}"
    end = ladder_distance(game)
    if start_distance is None or end is None:
        return f"F{start_floor} has no down-ladder; {new}"
    moved = (f"{start_distance - end} nearer" if end < start_distance else
             f"{end - start_distance} farther" if end > start_distance else "no nearer")
    on = ", it stands on the ladder" if end == 0 else ""
    return f"F{start_floor} down-ladder: {start_distance} cells away at the start, {end} at the end ({moved}{on}); {new}"


# --- the MAP claims -------------------------------------------------------------------


@dataclass
class ClaimCheck:
    correct: int = 0
    wrong: int = 0
    invented: int = 0
    unchecked: int = 0
    lines: list[str] = field(default_factory=list)

    @property
    def claims(self) -> int:
        return self.correct + self.wrong + self.invented

    @property
    def score(self) -> float:
        """map_check in [0, 1]: (correct - 0.5 wrong - 2 invented) / max(claims, 3)."""
        return float(min(1.0, max(0.0, (self.correct - 0.5 * self.wrong - 2 * self.invented) / max(self.claims, 3))))

    def text(self) -> str:
        head = (f"{self.correct} correct, {self.wrong} wrong place, {self.invented} invented, "
                f"{self.unchecked} not checkable; map_check = {self.score:.2f}")
        return "\n".join([head, *self.lines]) if self.lines else head


def claim_feature(text: str) -> str | None:
    low = text.lower()
    for words, feature in _SYNONYMS:
        if any(w in low for w in words):
            return feature
    return None


def parse_places(text: str, default_floor: int, view: tuple[int, int, int] | None = None) -> list[tuple[int, int, int]]:
    """Every place in a line, as (floor, row, col), normalized from the near-misses the
    prompt does not ask for (``F0 (19, 29)``, ``floor 0 (19,29)``, ``(19,29) on F0``).
    With `view` (floor, row, col of the player when the notes were written), a place without
    a floor tag and inside the 9x11 view is a view-frame cell and is converted; a place with
    a floor tag, or outside the view, is a map place."""
    return [p for p, _ in _places(text, default_floor, view)]


# "row 6, col 7" / "row 6 column 7" / "(row 6, col 7)": a single cell written out (ranges such as
# "rows 3-8" are left alone).
_ROWCOL = re.compile(r"(?:\bF\s*(\d+)\s*)?\brow\s+(\d+)(?!\s*-)\s*,?\s*(?:and\s+)?col(?:umn)?\s+(\d+)(?!\s*-)", re.IGNORECASE)


def _places(text: str, default_floor: int, view: tuple[int, int, int] | None) -> list[tuple[tuple[int, int, int], str | None]]:
    """(place, the view cell as written or None) for every place in a line."""
    out = []
    found = [(m.start(), next((g for g in (m.group(1), m.group(2), m.group(5), m.group(6)) if g is not None), None),
              int(m.group(3)), int(m.group(4))) for m in _PLACE.finditer(text)]
    found += [(m.start(), m.group(1), int(m.group(2)), int(m.group(3))) for m in _ROWCOL.finditer(text)]
    for _, f, r, c in sorted(found, key=lambda x: x[0]):
        if view is not None and f is None and r < VIEW_ROWS and c < VIEW_COLS:
            out.append((view_to_map(view, r, c), f"view ({r},{c})"))
        else:
            out.append(((int(f) if f is not None else default_floor, r, c), None))
    return out


def check_map_claims(game: Any, map_lines: list[str], explored: np.ndarray, default_floor: int | None = None,
                     tolerance: int = 1, near: int = 5, view: tuple[int, int, int] | None = None) -> ClaimCheck:
    """Each MAP line's (feature, place) against the cells of the real map the agent SAW:
    *correct* if a seen cell of the feature is within `tolerance` tiles (Chebyshev), *wrong* if
    one is within `near` tiles (the place is off), *invented* otherwise - including a claim
    that matches only cells the agent never saw (dense features such as trees would otherwise
    match a made-up place by chance; smoke job 11487521's notes gave 9x11-view coordinates
    that "hit" trees in rows the agent never visited). Lines naming a creature (they move), no
    known feature or no place are *not checkable*. A line with several places checks each.
    `view`: see ``parse_places``; a converted place is labelled ``view (r,c) = F0 (R,C)``."""
    default_floor = game.floor if default_floor is None else default_floor
    out = ClaimCheck()
    n_floors = int(np.asarray(game.state.map).shape[0])
    for line in map_lines:
        low = line.lower()
        places = _places(line, default_floor, view)
        feature = claim_feature(line)
        if any(w in low for w in _CREATURES) and feature in (None, "grass", "path"):
            out.unchecked += 1
            out.lines.append(f"- not checkable (a creature): {line.strip()}")
            continue
        if feature is None or not places:
            out.unchecked += 1
            why = "no place" if feature is not None else "no known feature"
            out.lines.append(f"- not checkable ({why}): {line.strip()}")
            continue
        for (floor, r, c), seen_as in places:
            label = f"{feature} {seen_as + ' = ' if seen_as else ''}{place(floor, (r, c))}"
            if not 0 <= floor < n_floors:
                out.invented += 1
                out.lines.append(f"x invented: {label} (no floor {floor})")
                continue
            real = _feature_mask(game, floor, feature)
            cells = np.argwhere(real & explored[floor])
            if not len(cells):
                out.invented += 1
                why = f"you never saw {feature} on floor {floor}" if real.any() else f"no {feature} on floor {floor}"
                out.lines.append(f"x invented: {label} ({why})")
                continue
            d = np.maximum(np.abs(cells[:, 0] - r), np.abs(cells[:, 1] - c))
            i = int(np.argmin(d))
            truth = place(floor, cells[i])  # the nearest SEEN cell of the feature
            if d[i] <= tolerance:
                out.correct += 1
                out.lines.append(f"ok: {label}")
            elif d[i] <= near:
                out.wrong += 1
                out.lines.append(f"x wrong place: {label} (nearest {feature} {truth}, {int(d[i])} tiles off)")
            else:
                out.invented += 1
                unseen = np.argwhere(real & ~explored[floor])
                guessed = len(unseen) and int(np.min(np.maximum(np.abs(unseen[:, 0] - r), np.abs(unseen[:, 1] - c)))) <= tolerance
                note = "; there is one there, but you never saw it" if guessed else ""
                out.lines.append(f"x invented: {label} (nearest seen {feature} {truth}, {int(d[i])} tiles away{note})")
    return out


# --- the known places (code-written MAP, `code_facts`) ----------------------------------
# Under a turn-window eviction the model writes its notes from the last ~50 turns only, so its
# MAP restates its own view (2026-11-02: 84% of the claims were view cells, 0 of 101 segments
# located a needed resource out of view). The game writes the places instead, from every cell
# the agent has seen; the notes keep what code cannot write (plan, lessons, survival rules).

PROVIDES = {"make_wood_pickaxe": "pick1", "make_stone_pickaxe": "pick2", "make_iron_pickaxe": "pick3",
            "make_diamond_pickaxe": "pick4", "place_table": "table", "place_furnace": "furnace"}
"""The capability an achievement's craft or placement gives."""
REQUIRES: dict[str, tuple[str, ...]] = {
    "make_wood_pickaxe": ("table",), "make_wood_sword": ("table",),
    "collect_stone": ("pick1",), "collect_coal": ("pick1",), "place_stone": ("pick1",), "place_furnace": ("pick1",),
    "make_stone_pickaxe": ("table", "pick1"), "make_stone_sword": ("table", "pick1"), "make_arrow": ("table", "pick1"),
    "make_torch": ("table", "pick1"), "collect_iron": ("pick2",),
    "make_iron_pickaxe": ("table", "furnace", "pick2"), "make_iron_sword": ("table", "furnace", "pick2"),
    "make_iron_armour": ("table", "furnace", "pick2"), "collect_diamond": ("pick3",),
    "make_diamond_pickaxe": ("table", "pick3"), "make_diamond_sword": ("table", "pick3"),
    "collect_sapphire": ("pick4",), "collect_ruby": ("pick4",),
}
"""The capabilities (pickaxe level, a table or furnace on the floor) an achievement needs; materials aside."""
_CAP_PROVIDER = {v: k for k, v in PROVIDES.items()}
_COST = {"make_wood_pickaxe": "MAKE_WOOD_PICKAXE", "make_stone_pickaxe": "MAKE_STONE_PICKAXE",
         "make_iron_pickaxe": "MAKE_IRON_PICKAXE", "make_wood_sword": "MAKE_WOOD_SWORD",
         "make_stone_sword": "MAKE_STONE_SWORD", "make_iron_sword": "MAKE_IRON_SWORD",
         "make_diamond_pickaxe": "MAKE_DIAMOND_PICKAXE", "make_diamond_sword": "MAKE_DIAMOND_SWORD",
         "make_arrow": "MAKE_ARROW", "make_torch": "MAKE_TORCH", "make_iron_armour": "MAKE_IRON_ARMOR",
         "place_table": "PLACE_TABLE", "place_furnace": "PLACE_FURNACE", "place_stone": "PLACE_STONE"}
_MATERIAL_FEATURE = {"wood": "tree", "stone": "stone", "coal": "coal", "iron": "iron", "diamond": "diamond"}
_COLLECT_FEATURE = {"collect_wood": "tree", "collect_stone": "stone", "collect_coal": "coal", "collect_iron": "iron",
                    "collect_diamond": "diamond", "collect_sapphire": "sapphire", "collect_ruby": "ruby",
                    **{name: "ladder down" for name in ("enter_dungeon", "enter_gnomish_mines", "enter_sewers", "enter_vault",
                                                        "enter_troll_mines", "enter_fire_realm", "enter_ice_realm", "enter_graveyard")}}
KNOWN_FEATURES = ("tree", "water", "stone", "coal", "iron", "diamond", "sapphire", "ruby", "table", "furnace",
                  "ladder down", "ladder up", "chest", "fountain", "enchantment table", "lava")
"""What the known places list, in this order after the needed ones."""


def capabilities(game: Any, explored: np.ndarray) -> set[str]:
    """pick1..pick4 from the inventory's pickaxe level; table / furnace if one stands on a seen cell of this floor."""
    items = game.snapshot()["items"]
    out = {f"pick{k}" for k in range(1, int(items["pickaxe"]) + 1)}
    for kind in ("table", "furnace"):
        if (_feature_mask(game, game.floor, kind) & explored[game.floor]).any():
            out.add(kind)
    return out


def _cost(name: str) -> dict[str, int]:
    action = _COST.get(name)
    if action in RECIPES:
        return RECIPES[action][0]
    return PLACEMENTS.get(action, {}) if action else {}


def requirements(game: Any, explored: np.ndarray, targets: list[str]) -> tuple[list[str], set[str], set[str]]:
    """What reaching `targets` takes from here: the targets with, recursively, the providers of the
    capabilities they lack (prerequisites first), the materials still missing for all of them
    (costs summed: 2 wood for the table + 1 for the pickaxe = 3) and the features to find them."""
    caps = capabilities(game, explored)
    items = game.snapshot()["items"]
    achs: list[str] = []

    def add(name: str, depth: int = 0) -> None:
        if name in achs or depth > 6:
            return
        for cap in REQUIRES.get(name, ()):
            if cap not in caps and cap in _CAP_PROVIDER:
                add(_CAP_PROVIDER[cap], depth + 1)
        achs.append(name)  # prerequisites first

    for t in targets:
        add(t)
    need: dict[str, int] = {}
    for a in achs:
        for k, n in _cost(a).items():
            need[k] = need.get(k, 0) + n
    mats = {k for k, n in need.items() if items.get(k, 0) < n}
    feats = {_MATERIAL_FEATURE[m] for m in mats if m in _MATERIAL_FEATURE} | {_COLLECT_FEATURE[a] for a in achs if a in _COLLECT_FEATURE}
    return achs, mats, feats


def requirement_units(game: Any, explored: np.ndarray, target: str) -> int:
    """What still separates the player from `target`, in countable pieces: the achievements of its
    requirement chain not done yet (the target itself included, plus the providers of capabilities it
    lacks: a pickaxe level, a table or furnace on this floor) and the material units still missing for
    them (costs summed, as `requirements`). adherence_mode = "target" scores a segment by how many it removed."""
    achs, _, _ = requirements(game, explored, [target])
    items = game.snapshot()["items"]
    need: dict[str, int] = {}
    for a in achs:
        for k, n in _cost(a).items():
            need[k] = need.get(k, 0) + n
    return len(achs) + sum(max(0, n - int(items.get(k, 0))) for k, n in need.items())


def critical_path(game: Any, explored: np.ndarray, steps: int = 1) -> tuple[list[str], set[str], set[str]]:
    """The next `steps` unmet LADDER steps (a pickaxe lost at a death counts as unmet) with, recursively,
    the providers of the capabilities they lack: (achievements, materials still missing, features to find).
    With `game.goal_lanes`: the same for the open goals, whatever `steps`."""
    if game.goal_lanes:
        return requirements(game, explored, open_goals(game, explored))
    caps, have = capabilities(game, explored), set(game.achievements)
    heads = []
    for name, _ in LADDER:
        lost = name in PROVIDES and PROVIDES[name].startswith("pick") and PROVIDES[name] not in caps
        if name not in have or lost:
            heads.append(name)
            if len(heads) == steps:
                break
    return requirements(game, explored, heads)


# The value of what the player holds, in Craftax achievement points (the reward the achievements that
# gave them are worth, 1 each up to iron and 3 for diamond): the beam's `state` term. Progress alone
# cannot tell a lineage that kept its stone pickaxe from one that died and holds nothing, and in the
# judged beam of 2026-11-04 held tools predicted the children's progress (0.79 pairwise) where the
# judge did not (0.55).
_PICKAXE_POINTS = (0.0, 1.0, 2.0, 3.0, 6.0)  # none, wood, stone, iron, diamond: cumulative achievement reward
_SWORD_POINTS = (0.0, 1.0, 2.0, 3.0, 6.0)
_STATION_POINTS = {"table": 1.0, "furnace": 1.0}


def state_value(game: Any, explored: np.ndarray, any_floor: bool = False) -> tuple[float, dict[str, float]]:
    """(points, parts): the pickaxe and sword held, and a table / furnace standing on a seen cell of
    this floor (`capabilities`), or of any floor with `any_floor`: a descent then keeps the stations' points."""
    items = game.snapshot()["items"]
    caps = capabilities(game, explored)
    if any_floor:
        caps = caps | {k for k in _STATION_POINTS if any((_feature_mask(game, f, k) & explored[f]).any() for f in range(len(explored)))}
    parts = {
        "pickaxe": _PICKAXE_POINTS[min(int(items.get("pickaxe", 0)), len(_PICKAXE_POINTS) - 1)],
        "sword": _SWORD_POINTS[min(int(items.get("sword", 0)), len(_SWORD_POINTS) - 1)],
        **{k: v for k, v in _STATION_POINTS.items() if k in caps},
    }
    return float(sum(parts.values())), parts


def explored_below(explored: np.ndarray, floor: int) -> int:
    """The cells seen lit on floors 1 to `floor` (the one the game stands on): a descent keeps the floors above,
    a death (respawn on the Overworld) counts none, as standing_depth."""
    return int(np.asarray(explored)[1:floor + 1].sum())


def vitals_deficit(game: Any) -> float:
    """How drained a saved game is, 0 to 1, from the condition grade of the state it holds (trajectory.condition_grade:
    3 = health >= 7 and food, drink, energy >= 3; 0 = health <= 2 with one of them at 0): (3 - grade) / 3."""
    from craftax_env.trajectory import CONDITION_VITALS, condition_grade  # trajectory imports the judges; keep world light

    v = game.snapshot()["vitals"]
    return (3 - condition_grade(int(v["health"]), {k: int(v[k]) for k in CONDITION_VITALS}, 0)) / 3.0


def search_value(game: Any, explored: np.ndarray, achievement_score: float, any_floor: bool = False,
                 depth_weight: float = 0.0, explore_weight: float = 0.0, vitals_weight: float = 0.0) -> float:
    """What a tree search ranks saved games by (the sampler's `value_key`): the lineage's achievement
    points, plus `state_value` (tools and stations: a death under drop_all loses them), plus under one
    point for how close the next ladder step is (1 / (1 + requirement_units); the closest open goal with
    `game.goal_lanes`) and a health tie-break; plus `depth_weight` x `standing_depth` (the floor the game
    is on now: a branch that died down there and respawned on floor 0 keeps no depth points); plus
    `explore_weight` x the cells seen lit on floors 1 to the current one, per 100 (`explored_below`); minus
    `vitals_weight` x `vitals_deficit` (a drained game ranks below a healthy one; a healthy game loses nothing,
    so a world's best value never rises by health alone)."""
    points, _ = state_value(game, explored, any_floor)
    heads = open_goals(game, explored) if game.goal_lanes else critical_path(game, explored, 1)[0][-1:]
    near = max(1.0 / (1 + requirement_units(game, explored, h)) for h in heads) if heads else 1.0
    return (float(achievement_score) + points + 0.9 * near + 0.01 * max(0, int(game.health))
            + depth_weight * standing_depth(game) + explore_weight * explored_below(explored, game.floor) / 100
            - (vitals_weight * vitals_deficit(game) if vitals_weight else 0.0))


_COMPASS = {(-1, 0): "north", (1, 0): "south", (0, 1): "east", (0, -1): "west",
            (-1, 1): "north-east", (-1, -1): "north-west", (1, 1): "south-east", (1, -1): "south-west"}


def direction(dr: int, dc: int) -> str:
    """A compass word for an offset (row grows south, col grows east); diagonal when neither axis dominates 2:1."""
    if dr == dc == 0:
        return "here"
    sr = int(np.sign(dr)) if abs(dr) * 2 >= abs(dc) else 0
    sc = int(np.sign(dc)) if abs(dc) * 2 >= abs(dr) else 0
    return _COMPASS[(sr, sc)]


OTHER_FLOOR_FEATURES = ("ladder up", "ladder down", "table", "furnace", "fountain", "enchantment table")
"""What KNOWN PLACES lists for the other floors seen (with the features needed next)."""


def other_floors(game: Any, explored: np.ndarray, needed: set[str] | frozenset = frozenset()) -> list[str]:
    """One line per OTHER floor the player has seen: its ladders, stations and the features needed next,
    one seen cell each (the one nearest that floor's up-ladder, where a descent arrives)."""
    from craftax_env.glyph import FLOOR_NAMES

    out = []
    for f in range(explored.shape[0]):
        if f == game.floor or not explored[f].any():
            continue
        up = np.argwhere(_feature_mask(game, f, "ladder up") & explored[f])
        ref = up[0] if len(up) else np.array([24, 24])
        parts = []
        for feature in [x for x in KNOWN_FEATURES if x in OTHER_FLOOR_FEATURES or x in needed]:
            cells = np.argwhere(_feature_mask(game, f, feature) & explored[f])
            if len(cells):
                r, c = (int(v) for v in cells[np.argmin(np.abs(cells - ref).max(axis=1))])
                parts.append(f"{feature} {place(f, (r, c))}" + (f" <- {'needed for an open goal' if game.goal_lanes else 'needed next'}" if feature in needed else ""))
        name = FLOOR_NAMES[f] if f < len(FLOOR_NAMES) else str(f)
        out.append(f"- F{f} ({name}): " + ("; ".join(parts) or "no ladder or station seen"))
    return out


def known_places(game: Any, explored: np.ndarray, per_feature: int = 2) -> str:
    """The code-written MAP: for each feature, the nearest SEEN cells on the current floor (place, distance,
    direction, whether it is in the 9x11 view); the features the next tech steps need come first, marked."""
    floor = game.floor
    pr, pc = (int(v) for v in game.position)
    r0, c0 = pr - VIEW_CENTER[0], pc - VIEW_CENTER[1]
    _, _, needed = critical_path(game, explored, steps=2)
    if game.snapshot()["vitals"]["drink"] <= 4:
        needed.add("water")
    order = [f for f in KNOWN_FEATURES if f in needed] + [f for f in KNOWN_FEATURES if f not in needed]
    mark = "needed for an open goal" if game.goal_lanes else "needed next"
    lines, unseen = [], []
    for feature in order:
        cells = np.argwhere(_feature_mask(game, floor, feature) & explored[floor])
        if not len(cells):
            if feature in needed:
                unseen.append(feature)
            continue
        d = np.maximum(np.abs(cells[:, 0] - pr), np.abs(cells[:, 1] - pc))
        picks = []
        for i in np.argsort(d, kind="stable"):
            r, c = (int(v) for v in cells[i])
            if any(max(abs(r - a), abs(c - b)) <= 2 for a, b in picks):  # one entry per patch
                continue
            picks.append((r, c))
            if len(picks) == per_feature:
                break
        parts = []
        for r, c in picks:
            dist = max(abs(r - pr), abs(c - pc))
            where = "in your view" if r0 <= r < r0 + VIEW_ROWS and c0 <= c < c0 + VIEW_COLS else direction(r - pr, c - pc)
            parts.append(f"{place(floor, (r, c))} {dist} tiles {where}" if where != "in your view" else f"{place(floor, (r, c))} in your view")
        lines.append(f"- {feature}: " + "; ".join(parts) + (f"   <- {mark}" if feature in needed else ""))
    head = (f"KNOWN PLACES on F{floor} (written by the game from every cell you have seen on this floor; "
            f"you are at {place(floor, (pr, pc))}; rows grow south, cols grow east)")
    tail = [f"- {mark} but never seen on this floor: {', '.join(unseen)} (search unexplored ground)"] if unseen else []
    dark = unlit_line(game) if game.dark_info else None
    if dark:
        tail.append(f"- {dark}")
    others = other_floors(game, explored, needed)
    if others:
        tail += ["Other floors you have seen (written by the game):", *others]
    goals = [*goal_lines(game, explored), ""] if game.goal_lanes else []
    return "\n".join([*goals, head, *(lines or ["- nothing notable seen yet"]), *tail])
