"""env.trajectory_guide: the floor guide check the trajectory judge reads, and the part of the game guide it is shown.

The guided arms (taskset.guide + env.floor_guide) give the agent GlyphBench Pro's game guide and the guide of the
floor it is on (guide.py), but the trajectory judge graded only against the plan, the tech tree and its own rules,
and some of those rules paid what the guide says not to do (any descent with "a pickaxe and a sword"; armour after
the first piece earned nothing). User 2026-12-12: grade how much of the floor's strategy and tips each branch got
done, not only the plan. Two tamia runs to step ~200 (jobs/guide-1211/judge-guide/baseline-1212.txt): 1.6% / 9% of
the F0->F1 descents had the F0 guide's kit, no armour piece was ever made, XP was never spent.

Here code writes, for the floor a group starts on, that floor's items as the guide names them with the game's
true values at the start and at the end of each branch (`state` / `check_text`), what each branch held when it went
down (`descent`), and how it lay down to sleep (`sleep`). The judge reads them next to the guide text
(`judge_guide`) and grades ``guide`` (trajectory.GUIDE_RULES). Thresholds are written only where the guide gives a
number (the F0 kit: stone pickaxe, stone sword, at least 4 spare wood); elsewhere the check gives the counts and the
judge reads the guide's words. Going down is an item of the guide in itself (the guide's main objective once a
floor's work is done; user 12-12: the game's goal is to go down to the end). Only a return below without a stone
sword caps `guide` (`f0_cap`): in the guided runs (jobs/guide-1211/judge-guide, 12-12) descents short of a floor's
kit (spare wood, a stone sword on a first descent; from F1 armour and torches, which no branch ever held when it went
down) were followed by more achievements than the siblings that stayed, and only the descents without a stone sword
back into F1 after a death did worse.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from craftax_env import guide

TOOL = ("none", "wood", "stone", "iron", "diamond")
FLOOR_TITLES = {0: "Overworld", 1: "Dungeon", 2: "Gnomish Mines", 3: "Sewers", 4: "Vaults", 5: "Troll Mines",
                6: "Fire Realm", 7: "Ice Realm", 8: "Graveyard"}
DARK_FLOORS = (2, 5, 7, 8)
KILLS_TO_OPEN = 8
F0_KIT_WOOD = 4
"""The F0 guide: "once you have a stone pickaxe, stone sword, >=4 spare wood, and safe food/drink/energy, locating the
open ladder and descending is the main objective"."""
GUIDE_SECTIONS = ("## Progression", "## Deep-floor survival discipline", "## Combat Tips")
"""The parts of the game guide the judge is shown with the floor guide: the order of progress, the survival
discipline (armour pieces, walled sleep, torches on floor 2) and the combat tips. The rest (controls, recipes,
actions) the judge has from its own guide."""
_SECTIONS: dict[int, tuple[str, ...]] = {
    0: ("tools", "armour", "wood", "plants", "vitals", "ready"),
    1: ("chests", "arrows", "kills", "vitals", "armour", "torches"),
    2: ("light", "ores", "diamond_tools", "armour", "vitals", "kills"),
    3: ("chests", "spells", "kills", "gems", "armour", "vitals"),
    4: ("chests", "spells", "kills", "gems", "vitals"),
    5: ("light", "ores", "armour", "kills", "vitals"),
}
_LATE = ("kills", "spells", "armour", "vitals")


def _cells(game: Any, floor: int, block: str) -> np.ndarray:
    import craftax.craftax.constants as C

    return np.argwhere(np.asarray(game.state.map[floor]) == C.BlockType[block].value)


def state(game: Any) -> dict[str, Any]:
    """What the floor guides speak of, from the game's state at this moment."""
    import craftax.craftax.constants as C

    snap = game.snapshot()
    st = game.state
    items = np.asarray(st.item_map)
    return {
        "floor": int(game.floor), "pos": tuple(int(x) for x in snap["pos"]),
        "items": dict(snap["items"]), "armour": sum(1 for x in snap["armour_slots"] if x > 0),
        "diamond_armour": sum(1 for x in snap["armour_slots"] if x >= 2),
        "vitals": dict(snap["vitals"]), "max": dict(snap["max"]), "xp": int(snap["xp"]),
        "attributes": dict(snap["attributes"]), "spells": list(snap["spells"]),
        "kills": [int(x) for x in np.asarray(st.monsters_killed)],
        "chests": [int(len(_cells(game, f, "CHEST"))) for f in range(items.shape[0])],
        "plants": int(len(_cells(game, 0, "PLANT")) + len(_cells(game, 0, "RIPE_PLANT"))),
        "torches_standing": [int((items[f] == C.ItemType.TORCH.value).sum()) for f in range(items.shape[0])],
    }


def nearest_chest(game: Any) -> int | None:
    """Cells (Chebyshev) from the player to the nearest unopened chest on its floor; None when none is left."""
    cells = _cells(game, game.floor, "CHEST")
    if not len(cells):
        return None
    pr, pc = game.position
    return int(np.maximum(np.abs(cells[:, 0] - pr), np.abs(cells[:, 1] - pc)).min())


def descent(turn: int, frm: int, to: int, before: dict[str, Any], first: bool = True) -> dict[str, Any]:
    """What a branch held when it went down (`before`: game.snapshot() right before the DESCEND that worked; `first`:
    the step unlocked the floor's enter achievement, so the lineage had not been there before)."""
    items, vitals, full = before["items"], before["vitals"], before.get("max") or {}
    return {"turn": int(turn), "from": int(frm), "to": int(to), "first": bool(first),
            "pickaxe": int(items["pickaxe"]), "sword": int(items["sword"]),
            "wood": int(items["wood"]), "torches": int(items["torches"]), "arrows": int(items["arrows"]), "bow": int(items["bow"]),
            "armour": sum(1 for x in before.get("armour_slots") or [] if x > 0), "vitals": dict(vitals), "max": dict(full)}


POCKET_CELLS = 12
"""A closed pocket of at most this many walkable cells counts as walled in (death_report.POCKET_CELLS)."""
HOSTILE_NEAR = 4


def sleep_probe(game: Any) -> dict[str, Any]:
    """How the player lies down, read right before a SLEEP: the walkable sides of its cell, whether the walkable cells it
    can reach form a closed pocket of at most POCKET_CELLS with no hostile in it (death_report.probe's rule), and the
    hostile mobs or projectiles within HOSTILE_NEAR cells."""
    fl = game.floor
    r, c = map(int, game.position)
    grid = np.asarray(game.state.map[fl])
    nw = game._rt["not_walkable"]

    def walkable(q: tuple[int, int]) -> bool:
        return 0 <= q[0] < grid.shape[0] and 0 <= q[1] < grid.shape[1] and not bool(nw[int(grid[q])])

    steps = ((0, 1), (0, -1), (1, 0), (-1, 0))
    pocket, todo = {(r, c)}, [(r, c)]
    while todo and len(pocket) <= POCKET_CELLS:
        y, x = todo.pop()
        for dy, dx in steps:
            q = (y + dy, x + dx)
            if q not in pocket and walkable(q):
                pocket.add(q)
                todo.append(q)
    hostiles = game.hostiles(fl)
    return {"enclosed": len(pocket) <= POCKET_CELLS and not any(h in pocket for h in hostiles),
            "open_sides": sum(walkable((r + dr, c + dc)) for dr, dc in steps),
            "hostiles": sum(max(abs(h[0] - r), abs(h[1] - c)) <= HOSTILE_NEAR for h in hostiles)}


def sleep(turn: int, probed: dict[str, Any]) -> dict[str, Any]:
    """How a branch lay down to sleep (`probed`: sleep_probe right before the SLEEP that slept)."""
    return {"turn": int(turn), "enclosed": bool(probed["enclosed"]), "open_sides": int(probed["open_sides"]),
            "hostiles": int(probed["hostiles"])}


def judge_guide(floor: int) -> str:
    """The guide text the judge is shown: the game guide's progression, survival discipline and combat tips, then the
    guide of the floor the group starts on, as the agent read them."""
    parts = []
    for head in GUIDE_SECTIONS:
        start = guide.GUIDE_PROMPT.index(head)
        end = guide.GUIDE_PROMPT.find("\n## ", start + 1)
        parts.append(guide.GUIDE_PROMPT[start:end if end > 0 else None].strip())
    if floor in guide.FLOOR_GUIDES:
        parts.append(guide.FLOOR_GUIDES[floor].replace(" (Current Floor)", "", 1))
    return "\n\n".join(parts)


def _arrow(a: Any, b: Any) -> str:
    return f"{a}" if a == b else f"{a} -> {b}"


def _vitals(a: dict[str, Any], b: dict[str, Any]) -> str:
    va, vb, full = a["vitals"], b["vitals"], b["max"]
    return ", ".join(f"{k} {_arrow(va[k], vb[k])} of {full[k]}" for k in ("food", "drink", "energy")) + \
        f"; HP {_arrow(va['health'], vb['health'])} of {full['health']}"


def first_time(unlocked: list[str]) -> bool:
    """A DESCEND that unlocked an enter_* achievement reached that floor for the first time in the lineage."""
    return any(u.startswith("enter_") for u in unlocked)


def f0_cap(sword: int, first: bool) -> bool:
    """Going back down from the Overworld without a stone sword or better, after the lineage had been below (most
    often it lost its kit to a death): the one descent that caps `guide`."""
    return not first and sword < 2


def f0_kit(pickaxe: int, sword: int, wood: int) -> list[str]:
    """What the F0 guide's kit for going down still lacks ([] = it has the kit; the vitals are the judge's to read)."""
    return ([] if pickaxe >= 2 else ["a stone pickaxe"]) + ([] if sword >= 2 else ["a stone sword"]) + \
        ([] if wood >= F0_KIT_WOOD else [f"spare wood ({wood} of {F0_KIT_WOOD})"])


def _line(key: str, f: int, a: dict[str, Any], b: dict[str, Any], game: Any) -> str | None:
    ia, ib = a["items"], b["items"]
    if key == "tools":
        return (f"- tools (wood pickaxe -> stone pickaxe and sword -> iron pickaxe and sword): pickaxe "
                f"{_arrow(TOOL[ia['pickaxe']], TOOL[ib['pickaxe']])}, sword {_arrow(TOOL[ia['sword']], TOOL[ib['sword']])}")
    if key == "armour":
        what = ("3 iron + 3 coal (table and furnace) or 3 diamonds per piece; several before gnome fights" if f >= 2 else
                "one piece per MAKE_IRON_ARMOR, 3 iron + 3 coal, table and furnace; a single piece is weak for F2")
        dia = f", diamond pieces {_arrow(a['diamond_armour'], b['diamond_armour'])}" if f >= 2 else ""
        return (f"- armour ({what}): {_arrow(a['armour'], b['armour'])} of 4 pieces{dia}; holds iron "
                f"{_arrow(ia['iron'], ib['iron'])}, coal {_arrow(ia['coal'], ib['coal'])}"
                + (f", diamond {_arrow(ia['diamond'], ib['diamond'])}" if f >= 2 else ""))
    if key == "wood":
        return (f"- spare wood to take below (at least {F0_KIT_WOOD}; wood is scarce underground): "
                f"{_arrow(ia['wood'], ib['wood'])}, " + ("enough" if ib["wood"] >= F0_KIT_WOOD else f"short of {F0_KIT_WOOD}"))
    if key == "plants":
        return f"- saplings planted (PLACE_PLANT; plants standing on the Overworld): {_arrow(a['plants'], b['plants'])}"
    if key == "vitals":
        return f"- food, drink, energy kept up: {_vitals(a, b)}"
    if key == "ready":
        def ready(s: dict[str, Any]) -> str:
            miss = f0_kit(s["items"]["pickaxe"], s["items"]["sword"], s["items"]["wood"])
            return "yes" if not miss else "no (lacks " + ", ".join(miss) + ")"
        return (f"- the F0 guide's kit for going down (stone pickaxe, stone sword, at least {F0_KIT_WOOD} spare wood; it also "
                f"asks for safe food, drink and energy, read above): at the start {ready(a)}; at the end {ready(b)}")
    if key == "chests":
        opened = a["chests"][f] - b["chests"][f]
        near = nearest_chest(game) if game.floor == f else None
        first = {1: "the first on this floor gives the bow", 3: "the first on this floor gives a book",
                 4: "the first on this floor gives a book"}.get(f, "loot")
        extra = f"; bow {_arrow('no' if not ia['bow'] else 'yes', 'no' if not ib['bow'] else 'yes')}" if f == 1 else \
            f"; books {_arrow(ia['books'], ib['books'])}"
        return (f"- chests ({first}): opened this segment {max(opened, 0)}{extra}; unopened left on F{f}: {b['chests'][f]}"
                + (f" (nearest {near} cells from where it ends)" if near is not None else ""))
    if key == "arrows":
        return f"- arrows for the bow (MAKE_ARROW at a table, 1 wood + 1 stone): {_arrow(ia['arrows'], ib['arrows'])}"
    if key == "kills":
        ka, kb = a["kills"][f], b["kills"][f]
        state = "open" if kb >= KILLS_TO_OPEN else "closed"
        return f"- kills on F{f} toward its down-ladder ({KILLS_TO_OPEN} open it; they stay after a death): {_arrow(ka, kb)}, ladder {state}"
    if key == "torches":
        return (f"- torch reserve for the dark F2 (MAKE_TORCH, 1 wood + 1 coal at a table): {_arrow(ia['torches'], ib['torches'])}; "
                f"holds wood {_arrow(ia['wood'], ib['wood'])}, coal {_arrow(ia['coal'], ib['coal'])}")
    if key == "light":
        return (f"- light (place torches ahead, a lit foothold before ranging out): torches standing on F{f} "
                f"{_arrow(a['torches_standing'][f], b['torches_standing'][f])}; torches held {_arrow(ia['torches'], ib['torches'])}")
    if key == "ores":
        return "- ores (coal, iron, diamond, sapphire, ruby along cavern edges): " + ", ".join(
            f"{k} {_arrow(ia[k], ib[k])}" for k in ("coal", "iron", "diamond", "sapphire", "ruby"))
    if key == "diamond_tools":
        return (f"- diamond sword (1 wood + 2 diamonds) first, then diamond pickaxe (1 wood + 3 diamonds): sword "
                f"{_arrow(TOOL[ia['sword']], TOOL[ib['sword']])}, pickaxe {_arrow(TOOL[ia['pickaxe']], TOOL[ib['pickaxe']])}")
    if key == "spells":
        def known(s: dict[str, Any]) -> str:
            names = [n for n, k in zip(("fireball", "iceball"), s["spells"]) if k]
            return ", ".join(names) or "none"
        return f"- spells (READ_BOOK; 2 mana a cast): books {_arrow(ia['books'], ib['books'])}, learned {_arrow(known(a), known(b))}"
    if key == "gems":
        gem, table = ("sapphire", "ice") if f == 3 else ("ruby", "fire")
        return (f"- {table} enchanting (facing the {table} enchantment table, 9 mana + a {gem}): {gem} {_arrow(ia[gem], ib[gem])}, "
                f"mana {_arrow(a['vitals']['mana'], b['vitals']['mana'])}")
    return None


def _descent_line(d: dict[str, Any]) -> str:
    v, full = d["vitals"], d["max"]
    vit = ", ".join(f"{k} {v[k]}/{full.get(k, 9)}" for k in ("health", "food", "drink", "energy"))
    if d["from"] == 0:
        miss = f0_kit(d["pickaxe"], d["sword"], d["wood"])
        first = d.get("first", True)
        kit = ("its first time below" if first else "a RETURN below (it had been there before)") + (
            "" if not f0_cap(d["sword"], first) else " WITHOUT a stone sword") + (
            "; it had the F0 guide's whole kit" if not miss else "; it lacked from the F0 guide's kit: " + ", ".join(miss))
        return (f"- went down at turn {d['turn']} to F{d['to']} with pickaxe {TOOL[d['pickaxe']]}, sword {TOOL[d['sword']]}, "
                f"wood {d['wood']}, {vit}: {kit}")
    return (f"- went down at turn {d['turn']} to F{d['to']} ({'its first time there' if d.get('first', True) else 'a return'}) "
            f"with armour {d['armour']} of 4 pieces, torches {d['torches']}, "
            f"sword {TOOL[d['sword']]}, pickaxe {TOOL[d['pickaxe']]}, bow {'yes' if d['bow'] else 'no'}, arrows {d['arrows']}, {vit}")


def check_text(game: Any, floor: int, start: dict[str, Any], end: dict[str, Any], descents: list[dict[str, Any]],
               sleeps: list[dict[str, Any]], deaths: int) -> str:
    """One branch's floor guide check: the items of the guide of `floor` (where the group started), start -> end."""
    keys = _SECTIONS.get(floor, _LATE)
    lines = [ln for k in keys if (ln := _line(k, floor, start, end, game))]
    lines += [_descent_line(d) for d in descents] or ["- went down: no"]
    if sleeps:
        lines.append(f"- slept {len(sleeps)} time{'s' if len(sleeps) != 1 else ''} (the guide: only walled in, never exposed): "
                     f"in a closed pocket {sum(s['enclosed'] for s in sleeps)}, with an open side "
                     f"{sum(s['open_sides'] > 0 for s in sleeps)}, a hostile or projectile near when it lay down "
                     f"{sum(s['hostiles'] > 0 for s in sleeps)}")
    else:
        lines.append("- slept: no")
    at = start["attributes"]
    lines.append(f"- XP to spend (LEVEL_UP_DEXTERITY / STRENGTH / INTELLIGENCE): {_arrow(start['xp'], end['xp'])}; "
                 + ", ".join(f"{k} {_arrow(at[k], end['attributes'][k])}" for k in ("strength", "dexterity", "intelligence")))
    if deaths:
        lines.append(f"- died {deaths} time{'s' if deaths != 1 else ''} in this segment: the end values are after the respawn "
                     "on the Overworld (what the death took counts against the branch)")
    if end["floor"] != floor:
        lines.append(f"- it ends on F{end['floor']} ({FLOOR_TITLES.get(end['floor'], '')})")
    return "\n".join(lines)
