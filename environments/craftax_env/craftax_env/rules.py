"""CONFIRMED RULES: the mechanics a lineage has confirmed, written by the game (`env.code_rules`).

The split of the tree's carried text: code writes facts, the model writes what code cannot. KNOWN
PLACES took the positions; this takes the recipes and mining rules, so the model's memory holds
LESSONS only and a wrong recipe never reaches a child. A line is written only from what the player
did or was told in this game (never from the rule tables ahead of time):

- a craft or placement that worked: its cost and stations (what the action just used);
- a craft or placement that failed: what the action feedback said was missing ("needs at least",
  the union over the failures; only with action feedback, else the game said nothing);
- a DO that collected something: what the block gave, and the pickaxe held;
- a DO on a block the pickaxe was too weak for: the pickaxe the feedback named.

The state is plain JSON, saved with the game, so every child inherits its parent's rules.
"""

from __future__ import annotations

from typing import Any

from craftax_env import glyph

HEADER = "CONFIRMED RULES (written by the game from what you did and were told in this game; not the full rules)"
EMPTY = "(nothing confirmed yet)"
MINING_LEVEL = glyph.MINE_LEVEL
"""The pickaxe level a block needs, as glyph.feedback tells it."""
PICKAXE = {0: "no pickaxe", 1: "a wood pickaxe", 2: "a stone pickaxe", 3: "an iron pickaxe", 4: "a diamond pickaxe"}


def _amount(costs: dict[str, int]) -> str:
    return ", ".join(f"{n} {k}" for k, n in costs.items())


def _stations(stations: tuple[str, ...]) -> str:
    if not stations:
        return ""
    names = " and ".join(f"a {s}" for s in stations)
    return f", with {names} within one step"


class ConfirmedRules:
    def __init__(self, saved: dict[str, Any] | None = None) -> None:
        saved = saved or {}
        self.done: dict[str, int] = dict(saved.get("done") or {})  # build action -> game turn it first worked
        self.needs: dict[str, list[str]] = {k: list(v) for k, v in (saved.get("needs") or {}).items()}  # what failures named
        self.gives: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (saved.get("gives") or {}).items()}  # block -> items, pickaxe
        self.blocked: dict[str, int] = dict(saved.get("blocked") or {})  # block -> the pickaxe level the game named
        self.lit: int = int(saved.get("lit") or 0)  # env.dark_info: the most unlit cells one placed torch lit

    def dump(self) -> dict[str, Any]:
        return {"done": dict(self.done), "needs": {k: list(v) for k, v in self.needs.items()},
                "gives": {k: dict(v) for k, v in self.gives.items()}, "blocked": dict(self.blocked),
                **({"lit": self.lit} if self.lit else {})}

    def observe(self, name: str, before: dict, after: dict, turn: int, told: bool = True, dark: bool = False) -> bool:
        """Record what action `name` showed, from the snapshots around it (glyph.CraftaxGame.snapshot).
        `told`: the player was shown the reason of a failure (action feedback). `dark`: env.dark_info,
        a torch that lit cells is recorded. True when a line changed."""
        had, has = before["items"], after["items"]
        lit = before.get("unlit", 0) - after.get("unlit", 0)
        more_lit = dark and name == "PLACE_TORCH" and had["torches"] > has["torches"] and lit > self.lit
        if more_lit:
            self.lit = int(lit)
        if name in glyph.RECIPES or name in glyph.PLACEMENTS:
            costs = glyph.RECIPES[name][0] if name in glyph.RECIPES else glyph.PLACEMENTS[name]
            stations = glyph.RECIPES[name][1] if name in glyph.RECIPES else ()
            if all(had[k] - has[k] == n for k, n in costs.items()):
                if name in self.done:
                    return bool(more_lit)
                self.done[name] = int(turn)
                self.needs.pop(name, None)
                return True
            if not told or name in self.done:
                return False
            upgrade = glyph.RECIPES[name][2] if name in glyph.RECIPES else None
            if upgrade is not None and had.get(upgrade[0], 0) >= upgrade[1]:
                return False  # refused as an equal or better tool: nothing was missing
            missing = [f"{n} {k}" for k, n in costs.items() if had[k] < n]
            missing += [f"a {s} within one step" for s in stations if not before[f"near_{s}"]]
            known = self.needs.setdefault(name, [])
            new = [m for m in missing if m not in known]
            known += new
            if not known:
                del self.needs[name]
            return bool(new)
        if name != "DO" or before["mob_ahead"]:
            return False
        block = before["ahead"]
        gained = sorted(k for k in has if has[k] > had[k])
        pickaxe = int(had["pickaxe"])
        if gained:
            old = self.gives.get(block)
            # the weakest pickaxe it was collected with: the most a line can say about what it needs
            new = {"items": sorted(set(gained) | set((old or {}).get("items", []))),
                   "pickaxe": min(pickaxe, old["pickaxe"]) if old else pickaxe}
            self.blocked.pop(block, None)
            if new == old:
                return False
            self.gives[block] = new
            return True
        need = MINING_LEVEL.get(block)
        if told and need is not None and pickaxe < need and block not in self.gives and self.blocked.get(block) != need:
            self.blocked[block] = need
            return True
        return False

    def lines(self) -> list[str]:
        out = []
        for name in (*glyph.PLACEMENTS, *glyph.RECIPES):
            costs = glyph.RECIPES[name][0] if name in glyph.RECIPES else glyph.PLACEMENTS[name]
            stations = glyph.RECIPES[name][1] if name in glyph.RECIPES else ()
            if name in self.done:
                tail = f"; {glyph.PLACE_CELLS[name]}" if name in glyph.PLACEMENTS else _stations(stations)
                lit = f" It lit up to {self.lit} cells around it that had no light." if name == "PLACE_TORCH" and self.lit else ""
                out.append(f"- {name}: worked at turn {self.done[name]}. Uses {_amount(costs)}{tail}.{lit}")
            elif name in self.needs:
                out.append(f"- {name}: has not worked yet. The game said it needs at least: {', '.join(self.needs[name])}.")
        for block, got in self.gives.items():
            tool = f" (collected with {PICKAXE.get(got['pickaxe'], 'a pickaxe')})" if block in MINING_LEVEL else ""
            chance = {"grass": " (only sometimes: about 1 DO in 10)", "chest": " (random loot, once per chest)"}.get(block, "")
            out.append(f"- DO on {block}: gives {', '.join(got['items'])}{tool}{chance}.")
        for block, need in self.blocked.items():
            out.append(f"- DO on {block}: nothing collected yet. The game said it needs {PICKAXE[need]}.")
        return out

    def text(self) -> str:
        return "\n".join([HEADER, *(self.lines() or [EMPTY])])


__all__ = ["ConfirmedRules", "HEADER"]
