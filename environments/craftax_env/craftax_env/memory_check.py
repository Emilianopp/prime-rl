"""Code checks of the player's memory (player.memory): what the model wrote in RULES and LESSONS
against the game's own tables, the way KNOWN PLACES replaced the model's positions.

Checked, conservatively (a line the parser does not understand is left alone):
- recipe claims: "<item> requires/needs/uses/recipe ... <materials, stations>" against
  glyph.RECIPES and glyph.PLACEMENTS: a material the recipe does not use, a count that differs,
  or a station it does not need makes the claim wrong; leaving something out does not.
- mining claims: "<level> pickaxe can/cannot mine <resource>", "<resource> needs a <level>
  pickaxe" against the pickaxe level each resource needs.
Counted, not judged: lines that hold a place (the game writes KNOWN PLACES) and repeated lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from craftax_env import glyph

_LEVEL = {"wood": 1, "wooden": 1, "stone": 2, "iron": 3, "diamond": 4}
MINING_LEVEL = {"stone": 1, "coal": 1, "iron": 2, "diamond": 3}
"""Craftax's mine_block: the pickaxe level a resource needs (wood 1, stone 2, iron 3)."""

_TOOL = r"(wood(?:en)?|stone|iron|diamond)[ _-]+(pickaxe|sword)"
_TARGETS: list[tuple[re.Pattern[str], Any]] = [
    (re.compile(rf"\b{_TOOL}s?\b", re.I), lambda m: f"MAKE_{'WOOD' if m.group(1).lower().startswith('wood') else m.group(1).upper()}_{m.group(2).upper()}"),
    (re.compile(r"\b(iron|diamond)[ _-]+armou?r\b", re.I), lambda m: f"MAKE_{m.group(1).upper()}_ARMOUR"),
    (re.compile(r"\barrows?\b", re.I), lambda m: "MAKE_ARROW"),
    (re.compile(r"\btorch(?:es)?\b", re.I), lambda m: "MAKE_TORCH"),
    (re.compile(r"\b(?:crafting[ _-]+)?table\b", re.I), lambda m: "PLACE_TABLE"),
    (re.compile(r"\bfurnace\b", re.I), lambda m: "PLACE_FURNACE"),
]
_TRIGGER = re.compile(
    r"\b(?:requires?|needs?|uses?|costs?|takes?|consumes?|recipe|"
    r"(?:is |are |was |were )?(?:crafted|made|built|placed) (?:at|with|using|from|by))\b(?!\s+to\b)", re.I)
_NOT_A_RECIPE = re.compile(r"\b(?:required|needed|necessary|used)\s+(?:to|for)\b", re.I)
_MATERIAL = re.compile(r"(?:\b(\d+)\s*x?\s*)?\b(wood|stone|coal|iron|diamond|sapling)s?\b(?!\s*(?:wall|block|cell|deposit))", re.I)
_STATION = re.compile(r"\b(table|furnace)\b", re.I)
_PLACE = re.compile(r"\bF\d+\s*\(\s*\d+\s*,\s*\d+\s*\)|\(\s*\d+\s*,\s*\d+\s*\)")
_PICKAXE = re.compile(r"\b(wood(?:en)?|stone|iron|diamond)[ _-]+pickaxe\b", re.I)
_BARE = re.compile(r"\b(?:bare hands?|no pickaxe|without (?:a |any )?pickaxe)\b", re.I)
_MINE = re.compile(r"\b(?:mine[ds]?|mining|mineable|collect(?:ed|s)?|break|dig)\b", re.I)
_NEGATED = re.compile(r"\b(?:cannot|can not|not|no|unable|fails?|failed|never|\w+n't)\b", re.I)
_NEEDS = re.compile(r"\b(?:requires?|required|needs?|needed|necessary|must have|only with)\b", re.I)
_RESOURCE = re.compile(r"\b(stone|coal|iron|diamond)s?\b(?![ _-]+(?:pickaxe|sword|armou?r))", re.I)


@dataclass
class Claim:
    text: str
    kind: str  # "recipe" | "mining"
    target: str
    ok: bool
    why: str = ""


@dataclass
class MemoryCheck:
    claims: list[Claim] = field(default_factory=list)
    lines: int = 0
    place_lines: int = 0
    repeated_lines: int = 0

    @property
    def ok(self) -> int:
        return sum(c.ok for c in self.claims)

    @property
    def wrong(self) -> int:
        return sum(not c.ok for c in self.claims)

    @property
    def score(self) -> float:
        """(right - wrong) / checked claims, in [-1, 1]; 0 when nothing could be checked."""
        return (self.ok - self.wrong) / len(self.claims) if self.claims else 0.0

    def log(self) -> dict[str, Any]:
        return {"lines": self.lines, "ok": self.ok, "wrong": self.wrong, "score": self.score, "place_lines": self.place_lines,
                "repeated_lines": self.repeated_lines,
                "claims": [{"text": c.text[:160], "kind": c.kind, "target": c.target, "ok": c.ok, "why": c.why} for c in self.claims[:40]]}


def _norm(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip().lstrip("-*•0123456789.) ").lower())


def split_lines(text: str) -> list[str]:
    """One claim per line or sentence (a recipe list keeps its commas)."""
    out = []
    for line in (text or "").splitlines():
        for part in re.split(r"(?<=[.;!])\s+(?=[A-Z\-])", line):
            part = part.strip().lstrip("-*• ").strip()
            if len(part) >= 8:
                out.append(part)
    return out


def _first_target(text: str) -> tuple[int, int, str] | None:
    """(start, end, recipe name) of the first item the line names."""
    best = None
    for pattern, name in _TARGETS:
        m = pattern.search(text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), m.end(), name(m))
    return best


def check_recipe(line: str) -> Claim | None:
    text = re.sub(r"\b(MAKE|PLACE)_", lambda m: m.group(1) + " ", line.replace("_", " "), flags=re.I)
    target = _first_target(text)
    if target is None or _NOT_A_RECIPE.search(text):
        return None
    _, end, name = target
    trigger = _TRIGGER.search(text, end)
    if trigger is None or trigger.start() - end > 40:
        return None
    if name in glyph.RECIPES:
        costs, stations, _ = glyph.RECIPES[name]
    elif name in glyph.PLACEMENTS:
        costs, stations = glyph.PLACEMENTS[name], None  # a placement's surroundings are not checked
    else:
        return None
    rest = re.sub(_TOOL, " ", text[trigger.end():].split(";")[0], flags=re.I)  # a tool named as a prerequisite is not a material
    rest = re.sub(r"\([^)]*\)", " ", rest)  # "(confirmed at turn 78)"
    problems, seen = [], False
    for m in _MATERIAL.finditer(rest):
        material, count = m.group(2).lower(), m.group(1)
        seen = True
        if material not in costs:
            problems.append(f"no {material}")
        elif count is not None and int(count) != costs[material]:
            problems.append(f"{material} x{count}")
    if stations is not None:
        for m in _STATION.finditer(rest):
            seen = True
            if m.group(1).lower() not in stations:
                problems.append(f"no {m.group(1).lower()}")
    if not seen:
        return None
    return Claim(line, "recipe", name, not problems, ", ".join(dict.fromkeys(problems)))


def _mining_clause(text: str) -> tuple[str, bool] | None:
    if not _MINE.search(text):
        return None
    pick, bare = _PICKAXE.search(text), _BARE.search(text)
    if pick is None and bare is None or len({m.group(1).lower()[:4] for m in _PICKAXE.finditer(text)}) > 1:
        return None
    level = 0 if pick is None else _LEVEL[pick.group(1).lower()]
    rest = text if pick is None else text[:pick.start()] + " " + text[pick.end():]
    resources = {m.group(1).lower() for m in _RESOURCE.finditer(rest)}
    if len(resources) != 1:
        return None
    name = resources.pop()
    need = MINING_LEVEL[name]
    if pick is not None and (bare is not None or re.search(r"\bwithout\b", text, re.I)):
        ok = level == need  # "Y cannot be mined with bare hands / without an X pickaxe"
    elif _NEGATED.search(text):
        ok = level < need  # "X cannot mine Y"
    elif pick is None:
        return None  # "tried to mine Y without a pickaxe": says nothing by itself
    elif _NEEDS.search(text) and pick is not None:
        ok = level == need  # "Y needs an X pickaxe": the lowest that works
    else:
        ok = level >= need  # "X can mine Y"
    return name, ok


def check_mining(line: str) -> Claim | None:
    """The first clause of the line that names one pickaxe (or bare hands), one resource and mining."""
    text = re.sub(r"\([^)]*\)", " ", line.replace("_", " "))
    for clause in re.split(r"[;,:]|\s[-–—]\s|\bbut\b|\band\b", text):
        found = _mining_clause(clause)
        if found is not None:
            name, ok = found
            return Claim(line, "mining", name, ok, "" if ok else f"{name} needs pickaxe level {MINING_LEVEL[name]}")
    return None


def check_memory(entries: dict[str, str], before: dict[str, str] | None = None) -> MemoryCheck:
    """Check the lines the entries hold that `before` did not (None: every line)."""
    old = {_norm(line) for text in (before or {}).values() for line in split_lines(text)}
    result, seen = MemoryCheck(), set()
    for text in entries.values():
        for line in split_lines(text):
            key = _norm(line)
            if key in seen:
                result.repeated_lines += 1
                continue
            seen.add(key)
            if key in old:
                continue
            result.lines += 1
            result.place_lines += bool(_PLACE.search(line))
            if "?" in line or "WRONG" in line:  # the model's own doubt or correction: not a claim
                continue
            claim = check_recipe(line) or check_mining(line)
            if claim is not None:
                result.claims.append(claim)
    return result
