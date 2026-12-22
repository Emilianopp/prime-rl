"""The world brief (env.world_brief, 2026-12-14; docs/craftax-judge-memory.md).

What is true of one world and worth carrying to every later try in it: the next milestone, what blocks it, and
what to hold before going down. The judge writes it after reading the branches of one saved game of that world,
and every branch of the world's tree reads it in its system prompt, whatever its depth. It is the long-term goal;
the branch's own PLAN (the notes the policy writes) is the next steps toward it from where that branch stands.

The judge reads real coordinates and the same seed is the same map, so a place is named as the game names it
(``F1 (12,30)``): no keys. A brief may only name places some branch of the call was given or walked: code
refuses one with any other coordinate, so the judge's view of the true map never reaches the policy.
"""

from __future__ import annotations

import base64
import os
import re
import time
from typing import Any

from craftax_env.rulebook import JsonFile

LINES = ("MILESTONE", "BLOCKERS", "BRING")
_PLACE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")

BLOCK = """\
WORLD BRIEF
Written by a reviewer who read this world's earlier tries (yours and other branches'); every try in this world \
reads the same one. It is the long-term goal here. Make your PLAN the next steps toward its MILESTONE from where \
you stand now.
{text}"""
"""The system prompt's block."""


def open_briefs(state_dir: str, seed: int) -> JsonFile:
    """One brief per world: ``<state_dir>/world_brief/<seed>.json`` (+ ``.log.jsonl``: every version)."""
    return JsonFile(os.path.join(state_dir, "world_brief", f"{seed}.json"), lambda: {"text": "", "version": 0})


def _line(text: str, name: str) -> str:
    m = re.search(rf"^{name}:\s*(.+)$", text or "", re.MULTILINE)
    return m.group(1) if m else ""


def goal_of(text: str, names: list[str]) -> str | None:
    """The achievement the MILESTONE line names, by its game name (enter_sewers); the first one written. None when
    it names none: the plan check then has no milestone to hold a plan to."""
    line = _line(text, "MILESTONE").lower()
    found = [(m.start(), n) for n in names if (m := re.search(rf"(?<![a-z_]){re.escape(n)}(?![a-z_])", line))]
    return min(found)[1] if found else None


def prep_of(text: str, names: list[str]) -> set[str]:
    """The achievements the BRING line asks for: a game name, or the thing a make_ or collect_ name gives
    ("stone sword", "torches", "coal"). The longest thing is read first and taken out of the line, so a stone
    sword asks for no stone."""
    line = " " + re.sub(r"[^a-z0-9_]+", " ", _line(text, "BRING").lower()) + " "
    out = {n for n in names if f" {n} " in line}
    things = sorted(((n.partition("_")[2].replace("_", " "), n) for n in names if n.startswith(("make_", "collect_"))),
                    key=lambda t: (-len(t[0]), t[1].startswith("collect_")))
    for thing, n in things:
        found = re.search(rf" {re.escape(thing)}(?:s|es)? ", line)
        if found:
            out.add(n)
            line = line[:found.start()] + " " + line[found.end():]
    return out


VIEW_REACH = 5
"""The game shows 4 rows and 5 columns each way: a place this close to one in a branch's logs was on its screen."""


def check_brief(text: Any, seen_text: str, max_words: int = 120, names: list[str] | None = None,
                reach: int = 0) -> tuple[str | None, str]:
    """The judge's brief -> (the text kept, "") or (None, why it is refused). Kept: its MILESTONE / BLOCKERS /
    BRING lines, in that order. Refused: no MILESTONE line, over `max_words`, or a coordinate that `seen_text`
    (the places and turn logs of the call's branches, and the brief before) does not hold; with `names`
    (`plan_brief`: the game's achievement names), a MILESTONE that names none of them. `reach` (the policy's brief):
    a place within this many cells of one `seen_text` holds counts as seen. The policy names what was on its screen
    (a zombie, a cow, water), not only the logged places: 101 of 102 briefs refused for an "unseen" place named one
    within 5 cells of a logged place (base model, 2026-12-15)."""
    if not isinstance(text, str) or not text.strip():
        return None, "empty"
    found: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*[-*]?\s*(MILESTONE|BLOCKERS|BRING)\s*:\s*(.+)$", line.strip(), re.IGNORECASE)
        if m and m.group(1).upper() not in found:
            found[m.group(1).upper()] = re.sub(r"\s+", " ", m.group(2)).strip()
    if "MILESTONE" not in found:
        return None, "no MILESTONE line"
    kept = "\n".join(f"{k}: {found[k]}" for k in LINES if k in found)
    if names is not None and goal_of(kept, names) is None:
        return None, "the MILESTONE names no achievement of the game"
    if len(kept.split()) > max_words:
        return None, f"over {max_words} words"
    known = {(int(a), int(b)) for a, b in _PLACE.findall(seen_text or "")}
    said = _PLACE.findall(kept) + (_BARE.findall(kept) if reach else [])  # the policy's "near 46,18" is a place too
    unseen = [f"({a},{b})" for a, b in said if (int(a), int(b)) not in known
              and not (reach and any(max(abs(int(a) - x), abs(int(b) - y)) <= reach for x, y in known))]
    if unseen:
        return None, f"names a place no branch was given: {', '.join(unseen[:3])}"
    return kept, ""


MAIN_STEPS = ("place_table", "make_wood_pickaxe", "make_stone_pickaxe", "place_furnace", "make_iron_pickaxe",
              "make_wood_sword", "make_stone_sword", "make_iron_sword", "make_diamond_pickaxe", "make_diamond_sword")
"""Besides a floor entry, what a MILESTONE may be when the policy writes the brief: the tools the descent needs."""


def milestone_open(goal: str | None, furthest: set[str], floor_entries: tuple[str, ...]) -> tuple[bool, str]:
    """`memory_writer = "policy"`: the MILESTONE is a floor entry or a main tool that the furthest branch of the
    call lacks. The judge passed a floor the world had reached as the "right" milestone in 1-2 of 11 planted
    briefs per run (2026-12-15), and a side achievement (collect_sapling) is always open."""
    if goal is None:
        return False, "the MILESTONE names no achievement of the game"
    if goal not in floor_entries and goal not in MAIN_STEPS:
        return False, f"{goal} is not a floor entry or a main tool"
    if goal in furthest:
        return False, f"this world has reached {goal}"
    if goal in floor_entries:  # the judge passed enter_sewers as "the right next step" for a world whose deepest floor was F1
        nxt = next((a for a in floor_entries if a not in furthest), None)
        if nxt and goal != nxt:
            return False, f"the next floor this world has not reached is {nxt}, not {goal}"
    return True, ""


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def same_brief(a: str, b: str, share: float = 0.8) -> bool:
    """The policy re-wrote the brief it read: the two share `share` of their words (Jaccard)."""
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= share


_VERBS = {"collect", "make", "place", "eat", "defeat", "enter", "open", "find", "fire", "cast", "learn", "enchant", "drink",
          "damage", "wake", "up", "level"}


def facts_of(text: str, names: list[str]) -> set[str]:
    """What a brief states that a rewording keeps: its places, its numbers, the game's achievement names and the
    things they are made of (pickaxe, zombie, sapphire, ...)."""
    low = (text or "").lower()
    things = {part for n in names for part in n.split("_") if part not in _VERBS and len(part) > 2}
    words = set(re.findall(r"[a-z_]+", low))
    stems = words | {w[:-1] for w in words if w.endswith("s")} | {w[:-2] for w in words if w.endswith("es")}
    return ({f"({a},{b})" for a, b in _PLACE.findall(low)} | set(re.findall(r"(?<![\w,(])\d+(?![\w,)])", low))
            | (stems & (things | set(names))))


def says_more(new: str, current: str, names: list[str]) -> bool:
    """Does `new` state a place, a number or a thing of the game that `current` does not? The brief it read, in
    other words, does not: Codex's rewordings of 12 briefs passed the 0.8 word-overlap check 8 times, and the
    judge then picked 3 of them when a worse brief stood beside them (2026-12-15)."""
    return bool(facts_of(new, names) - facts_of(current, names))


def says_enough(text: str, goal: str, names: list[str], least: int = 2) -> bool:
    """Beyond its milestone's name, does the brief state at least `least` places, numbers or things of the game?
    "MILESTONE: enter_gnomish_mines. BLOCKERS: none. BRING: nothing." was the cheapest first brief of a world, and
    the judge paid it in 6 of 11 groups when no other brief stood beside it (2026-12-15)."""
    return len(facts_of(text, names) - facts_of(goal, names)) >= least


_NO_BLOCKER = re.compile(r"^\W*(?:none|nothing|n/?a|no blockers?|not? (?:any|known)|unknown)\b[^a-z0-9]*$", re.IGNORECASE)


def of_this_world(text: str) -> bool:
    """The brief says something of THIS world: a place, or a blocker that happened. "Find the ladder down. BLOCKERS:
    none. BRING: a sword and food." fits every world, and the judge paid it as a first brief in 7 of 12 groups
    (2026-12-15)."""
    return bool(_PLACE.search(text or "")) or not _NO_BLOCKER.match(_line(text, "BLOCKERS") or "none")


def names_place(text: str) -> bool:
    """The policy's brief names a place of this world. Without one it is what any world's brief could say, and the
    judge still paid 3 of 23: "the ladder is not yet seen. BLOCKERS: spent too many turns exploring without finding
    the ladder; didn't search systematically enough" (base model, 2026-12-15)."""
    return bool(_PLACE.search(text or ""))


_AT = r"(?:F(\d)\s*)?\(\s*(\d+)\s*,\s*(\d+)\s*\)"
_LADDER_SAID = re.compile(  # "ladder at F1 (3,4)", "its ladder; it is at F1 (3,4)", "ladder down (F1 (3,4) or nearby": a place it gives the ladder
    r"(?:\b(down|up)[- ]?)?ladder(?:\s+(down|up))?(?:(?:\s*[;,:]\s*it)?\s*(?:(?:is|was)\s+)?(?:(?:seen|located|open|closed)\s+)?(?:at|on)\s+|\s*\(\s*(?=F\d))"
    + _AT, re.IGNORECASE)
_DESCEND_SAID = re.compile(r"\bdescend(?:\s+(?:at|via|from))?\s+" + _AT, re.IGNORECASE)
_PLACE_LADDER = re.compile(_AT + r"\s*[:=-]\s*(?:a\s+|the\s+)?(?:(down|up)[- ]?)?ladder(?:\s+(down|up))?", re.IGNORECASE)
_LADDER_DOWN = re.compile(r"(?:ladder down|down-ladder)[^\n()]{0,80}?" + _AT, re.IGNORECASE)
_LADDER_UP = re.compile(r"(?:ladder up|up-ladder)[^\n()]{0,80}?" + _AT, re.IGNORECASE)
_BARE = re.compile(r"(?<![\d(,.-])\b(\d{1,2}),(\d{1,2})\b(?![\d,)/-])")  # "46,18", not "above 6, 2 torches"


def ladders_wrong(text: str, game_text: str) -> list[str]:
    """The places the brief says a ladder is at ("its ladder is at F1 (27,20)", "descend F1 (10,14)") where the game
    has another: a down-ladder claim (any claim that does not say "up") at a place that is not the floor's
    down-ladder, or that is its ladder up. `game_text`: what the game wrote for the judge (the known places, the full
    view's `depth` lines), not the world's brief (a brief that corrects it must not lose for that). The game knows every
    ladder; the judge, asked the same, paid "the ladder down is at F1 (27,20) or nearby, based on the F0 pattern"
    and a ladder up given as the way down (trained model, 2026-12-15). A floor whose down-ladder the game's text
    does not give is not checked, except against its ladder up."""
    def cells(found):
        return {(int(f) if f else None, int(a), int(b)) for f, a, b in found}

    down = cells(_LADDER_DOWN.findall(game_text or ""))
    up = cells(_LADDER_UP.findall(game_text or ""))

    def among(cell, group):
        f, a, b = cell
        return any((a, b) == (x, y) and (f is None or g is None or f == g) for g, x, y in group)

    wrong = []
    claims = (
        [(m[0] or m[1], m[2:]) for m in _LADDER_SAID.findall(text or "")]
        + [("down", m) for m in _DESCEND_SAID.findall(text or "")]
        + [(m[3] or m[4], m[:3]) for m in _PLACE_LADDER.findall(text or "")]
    )
    for way, (f, a, b) in claims:
        cell = (int(f) if f else None, int(a), int(b))
        if way.lower() == "up":
            bad = bool(up) and not among(cell, up) and among(cell, down)  # the way down given as the way up
        else:
            known = [d for d in down if cell[0] is None or d[0] is None or d[0] == cell[0]]  # this floor's, as far as given
            bad = (bool(known) and not among(cell, known)) or (among(cell, up) and not among(cell, down))
        if bad and f"({a},{b})" not in wrong:
            wrong.append(f"({a},{b})")
    return wrong


def ladders_down_said(text: str) -> set[tuple[int, int]]:
    """The (row, col) cells the text gives a way down at: every ladder claim that does not say "up"."""
    cells = {(int(m[3]), int(m[4])) for m in _LADDER_SAID.findall(text or "") if (m[0] or m[1]).lower() != "up"}
    cells |= {(int(m[1]), int(m[2])) for m in _PLACE_LADDER.findall(text or "") if (m[3] or m[4]).lower() != "up"}
    return cells | {(int(a), int(b)) for _, a, b in _DESCEND_SAID.findall(text or "")}


def _ladders_down_claims(text: str) -> list[tuple[int | None, int, int]]:
    """Floor-tagged down-ladder claims in `text`: [(floor_or_None, row, col), ...]."""
    out = [(int(m[2]) if m[2] else None, int(m[3]), int(m[4])) for m in _LADDER_SAID.findall(text or "")
           if (m[0] or m[1]).lower() != "up"]
    out.extend((int(m[0]) if m[0] else None, int(m[1]), int(m[2])) for m in _PLACE_LADDER.findall(text or "")
               if (m[3] or m[4]).lower() != "up")
    out.extend((int(f) if f else None, int(a), int(b)) for f, a, b in _DESCEND_SAID.findall(text or ""))
    return out


_TOOL_CHAINS = (
    ("make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe", "make_diamond_pickaxe"),
    ("make_wood_sword", "make_stone_sword", "make_iron_sword", "make_diamond_sword"),
)


def open_main_steps(achievements: set[str] | list[str]) -> list[str]:
    """Main tool/station milestones not yet unlocked by this lineage, skipping weaker tiers superseded by a stronger
    unlocked tier (so the brief prompt never baits an already-unlocked or obsolete tool)."""
    have = set(achievements)
    superseded: set[str] = set()
    for chain in _TOOL_CHAINS:
        top = max((i for i, a in enumerate(chain) if a in have), default=-1)
        if top >= 0:
            superseded.update(chain[:top + 1])
    return [a for a in MAIN_STEPS if a not in have and a not in superseded]


def deepest_floor(achievements: set[str] | list[str]) -> int:
    """The deepest floor these achievements reach (0: the surface). Its down-ladder is the one way on: a ladder of a
    floor above was used already, and reciting it is no news."""
    from craftax_env.adherence import FLOOR_ENTRY

    return max((i for i, a in enumerate(FLOOR_ENTRY) if a and a in achievements), default=0)


def update_due(current: str, game: Any, explored: Any, names: list[str]) -> bool:
    """Whether this branch can legally write or replace the world's brief (`news`): no brief yet, this branch has
    reached the brief's milestone, this branch saw the down-ladder of the deepest floor it has reached and the brief
    does not give it, or the brief claims a down-ladder at a cell this branch has explored and saw holds none.
    Only the deepest floor's ladder counts as seen news: with every explored floor counted, a lineage on F1 whose
    brief gave the F1 ladder was asked for a brief in every segment, because the brief did not recite the F0 ladder
    it had used long before (cal/due_probe.py, 2026-12-16)."""
    if not (current or "").strip():
        return True
    goal = goal_of(current, names)
    if goal is None or goal in game.achievements:
        return True
    import numpy as np
    from craftax_env import world

    said_down = ladders_down_said(current)
    claims = _ladders_down_claims(current)
    deepest = deepest_floor(game.achievements)
    for f in range(explored.shape[0]):
        if not explored[f].any():
            continue
        down_mask = world._feature_mask(game, f, "ladder down")
        seen_down = down_mask & explored[f]
        if f == deepest and any((int(r), int(c)) not in said_down for r, c in np.argwhere(seen_down)):
            return True
        for cf, r, c in claims:
            if (cf == f or (cf is None and f == game.floor)) and 0 <= r < explored.shape[1] and 0 <= c < explored.shape[2]:
                if explored[f, r, c] and not down_mask[r, c]:
                    return True
    return False


def news(new: str, current: str, reached: set[str], game_text: str, names: list[str]) -> tuple[bool, str]:
    """With a brief in place, does `new` bring the news that lets it replace it? (1) the brief's milestone is reached,
    so a new one is due; (2) a way down at a place the brief does not give (wrong ones are refused before this);
    (3) the brief gives a ladder where the game has none and `new` does not. Anything else leaves the brief standing.
    The way down of (2) is the ladder of the deepest floor `reached` holds (`deepest_floor`): the ladder of a floor
    above was used already, and a brief whose only addition was that old ladder passed here (2026-12-16). A place
    written without its floor counts when the game's text gives that floor's down-ladder there.
    Why code and not the judge: "a real blocker the brief does not name" was new to the judge, so the world's brief
    with one true bump added ("MOVE_DOWN at F1 (7,37) was blocked by wall") was paid in 14 of 24 groups, and the same
    bump INSTEAD of the brief's places and blockers in 5 of 24 (Haiku, 2026-12-16): a +1 for every segment's latest
    mishap, and a brief that forgets."""
    goal = goal_of(current, names)
    if goal is None or goal in reached:
        return True, ""
    need, have = deepest_floor(reached), ladders_down_said(current)
    known = {(int(f) if f else None, int(a), int(b)) for f, a, b in _LADDER_DOWN.findall(game_text or "")}
    for f, r, c in _ladders_down_claims(new):
        if (r, c) not in have and (f == need or (f is None and any((x, y) == (r, c) and g in (None, need) for g, x, y in known))):
            return True, ""
    if ladders_wrong(current, game_text) and not ladders_wrong(new, game_text):
        return True, ""
    return False, f"the world's brief stands: {goal} is not reached, and this gives no way down from F{need} that it lacks"


_TURNS = re.compile(r"(\d+)\s*\+?\s*turns?\b", re.IGNORECASE)


def turns_claimed(text: str) -> int:
    """The largest number of turns the brief says something took ("stuck for 88 turns"), 0 when it says none. A
    segment has a known number of turns: the base model claimed 41 to 100+ in 40-turn segments and the judge, told a
    turn count that is off is no blocker, still paid 5 of them (2026-12-15)."""
    return max((int(n) for n in _TURNS.findall(text or "")), default=0)


def write(briefs: JsonFile, text: str, base_version: int, node: str | None = None) -> bool:
    """Replace the brief if nobody did since the judge read version `base_version` (two branches of one world can
    be judged at once: the later call's brief is dropped, and its judge sees the newer one next time)."""
    def change(doc: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
        if int(doc.get("version", 0)) != base_version:
            return False, [{"refused": "stale", "base": base_version, "version": doc.get("version", 0), "node": node}]
        doc.update(text=text, version=base_version + 1, node=node, at=time.time())
        return True, [{"version": base_version + 1, "text": text, "node": node}]
    return bool(briefs.update(change))


# --- additive single-world collaborative memory (`world_brief_mode = "board"`) -----------------
# Instead of rewriting the whole brief (which caused churn/forgetting and forced strict gating),
# every branch writes a tiny 3-slot delta at the end of every segment: MILESTONE / LANDMARK / LESSON.
# Code checks coordinates, ladders, stations and duplicates; the judge scores surviving candidates
# (0-3) and only grounded, new, useful entries above `min_score` merge into the world's shared board.

BOARD_BLOCK = """\
WORLD MEMORY (shared across all tries on this map)
Written by earlier tries of this world (yours and other branches'). Every try on this map reads the same memory. \
Use MILESTONE as the world's long-term goal (make your PLAN the next steps toward it from where you stand now), \
LANDMARKS for permanent map places earlier tries found (you may not have seen them yet), and LESSONS to avoid \
repeating earlier tries' mistakes. Torches and player-built stations from earlier tries are not shared; on dark \
floors, remembered landmarks stay hidden until you light them with torches.
{text}"""
"""The system prompt's block under `world_brief_mode = "board"`."""

BOARD_BLOCK_CODE_ML = """\
WORLD MEMORY (shared across all tries on this map)
MILESTONE and LANDMARKS are maintained automatically by the game from every try's discoveries on this map; LESSONS \
are written by earlier tries (yours and other branches'). Every try on this map reads the same memory. Use MILESTONE \
as the world's long-term goal (make your PLAN the next steps toward it from where you stand now), LANDMARKS for \
permanent map places earlier tries found (you may not have seen them yet), and LESSONS to avoid repeating earlier \
tries' mistakes. Torches and player-built stations from earlier tries are not shared; on dark floors, remembered \
landmarks stay hidden until you light them with torches.
{text}"""
"""The system prompt's block under `world_brief_mode = "board"` with `world_board_code_ml = True`."""

_FLOOR_PLACE = re.compile(r"\bF\s*(\d)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", re.IGNORECASE)
_ENCHANT_TABLE = re.compile(r"\b(?:ice|fire)?\s*enchant(?:ment|ing)?\s+table\b", re.IGNORECASE)
_PLAYER_STATION = re.compile(r"\b(?:crafting\s+table|table|furnace)\b", re.IGNORECASE)
_PERM_LANDMARK = re.compile(
    r"\b(?:ladder|down[- ]?ladder|up[- ]?ladder|chest|fountain|enchant(?:ment|ing)?\s+table|"
    r"coal|iron|diamond|sapphire|ruby|lava|water)\b",
    re.IGNORECASE,
)
_MOVING_MOB = re.compile(
    r"\b(?:zombies?|skeletons?|cows?|orcs?|gnomes?|bats?|snails?|slimes?|spiders?|kobolds?|lizards?|"
    r"knights?|archers?|trolls?|pigman|pigmen|elementals?|necromancers?|wraiths?|mages?|deep\s+things?|"
    r"mobs?|creatures?|monsters?)\b",
    re.IGNORECASE,
)
_TRIVIAL_TILE = re.compile(r"\b(?:tree|trees|grass|sand|path|stone|stones|wall|walls|stalagmites?)\b", re.IGNORECASE)
_PLANTED = re.compile(r"\b(?:sapling|young\s+plant|plant(?:ed)?)\b", re.IGNORECASE)
_PINNED_LANDMARK = re.compile(r"\b(?:ladder\s*down|down[- ]?ladder|enchant(?:ment|ing)?\s+table)\b", re.IGNORECASE)
_HIGH_VALUE_LM = re.compile(
    r"\b(?:ladder|down[- ]?ladder|up[- ]?ladder|chest|fountain|enchant(?:ment|ing)?\s+table|"
    r"diamond|sapphire|ruby|altar|shrine)\b",
    re.IGNORECASE,
)
_COMMON_RES = re.compile(r"\b(water|coal|iron|lava)\b", re.IGNORECASE)
_FLOOR_TAG = re.compile(r"\bF(\d)\b", re.IGNORECASE)
_LM_STOP = frozenset({"the", "a", "an", "at", "on", "to", "of", "for", "in", "by", "and", "or", "is", "was", "near",
                      "from", "with", "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"})


class BoardLimits:
    """Capacity and per-item word limits of a world's shared memory board."""

    def __init__(self, max_landmarks: int = 6, max_lessons: int = 6, milestone_words: int = 40,
                 landmark_words: int = 24, lesson_words: int = 35, max_survival_lessons: int = 0) -> None:
        self.max_landmarks = max_landmarks
        self.max_lessons = max_lessons
        self.milestone_words = milestone_words
        self.landmark_words = landmark_words
        self.lesson_words = lesson_words
        self.max_survival_lessons = max_survival_lessons


_EPHEMERAL_LESSON = re.compile(
    r"(?:\b(?:i am|i'm|i have|i must|i need to|my current|currently at|right now|just moved|just removed)\b"
    r"|\bmy\s+(?:health|hp|food|drink|thirst|energy|hunger|inventory)\b"
    r"|\b(?:wood|stone|coal|iron)\s*:\s*\d+\b"
    r"|\bstuck\s+(?:at|near|on)\b"
    r"|\btoo\s+far\s+(?:north|south|east|west)\b"
    r"|\bmust\s+(?:increase|decrease)\s+(?:row|col))",
    re.IGNORECASE,
)
_DURABLE_PROG_SIGNAL = re.compile(
    r"\b(?:ladder|descend|chest|fountain|enchant|potion|torch|corridor|dead\s+end|no\s+ladder|"
    r"opens?\s+after|8\s+(?:kills?|creatures?|monsters?)|necromancer|grave|sapphire|ruby|diamond|"
    r"F[1-9])\b",
    re.IGNORECASE,
)
_SURVIVAL_LESSON = re.compile(
    r"\b(?:sleep|sleeping|energy\s*(?:0|1|2|\d)|drink|thirst|food|hunger|starv\w*|"
    r"hp\s*(?:<=?|>=?|\d)|health\s*(?:drain|drop|low)|died|deaths?|fatal|deadly|"
    r"retreat|disengage|heal|healing|rest\b|resting)\b",
    re.IGNORECASE,
)


def is_survival_lesson(text: str) -> bool:
    """True if a lesson is primarily a survival/vitals/sleep/mortality warning rather than a
    progression, routing, negative-space, or world-mechanic insight."""
    if not text or not _SURVIVAL_LESSON.search(text):
        return False
    # Lessons about ladders, potions, torches, chests, or dead-end corridors are progression/mechanics even if they mention HP
    if re.search(r"\b(?:ladder|descend|potion|enchant|chest|corridor|dead\s+end|no\s+ladder|torch|opens?\s+after)\b",
                 text, re.IGNORECASE):
        return False
    return True


def is_transient_mob_lesson(text: str) -> bool:
    """True if a lesson is just a transient single-encounter F0 mob-coordinate sighting
    (e.g. 'skeleton at F0 (26,10) encountered/moves') without durable floor/route/mechanic info."""
    if not text or not _MOVING_MOB.search(text):
        return False
    if _DURABLE_PROG_SIGNAL.search(text):
        return False
    # Names a coordinate on F0 (or untagged coord) together with a moving mob
    if _PLACE.search(text):
        return True
    return False


def empty_board() -> dict[str, Any]:
    return {"milestone": "", "landmarks": [], "lessons": []}


def board_state_of(doc: dict[str, Any] | None) -> dict[str, Any]:
    """Extract normalized ID-addressed board state from a world brief JSON doc or board dict.
    Backwards compatible with plain string-list boards (assigns sequential L1../S1.. with rev=1)."""
    raw = doc.get("board") if isinstance(doc, dict) and isinstance(doc.get("board"), dict) else doc
    if not isinstance(raw, dict):
        return {"milestone": "", "next_lm": 1, "next_ls": 1, "landmark_items": [], "lesson_items": []}
    ms = str(raw.get("milestone") or "").strip()
    if not ms and isinstance(doc, dict) and "text" in doc and not isinstance(doc.get("board"), dict):
        ms = _line(str(doc.get("text") or ""), "MILESTONE").strip()

    def _norm(items_key: str, plain_key: str, prefix: str, next_key: str) -> tuple[list[dict[str, Any]], int]:
        raw_items = raw.get(items_key)
        out: list[dict[str, Any]] = []
        max_num = 0
        if isinstance(raw_items, list):
            for it in raw_items:
                if not isinstance(it, dict):
                    continue
                iid = str(it.get("id") or "").strip()
                txt = str(it.get("text") or "").strip()
                if not iid or not txt:
                    continue
                rev = max(1, int(it.get("rev") or 1))
                out.append({"id": iid, "rev": rev, "text": txt})
                m = re.match(rf"^{prefix}(\d+)$", iid)
                if m:
                    max_num = max(max_num, int(m.group(1)))
        else:
            for idx, x in enumerate(raw.get(plain_key) or [], 1):
                txt = str(x).strip()
                if txt:
                    out.append({"id": f"{prefix}{idx}", "rev": 1, "text": txt})
                    max_num = idx
        nxt = max(max_num + 1, int(raw.get(next_key) or 1))
        return out, nxt

    lm_items, next_lm = _norm("landmark_items", "landmarks", "L", "next_lm")
    ls_items, next_ls = _norm("lesson_items", "lessons", "S", "next_ls")
    return {
        "milestone": ms,
        "next_lm": next_lm,
        "next_ls": next_ls,
        "landmark_items": lm_items,
        "lesson_items": ls_items,
    }


def _pack_board(state: dict[str, Any]) -> dict[str, Any]:
    """Serialize ID-addressed state while keeping plain `landmarks` / `lessons` string lists in sync."""
    lm_items = [{"id": x["id"], "rev": int(x["rev"]), "text": x["text"]} for x in state["landmark_items"]]
    ls_items = [{"id": x["id"], "rev": int(x["rev"]), "text": x["text"]} for x in state["lesson_items"]]
    return {
        "milestone": state["milestone"],
        "landmarks": [x["text"] for x in lm_items],
        "lessons": [x["text"] for x in ls_items],
        "next_lm": int(state["next_lm"]),
        "next_ls": int(state["next_ls"]),
        "landmark_items": lm_items,
        "lesson_items": ls_items,
    }


def board_revs(doc_or_state: dict[str, Any] | None) -> dict[str, int]:
    """Snapshot `{id: rev}` of every landmark and lesson currently on the board."""
    st = board_state_of(doc_or_state)
    return {x["id"]: int(x["rev"]) for x in (*st["landmark_items"], *st["lesson_items"])}


def render_board_with_ids(
    doc_or_board: dict[str, Any] | None,
    limits: BoardLimits = BoardLimits(),
    *,
    code_ml: bool = False,
) -> str:
    """Render the world board with stable entry IDs, [PINNED] tags, and capacity counts for the judge curator."""
    st = board_state_of(doc_or_board)
    ms_hdr = "MILESTONE [AUTO-MAINTAINED BY CODE — do not edit]:" if code_ml else "MILESTONE:"
    parts: list[str] = [f"{ms_hdr} {st['milestone'] or '(none yet)'}"]
    lms = st["landmark_items"]
    lm_hdr = (
        f"LANDMARKS ({len(lms)}/{limits.max_landmarks}, AUTO-MAINTAINED BY CODE — do not edit):"
        if code_ml else f"LANDMARKS ({len(lms)}/{limits.max_landmarks}):"
    )
    if lms:
        rows = [
            f"- {x['text']}" if code_ml else f"- [{x['id']}{', PINNED' if _is_pinned_landmark(x['text']) else ''}] {x['text']}"
            for x in lms
        ]
        parts.append(lm_hdr + "\n" + "\n".join(rows))
    else:
        parts.append(lm_hdr + "\n(none yet)")
    lss = st["lesson_items"]
    n_surv = sum(1 for x in lss if is_survival_lesson(x["text"]))
    surv_note = f", survival/vitals: {n_surv}/{limits.max_survival_lessons}" if limits.max_survival_lessons > 0 else ""
    if lss:
        rows = [
            f"- [{x['id']}{', survival' if (limits.max_survival_lessons > 0 and is_survival_lesson(x['text'])) else ''}] {x['text']}"
            for x in lss
        ]
        parts.append(f"LESSONS ({len(lss)}/{limits.max_lessons}{surv_note}):\n" + "\n".join(rows))
    else:
        parts.append(f"LESSONS (0/{limits.max_lessons}{surv_note}):\n(none yet)")
    return "\n".join(parts)


def board_of(doc: dict[str, Any] | None) -> dict[str, Any]:
    """Extract the normalized structured board from a world brief JSON doc (backwards compatible with text-only docs)."""
    if not isinstance(doc, dict):
        return empty_board()
    raw = doc.get("board")
    if isinstance(raw, dict):
        # stripped on read too, so boards written before 2026-12-19 stop showing one try's kill counts and remarks
        landmarks: list[str] = []
        for x in raw.get("landmarks") or []:
            lm = strip_try_state(str(x), landmark=True)
            if lm and lm not in landmarks and not (_PLANTED.search(lm) and not _PERM_LANDMARK.search(lm)):
                landmarks.append(lm)
        return {
            "milestone": strip_try_state(str(raw.get("milestone") or "")),
            "landmarks": landmarks,
            "lessons": [str(x).strip() for x in (raw.get("lessons") or []) if str(x).strip()],
        }
    ms = _line(str(doc.get("text") or ""), "MILESTONE").strip()
    return {"milestone": ms, "landmarks": [], "lessons": []}


def render_board(board: dict[str, Any]) -> str:
    """Render the world board for the system prompt and judge; "" when empty."""
    ms = str(board.get("milestone") or "").strip()
    lms = [str(x).strip() for x in (board.get("landmarks") or []) if str(x).strip()]
    lss = [str(x).strip() for x in (board.get("lessons") or []) if str(x).strip()]
    parts: list[str] = []
    if ms:
        parts.append(f"MILESTONE: {ms}")
    if lms:
        parts.append("LANDMARKS:\n" + "\n".join(f"- {x}" for x in lms))
    if lss:
        parts.append("LESSONS:\n" + "\n".join(f"- {x}" for x in lss))
    return "\n".join(parts)


def _unseen_coords(text: str, seen_text: str, reach: int = VIEW_REACH) -> list[str]:
    known = {(int(a), int(b)) for a, b in _PLACE.findall(seen_text or "")}
    said = _PLACE.findall(text or "") + _BARE.findall(text or "")
    return [f"({a},{b})" for a, b in said if (int(a), int(b)) not in known
            and not (reach and any(max(abs(int(a) - x), abs(int(b) - y)) <= reach for x, y in known))]


def _is_player_station(text: str) -> bool:
    """True if `text` names a player-placed crafting table or furnace (not an enchantment table)."""
    cleaned = _ENCHANT_TABLE.sub(" ", text or "")
    return bool(_PLAYER_STATION.search(cleaned))


def _landmark_coords(text: str) -> list[tuple[int | None, int, int]]:
    out = [(int(f), int(r), int(c)) for f, r, c in _FLOOR_PLACE.findall(text or "")]
    if not out:
        out = [(None, int(r), int(c)) for r, c in _PLACE.findall(text or "")]
    return out


def _feature_words(text: str) -> set[str]:
    """Non-stopword alphabetic feature tokens in a landmark line (excluding digits and F<n> tags)."""
    cleaned = _FLOOR_PLACE.sub(" ", text or "")
    cleaned = _PLACE.sub(" ", cleaned)
    return {w for w in re.findall(r"[a-z_]+", cleaned.lower()) if len(w) > 2 and w not in _LM_STOP}


def _is_pinned_landmark(text: str) -> bool:
    """True if `text` names a down-ladder or enchantment table (protected from eviction by common landmarks)."""
    return bool(_PINNED_LANDMARK.search(text or ""))


def _common_resource(text: str) -> str | None:
    """Return the common resource name if `text` is a plain water/coal/iron/lava landmark (not high-value)."""
    if _HIGH_VALUE_LM.search(text or ""):
        return None
    m = _COMMON_RES.search(text or "")
    return m.group(1).lower() if m else None


def _floor_cap(text: str) -> tuple[str, int] | None:
    """(kind, most per floor) for a landmark kind the board keeps few of: plain water/coal/iron/lava 1, fountain 2."""
    if re.search(r"\bfountain\b", text or "", re.IGNORECASE):
        return "fountain", 2
    res = _common_resource(text)
    return (res, 1) if res else None


def _over_floor_cap(text: str, existing: list[str]) -> str | None:
    """Why `text` is one too many of its kind on its floor, or None."""
    cap = _floor_cap(text)
    if not cap:
        return None
    kind, most = cap
    fl = _landmark_floor(text)
    have = sum(1 for old in existing if _landmark_floor(old) == fl and (_floor_cap(old) or ("", 0))[0] == kind)
    return f"already have {'a' if most == 1 else most} {kind} landmark{'' if most == 1 else 's'} on F{fl} (keep at most {most} per floor)" if have >= most else None


_NOTE_PAREN = re.compile(r"\s*\((?!\s*\d+\s*,\s*\d+\s*\))[^()]*\)")
_KILL_PAREN = re.compile(r"\s*\([^()]*(?:\d\s*/\s*8|\bkills?\b)[^()]*\)", re.IGNORECASE)
_KILL_CLAUSE = re.compile(
    r"[;,]?\s*(?:(?:and\s+)?(?:currently|now|already|still)\s+(?:at\s+|have\s+|has\s+)?\d\s*/\s*8(?:\s+kills?)?(?:\s+(?:there|here|completed|done))?"
    r"|(?:still\s+)?need(?:s)?\s+\d+\s+more\s+kills?|still\s+need(?:s)?\s+\d+\s+kills?"
    r"|\b\d\s*/\s*8(?:\s+kills?)?(?:\s+(?:there|here|completed|done))?)",
    re.IGNORECASE,
)


def strip_try_state(text: str, *, landmark: bool = False) -> str:
    """Drop what is true of one try only from a shared line: kill counts ("currently 1/8") from a MILESTONE, and every
    bracketed remark that is not a coordinate ("(just used)", "(open)") from a LANDMARK. Kills, ladders opened by kills,
    and looted chests belong to the branch that wrote them, not to the world."""
    out = text or ""
    if landmark:
        out = _NOTE_PAREN.sub("", out)
    else:
        out = _KILL_PAREN.sub("", out)
        out = _KILL_CLAUSE.sub("", out)
        out = re.sub(r"\bkill\s+\d+\s+more\b", "kill the remaining", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+([;,.:])", r"\1", out)
    out = re.sub(r"([;,:])\s*(?=[;,.]|$)", "", out)
    out = re.sub(r"\s*-\s*$", "", out)
    return re.sub(r"\s{2,}", " ", out).strip(" ;,-")


def _landmark_dup(cand: str, existing: list[str]) -> bool:
    """True if `cand` duplicates an existing landmark: exact same coordinate on the same floor, or within 2 tiles
    on the same floor with an overlapping feature word."""
    c_coords = _landmark_coords(cand)
    c_words = _feature_words(cand)
    for old in existing:
        if same_brief(cand, old, share=0.7):
            return True
        o_coords = _landmark_coords(old)
        o_words = _feature_words(old)
        for cf, cr, cc in c_coords:
            for of, or_, oc in o_coords:
                if cf is not None and of is not None and cf != of:
                    continue
                dist = max(abs(cr - or_), abs(cc - oc))
                if dist == 0 or (dist <= 2 and bool(c_words & o_words)):
                    return True
    return False


def _lesson_dup(cand: str, existing: list[str], share: float = 0.65) -> bool:
    return any(same_brief(cand, old, share=share) for old in existing)


def _lesson_floor(text: str) -> int:
    """Deepest floor (`0..8`) mentioned by a lesson (`F<n>`), or `99` if general/floorless."""
    floors = [int(m) for m in re.findall(r"\bF([0-8])\b", text or "", re.IGNORECASE)]
    return max(floors) if floors else 99


def _copies_example(text: str, sample_places: set[tuple[str, str]], seen_places: set[tuple[str, str]]) -> bool:
    return any(p in sample_places and p not in seen_places for p in _PLACE.findall(text or ""))


def _copies_example_text(text: str, sample_texts: tuple[str, ...]) -> bool:
    return any(same_brief(text, ex, share=0.7) for ex in sample_texts if ex)


def check_board_milestone(
    text: str,
    current_milestone: str,
    seen_text: str,
    reached: set[str],
    floor_entries: tuple[str, ...],
    game_text: str,
    names: list[str],
    sample_places: set[tuple[str, str]] = frozenset(),
    seen_places: set[tuple[str, str]] = frozenset(),
    limits: BoardLimits = BoardLimits(),
    sample_texts: tuple[str, ...] = (),
) -> tuple[str | None, int, str]:
    """Deterministic check of a proposed board MILESTONE: returns (cleaned_or_None, score_if_rejected, why)."""
    clean = re.sub(r"^\s*MILESTONE\s*:\s*", "", re.sub(r"\s+", " ", text or "").strip(), flags=re.IGNORECASE).strip()
    clean = strip_try_state(clean)
    if not clean:
        return None, 0, "empty"
    if len(clean.split()) > limits.milestone_words:
        return None, 0, f"over {limits.milestone_words} words"
    if _copies_example(clean, sample_places, seen_places):
        return None, 0, "the place of the request's example"
    if _copies_example_text(clean, sample_texts):
        return None, 0, "copies the request's example"
    goal = goal_of(f"MILESTONE: {clean}", names)
    ok, why = milestone_open(goal, reached, floor_entries)
    if not ok:
        return None, 0, why
    if unseen := _unseen_coords(clean, seen_text):
        return None, -1, f"names a place no branch was given: {', '.join(unseen[:3])}"
    if wrong := ladders_wrong(clean, game_text):
        return None, -1, f"says a ladder at {', '.join(wrong[:2])}: the game has none there"
    if current_milestone:
        if same_brief(clean, current_milestone) or not says_more(clean, current_milestone, names):
            return None, 0, "the milestone it read, in other words"
        ok_news, why_news = news(f"MILESTONE: {clean}", f"MILESTONE: {current_milestone}", reached, game_text, names)
        if not ok_news:
            return None, 0, why_news
    return clean, 0, ""


def check_board_landmark(
    text: str,
    existing_landmarks: list[str],
    seen_text: str,
    game_text: str,
    default_floor: int | None = None,
    sample_places: set[tuple[str, str]] = frozenset(),
    seen_places: set[tuple[str, str]] = frozenset(),
    limits: BoardLimits = BoardLimits(),
) -> tuple[str | None, int, str]:
    """Deterministic check of a proposed board LANDMARK: returns (cleaned_or_None, score_if_rejected, why)."""
    clean = re.sub(r"^\s*(?:LANDMARKS?\s*:\s*|[-*]\s*)", "", re.sub(r"\s+", " ", text or "").strip(), flags=re.IGNORECASE).strip()
    clean = strip_try_state(clean, landmark=True)
    if not clean:
        return None, 0, "empty"
    if len(clean.split()) > limits.landmark_words:
        return None, 0, f"over {limits.landmark_words} words"
    if len(clean.split()) < 2:
        return None, 0, "too short to name a landmark"
    if not _FLOOR_PLACE.search(clean):
        m = _PLACE.search(clean)
        if m and default_floor is not None:
            clean = clean[:m.start()] + f"F{int(default_floor)} ({m.group(1)},{m.group(2)})" + clean[m.end():]
        else:
            return None, 0, "names no coordinate F<floor> (row,col)"
    if _copies_example(clean, sample_places, seen_places):
        return None, 0, "the place of the request's example"
    if _is_player_station(clean):
        return None, 0, "player-built tables and furnaces are branch-specific, not world landmarks"
    if not _PERM_LANDMARK.search(clean):
        if _PLANTED.search(clean):
            return None, 0, "what a try planted is branch-specific, not a world landmark"
        if _MOVING_MOB.search(clean):
            return None, 0, "moving creatures are not permanent map landmarks"
        if _TRIVIAL_TILE.search(clean):
            return None, 0, "common terrain (tree/stone/wall/grass) is not a world landmark"
    if unseen := _unseen_coords(clean, seen_text):
        return None, -1, f"names a place no branch was given: {', '.join(unseen[:3])}"
    if wrong := ladders_wrong(clean, game_text):
        return None, -1, f"says a ladder at {', '.join(wrong[:2])}: the game has none there"
    if (";" in clean and len(_PLACE.findall(clean)) >= 2) or len(_FLOOR_PLACE.findall(clean)) >= 3:
        return None, 0, "list only one landmark coordinate per line"
    if _landmark_dup(clean, existing_landmarks):
        return None, 0, "already in LANDMARKS"
    if why := _over_floor_cap(clean, existing_landmarks):
        return None, 0, why
    return clean, 0, ""


def check_board_lesson(
    text: str,
    existing_lessons: list[str],
    seen_text: str,
    game_text: str,
    played_turns: int = 10**6,
    sample_places: set[tuple[str, str]] = frozenset(),
    seen_places: set[tuple[str, str]] = frozenset(),
    limits: BoardLimits = BoardLimits(),
    sample_texts: tuple[str, ...] = (),
) -> tuple[str | None, int, str]:
    """Deterministic check of a proposed board LESSON: returns (cleaned_or_None, score_if_rejected, why)."""
    clean = re.sub(r"^\s*(?:LESSONS?\s*:\s*|[-*]\s*)", "", re.sub(r"\s+", " ", text or "").strip(), flags=re.IGNORECASE).strip()
    if not clean:
        return None, 0, "empty"
    words = clean.split()
    if len(words) < 4:
        return None, 0, "too short to be a lesson"
    if len(words) > limits.lesson_words:
        return None, 0, f"over {limits.lesson_words} words"
    if _copies_example(clean, sample_places, seen_places):
        return None, 0, "the place of the request's example"
    if _copies_example_text(clean, sample_texts):
        return None, 0, "copies the request's example"
    if unseen := _unseen_coords(clean, seen_text):
        return None, -1, f"names a place no branch was given: {', '.join(unseen[:3])}"
    if wrong := ladders_wrong(clean, game_text):
        return None, -1, f"says a ladder at {', '.join(wrong[:2])}: the game has none there"
    if turns_claimed(clean) > played_turns:
        return None, 0, f"says {turns_claimed(clean)} turns: the segment had {played_turns}"
    if _EPHEMERAL_LESSON.search(clean):
        return None, 0, "ephemeral single-try position/inventory state is not a shared world lesson"
    if is_transient_mob_lesson(clean):
        return None, 0, "transient F0 mob-coordinate sighting is not a permanent world lesson"
    if _lesson_dup(clean, existing_lessons):
        return None, 0, "already in LESSONS"
    return clean, 0, ""


def _landmark_floor(text: str) -> int:
    m = _FLOOR_PLACE.search(text or "")
    return int(m.group(1)) if m else 0


def apply_board_updates(
    briefs: JsonFile,
    *,
    milestone: str | None = None,
    landmarks: list[str] = (),
    lessons: list[str] = (),
    reached: set[str] = frozenset(),
    names: list[str] | None = None,
    limits: BoardLimits = BoardLimits(),
    node: str | None = None,
) -> dict[str, Any]:
    """Merge accepted MILESTONE / LANDMARKS / LESSONS into the world's shared board under lock.
    Returns counts of what entered and the new version."""
    from craftax_env.adherence import FLOOR_ENTRY

    floor_rank = {a: i for i, a in enumerate(FLOOR_ENTRY) if a}

    def change(doc: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        board = board_of(doc)
        added_ms = False
        added_lm: list[str] = []
        added_ls: list[str] = []
        evicted: list[str] = []
        if milestone:
            cur_ms = board["milestone"]
            regress = False
            if cur_ms and names:
                cur_g = goal_of(f"MILESTONE: {cur_ms}", names)
                new_g = goal_of(f"MILESTONE: {milestone}", names)
                if cur_g in floor_rank and new_g in floor_rank and floor_rank[new_g] < floor_rank[cur_g]:
                    regress = True
            if not regress and milestone != cur_ms:
                board["milestone"] = milestone
                added_ms = True
        for lm in landmarks:
            if _landmark_dup(lm, board["landmarks"]):
                continue
            if _over_floor_cap(lm, board["landmarks"]):
                continue
            board["landmarks"].append(lm)
            added_lm.append(lm)
            while len(board["landmarks"]) > limits.max_landmarks:
                # evict unpinned, shallowest-floor, oldest landmarks first; down-ladders & enchantment tables stay pinned
                lms = board["landmarks"]
                idx = min(range(len(lms)), key=lambda i: (_is_pinned_landmark(lms[i]), _landmark_floor(lms[i]), i))
                evicted.append(f"landmark:{lms.pop(idx)}")
        for ls in lessons:
            if _lesson_dup(ls, board["lessons"]):
                continue
            board["lessons"].append(ls)
            added_ls.append(ls)
            while len(board["lessons"]) > limits.max_lessons:
                # oldest out first, and never the lesson this update just added. (Until 2026-12-19 the lowest floor
                # went first and a lesson naming no floor counted as the deepest: 25% of admitted lessons left in the
                # update that added them and the boards kept only lines with no floor in them.)
                evicted.append(f"lesson:{board['lessons'].pop(0)}")
        if not (added_ms or added_lm or added_ls):
            return {"changed": False, "version": int(doc.get("version", 0)), "milestone": False,
                    "landmarks": 0, "lessons": 0}, []
        ver = int(doc.get("version", 0)) + 1
        text = render_board(board)
        doc.update(board=board, text=text, version=ver, node=node, at=time.time())
        row = {"version": ver, "node": node, "milestone": milestone if added_ms else None,
               "landmarks_added": added_lm, "lessons_added": added_ls,
               **({"evicted": evicted} if evicted else {}), "text": text}
        return {"changed": True, "version": ver, "milestone": added_ms,
                "landmarks": len(added_lm), "lessons": len(added_ls)}, [row]

    return briefs.update(change)


# --- code-written MILESTONE and LANDMARKS (`world_board_code_ml = True`) ----------------------
# Code maintains MILESTONE and LANDMARKS deterministically from the union of all branches' seen maps
# (zero hallucinations, zero branch-specific kill/inventory leakage), while the policy writes LESSONS only.

# (kind, priority, per_floor_cap, cluster_radius, pinned, label)
_CODE_LM_SPECS: dict[str, tuple[int, int, int, bool, str]] = {
    "ladder_down":  (0, 1, 0, True,  "down-ladder"),
    "ladder_up":    (1, 1, 0, True,  "up-ladder"),
    "enchant_fire": (2, 2, 0, True,  "fire enchantment table"),
    "enchant_ice":  (2, 2, 0, True,  "ice enchantment table"),
    "necromancer":  (2, 1, 0, True,  "necromancer"),
    "grave":        (3, 3, 0, True,  "grave"),
    "chest":        (3, 4, 0, False, "chest"),
    "fountain":     (4, 3, 0, False, "fountain"),
    "diamond":      (5, 3, 2, False, "diamond vein"),
    "sapphire":     (5, 2, 2, False, "sapphire vein"),
    "ruby":         (5, 2, 2, False, "ruby vein"),
    "iron":         (6, 2, 2, False, "iron vein"),
    "coal":         (7, 2, 2, False, "coal vein"),
    "water":        (8, 1, 2, False, "water"),
    "lava":         (9, 1, 2, False, "lava"),
}


def _pack_mask(mask_2d: Any) -> str:
    import numpy as np

    arr = np.asarray(mask_2d, dtype=np.uint8).reshape(-1)
    return base64.b64encode(np.packbits(arr).tobytes()).decode("ascii")


def _unpack_mask(b64: str, shape: tuple[int, int]) -> Any:
    import numpy as np

    h, w = shape
    raw = np.frombuffer(base64.b64decode(b64.encode("ascii")), dtype=np.uint8)
    bits = np.unpackbits(raw)[: h * w]
    return bits.reshape((h, w)).astype(bool)


def _cluster_points(pts: list[tuple[int, int]], anchor: tuple[int, int], radius: int, limit: int) -> list[tuple[int, int]]:
    """Rank (row, col) points nearest `anchor` (Chebyshev) and greedily drop points within `radius` of a kept one."""
    ranked = sorted(set(pts), key=lambda rc: (max(abs(rc[0] - anchor[0]), abs(rc[1] - anchor[1])), rc[0], rc[1]))
    picks: list[tuple[int, int]] = []
    for r, c in ranked:
        if radius > 0 and any(max(abs(r - a), abs(c - b)) <= radius for a, b in picks):
            continue
        picks.append((r, c))
        if len(picks) >= limit:
            break
    return picks


def _format_code_landmark(floor: int, kind: str, row: int, col: int) -> str:
    from craftax_env.glyph import FLOOR_NAMES

    if kind == "ladder_down" and floor + 1 < len(FLOOR_NAMES):
        label = f"down-ladder to F{floor + 1} ({FLOOR_NAMES[floor + 1]})"
    elif kind == "ladder_up" and floor > 0:
        label = f"up-ladder to F{floor - 1} ({FLOOR_NAMES[floor - 1]})"
    else:
        label = _CODE_LM_SPECS[kind][4]
    return f"F{floor} ({row},{col}): {label}"


def extract_code_board_obs(
    game: Any,
    explored: Any,
    *,
    map_before: Any = None,
    item_map_before: Any = None,
) -> dict[str, Any]:
    """Extract a compact, JSON-serializable snapshot of all permanent landmarks and explored cells this branch saw.
    Pass `map_before` / `item_map_before` (from segment start) so chests opened or ores mined during this segment
    still register as permanent map landmarks of the seed for other branches."""
    import craftax.craftax.constants as C
    import numpy as np

    exp = np.asarray(explored, dtype=bool)
    n_floors, h, w = exp.shape
    maps = [np.asarray(game.state.map)]
    imaps = [np.asarray(game.state.item_map)]
    if map_before is not None:
        maps.append(np.asarray(map_before))
    if item_map_before is not None:
        imaps.append(np.asarray(item_map_before))

    block_kinds: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("enchant_fire", (C.BlockType.ENCHANTMENT_TABLE_FIRE.value,)),
        ("enchant_ice", (C.BlockType.ENCHANTMENT_TABLE_ICE.value,)),
        ("necromancer", (C.BlockType.NECROMANCER.value, C.BlockType.NECROMANCER_VULNERABLE.value)),
        ("grave", (C.BlockType.GRAVE.value, C.BlockType.GRAVE2.value, C.BlockType.GRAVE3.value)),
        ("chest", (C.BlockType.CHEST.value,)),
        ("fountain", (C.BlockType.FOUNTAIN.value,)),
        ("diamond", (C.BlockType.DIAMOND.value,)),
        ("sapphire", (C.BlockType.SAPPHIRE.value,)),
        ("ruby", (C.BlockType.RUBY.value,)),
        ("iron", (C.BlockType.IRON.value,)),
        ("coal", (C.BlockType.COAL.value,)),
        ("water", (C.BlockType.WATER.value,)),
        ("lava", (C.BlockType.LAVA.value,)),
    )

    landmarks: list[list[Any]] = []  # [floor, kind, row, col]
    explored_b64: dict[str, str] = {}
    for f in range(n_floors):
        seen = exp[f]
        if not seen.any():
            continue
        explored_b64[str(f)] = _pack_mask(seen)
        up_mask = np.zeros((h, w), dtype=bool)
        down_mask = np.zeros((h, w), dtype=bool)
        for im in imaps:
            imf = im[f]
            up_mask |= imf == C.ItemType.LADDER_UP.value
            down_mask |= np.isin(imf, [C.ItemType.LADDER_DOWN.value, C.ItemType.LADDER_DOWN_BLOCKED.value])
        up_pts = [(int(r), int(c)) for r, c in np.argwhere(up_mask & seen)]
        down_pts = [(int(r), int(c)) for r, c in np.argwhere(down_mask & seen)]
        anchor = up_pts[0] if up_pts else (h // 2, w // 2)
        for r, c in down_pts[:1]:
            landmarks.append([f, "ladder_down", r, c])
        for r, c in up_pts[:1]:
            landmarks.append([f, "ladder_up", r, c])
        for kind, vals in block_kinds:
            _, cap, radius, _, _ = _CODE_LM_SPECS[kind]
            bm = np.zeros((h, w), dtype=bool)
            for m in maps:
                bm |= np.isin(m[f], vals)
            pts = [(int(r), int(c)) for r, c in np.argwhere(bm & seen)]
            if not pts:
                continue
            # Keep up to max(cap * 3, 6) clustered patches per branch so merging with a later up-ladder anchor stays accurate
            kept = _cluster_points(pts, anchor, radius, max(cap * 3, 6))
            for r, c in kept:
                landmarks.append([f, kind, r, c])

    deep = max(deepest_floor(game.achievements), int(game.floor))
    return {
        "deepest_floor": deep,
        "shape": [h, w],
        "explored_b64": explored_b64,
        "landmarks": landmarks,
    }


def _unexplored_hint(seen_2d: Any) -> str:
    """Summarize % explored and the top 1-2 most unseen map quadrants on a floor (zero oracle info)."""
    import numpy as np

    seen = np.asarray(seen_2d, dtype=bool)
    h, w = seen.shape
    pct = int(round(100.0 * float(seen.mean())))
    mh, mw = h // 2, w // 2
    quads = [
        (f"NW (rows 0-{mh - 1}, cols 0-{mw - 1})", int((~seen[:mh, :mw]).sum())),
        (f"NE (rows 0-{mh - 1}, cols {mw}-{w - 1})", int((~seen[:mh, mw:]).sum())),
        (f"SW (rows {mh}-{h - 1}, cols 0-{mw - 1})", int((~seen[mh:, :mw]).sum())),
        (f"SE (rows {mh}-{h - 1}, cols {mw}-{w - 1})", int((~seen[mh:, mw:]).sum())),
    ]
    quads.sort(key=lambda kv: (-kv[1], kv[0]))
    top = [name for name, cnt in quads[:2] if cnt >= max(40, (h * w) // 32)]
    if top:
        return f"{pct}% explored; most unseen in {', '.join(top)}"
    return f"{pct}% explored"


def build_code_milestone(
    deepest: int,
    selected_landmarks: list[tuple[int, str, int, int]],
    explored_union: dict[int, Any],
) -> str:
    """Build the deterministic, world-invariant MILESTONE line (zero per-try kill/inventory/position leakage)."""
    from craftax_env.adherence import FLOOR_ENTRY
    from craftax_env.glyph import FLOOR_NAMES, LAST_FLOOR

    if deepest >= LAST_FLOOR:
        return f"defeat_necromancer (F{LAST_FLOOR} {FLOOR_NAMES[LAST_FLOOR]}): destroy graves and defeat the Necromancer on F{LAST_FLOOR}."
    target_fl = deepest + 1
    goal = FLOOR_ENTRY[target_fl] if target_fl < len(FLOOR_ENTRY) else f"enter_floor_{target_fl}"
    target_name = FLOOR_NAMES[target_fl] if target_fl < len(FLOOR_NAMES) else f"Floor {target_fl}"
    down_by_fl = {f: f"F{f} ({r},{c})" for f, k, r, c in selected_landmarks if k == "ladder_down"}
    cur_loc = down_by_fl.get(deepest)

    if deepest == 0:
        if cur_loc:
            return f"{goal} (F1 {target_name}): open F0 down-ladder is at {cur_loc} — stand on it and DESCEND when ready."
        hint = _unexplored_hint(explored_union[0]) if 0 in explored_union else "0% explored"
        return f"{goal} (F1 {target_name}): F0 down-ladder not seen yet ({hint}) — explore unseen F0 ground to find it and DESCEND."

    prev_steps = [down_by_fl.get(f, f"F{f} down-ladder (unseen)") for f in range(deepest)]
    route = " -> ".join(prev_steps)
    kills_note = " (8 kills/floor on F1+)" if deepest >= 2 else ""
    if cur_loc:
        return (f"{goal} (F{target_fl} {target_name}): via {route}{kills_note} to F{deepest}; "
                f"kill 8 monsters on F{deepest} to open down-ladder at {cur_loc}, then DESCEND.")
    hint = _unexplored_hint(explored_union[deepest]) if deepest in explored_union else "0% explored"
    return (f"{goal} (F{target_fl} {target_name}): via {route}{kills_note} to F{deepest}; "
            f"kill 8 monsters on F{deepest} and find F{deepest}'s down-ladder ({hint}; light dark rooms with torches), then DESCEND.")


def merge_code_board(
    prev_state: dict[str, Any] | None,
    obs_list: list[dict[str, Any]],
    *,
    max_landmarks: int = 24,
) -> tuple[str, list[str], dict[str, Any]]:
    """Merge branch observations into persisted `code_state` and render (milestone, landmarks, new_code_state)."""
    import numpy as np

    prev = prev_state if isinstance(prev_state, dict) else {}
    shape_raw = prev.get("shape") or next((o.get("shape") for o in obs_list if o.get("shape")), [48, 48])
    shape = (int(shape_raw[0]), int(shape_raw[1]))
    h, w = shape

    deepest = int(prev.get("deepest_floor", 0))
    explored_union: dict[int, Any] = {}
    for fk, b64 in (prev.get("explored_b64") or {}).items():
        explored_union[int(fk)] = _unpack_mask(b64, shape)

    raw_pts: dict[tuple[int, str], set[tuple[int, int]]] = {}
    for entry in (prev.get("raw_landmarks") or []):
        if len(entry) == 4 and entry[1] in _CODE_LM_SPECS:
            raw_pts.setdefault((int(entry[0]), str(entry[1])), set()).add((int(entry[2]), int(entry[3])))

    for obs in obs_list:
        if not isinstance(obs, dict):
            continue
        deepest = max(deepest, int(obs.get("deepest_floor", 0)))
        for fk, b64 in (obs.get("explored_b64") or {}).items():
            f = int(fk)
            m = _unpack_mask(b64, shape)
            explored_union[f] = m if f not in explored_union else (explored_union[f] | m)
        for entry in (obs.get("landmarks") or []):
            if len(entry) == 4 and entry[1] in _CODE_LM_SPECS:
                raw_pts.setdefault((int(entry[0]), str(entry[1])), set()).add((int(entry[2]), int(entry[3])))

    floors_present = sorted(set(explored_union.keys()) | {f for f, _ in raw_pts})
    anchors: dict[int, tuple[int, int]] = {}
    for f in floors_present:
        ups = sorted(raw_pts.get((f, "ladder_up"), ()))
        anchors[f] = ups[0] if ups else (h // 2, w // 2)

    # Per-floor clustered selection (and compact raw_landmarks persistence)
    candidates: list[tuple[int, str, int, int, int, bool, int]] = []  # (floor, kind, r, c, prio, pinned, rank_in_kind)
    compact_raw: list[list[Any]] = []
    for f in floors_present:
        anchor = anchors[f]
        for kind, (prio, cap, radius, pinned, _) in _CODE_LM_SPECS.items():
            pts = list(raw_pts.get((f, kind), ()))
            if not pts:
                continue
            kept_raw = _cluster_points(pts, anchor, radius, max(cap * 3, 6))
            for r, c in kept_raw:
                compact_raw.append([f, kind, r, c])
            for rank_i, (r, c) in enumerate(kept_raw[:cap]):
                candidates.append((f, kind, r, c, prio, pinned, rank_i))

    # Enforce global max_landmarks: keep all pinned items first, then high-value (prio<=5) & deeper floors before common resources
    if len(candidates) > max_landmarks:
        by_keep = sorted(
            candidates,
            key=lambda x: (not x[5], x[4] >= 6, -x[0], x[4], x[6], x[2], x[3]),
        )
        candidates = by_keep[:max_landmarks]

    # Render ordered cleanly by (floor, priority, row, col)
    candidates.sort(key=lambda x: (x[0], x[4], x[2], x[3]))
    selected = [(f, kind, r, c) for f, kind, r, c, _, _, _ in candidates]
    landmark_lines = [_format_code_landmark(f, kind, r, c) for f, kind, r, c in selected]
    milestone = build_code_milestone(deepest, selected, explored_union)

    new_state = {
        "deepest_floor": deepest,
        "shape": [h, w],
        "explored_b64": {str(f): _pack_mask(explored_union[f]) for f in sorted(explored_union)},
        "raw_landmarks": compact_raw,
    }
    return milestone, landmark_lines, new_state


def apply_code_board_updates(
    briefs: JsonFile,
    *,
    obs_list: list[dict[str, Any]],
    lessons: list[str] = (),
    limits: BoardLimits = BoardLimits(),
    node: str | None = None,
) -> dict[str, Any]:
    """Deterministically update MILESTONE and LANDMARKS from `obs_list` and merge approved `lessons` under lock."""
    def change(doc: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        board = board_of(doc)
        old_ms = board["milestone"]
        old_lms = list(board["landmarks"])
        prev_state = doc.get("code_state")
        new_ms, new_lms, new_state = (
            merge_code_board(prev_state, obs_list, max_landmarks=limits.max_landmarks)
            if obs_list else (old_ms, old_lms, prev_state)
        )
        added_ls: list[str] = []
        evicted: list[str] = []
        for ls in lessons:
            if _lesson_dup(ls, board["lessons"]):
                continue
            board["lessons"].append(ls)
            added_ls.append(ls)
            while len(board["lessons"]) > limits.max_lessons:
                evicted.append(f"lesson:{board['lessons'].pop(0)}")

        ms_changed = bool(obs_list) and new_ms != old_ms
        lms_changed = bool(obs_list) and new_lms != old_lms
        state_changed = bool(obs_list) and new_state != prev_state
        if obs_list:
            board["milestone"] = new_ms
            board["landmarks"] = new_lms
            doc["code_state"] = new_state

        if not (ms_changed or lms_changed or added_ls):
            return {"changed": state_changed, "version": int(doc.get("version", 0)),
                    "milestone": False, "landmarks": 0, "lessons": 0}, []

        ver = int(doc.get("version", 0)) + 1
        text = render_board(board)
        doc.update(board=board, text=text, version=ver, node=node, at=time.time())
        added_lms = [x for x in new_lms if x not in old_lms]
        row = {"version": ver, "node": node, "code_ml": True,
               "milestone": new_ms if ms_changed else None,
               "landmarks_added": added_lms, "lessons_added": added_ls,
               **({"evicted": evicted} if evicted else {}), "text": text}
        return {"changed": True, "version": ver, "milestone": ms_changed,
                "landmarks": len(added_lms), "lessons": len(added_ls)}, [row]

    return briefs.update(change)


def apply_board_ops(
    briefs: JsonFile,
    ops: dict[str, Any],
    *,
    seen_text: str,
    game_text: str,
    reached: set[str],
    floor_entries: tuple[str, ...] = (),
    names: list[str] | None = None,
    default_floor: int | None = None,
    played_turns: int = 10**6,
    base_revs: dict[str, int] | None = None,
    limits: BoardLimits = BoardLimits(),
    max_ops_per_kind: tuple[int, int, int] = (2, 2, 2),
    code_obs: list[dict[str, Any]] | None = None,
    node: str | None = None,
) -> dict[str, Any]:
    """Validate and apply judge-curated board patch (`milestone`, `landmarks`, `lessons` add/update/drop ops)
    under lock with strict zero-leak coordinate checks, pinned-landmark protection, survival-lesson cap,
    optional `code_obs` (`world_board_code_ml=True`), and per-entry `rev` concurrency."""
    from craftax_env.adherence import FLOOR_ENTRY

    names = list(names) if names is not None else []
    floor_rank = {a: i for i, a in enumerate(FLOOR_ENTRY) if a}
    max_add, max_upd, max_drop = max_ops_per_kind
    use_code_ml = code_obs is not None

    def change(doc: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        st = board_state_of(doc)
        lm_items = st["landmark_items"]
        ls_items = st["lesson_items"]
        refused: list[dict[str, Any]] = []
        applied: dict[str, list[Any]] = {
            "lm_add": [], "lm_update": [], "lm_drop": [],
            "ls_add": [], "ls_update": [], "ls_drop": [],
        }
        evicted: list[str] = []
        added_ms = False
        new_ms: str | None = None
        code_lms_changed = False
        code_state_changed = False

        # Helper: check per-entry rev for concurrency safety (`WORLD_INFLIGHT=2`)
        def _rev_ok(item: dict[str, Any]) -> bool:
            if base_revs is None:
                return True
            return base_revs.get(item["id"]) == int(item["rev"])

        if use_code_ml:
            # Deterministic code-written MILESTONE and LANDMARKS from seen map union
            old_ms = st["milestone"]
            old_lm_texts = [x["text"] for x in lm_items]
            prev_state = doc.get("code_state")
            if code_obs:
                merged_ms, merged_lms, new_state = merge_code_board(
                    prev_state, code_obs, max_landmarks=limits.max_landmarks,
                )
                code_state_changed = new_state != prev_state
                doc["code_state"] = new_state
                if merged_ms != old_ms:
                    st["milestone"] = merged_ms
                    new_ms = merged_ms
                    added_ms = True
                if merged_lms != old_lm_texts:
                    code_lms_changed = True
                    # Rebuild landmark_items cleanly from deterministic code output
                    st["landmark_items"] = [{"id": f"L{i}", "rev": 1, "text": t} for i, t in enumerate(merged_lms, 1)]
                    st["next_lm"] = len(merged_lms) + 1
                    lm_items = st["landmark_items"]
                    for t in merged_lms:
                        if t not in old_lm_texts:
                            applied["lm_add"].append({"id": "code", "text": t})
        else:
            # 1. Judge-curated Milestone
            raw_ms = ops.get("milestone")
            if isinstance(raw_ms, str) and raw_ms.strip() and raw_ms.strip().lower() not in ("keep", "none", "null"):
                clean_ms, _, why_ms = check_board_milestone(
                    raw_ms, st["milestone"], seen_text, reached, floor_entries, game_text, names, limits=limits,
                )
                if clean_ms is None:
                    refused.append({"kind": "milestone", "op": "set", "text": raw_ms.strip()[:160], "why": why_ms})
                else:
                    regress = False
                    if st["milestone"]:
                        cur_g = goal_of(f"MILESTONE: {st['milestone']}", names)
                        new_g = goal_of(f"MILESTONE: {clean_ms}", names)
                        if cur_g in floor_rank and new_g in floor_rank and floor_rank[new_g] < floor_rank[cur_g]:
                            regress = True
                    if regress:
                        refused.append({"kind": "milestone", "op": "set", "text": clean_ms, "why": "regresses milestone floor"})
                    elif clean_ms != st["milestone"]:
                        st["milestone"] = clean_ms
                        new_ms = clean_ms
                        added_ms = True

            # 2. Judge-curated Landmarks
            raw_lm_ops = ops.get("landmarks") if isinstance(ops.get("landmarks"), list) else []
            lm_updates = [x for x in raw_lm_ops if isinstance(x, dict) and str(x.get("op") or "").lower() == "update"]
            lm_drops = [x for x in raw_lm_ops if isinstance(x, dict) and str(x.get("op") or "").lower() == "drop"]
            lm_adds = [x for x in raw_lm_ops if isinstance(x, dict) and str(x.get("op") or "").lower() == "add"]

            valid_lm_adds: list[str] = []
            pinned_add_floors: set[int] = set()
            for op in lm_adds:
                if len(valid_lm_adds) >= max_add:
                    refused.append({"kind": "landmark", "op": "add", "text": str(op.get("text") or "")[:160], "why": f"over per-call cap ({max_add})"})
                    continue
                txt = str(op.get("text") or "")
                clean, _, why = check_board_landmark(txt, [], seen_text, game_text, default_floor=default_floor, limits=limits)
                if clean is None:
                    refused.append({"kind": "landmark", "op": "add", "text": txt[:160], "why": why})
                else:
                    valid_lm_adds.append(clean)
                    if _is_pinned_landmark(clean):
                        pinned_add_floors.add(_landmark_floor(clean))

            n_lm_upd = 0
            for op in lm_updates:
                iid = str(op.get("id") or "").strip().upper()
                txt = str(op.get("text") or "")
                if n_lm_upd >= max_upd:
                    refused.append({"kind": "landmark", "op": "update", "id": iid, "text": txt[:160], "why": f"over per-call cap ({max_upd})"})
                    continue
                target = next((x for x in lm_items if x["id"] == iid), None)
                if target is None:
                    refused.append({"kind": "landmark", "op": "update", "id": iid, "text": txt[:160], "why": "id not found"})
                    continue
                if not _rev_ok(target):
                    refused.append({"kind": "landmark", "op": "update", "id": iid, "text": txt[:160], "why": "concurrently modified"})
                    continue
                others = [x["text"] for x in lm_items if x["id"] != iid]
                clean, _, why = check_board_landmark(txt, others, seen_text, game_text, default_floor=default_floor, limits=limits)
                if clean is None:
                    refused.append({"kind": "landmark", "op": "update", "id": iid, "text": txt[:160], "why": why})
                    continue
                if _is_pinned_landmark(target["text"]) and not _is_pinned_landmark(clean) and not ladders_wrong(target["text"], game_text):
                    refused.append({"kind": "landmark", "op": "update", "id": iid, "text": clean, "why": "cannot overwrite pinned landmark with unpinned entry"})
                    continue
                if clean != target["text"]:
                    old_txt = target["text"]
                    target["text"] = clean
                    target["rev"] = int(target["rev"]) + 1
                    n_lm_upd += 1
                    applied["lm_update"].append({"id": iid, "old": old_txt, "text": clean})

            n_lm_drop = 0
            for op in lm_drops:
                iid = str(op.get("id") or "").strip().upper()
                if n_lm_drop >= max_drop:
                    refused.append({"kind": "landmark", "op": "drop", "id": iid, "why": f"over per-call cap ({max_drop})"})
                    continue
                target = next((x for x in lm_items if x["id"] == iid), None)
                if target is None:
                    continue
                if not _rev_ok(target):
                    refused.append({"kind": "landmark", "op": "drop", "id": iid, "why": "concurrently modified"})
                    continue
                if _is_pinned_landmark(target["text"]):
                    fl = _landmark_floor(target["text"])
                    if not ladders_wrong(target["text"], game_text) and fl not in pinned_add_floors:
                        refused.append({"kind": "landmark", "op": "drop", "id": iid, "why": "pinned landmark (down-ladder/enchantment table) protected from drop"})
                        continue
                lm_items.remove(target)
                n_lm_drop += 1
                applied["lm_drop"].append({"id": iid, "text": target["text"], "why": str(op.get("why") or "")[:120]})

            for clean in valid_lm_adds:
                existing_lms = [x["text"] for x in lm_items]
                if _landmark_dup(clean, existing_lms):
                    refused.append({"kind": "landmark", "op": "add", "text": clean, "why": "already in LANDMARKS"})
                    continue
                if why_cap := _over_floor_cap(clean, existing_lms):
                    refused.append({"kind": "landmark", "op": "add", "text": clean, "why": why_cap})
                    continue
                lid = f"L{int(st['next_lm'])}"
                st["next_lm"] = int(st["next_lm"]) + 1
                lm_items.append({"id": lid, "rev": 1, "text": clean})
                applied["lm_add"].append({"id": lid, "text": clean})
                while len(lm_items) > limits.max_landmarks:
                    idx = min(range(len(lm_items)), key=lambda i: (_is_pinned_landmark(lm_items[i]["text"]), _landmark_floor(lm_items[i]["text"]), i))
                    gone = lm_items.pop(idx)
                    evicted.append(f"landmark:{gone['id']}:{gone['text']}")

        # 3. Judge-curated Lessons (drop -> update -> add, enforcing max_survival_lessons cap)
        raw_ls_ops = ops.get("lessons") if isinstance(ops.get("lessons"), list) else []
        ls_updates = [x for x in raw_ls_ops if isinstance(x, dict) and str(x.get("op") or "").lower() == "update"]
        ls_drops = [x for x in raw_ls_ops if isinstance(x, dict) and str(x.get("op") or "").lower() == "drop"]
        ls_adds = [x for x in raw_ls_ops if isinstance(x, dict) and str(x.get("op") or "").lower() == "add"]

        n_ls_drop = 0
        for op in ls_drops:
            iid = str(op.get("id") or "").strip().upper()
            if n_ls_drop >= max_drop:
                refused.append({"kind": "lesson", "op": "drop", "id": iid, "why": f"over per-call cap ({max_drop})"})
                continue
            target = next((x for x in ls_items if x["id"] == iid), None)
            if target is None:
                continue
            if not _rev_ok(target):
                refused.append({"kind": "lesson", "op": "drop", "id": iid, "why": "concurrently modified"})
                continue
            ls_items.remove(target)
            n_ls_drop += 1
            applied["ls_drop"].append({"id": iid, "text": target["text"], "why": str(op.get("why") or "")[:120]})

        n_ls_upd = 0
        for op in ls_updates:
            iid = str(op.get("id") or "").strip().upper()
            txt = str(op.get("text") or "")
            if n_ls_upd >= max_upd:
                refused.append({"kind": "lesson", "op": "update", "id": iid, "text": txt[:160], "why": f"over per-call cap ({max_upd})"})
                continue
            target = next((x for x in ls_items if x["id"] == iid), None)
            if target is None:
                refused.append({"kind": "lesson", "op": "update", "id": iid, "text": txt[:160], "why": "id not found"})
                continue
            if not _rev_ok(target):
                refused.append({"kind": "lesson", "op": "update", "id": iid, "text": txt[:160], "why": "concurrently modified"})
                continue
            others = [x["text"] for x in ls_items if x["id"] != iid]
            clean, _, why = check_board_lesson(txt, others, seen_text, game_text, played_turns=played_turns, limits=limits)
            if clean is None:
                refused.append({"kind": "lesson", "op": "update", "id": iid, "text": txt[:160], "why": why})
                continue
            if (limits.max_survival_lessons > 0 and is_survival_lesson(clean) and not is_survival_lesson(target["text"])
                    and sum(1 for x in ls_items if is_survival_lesson(x["text"])) >= limits.max_survival_lessons):
                refused.append({"kind": "lesson", "op": "update", "id": iid, "text": clean, "why": f"survival/vitals lesson cap ({limits.max_survival_lessons}) reached"})
                continue
            if clean != target["text"]:
                old_txt = target["text"]
                target["text"] = clean
                target["rev"] = int(target["rev"]) + 1
                n_ls_upd += 1
                applied["ls_update"].append({"id": iid, "old": old_txt, "text": clean})

        n_ls_add = 0
        for op in ls_adds:
            txt = str(op.get("text") or "")
            if n_ls_add >= max_add:
                refused.append({"kind": "lesson", "op": "add", "text": txt[:160], "why": f"over per-call cap ({max_add})"})
                continue
            existing_lss = [x["text"] for x in ls_items]
            clean, _, why = check_board_lesson(txt, existing_lss, seen_text, game_text, played_turns=played_turns, limits=limits)
            if clean is None:
                refused.append({"kind": "lesson", "op": "add", "text": txt[:160], "why": why})
                continue
            if (limits.max_survival_lessons > 0 and is_survival_lesson(clean)
                    and sum(1 for x in ls_items if is_survival_lesson(x["text"])) >= limits.max_survival_lessons):
                refused.append({"kind": "lesson", "op": "add", "text": clean, "why": f"survival/vitals lesson cap ({limits.max_survival_lessons}) reached"})
                continue
            sid = f"S{int(st['next_ls'])}"
            st["next_ls"] = int(st["next_ls"]) + 1
            ls_items.append({"id": sid, "rev": 1, "text": clean})
            n_ls_add += 1
            applied["ls_add"].append({"id": sid, "text": clean})
            while len(ls_items) > limits.max_lessons:
                gone = ls_items.pop(0)
                evicted.append(f"lesson:{gone['id']}:{gone['text']}")

        changed = added_ms or code_lms_changed or any(applied.values())
        summary = {
            "changed": bool(changed or code_state_changed),
            "version": int(doc.get("version", 0)) + (1 if changed else 0),
            "milestone": added_ms,
            "code_ml": use_code_ml,
            **{k: len(v) for k, v in applied.items()},
            "refused": len(refused),
            **({"refused_items": refused} if refused else {}),
        }
        if not changed:
            return summary, []

        packed = _pack_board(st)
        ver = int(doc.get("version", 0)) + 1
        text = render_board(packed)
        doc.update(board=packed, text=text, version=ver, node=node, at=time.time())
        row = {
            "version": ver, "node": node, "by": "judge_curator", "code_ml": use_code_ml,
            "milestone": new_ms, **applied,
            **({"evicted": evicted} if evicted else {}),
            **({"refused": refused} if refused else {}),
            "text": text,
        }
        return summary, [row]

    return briefs.update(change)
