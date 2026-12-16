"""The rule book (env.rule_book, 2026-12-14; docs/craftax-judge-memory.md).

Memory as compiled reasoning: the judge reads the eight branches of one saved game, and what it concludes is
stored as a rule the game itself can check: a trigger, a short behaviour, and the consequence the behaviour
should have. The game detects the trigger during play and shows the rule on that turn only; the policy decides
what to do with it and works out the steps. Code never names the next action.

One book for every world: a rule such as "below the Overworld, more than half the view dark, torches held ->
place a torch" is true of the game, not of one seed, so a rule learned in one world fires in all of them. A rule
carries no place: its trigger is made of the atoms below (counts, floor, light, ladder, what is near).

A rule's life:
- **trial**: the judge proposed it and it parsed. It is checked every turn and never shown, so its occasions
  give the rate at which its consequence happens with no rule shown, and how often it fires.
- **active**: shown on a random `show_share` of its occasions. Shown and hidden occasions of the same rule
  are the comparison that keeps or drops it; no writer is paid by it.
- **learned**: the policy now gets the consequence as often without the rule as with it. No longer shown,
  still checked and still paid.
- **retired**: fired too often or never, its consequence happens anyway, or showing it did not help.

The `rules` reward pays the consequence of an active or learned rule whether or not the rule was shown, so
the policy is paid for recognising the situation itself, and the shown share can fall as it does.
"""

from __future__ import annotations

import collections
import fcntl
import json
import os
import random
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np

from craftax_env import world

NEAR = 4
"""``near <feature>``: a seen cell of the feature within this many tiles (a square; the view is 9 x 11)."""
ITEMS = ("wood", "stone", "coal", "iron", "diamond", "sapphire", "ruby", "sapling", "arrows", "torches", "books",
         "pickaxe", "sword", "bow", "potions", "armour")
VITALS = ("health", "food", "drink", "energy", "mana")
COUNTS = ITEMS + VITALS + ("kills", "xp", "dark", "floor", "achievements", "seen")
"""What a count atom can name. ``dark``: the percent of the view's cells with no light; ``seen``: the cells this
lineage has seen lit, all floors; ``kills``: monsters killed on the current floor (the ladder needs 8)."""
_ALIAS = {"hp": "health", "torch": "torches", "arrow": "arrows", "book": "books", "potion": "potions", "armor": "armour",
          "thirst": "drink", "hunger": "food", "saplings": "sapling", "diamonds": "diamond", "level": "floor"}
FEATURES = tuple(f for f in world._FEATURES if f not in ("grass", "sand", "path", "ladder"))
"""What ``near <feature>`` can name (world._FEATURES without the ground and the either-way ladder)."""
_FLAGS = {"night": "night", "asleep": "asleep", "ladder open": "ladder_open", "ladder seen": "ladder_seen",
          "on ladder": "on_ladder", "on the ladder": "on_ladder"}
_OPS: dict[str, Callable[[int, int], bool]] = {
    "<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b, ">": lambda a, b: a > b,
    "=": lambda a, b: a == b}
_COUNT = re.compile(r"^([a-z_ ]+?)\s*(<=|>=|==|=|<|>)\s*(\d+)%?$")
_DELTA = re.compile(r"^([a-z_ ]+?)\s+(up|down)(?:\s+(?:by\s+)?(\d+))?$")
_FLOOR = re.compile(r"^(?:on\s+)?f(?:loor\s*)?(\d+)$")
_ENEMY = re.compile(r"^(?:near\s+(?:an?\s+)?enemy|enemy\s+near|enemy\s+in\s+view|enemy\s+within\s+(\d+))$")
_NEAR = re.compile(r"^near\s+(?:an?\s+|the\s+)?(.+)$")

CONDITION_HELP = """\
A condition is one or more parts joined by " and "; "no " in front of a part negates it. The parts the game can check:
- a count compared with a number: {counts}. Examples: energy<=2, torches>=1, kills<8, dark>=50 (dark = the percent \
of the view that is unlit).
- on F<n> (the floor: F0 Overworld, F1 Dungeon, F2 Gnomish Mines, ...), underground (any floor below F0), night, asleep
- ladder open (this floor's down-ladder is open), ladder seen (the agent has seen it), on ladder (standing on it)
- near <feature>: a cell of it the agent has seen within {near} tiles. Features: {features}.
- near enemy (a hostile mob in view), enemy within <n> (within n tiles)
In "done" only, a change since the rule fired: "<count> up <n>" or "<count> down <n>" (seen up 8, energy up 2, \
kills up 1, torches down 1, floor up 1).""".format(counts=", ".join(COUNTS), near=NEAR, features=", ".join(FEATURES))
"""The condition language, as the judge's prompt explains it."""


# --- what the game can check ------------------------------------------------------------------
def facts(game: Any, explored: np.ndarray) -> dict[str, Any]:
    """Everything a condition can ask about the game right now, read once per observation."""
    import craftax.craftax.constants as C

    snap = game.snapshot()
    floor = game.floor
    r, c = (int(v) for v in game.position)
    seen = explored[floor]
    box = (slice(max(0, r - NEAR), r + NEAR + 1), slice(max(0, c - NEAR), c + NEAR + 1))
    near = {f for f in FEATURES if (world._feature_mask(game, floor, f) & seen)[box].any()}
    _, view = game.visible()
    rows, cols = view.shape
    foes = [max(abs(a - r), abs(b - c)) for a, b in game.hostiles(floor) if 0 <= a < rows and 0 <= b < cols and view[a, b]]
    ladder = world._feature_mask(game, floor, "ladder down")
    lit, cells = game.view_light()
    light = getattr(game.state, "light_level", None)
    return {
        "counts": {**snap["items"], **snap["vitals"], "kills": snap["kills"], "xp": snap["xp"],
                   "dark": round(100 * (1 - lit / cells)) if cells else 0, "floor": floor,
                   "achievements": snap["achievements"], "seen": int(explored.sum())},
        "near": near, "enemy": min(foes) if foes else None,
        "night": floor == 0 and light is not None and float(np.asarray(light)) < 0.3,  # the HUD's "Night"
        "asleep": bool(snap["asleep"]),
        "ladder_open": bool(ladder.any()) and (floor == 0 or snap["kills"] >= int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL)),
        "ladder_seen": bool((ladder & seen).any()), "on_ladder": bool(ladder[r, c]),
    }


def _count_name(text: str) -> str | None:
    name = re.sub(r"\s+", "", text.strip().lower())
    name = _ALIAS.get(name, name)
    return name if name in COUNTS else None


def _atom(part: str, deltas: bool) -> tuple | None:
    if part == "dark":
        return ("count", "dark", ">=", 50)
    if part == "underground":
        return ("count", "floor", ">=", 1)
    if part in _FLAGS:
        return ("flag", _FLAGS[part])
    if m := _FLOOR.match(part):
        return ("count", "floor", "=", int(m.group(1)))
    if m := _ENEMY.match(part):
        return ("enemy", int(m.group(1)) if m.group(1) else 99)
    if m := _COUNT.match(part):
        name = _count_name(m.group(1))
        return ("count", name, "=" if m.group(2) == "==" else m.group(2), int(m.group(3))) if name else None
    if (m := _DELTA.match(part)) and (name := _count_name(m.group(1))):  # not "near ladder up": that is a feature
        return ("delta", name, m.group(2), int(m.group(3) or 1)) if deltas else None
    if (name := _count_name(part)) and name not in ("floor", "dark", "seen"):  # "bow", "no bow": at least one held
        return ("count", name, ">=", 1)
    if m := _NEAR.match(part):
        feature = re.sub(r"\s+", " ", m.group(1).strip())
        feature = {"down ladder": "ladder down", "up ladder": "ladder up", "crafting table": "table"}.get(feature, feature)
        feature = feature if feature in FEATURES else feature[:-1] if feature.endswith("s") and feature[:-1] in FEATURES else None
        return ("near", feature) if feature else None
    return None


def parse(text: str, deltas: bool = False) -> list[tuple] | None:
    """``underground and dark>=50 and no near enemy`` -> its atoms; None when any part is not something the game
    can check (the rule is then refused: a trigger the game cannot check would never fire). `deltas`: allow the
    "<count> up <n>" parts of a rule's consequence."""
    text = (text or "").strip().lower()
    # how the policy wrote floors and enemies (2026-12-15): "enemy within 6 on F1", "drink<=2 (F0)", "near enemy within 2"
    text = re.sub(r"\(\s*(f\d)\s*\)", r" and on \1", text)
    text = re.sub(r"(?<!and)(?<!^)\s+on (f\d)\b", r" and on \1", text)
    text = re.sub(r"\bnear (?:an? )?enemy within\b", "enemy within", text)
    text = re.sub(r"\b(no|not) enemy(?! within)\b", r"\1 near enemy", text)
    text = re.sub(r"\bladder (?:is )?not (open|seen)\b", r"no ladder \1", text)
    text = re.sub(r"\s+on any floor\b", "", text)
    # more of its forms (trillium smoke 1575583, 2026-12-16): "table placed", "furnace up 1" (a station stands beside
    # you: near table), "stone_pickaxe>=1", "iron near"
    text = re.sub(r"\b(table|furnace) (?:placed|up 1|\+ ?1)(?![\w.])|\bplaced (?:an? )?(table|furnace)\b", lambda m: f"near {m.group(1) or m.group(2)}", text)
    text = re.sub(r"\b(wood|stone|iron|diamond)_(pickaxe|sword)\b", r"\1 \2", text)
    text = re.sub(r"(?:(?<=^)|(?<=and )|(?<=, ))(" + "|".join(sorted(FEATURES, key=len, reverse=True)) + r") near(?= and|,|$)", r"near \1", text)
    # "iron pickaxe +1": the count is `pickaxe`; "stone pickaxe" held: pickaxe>=2
    text = re.sub(r"\b(?:wood|stone|iron|diamond) (pickaxe|sword)(?=\s*(?:\+|up\b|down\b))", r"\1", text)
    text = re.sub(r"\b(wood|stone|iron|diamond) (pickaxe|sword)\b(?:\s*>=\s*1\b)?(?!\s*[<>=])",
                  lambda m: f"{m.group(2)}>={('wood', 'stone', 'iron', 'diamond').index(m.group(1)) + 1}", text)
    if deltas:
        text = re.sub(r"\b([a-z_]+)\s*\+\s*(\d+)\b", r"\1 up \2", text)  # "pickaxe +1"
    parts = [p.strip() for p in re.split(r"\s+and\s+|\s*[,;&]\s*", text) if p.strip()]
    out: list[tuple] = []
    for p in parts:
        negated = re.match(r"^(?:no|not)\s+(.+)$", p)
        atom = _atom(re.sub(r"\s+", " ", negated.group(1) if negated else p), deltas)
        if atom is None and not negated and out and out[-1][0] == "near":  # "near table and furnace"
            atom = _atom("near " + p, deltas)
        if atom is None:
            _UNREAD.append(p)
            return None
        out.append(("not", atom) if negated else atom)
    return out or None


_UNREAD: collections.deque = collections.deque(maxlen=1)
"""The part the last failed `parse` stopped at (for the reason a writer is given)."""


def _unread() -> str:
    part = _UNREAD[-1] if _UNREAD else ""
    return f": `{part[:60]}` is no part it knows (join parts with \" and \"; no \"or\", no place, no creature name)" if part else ""


def text_of(cond: list[tuple]) -> str:
    """The parsed condition spelled one way, whatever the judge wrote (what the policy reads; the duplicate check)."""
    def one(a: tuple) -> str:
        if a[0] == "not":
            return f"no {one(a[1])}"
        if a[0] == "count":
            return f"on F{a[3]}" if a[1] == "floor" and a[2] == "=" else "underground" if a[1:] == ("floor", ">=", 1) else \
                f"{'HP' if a[1] == 'health' else a[1]}{a[2]}{a[3]}"
        if a[0] == "delta":
            return f"{'HP' if a[1] == 'health' else a[1]} {a[2]} {a[3]}"
        if a[0] == "flag":
            return a[1].replace("_", " ")
        if a[0] == "enemy":
            return "near enemy" if a[1] >= 99 else f"enemy within {a[1]}"
        return f"near {a[1]}"
    return " and ".join(one(a) for a in cond)


def holds(cond: list[tuple], now: dict[str, Any], base: dict[str, Any] | None = None) -> bool:
    """Whether every atom is true of `now` (facts); a delta atom compares with `base`, the facts when the rule fired
    (False without one)."""
    def one(a: tuple) -> bool:
        if a[0] == "not":
            return not one(a[1])
        if a[0] == "count":
            return _OPS[a[2]](now["counts"][a[1]], a[3])
        if a[0] == "delta":
            if base is None:
                return False
            change = now["counts"][a[1]] - base["counts"][a[1]]
            return change >= a[3] if a[2] == "up" else change <= -a[3]
        if a[0] == "flag":
            return bool(now[a[1]])
        if a[0] == "enemy":
            return now["enemy"] is not None and now["enemy"] <= a[1]
        return a[1] in now["near"]
    return all(one(a) for a in cond)


# --- one rule ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Limits:
    """When a rule enters, is shown, and leaves."""

    per_floor: int = 12
    """Active rules per floor tag (the untagged ones count as one more floor)."""
    trials: int = 6
    """Trial rules per floor tag: a full list refuses new proposals until a trial settles."""
    probation: int = 8
    """Closed occasions a trial rule needs before it can turn active."""
    max_rate: float = 0.2
    """A rule that fires on more than this share of the turns it is checked on (after `rate_turns`) is advice,
    not a rule: retired."""
    rate_turns: int = 200
    dead_turns: int = 3000
    """Checked on this many turns with fewer than 3 firings: retired (its situation does not come up)."""
    anyway: float = 0.9
    """A trial rule whose consequence happens this often with nothing shown has no room to help: retired."""
    verdict_n: int = 24
    """Shown and hidden occasions (each) before an active rule is judged by its lift (shown rate - hidden rate)."""
    harm: float = -0.1
    """Lift below this at `verdict_n`: retired."""
    settle_n: int = 72
    """At this many each, a lift of `learned_lift` or less settles the rule: learned if the consequence comes
    `learned_rate` of the time unshown, else retired."""
    learned_lift: float = 0.05
    learned_rate: float = 0.6
    window: int = 144
    """The policy changes under the counts: when a rule's shown or hidden occasions reach this, its four occasion
    counts are halved, so the older half of what was counted weighs half."""
    relapse: float = 0.15
    """A learned rule whose consequence, with nothing shown, falls this far below `learned_rate` is active again."""
    do_chars: int = 200
    why_chars: int = 240
    max_within: int = 16


LIVE = ("trial", "active", "learned")
PAID = ("active", "learned")
_STATS = ("turns", "fired", "moot", "shown", "shown_done", "hidden", "hidden_done", "open")


def check_rule(fields: Any, limits: Limits = Limits()) -> tuple[dict[str, Any] | None, str]:
    """A proposal as the judge wrote it -> (the rule, "") or (None, why it is refused). The trigger and the
    consequence must parse; the behaviour must name at least one action of the game."""
    from craftax_env import glyph

    if not isinstance(fields, dict):
        return None, "not an object"
    # "sword up 1 within 16": the turns belong in "within"; taken from here when that field is missing
    said = re.search(r"(?<!enemy)\s+within\s+(\d+)(?:\s+turns?)?\s*$", str(fields.get("done") or ""), re.I)  # not "no enemy within 2"
    if said:
        fields = {**fields, "done": str(fields["done"])[:said.start()], "within": fields.get("within") or int(said.group(1))}
    _UNREAD.clear()
    when = parse(str(fields.get("when") or ""))
    if when is None:
        return None, "the game cannot check 'when'" + _unread()
    done = parse(str(fields.get("done") or ""), deltas=True)
    if done is None:
        return None, "the game cannot check 'done'" + _unread()
    if any(a[0] == "delta" and a[3] <= 0 for a in done):
        return None, "'done' is true from the start (a change of 0)"
    do = re.sub(r"\s+", " ", str(fields.get("do") or "")).strip()
    if re.search(r"\(\s*\d+\s*,\s*\d+\s*\)", do):
        return None, "'do' names a place: a rule is for every world"
    if not do or len(do) > limits.do_chars:
        return None, f"'do' is empty or over {limits.do_chars} characters"
    if not any(re.search(rf"\b{re.escape(a)}\b", do) for a in (*glyph.ACTION_NAMES, "MOVE")):  # MOVE: any of the four
        return None, "'do' names no action of the game"
    floor = fields.get("floor")
    floor = int(floor) if isinstance(floor, (int, float)) or (isinstance(floor, str) and floor.strip().isdigit()) else None
    if floor is not None and not 0 <= floor <= 8:
        return None, "no such floor"
    try:
        within = int(fields.get("within") or 6)
    except (TypeError, ValueError):
        within = 6
    return {"floor": floor, "when": text_of(when), "do": do, "done": text_of(done),
            "within": max(1, min(limits.max_within, within)),
            "why": re.sub(r"\s+", " ", str(fields.get("why") or "")).strip()[:limits.why_chars]}, ""


def rule_line(rule: dict[str, Any]) -> str:
    """The rule as the turn message shows it on the turn its trigger became true."""
    s = rule.get("stats") or {}
    held = f" It held {s['shown_done']} of the {s['shown']} times it was shown." if s.get("shown", 0) >= 8 else ""
    return (f"[Rule {rule['id']}, now that {rule['when']}] {rule['do']} Done when: {rule['done']}, "
            f"within {rule['within']} turns.{held}")


def rule_row(rule: dict[str, Any]) -> str:
    """The rule as the judge's prompt lists it, with what the game counted."""
    s = rule.get("stats") or {}
    rate = lambda a, b: f"{s.get(a, 0)}/{s.get(b, 0)}"  # noqa: E731
    floor = "any floor" if rule.get("floor") is None else f"F{rule['floor']}"
    return (f"{rule['id']} ({rule['status']}, {floor}) when: {rule['when']} | do: {rule['do']} | done: {rule['done']} "
            f"within {rule['within']} | consequence came {rate('shown_done', 'shown')} shown, "
            f"{rate('hidden_done', 'hidden')} not shown; fired {s.get('fired', 0)} times in {s.get('turns', 0)} turns")


def writer_rules(book: dict[str, Any]) -> str:
    """Every rule in the book that `known_as(..., loose=True)` deduplicates against — live and retired, all floors —
    so the policy writer sees everything it must not repeat."""
    rules = book.get("rules") or []
    lines = [rule_row(r) for r in rules if r.get("status") in LIVE]
    for r in rules:
        if r.get("status") not in LIVE:
            floor = "any floor" if r.get("floor") is None else f"F{r['floor']}"
            lines.append(f"{r['id']} ({r.get('status', 'retired')}, {floor}) when: {r['when']} | do: {r['do']} | done: {r['done']}")
    return "\n".join(lines)


SYSTEM_NOTE = """\
RULES
Some turn messages carry a line that starts with [Rule ...]. A reviewer wrote it from how many earlier games went, \
and the game checked its condition on that turn. It names what to do and how you can tell it is done; the steps \
are yours to work out. Follow it unless what you see now makes it wrong. The same situations come up when no \
rule is shown: act on them then too."""
"""The system prompt's paragraph when the rule book is on."""


STATIC_HEAD = {
    "advice": "ADVICE\nA reviewer wrote these lines from how many earlier games went. Each names a situation and what to do "
              "in it; the steps are yours to work out. Follow a line when its situation comes up, unless what you see "
              "then makes it wrong.",
    "outcome": "WHAT EARLIER GAMES SHOWED\nA reviewer wrote these lines from how many earlier games went.",
}


def static_block(rules: list[dict[str, Any]], form: str) -> str:
    """The active rules as one system-prompt block (`env.rule_form` "advice" / "outcome": the replay test's arms
    against the triggered line); "" with no active rule."""
    shown = [r for r in rules if r["status"] in PAID]
    if not shown:
        return ""
    if form == "advice":
        lines = [f"- When {r['when']}: {r['do']}" for r in shown]
    else:
        lines = [f"- {r['why']}" for r in shown if r.get("why")]
    return "\n".join([STATIC_HEAD[form], *lines]) if lines else ""


# --- the book ---------------------------------------------------------------------------------
class JsonFile:
    """One JSON document shared by every process of a run: read without a lock, changed under one."""

    def __init__(self, path: str, empty: Callable[[], dict[str, Any]]) -> None:
        self.path, self._empty = path, empty
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def read(self) -> dict[str, Any]:
        try:
            with open(self.path) as f:
                return {**self._empty(), **json.load(f)}
        except (FileNotFoundError, json.JSONDecodeError):
            return self._empty()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with open(self.path + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def update(self, change: Callable[[dict[str, Any]], tuple[Any, list[dict[str, Any]]]]) -> Any:
        """`change(doc)` edits the document in place and returns (its result, rows for the log)."""
        with self._locked():
            doc = self.read()
            result, rows = change(doc)
            tmp = f"{self.path}.tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(doc, f)
            os.replace(tmp, self.path)
            if rows:
                with open(self.path + ".log.jsonl", "a") as f:
                    f.writelines(json.dumps({"at": time.time(), **row}) + "\n" for row in rows)
        return result


def open_book(state_dir: str) -> JsonFile:
    """The run's one rule book: ``<state_dir>/rule_book/book.json`` (+ ``.log.jsonl``: every entry and status change)."""
    return JsonFile(os.path.join(state_dir, "rule_book", "book.json"), lambda: {"next": 1, "rules": []})


def _tag(rule: dict[str, Any]) -> Any:
    return rule.get("floor")


def live(book: dict[str, Any], floor: int | None = None) -> list[dict[str, Any]]:
    """The rules still checked; with `floor`, those that can fire there (its own tag or none)."""
    return [r for r in book["rules"] if r["status"] in LIVE and (floor is None or _tag(r) in (None, floor))]


def signature(rule: dict[str, Any]) -> tuple:
    """What makes two rules the same rule: the floor, what the trigger looks at (its thresholds aside) and the
    consequence. `drink<=2 and near water` and `drink<=4 and near water`, both done at `drink up 1`, are one rule:
    the writer re-proposed such pairs in 6 of its first 28 rules."""
    def kind(a: tuple) -> tuple:
        return ("not", kind(a[1])) if a[0] == "not" else (a[0],) if a[0] == "enemy" else (a[0], a[1])
    when = parse(rule["when"]) or []
    return (_tag(rule), tuple(sorted(map(str, {kind(a) for a in when if a[:2] != ("count", "floor")}))), rule["done"])


def _kinds(cond: list[tuple]) -> frozenset:
    """What a condition looks at, its numbers and the floor aside."""
    def kind(a: tuple) -> tuple:
        return ("not", kind(a[1])) if a[0] == "not" else (a[0],) if a[0] == "enemy" else (a[0], a[1])
    return frozenset(map(str, (kind(a) for a in cond if a[:2] != ("count", "floor"))))


def _results(done: list[tuple]) -> frozenset:
    """What a consequence asks for: each count and which way it goes, as a change or as a level (`drink up 2` and
    `drink>=6` are one result, `floor up 1` and `floor down 1` are two); the other atoms as `_kinds` reads them."""
    out = set()
    for a in done:
        if a[0] == "delta":
            out.add((a[1], a[2]))
        elif a[0] == "count":
            out.add((a[1], "up" if a[2] in (">=", ">") else "down" if a[2] in ("<=", "<") else "="))
        else:
            out |= _kinds([a])
    return frozenset(out)


def same_rule(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """`signature` made loose, for a WRITER that is paid for a new rule (`memory_writer = "policy"`): the same rule
    is also one whose consequence asks for the same things (`_results`: `drink up 1`, `drink up 3`, `drink>=6`) and
    whose trigger is the other's with parts added or dropped, on any floor. The policy-written lines of wmguide40
    were paid above the sibling mean for a line the list already held in other words (steps 1-50 -> 151-200:
    "supported, already said" 12% -> 25% of the lines, "supported and new" 3.3% -> 1.5%)."""
    if signature(a) == signature(b):
        return True
    done_a, done_b = _results(parse(a["done"], deltas=True) or []), _results(parse(b["done"], deltas=True) or [])
    when_a, when_b = _kinds(parse(a["when"]) or []), _kinds(parse(b["when"]) or [])
    if done_a != done_b:
        return False
    # the same action for the same result from a trigger that shares a part: `energy<=2 and near water and no near
    # enemy | SLEEP | energy up 2` and `energy<=2 and no near enemy and near stone | SLEEP ... | energy up 2` were
    # both paid in one smoke (Haiku judge, 2026-12-16). With DO the thing it is done to must be the same too.
    if when_a <= when_b or when_b <= when_a:
        return True
    acts = _actions(a["do"]) - {"MOVE"}  # walking there first is no other rule
    near = lambda kinds: {k for k in kinds if k.startswith("('near'")}  # what a DO is done to: water and a fountain are two rules
    return bool(when_a & when_b) and acts == _actions(b["do"]) - {"MOVE"} and ("DO" not in acts or near(when_a) == near(when_b))


def _actions(do: str) -> frozenset:
    """The game actions a rule's `do` names (the four moves as one)."""
    from craftax_env import glyph
    found = {a for a in glyph.ACTION_NAMES if re.search(rf"\b{re.escape(a)}\b", do or "")}
    if re.search(r"\bMOVE\b", do or "") or any(a.startswith("MOVE_") for a in found):
        found = {a for a in found if not a.startswith("MOVE_")} | {"MOVE"}
    return frozenset(found)


HELD_FOR = {"SHOOT_ARROW": ("bow", "arrows"), "PLACE_TORCH": ("torches",), "PLACE_STONE": ("stone",), "READ_BOOK": ("books",),
            "DRINK_POTION": ("potions",)}
"""What an action spends or uses: a rule that names it must say in `when` that it is held (`bow>=1 and arrows>=1`)."""


_WRITTEN = re.compile(r"^\s*(?:\d+[.)]\s*)?when\b[:\s]+(?P<when>.+?)\s*[|;,]?\s*(?:->\s*)?\bdo\b[:\s]+(?P<do>.+?)\s*[|;,]?\s*"
                      r"(?:->\s*)?\bdone\b(?:\s+when\b)?[:\s]+(?P<done>.+?)\s*$", re.IGNORECASE)
_WITHIN = re.compile(r"\s*[|;,]?\s*(?<!enemy)\s+within\b[:\s]*(\d+)(?:\s+(?:turns?|replies))?\s*\.?\s*$", re.IGNORECASE)


def read_written(line: str) -> dict[str, Any] | None:
    """The policy's one-line rule (`when <situation> | do <what> | done <what the game shows> | within <turns>`)
    as the fields `check_rule` takes; None when the line has not the three parts. The floor is said in the
    situation ("on F2"), so the rule itself carries no floor tag."""
    line = re.sub(r"\s+", " ", (line or "").replace("`", "")).strip()
    within = None
    said = _WITHIN.search(line)
    if said:
        within, line = int(said.group(1)), line[:said.start()]
    m = _WRITTEN.match(line)
    if not m:
        return None
    return {"floor": None, "when": m.group("when").strip(" |;,"), "do": m.group("do").strip(" |;,"),
            "done": m.group("done").strip(" |;,."), "within": within, "why": ""}


def written_rule(line: str | None, book: dict[str, Any], example: str = "") -> dict[str, Any]:
    """What one branch can tell of the rule its policy wrote (`memory_writer = "policy"`): {"state", "score", ...}.
    unreadable (-1): no RULE part, not the three-part line, or a situation or result the game cannot check;
    none (0): "none"; refused (0): the request's example, a rule the book has (`same_rule`), a `do` that names no
    action, or a result with no purpose; candidate (0 so far): its "rule" goes on to the group's checks."""
    if line is None:
        return {"state": "unreadable", "score": -1, "why": "no RULE part"}
    if not line:
        return {"state": "none", "score": 0}
    shown = line[:300]
    fields = read_written(line)
    if fields is None:
        return {"state": "unreadable", "score": -1, "why": "not `when ... | do ... | done ...`", "line": shown}
    rule, why = check_rule(fields)
    if rule is None:
        return {"state": "refused" if why.startswith("'do'") else "unreadable", "score": 0 if why.startswith("'do'") else -1,
                "why": why, "line": shown}
    sample = check_rule(read_written(example) or {})[0] if example else None
    if sample is not None and same_rule(rule, sample):
        return {"state": "refused", "score": 0, "why": "the request's example", "line": shown}
    old = known_as(book, rule, loose=True)
    if old is not None:
        return {"state": "refused", "score": 0, "why": f"the book has it as {old['id']} ({old['status']})", "line": shown}
    kind, why = purpose(rule)
    if kind is None:
        return {"state": "refused", "score": 0, "why": why, "line": shown}
    return {"state": "candidate", "score": 0, "rule": rule, "purpose": kind, "line": shown}


MATERIALS = ("wood", "stone", "coal", "iron", "diamond", "sapphire", "ruby", "sapling")
GEAR = ("pickaxe", "sword", "bow", "armour", "torches", "arrows", "books", "potions")
LOW = 4
"""A vital at this or less (of 9) is low: restoring it is a purpose."""
MINED_WITH = {"stone": 1, "coal": 1, "iron": 2, "diamond": 3, "sapphire": 4, "ruby": 4}
"""The pickaxe (1 wood .. 4 diamond) the game asks for a material (world.REQUIRES)."""
PICKAXES = ("no", "a wood", "a stone", "an iron", "a diamond")


def tool_missing(rule: dict[str, Any]) -> str:
    """Why the consequence cannot come from the trigger as written ("" when it can): a material is mined only with
    its pickaxe, so the trigger must say that pickaxe is held. The base model wrote `near stone and stone<1 and
    wood>=1 | DO to mine it | stone up 1` from a segment where it happened to hold a pickaxe, and the judge found it
    grounded and uncontradicted (2026-12-15): true in that log, false as a rule."""
    when, done = parse(rule["when"]) or [], parse(rule["done"], deltas=True) or []
    held = max((a[3] + (a[2] == ">") for a in when if a[0] == "count" and a[1] == "pickaxe" and a[2] in (">=", ">", "=")), default=0)
    for a in done:
        need = MINED_WITH.get(a[1]) if a[0] == "delta" and a[2] == "up" else None
        if need and held < need and ("near", a[1]) in when:  # mined from the cell beside it (a chest asks no tool)
            return (f"{a[1]} is mined only with {PICKAXES[need]} pickaxe or better: 'when' must say pickaxe>={need}, "
                    "or the rule fails whenever it is not held")
    # the same for what an action spends: `kills<7 and near enemy | SHOOT_ARROW | kills up 1` and `drink<=2 and near
    # water | DRINK_POTION_RED (or face water + DO) | drink up 9` were paid by both judge calls (Haiku, 2026-12-16)
    from craftax_env import glyph
    has: dict[str, int] = {}
    for a in when:
        if a[0] == "count" and a[2] in (">=", ">", "="):
            has[a[1]] = max(has.get(a[1], 0), a[3] + (a[2] == ">"))
    for act in sorted(_actions(rule.get("do") or "")):
        # a craft or a placement spends what the game's tables say, at its stations: `wood<=2 and near table |
        # MAKE_WOOD_PICKAXE | pickaxe up 1` (true with wood 1 or 2, not with 0) was paid in the resume smoke 1575876
        cost, stations, _ = glyph.RECIPES.get(act, (glyph.PLACEMENTS.get(act, {}), (), None))
        need = {**{n: 1 for n in next((v for k, v in HELD_FOR.items() if act.startswith(k)), ())}, **cost}
        lacking = [f"{n}>={k}" for n, k in need.items() if has.get(n, 0) < k] + [f"near {s}" for s in stations if ("near", s) not in when]
        if lacking:
            return (f"{act} needs {', '.join(f'{k} {n}' for n, k in need.items())}{' at the ' + ' and '.join(stations) if stations else ''}: "
                    f"'when' must say {' and '.join(lacking)}, or the rule fails whenever that is not so")
    return ""


def purpose(rule: dict[str, Any]) -> tuple[str | None, str]:
    """What the rule's consequence is for, by the game's own goals: (a purpose, "") or (None, why it has none).

    A rule is obeyed whatever it is worth (replay 2026-12-15: a pointless "place a stone" rule was done on 48% of
    the occasions it was shown, 2% unshown), and segment outcomes cannot tell such a rule from a good one, so its
    worth is read from the consequence itself. At least one part of "done" must be one of:

    - progress: a tool, weapon, armour, torch, arrow, book or potion gained, a floor deeper, a kill, an
      achievement, xp;
    - supply: a material gained that the trigger says is short (`wood<4`, `coal=0`, `no iron`);
    - vital: health, food, drink or energy gained while the trigger has it at LOW or less; a floor up (a retreat)
      or no enemy near, while the trigger has health at LOW or less or an enemy near;
    - light: new cells seen, or the view no longer dark, while the trigger is underground, dark, or has no ladder
      seen;
    - station: a table or furnace near that the trigger says is not near; standing on the open ladder.

    Spending alone (`stone down 1`, `torches down 1`) is no purpose: the rule must name what the spending buys."""
    when, done = parse(rule["when"]) or [], parse(rule["done"], deltas=True) or []
    flat = [a for a in when if a[0] != "not"]
    nots = [a[1] for a in when if a[0] == "not"]
    if why := tool_missing(rule):
        return None, why

    def bounded(name: str, at_most: int | None = None) -> bool:
        """The trigger holds the count down: `name<k`, `name<=k`, `name=k`, or `no name`."""
        for a in flat:
            if a[0] == "count" and a[1] == name and a[2] in ("<", "<=", "="):
                top = a[3] - 1 if a[2] == "<" else a[3]
                if at_most is None or top <= at_most:
                    return True
        return at_most is None and any(a[0] == "count" and a[1] == name and a[2] == ">=" for a in nots)

    threat = any(a[0] == "enemy" for a in flat)
    below = any(a[0] == "count" and a[1] == "floor" and (a[2] in (">=", ">") or (a[2] == "=" and a[3] >= 1)) for a in flat)
    lost = below or any(a == ("count", "dark", ">=", 50) or (a[0] == "count" and a[1] == "dark") for a in flat) \
        or ("flag", "ladder_seen") in nots
    for a in done:
        if a[0] == "delta" and a[2] == "up":
            if a[1] in GEAR or a[1] in ("floor", "kills", "achievements", "xp"):
                return "progress", ""
            if a[1] in MATERIALS and bounded(a[1]):
                return "supply", ""
            if a[1] in ("health", "food", "drink", "energy") and bounded(a[1], LOW):
                return "vital", ""
            if a[1] == "seen" and lost:
                return "light", ""
        if a == ("delta", "floor", "down", a[3] if len(a) > 3 else 1) and (bounded("health", LOW) or threat):
            return "vital", ""
        if a[0] == "not" and a[1][0] == "enemy" and (threat or bounded("health", LOW)):
            return "vital", ""
        if a[0] == "near" and a[1] in ("table", "furnace") and ("near", a[1]) in nots:
            return "station", ""
        if a == ("flag", "on_ladder") and ("flag", "ladder_open") in flat:
            return "station", ""
        if a[0] == "count" and a[1] == "dark" and a[2] in ("<", "<=") and lost:
            return "light", ""
    return None, f"'done' ({rule['done']}) is nothing the game's goals need from this trigger: name what it gains"


def backtest(rule: dict[str, Any], segments: list[list[dict[str, Any]]]) -> dict[str, int]:
    """The rule over stored play it was never shown in: each segment is its turns' `facts`. Returns the turns
    checked, the occasions its trigger became true, and those whose consequence came within its turns."""
    out = {"turns": 0, "fired": 0, "done": 0, "held": 0}
    when = parse(rule["when"]) or []
    for seg in segments:
        t = Tracker([{**rule, "id": "R0", "status": "trial"}], 0.0, random.Random(0))
        for i, now in enumerate(seg):
            t.observe(now, i)
            out["held"] += int(_tag(rule) in (None, now["counts"]["floor"]) and holds(when, now))
        tally = t.finish()["tally"].get("R0") or {"hidden": 0, "hidden_done": 0}
        out["turns"] += len(seg)
        out["fired"] += tally["hidden"]
        out["done"] += tally["hidden_done"]
    return out


def needed(test: dict[str, int], limits: Limits = Limits()) -> tuple[bool, str]:
    """Is there room for the rule in how the policy plays now (`backtest`, or a hidden arm's counts)? Its situation
    must come up, not on most turns, and its consequence must not already come most of the time."""
    if test["fired"] < 3:
        return False, f"its trigger came up {test['fired']} times in {test['turns']} turns of recent play"
    if test["turns"] >= limits.rate_turns and test["fired"] > limits.max_rate * test["turns"]:
        return False, f"its trigger fires on {test['fired']} of {test['turns']} turns: advice, not a rule"
    if test["turns"] >= 40 and test.get("held", 0) > 0.5 * test["turns"]:  # it fires once and then stays true
        return False, f"its situation holds on {test['held']} of {test['turns']} turns: advice, not a rule"
    if test["done"] >= limits.learned_rate * test["fired"]:
        return False, f"its consequence already comes unprompted ({test['done']}/{test['fired']})"
    return True, ""


def known_as(book: dict[str, Any], rule: dict[str, Any], loose: bool = False) -> dict[str, Any] | None:
    """The rule of the book, live or retired, that `rule` repeats (`signature`; `loose`: `same_rule`), or None."""
    same = same_rule if loose else (lambda a, b: signature(a) == signature(b))
    return next((old for old in book["rules"] if same(old, rule)), None)


def propose(book: dict[str, Any], rule: dict[str, Any], limits: Limits, source: dict[str, Any] | None = None,
            loose: bool = False, displace: bool = False) -> tuple[str | None, str]:
    """Enter a checked rule (check_rule) as a trial: (its id, "") or (None, why not). A rule the book already
    has, live or retired, is not entered twice (`known_as`). `displace` (the policy writes, and a rule that earned
    its +1 always enters): a full trial list retires its trial with the fewest occasions, the oldest first."""
    old = known_as(book, rule, loose)
    if old is not None:
        return None, f"the book has it as {old['id']} ({old['status']})"
    trials = [r for r in book["rules"] if r["status"] == "trial" and _tag(r) == _tag(rule)]
    if len(trials) >= limits.trials:
        if not displace:
            return None, "the trial list of that floor is full"
        out = min(trials, key=lambda r: (r["stats"].get("shown", 0) + r["stats"].get("hidden", 0), r.get("born", 0.0)))
        out.update(status="retired", why="displaced by a newer rule before it was tried enough")
    rid = f"R{book['next']}"
    book["next"] += 1
    book["rules"].append({**rule, "id": rid, "status": "trial", "stats": dict.fromkeys(_STATS, 0),
                          "born": time.time(), "source": source or {}})
    return rid, ""


def _settle(rule: dict[str, Any], limits: Limits) -> tuple[str, str] | None:
    """(new status, why) when what the game counted settles the rule, else None."""
    s = rule["stats"]
    if rule["status"] not in LIVE:
        return None
    if s["turns"] >= limits.rate_turns and s["fired"] > limits.max_rate * s["turns"]:
        return "retired", f"fires on {s['fired']} of {s['turns']} turns: advice, not a rule"
    if s["turns"] >= limits.dead_turns and s["fired"] < 3:
        return "retired", f"fired {s['fired']} times in {s['turns']} turns"
    hidden_rate = s["hidden_done"] / s["hidden"] if s["hidden"] else 0.0
    if rule["status"] == "learned" and s["hidden"] >= limits.verdict_n and hidden_rate < limits.learned_rate - limits.relapse:
        return "active", f"no longer done without it ({s['hidden_done']}/{s['hidden']} with nothing shown)"
    if rule["status"] == "trial" and s["hidden"] >= limits.probation:
        if hidden_rate >= limits.anyway:
            return "retired", f"its consequence comes anyway ({s['hidden_done']}/{s['hidden']} with nothing shown)"
        return "active", f"{s['hidden']} occasions seen, consequence {s['hidden_done']}/{s['hidden']} with nothing shown"
    if rule["status"] == "active" and min(s["shown"], s["hidden"]) >= limits.verdict_n:
        lift = s["shown_done"] / s["shown"] - hidden_rate
        counted = f"{s['shown_done']}/{s['shown']} shown vs {s['hidden_done']}/{s['hidden']} not shown"
        if lift < limits.harm:
            return "retired", f"showing it does worse ({counted})"
        if min(s["shown"], s["hidden"]) >= limits.settle_n and lift <= limits.learned_lift:
            if hidden_rate >= limits.learned_rate:
                return "learned", f"done as often without it ({counted})"
            return "retired", f"showing it does not help ({counted})"
    return None


def record(book: dict[str, Any], tallies: dict[str, dict[str, int]], limits: Limits) -> list[dict[str, Any]]:
    """Add one segment's counts to the rules and settle them; returns the status changes (the log rows). A trial
    rule turns active only while its floor has room."""
    rows = []
    for rule in book["rules"]:
        for k, v in (tallies.get(rule["id"]) or {}).items():
            if k in rule["stats"]:
                rule["stats"][k] += int(v)
    for rule in book["rules"]:
        settled = _settle(rule, limits)
        if settled is None:
            s = rule["stats"]
            if max(s["shown"], s["hidden"]) >= limits.window:  # after the verdict on the full counts
                for k in ("shown", "shown_done", "hidden", "hidden_done"):
                    s[k] //= 2
            continue
        status, why = settled
        if status == "active" and sum(r["status"] == "active" and _tag(r) == _tag(rule) for r in book["rules"]) >= limits.per_floor:
            continue  # stays on trial until an active rule of its floor settles
        rows.append({"rule": rule["id"], "from": rule["status"], "to": status, "why": why, "stats": dict(rule["stats"])})
        rule["status"], rule["settled"] = status, why
    return rows


# --- one segment ------------------------------------------------------------------------------
def _survival(cond: list[tuple]) -> bool:
    """A trigger about the body or a threat: shown before any other rule that fires on the same turn."""
    return any(a[0] == "enemy" or (a[0] == "count" and a[1] in VITALS) for a in cond)  # "no near enemy" is not one


class Tracker:
    """The rules through one segment: which fire at each observation, which of those the policy is shown, and
    whether each one's consequence came within its turns.

    A rule fires when its trigger turns from false to true (at the first observation: when it is true), and not
    again while its last occasion is open. An occasion whose consequence is already true when it fires is moot:
    not shown, not counted. At most one rule is shown per turn."""

    def __init__(self, rules: list[dict[str, Any]], show_share: float, rng: random.Random) -> None:
        self.rules = []
        for r in rules:
            when, done = parse(r["when"]), parse(r["done"], deltas=True)
            if r["status"] in LIVE and when is not None and done is not None:
                self.rules.append((r, when, done))
        self.share, self.rng = show_share, rng
        self.on: set[str] = set()
        self.open: dict[str, dict[str, Any]] = {}
        self.occasions: list[dict[str, Any]] = []
        self.tally: dict[str, dict[str, int]] = {r["id"]: dict.fromkeys(_STATS, 0) for r, _, _ in self.rules}

    def _close(self, rid: str, done: bool, turn: int, why: str = "") -> None:
        occ = self.open.pop(rid)
        occ.update(done=done, closed=turn, **({"why": why} if why else {}))
        self.occasions.append(occ)
        side = "shown" if occ["shown"] else "hidden"
        self.tally[rid][side] += 1
        self.tally[rid][f"{side}_done"] += int(done)

    def observe(self, now: dict[str, Any], turn: int) -> list[str]:
        """Call once per observation with the game's facts and the reply count; returns the rule lines to show."""
        for r, _, done in self.rules:
            occ = self.open.get(r["id"])
            if occ is None:
                continue
            if holds(done, now, occ["base"]):
                self._close(r["id"], True, turn)
            elif turn - occ["turn"] >= r["within"]:
                self._close(r["id"], False, turn)
        fired = []
        floor = now["counts"]["floor"]
        for r, when, done in self.rules:
            if _tag(r) not in (None, floor):
                self.on.discard(r["id"])
                continue
            rid = r["id"]
            self.tally[rid]["turns"] += 1
            held = holds(when, now)
            if held and rid not in self.on and rid not in self.open:
                self.tally[rid]["fired"] += 1
                if holds(done, now, now):
                    self.tally[rid]["moot"] += 1
                else:
                    fired.append((r, when))
            (self.on.add if held else self.on.discard)(rid)
        drawn = [r for r, when in sorted(fired, key=lambda f: (not _survival(f[1]), int(f[0]["id"][1:])))
                 if r["status"] == "active" and self.rng.random() < self.share]
        show = drawn[0]["id"] if drawn else None
        for r, _ in fired:
            self.open[r["id"]] = {"rule": r["id"], "status": r["status"], "turn": turn, "shown": r["id"] == show, "base": now}
        return [rule_line(drawn[0])] if drawn else []

    def died(self, turn: int) -> None:
        """A death ends every open occasion without its consequence (the respawn changes every count)."""
        for rid in list(self.open):
            self._close(rid, False, turn, "died")
        self.on.clear()

    def finish(self) -> dict[str, Any]:
        """The segment is over: occasions still open are dropped (their turns ran out with the segment, not the
        rule). Returns the counts for the book, the occasions without their fact snapshots, and the ``rules``
        score: the share of the paid rules' closed occasions whose consequence came (None with none)."""
        for rid in self.open:
            self.tally[rid]["open"] += 1
        self.open.clear()
        closed = [{k: v for k, v in o.items() if k != "base"} for o in self.occasions]
        paid = [o for o in closed if o["status"] in PAID]
        return {"tally": {rid: t for rid, t in self.tally.items() if any(t.values())}, "occasions": closed,
                "score": sum(o["done"] for o in paid) / len(paid) if paid else None,
                "shown": sum(o["shown"] for o in closed), "paid": len(paid)}


def fired_text(occasions: list[dict[str, Any]], rules: dict[str, dict[str, Any]]) -> str:
    """One line per occasion for the judge: which rule fired when, whether the branch was shown it, how it ended."""
    lines = []
    for o in occasions:
        rule = rules.get(o["rule"]) or {}
        end = f"consequence came by reply {o['closed']}" if o["done"] else "died first" if o.get("why") == "died" else "consequence did not come"
        lines.append(f"{o['rule']} fired at reply {o['turn']} ({'shown to the agent' if o['shown'] else 'not shown'}): "
                     f"{rule.get('do', '?')} -> {end}")
    return "\n".join(lines) or "(no rule fired)"
