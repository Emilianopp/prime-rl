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


def check_brief(text: Any, seen_text: str, max_words: int = 120, names: list[str] | None = None) -> tuple[str | None, str]:
    """The judge's brief -> (the text kept, "") or (None, why it is refused). Kept: its MILESTONE / BLOCKERS /
    BRING lines, in that order. Refused: no MILESTONE line, over `max_words`, or a coordinate that `seen_text`
    (the places and turn logs of the call's branches, and the brief before) does not hold; with `names`
    (`plan_brief`: the game's achievement names), a MILESTONE that names none of them."""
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
    unseen = [f"({a},{b})" for a, b in _PLACE.findall(kept) if (int(a), int(b)) not in known]
    if unseen:
        return None, f"names a place no branch was given: {', '.join(unseen[:3])}"
    return kept, ""


def write(briefs: JsonFile, text: str, base_version: int, node: str | None = None) -> bool:
    """Replace the brief if nobody did since the judge read version `base_version` (two branches of one world can
    be judged at once: the later call's brief is dropped, and its judge sees the newer one next time)."""
    def change(doc: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
        if int(doc.get("version", 0)) != base_version:
            return False, [{"refused": "stale", "base": base_version, "version": doc.get("version", 0), "node": node}]
        doc.update(text=text, version=base_version + 1, node=node, at=time.time())
        return True, [{"version": base_version + 1, "text": text, "node": node}]
    return bool(briefs.update(change))
