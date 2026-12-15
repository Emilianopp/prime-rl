"""The code half of the notes reward under `code_facts` (the LLM half is the judge's `findings`
and, when the plan leaves the critical path, whether that is justified).

Offline replay on the 137 sibling groups of 2026-11-02 (children's progress after the end state's
effect is regressed out): `feasible` 0.57 +- 0.03 and `on_path` 0.57 +- 0.04 pairwise agreement; map
precision and finding-event matching anti-predicted (0.41 / 0.40), so they are not here.

- feasible (P2): of the subgoals that name an achievement, the fraction whose tools and stations
  (world.REQUIRES) are held at the end of the segment or made by an EARLIER subgoal; a subgoal for an
  achievement already unlocked whose capability is still held is wasted (infeasible). None: no
  subgoal names an achievement.
- on_path (P3): 1 if the first subgoal is on the critical path (world.critical_path: the next
  ladder step and the providers of the capabilities it lacks; the materials still missing for the
  next two steps, summed, and the features to find them), 0.5 if only the second one is, else 0.
  Logged only since 2026-11-04: under the drop-everything respawn the critical path says "rebuild the
  wood pickaxe" in 9 of 10 segments, so on_path graded the restart, not progress (judged beam
  w16-96k-cf: 0.28 pairwise agreement with the children's progress).
- on_track: 1 if the plan chains to an achievement this lineage has NOT unlocked (the `target`: the
  first such subgoal) and every subgoal before it serves that target (a provider of a capability it
  lacks, or a material or feature run of its requirement chain, world.requirements); 0.5 if a target
  exists but a subgoal before it is a detour; 0 if the plan only repeats unlocked achievements or
  names none. The notes reward's code half is mean(feasible, on_track) (`plan_track_score`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from craftax_env import world
from craftax_env.adherence import FLOOR_ENTRY, Subgoal, match_achievement, parse_plan


@dataclass
class PlanCheck:
    feasible: float | None
    on_path: float
    critical: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    on_track: float = 0.0
    target: str | None = None  # the first subgoal's achievement not yet unlocked (what the plan is for)
    target_n: int | None = None
    goal: str | None = None  # plan_brief: the achievement the world brief's MILESTONE names, if this lineage lacks it
    on_goal: float | None = None  # plan_brief: 1 / 0.5 / 0 as the first / only the second / no subgoal works toward it
    urgent: list[str] = field(default_factory=list)  # plan_brief: food / drink / energy at URGENT or less
    vital_first: float | None = None  # plan_brief: with an urgent vital, 1 if subgoal 1 restores one of them

    def text(self) -> str:
        head = (f"critical path (next tech step and what it lacks, prerequisites first): {', '.join(self.critical) or 'none'}; "
                f"first subgoal on it: {'yes' if self.on_path == 1 else 'only the second subgoal' if self.on_path == 0.5 else 'no'}; "
                f"feasible subgoals: {'n/a' if self.feasible is None else f'{self.feasible:.2f}'}; "
                + (f"new achievement the plan reaches: {self.target} (subgoal {self.target_n}), "
                   f"{'every' if self.on_track == 1 else 'not every'} subgoal before it serves it"
                   if self.target else "the plan reaches no achievement this lineage lacks"))
        if self.goal is not None:
            head += (f"; the world brief's milestone: {self.goal}, worked toward by "
                     f"{'subgoal 1' if self.on_goal == 1 else 'the second subgoal only' if self.on_goal == 0.5 else 'no early subgoal'}")
        if self.urgent:
            head += f"; urgent {', '.join(self.urgent)}: subgoal 1 {'restores it' if self.vital_first else 'does not restore it'}"
        return "\n".join([head, *self.lines])


def _on_path(s: Subgoal, achs: list[str], mats: set[str], feats: set[str]) -> bool:
    """A named achievement counts by name only ("make_wood_sword" names wood but is no wood run);
    a gather or search subgoal counts by the material or feature it targets."""
    if s.achievement and not s.achievement.startswith("collect_"):
        return s.achievement in achs
    if s.achievement and s.achievement in achs:
        return True
    if any(item in mats for item, _, _ in s.items):
        return True
    return bool(s.thing and s.thing in feats)


def check_plan(game: Any, explored: np.ndarray, plan_lines: list[str], view: tuple[int, int, int] | None = None,
               brief: str | None = None) -> PlanCheck:
    """`brief` (plan_brief): the world brief's text; the plan is then also checked against its MILESTONE and the
    urgent vitals (`against_brief`)."""
    names = [a.name.lower() for a in game._rt["achievements"]]
    subgoals = parse_plan(plan_lines, names, game.floor, view=view)
    achs, _, _ = world.critical_path(game, explored, steps=1)
    # The materials and features of the next TWO steps count: wood for the pickaxe right after the
    # table is on the path; a named craft still has to be the next step itself.
    _, mats, feats = world.critical_path(game, explored, steps=2)
    caps, have = world.capabilities(game, explored), set(game.achievements)
    lines, held, ok, named = [], set(caps), 0, 0
    for s in subgoals:
        a = s.achievement
        if not a:
            lines.append(f"- {s.n}. no achievement recognized: {s.goal[:80]}")
            continue
        named += 1
        lacks = [c for c in world.REQUIRES.get(a, ()) if c not in held]
        # A material run is never wasted (wood and stone are spent again and again); a craft or
        # placement already unlocked is wasted only while its capability is still held.
        wasted = (not a.startswith("collect_")) and a in have and (a not in world.PROVIDES or world.PROVIDES[a] in held)
        good = not lacks and not wasted
        ok += good
        why = "ok" if good else ("already unlocked" if wasted else f"lacks {', '.join(lacks)}")
        lines.append(f"- {s.n}. {a}: {why}{' (on the critical path)' if _on_path(s, achs, mats, feats) else ''}")
        if a in world.PROVIDES:
            held.add(world.PROVIDES[a])
    if subgoals:
        on_path = 1.0 if _on_path(subgoals[0], achs, mats, feats) else (
            0.5 if len(subgoals) > 1 and _on_path(subgoals[1], achs, mats, feats) else 0.0)
    else:
        on_path = 0.0
    on_track, target, target_n = _on_track(game, explored, subgoals, have)
    return PlanCheck(feasible=ok / named if named else None, on_path=on_path, critical=achs, lines=lines,
                     on_track=on_track, target=target, target_n=target_n,
                     **(against_brief(game, explored, subgoals, brief, names) if brief is not None else {}))


# --- the plan against the world brief (`plan_brief`) ---------------------------------------
# The plans of the guided runs collapsed to one "enter the next floor" subgoal, which is on track by
# construction. Against the brief a plan has something to be right about: the judge names the world's next
# milestone after reading eight branches, and the plan is this branch's next steps toward it from where it stands.
URGENT = 2
"""A vital (food, drink, energy) at this or less comes before the milestone."""
_VITAL_FIX = {"drink": (("collect_drink",), r"\b(?:drink|water|fountain)\b"),
              "food": (("eat_cow", "eat_plant", "eat_bat", "eat_snail"), r"\b(?:eat|food|cow|snail|bat|plant)\b"),
              "energy": (("wake_up",), r"\b(?:sleep|rest|energy)\b")}


def _restores(s: Subgoal, vital: str) -> bool:
    names, words = _VITAL_FIX[vital]
    return s.achievement in names or bool(re.search(words, s.goal.lower()))


def against_brief(game: Any, explored: np.ndarray, subgoals: list[Subgoal], brief_text: str, names: list[str]) -> dict[str, Any]:
    """The PlanCheck fields of `plan_brief`.

    - urgent / vital_first: food, drink or energy at URGENT or less at the end of the segment must be subgoal 1
      (the notes request says a vital comes first); that subgoal is then set aside for the rest.
    - goal / on_goal: the achievement the brief's MILESTONE names (brief.goal_of), if this lineage lacks it. A
      subgoal works toward it when it is the goal, a step, material run or search of its requirement chain
      (world.requirements), an earlier floor on the way down to it, the kills that open this floor's ladder, or
      something the brief's BRING line asks to hold (brief.prep_of). 1 if the first subgoal does, 0.5 if only the
      second. None (the brief names no achievement, or this lineage has it): the notes reward keeps on_track."""
    from craftax_env import brief as brief_mod

    vitals = game.snapshot()["vitals"]
    urgent = [v for v in ("drink", "food", "energy") if int(vitals.get(v, 9)) <= URGENT]
    out: dict[str, Any] = {"urgent": urgent}
    rest = subgoals
    if urgent:
        fixed = bool(subgoals) and any(_restores(subgoals[0], v) for v in urgent)
        out["vital_first"] = float(fixed)
        rest = subgoals[1:] if fixed else subgoals
    goal = brief_mod.goal_of(brief_text, names)
    if goal is None or goal in game.achievements:
        return out
    chain, mats, feats = world.requirements(game, explored, [goal])
    floors = FLOOR_ENTRY[game.floor + 1:FLOOR_ENTRY.index(goal) + 1] if goal in FLOOR_ENTRY else ()
    prep = brief_mod.prep_of(brief_text, names)

    def toward(s: Subgoal) -> bool:
        return (_serves(s, chain, mats, feats) or s.achievement in floors or s.achievement in prep
                or (bool(floors) and s.ladder_floor == game.floor))

    out.update(goal=goal, on_goal=1.0 if rest and toward(rest[0]) else 0.5 if len(rest) > 1 and toward(rest[1]) else 0.0)
    return out


def _serves(s: Subgoal, chain: list[str], mats: set[str], feats: set[str]) -> bool:
    """A subgoal before the target serves it when it is a step of the target's requirement chain, a
    run for a material the chain still lacks, or a search for the feature that gives one."""
    if s.achievement and s.achievement in chain:
        return True
    if s.achievement in world._COLLECT_FEATURE and world._COLLECT_FEATURE[s.achievement] in feats:
        return True
    if any(item in mats for item, _, _ in s.items):
        return True
    return bool(s.thing and s.thing in feats)


def _on_track(game: Any, explored: np.ndarray, subgoals: list[Subgoal], have: set[str]) -> tuple[float, str | None, int | None]:
    """(on_track, target, target subgoal number): see the module docstring."""
    for i, s in enumerate(subgoals):
        if s.achievement and s.achievement not in have:
            chain, mats, feats = world.requirements(game, explored, [s.achievement])
            before = subgoals[:i]
            return (1.0 if all(_serves(b, chain, mats, feats) for b in before) else 0.5), s.achievement, s.n
    return 0.0, None, None


def plan_code_score(feasible: float | None, on_path: float, deviation: float | None) -> tuple[float, float]:
    """(plan score, path score). path = on_path, raised to the judge's `deviation` verdict when the
    plan leaves the critical path (a vital or a danger first can be right); the judge's verdict is
    ignored when the first subgoal is on the path, and absent (judge failed) leaves on_path."""
    path = on_path if on_path >= 1.0 or deviation is None else max(on_path, float(deviation))
    plan = path if feasible is None else 0.5 * (path + feasible)
    return plan, path


def plan_track_score(feasible: float | None, on_track: float) -> float:
    """The code half of the notes reward since 2026-11-04: mean(feasible, on_track), on_track alone
    when no subgoal names an achievement (feasible None)."""
    return float(on_track) if feasible is None else 0.5 * (float(feasible) + float(on_track))


# --- the places a PLAN names (`plan_places`) ----------------------------------------------
# Under `code_facts` the game writes the KNOWN PLACES, but the PLAN is the model's own text and names places
# too. Mila chain-vittorch, 2026-12-10, world 50 with the floor-2 ladder open and never seen: 81 of 248 plans
# said "enter_sewers at F2 (47,17) south", a place no ladder was ever seen at (the ladder is at F2 (21,18), 20
# rows north); the child reads the plan and the place is copied down the lineage.

_PLAN_HEADER = re.compile(r"^\s*(?:#+\s*|\*\*)?(MAP|FINDINGS|PLAN|SURVIVAL|STATE)\s*(?:\*\*)?\s*:?\s*(?:\*\*)?\s*(.*)$", re.IGNORECASE)
"""segments._HEADER: a section header of the notes."""
_TAGGED_PLACE = re.compile(r"\b(?:at|@)\s+(?:the\s+)?(?:(?:down|up)[- ]?ladder\s+|ladder\s+)?(F\s*(\d+)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\))", re.IGNORECASE)
"""The place field of a subgoal, `<achievement> at <place>`: a place after "from", "toward" or "near" is where a
search starts or heads (half of the flagged lines of the first offline run), not where the thing is said to be."""
_LADDER_FEATURES = ("ladder down", "ladder up", "ladder")
PLACE_NEAR = 5
"""A resource place passes when a seen cell of the resource is within this many tiles ("the trees near F0 (22,31)")."""


def _plan_target(goal: str, names: list[str], floor: int) -> tuple[str | None, int | None]:
    """(what the place of a subgoal must hold, the floor an enter_* subgoal leads to): the resource of a collect_*
    achievement, the down-ladder of an enter_* one, or the ladder the goal names. (None, None): nothing code can
    check (a craft, a direction to search)."""
    a = match_achievement(goal, names)
    if a == "enter_dungeon" and floor >= 1:
        a = FLOOR_ENTRY[floor + 1] if floor + 1 < len(FLOOR_ENTRY) else None
    if a in world._COLLECT_FEATURE:
        return world._COLLECT_FEATURE[a], (FLOOR_ENTRY.index(a) if a in FLOOR_ENTRY else None)
    thing = world.claim_feature(goal)
    return (thing if thing in _LADDER_FEATURES else None), None


_OLD_NOTE = re.compile(r"\[the game: no ([a-z -]+?) seen on F(\d+) yet, F\d+ \(\d+,\d+\) is not one; search unexplored ground\]")
"""The note of the first version (82b02015a), which kept the made-up place and whatever direction followed it."""
_WHERE = re.compile(r"\bF\s*\d+\s*\(\s*\d+\s*,\s*\d+\s*\)|\b(?:north|south|east|west)", re.IGNORECASE)


def fix_plan_places(game: Any, explored: np.ndarray, notes: str) -> tuple[str, list[dict[str, Any]]]:
    """The notes with every PLAN place the game can show to be made up replaced by what the game knows, and the
    list of replacements. Checked: the first `F<floor> (row,col)` of a subgoal (before its "done when") whose goal
    is a collect_* or enter_* achievement or names a ladder, and only when it is the subgoal's place field
    ("... at F2 (47,17)"; a place a search starts from or heads to is left). The place stands when a SEEN cell of
    that feature is within 1 tile (a ladder) or `PLACE_NEAR` tiles (a resource). Otherwise the subgoal is rewritten
    from its place field on: the nearest seen cell of the feature on that floor, or, when none was seen there, a
    note that it is not seen yet. Nothing of the made-up place is kept (user, 2026-12-10): not its coordinates, not
    the direction or the route written after it, and no place or direction in the "done when" (an enter_* subgoal
    gets the game's own: the HUD shows the next floor). Only cells the agent saw are used, so nothing unseen is
    revealed. Other sections, places without a floor tag, and subgoals code cannot read are left as written."""
    names = [a.name.lower() for a in game._rt["achievements"]]
    n_floors = int(np.asarray(game.state.map).shape[0])
    out, fixes, section = [], [], ""
    for raw in (notes or "").splitlines():
        h = _PLAN_HEADER.match(raw)
        if h:
            section = h.group(1).upper()
        if section != "PLAN":
            out.append(raw)
            continue
        cut = raw.lower().find("done when")
        goal = raw if cut < 0 else raw[:cut]
        done = "" if cut < 0 else raw[cut + len("done when"):].strip(" :")
        old = _OLD_NOTE.search(goal)
        m = None if old else _TAGGED_PLACE.search(goal)
        feature, leads_to = _plan_target(goal, names, game.floor) if (m or old) else (None, None)
        if (m is None and old is None) or feature is None:
            out.append(raw)
            continue
        start = old.start() if old else m.start(1)
        written = old.group(0) if old else m.group(1)
        floor = int(old.group(2)) if old else int(m.group(2))
        name = "down-ladder" if feature == "ladder down" else "up-ladder" if feature == "ladder up" else feature
        cells = np.argwhere(world._feature_mask(game, floor, feature) & explored[floor]) if 0 <= floor < n_floors else np.zeros((0, 2), int)
        if len(cells) and not old:
            r, c = int(m.group(3)), int(m.group(4))
            d = np.maximum(np.abs(cells[:, 0] - r), np.abs(cells[:, 1] - c))
            i = int(np.argmin(d))
            if d[i] <= (1 if feature in _LADDER_FEATURES else PLACE_NEAR):
                out.append(raw)
                continue
        if len(cells):
            at = cells[int(np.argmin(np.abs(cells - np.asarray(game.position)).sum(1)))] if old else cells[i]
            new = f"{world.place(floor, at)} [the game: the {name} you saw]"
        elif 0 <= floor < n_floors:
            new = f"[the game: no {name} seen on F{floor} yet; search unexplored ground]"
        else:
            new = f"[the game: there is no floor {floor}]"
        if leads_to is not None:
            done = f"the HUD shows Floor: {leads_to}"
        elif _WHERE.search(done):
            done = ""
        fixes.append({"feature": feature, "was": written, "now": new, "line": raw.strip()[:160]})
        out.append(raw[:start] + new + (f" - done when {done}" if done else ""))
    return "\n".join(out), fixes
