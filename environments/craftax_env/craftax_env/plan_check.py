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
    next: float | None = None  # plan_next: 1 if subgoal 1 is a step that can be taken now toward the milestone (`next_step`)
    next_kind: str = ""  # plan_next: vital / descend / kills / search / make / supply
    next_why: str = ""  # plan_next: why it is not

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
        if self.next is not None:
            head += f"; subgoal 1 as the next step: {f'yes ({self.next_kind})' if self.next else f'no: {self.next_why}'}"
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
               brief: str | None = None, next_check: bool = False, guided: bool = True) -> PlanCheck:
    """`brief` (plan_brief): the world brief's text; the plan is then also checked against its MILESTONE and the
    urgent vitals (`against_brief`). `next_check` (plan_next): subgoal 1 is checked as the next step toward that
    milestone (`next_step`); a world with no brief yet, or a brief whose milestone this lineage has, is held to
    the next floor. `guided`: True enforces the F0 guide kit (`F0_KIT`) before descending; False (non-guided)
    does not force any F0 kit and lets the agent either descend or climb standard tool progression."""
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
    extra = against_brief(game, explored, subgoals, brief, names) if brief is not None else {}
    if next_check:
        from craftax_env import brief as brief_mod

        goal = extra.get("goal") or (FLOOR_ENTRY[game.floor + 1] if game.floor + 1 < len(FLOOR_ENTRY) else None)
        prep = brief_mod.prep_of(brief, names) if brief else set()
        if guided and game.floor == 0:  # the F0 guide's kit for going down, whatever the brief says (guide_check.f0_kit)
            prep = prep | F0_KIT
        score, kind, why = next_step(game, explored, subgoals, goal, prep, guided=guided)
        extra.update(next=score, next_kind=kind, next_why=why)
    return PlanCheck(feasible=ok / named if named else None, on_path=on_path, critical=achs, lines=lines,
                     on_track=on_track, target=target, target_n=target_n, **extra)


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


# --- the plan's first subgoal as the NEXT step (`plan_next`) -------------------------------
# on_track and on_goal ask where the plan leads, and "enter the next floor" leads there by construction: in
# nmguide, steps 1-50 -> 251-300, plans went from 3.15 subgoals to 1.0, 99% of them one "enter ..." goal, 98.9%
# scored 1, and the next segment reached the plan's target in 11.4% -> 0.0% of cases. The far goal now sits in the
# world brief; the plan is paid for its FIRST subgoal being something that can be done from this state.
_TIER = {"make_wood_sword": ("sword", 1), "make_stone_sword": ("sword", 2), "make_iron_sword": ("sword", 3),
         "make_diamond_sword": ("sword", 4), "make_wood_pickaxe": ("pickaxe", 1), "make_stone_pickaxe": ("pickaxe", 2),
         "make_iron_pickaxe": ("pickaxe", 3), "make_diamond_pickaxe": ("pickaxe", 4)}
_COMPASS = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1)}
F0_KIT = frozenset({"make_stone_pickaxe", "make_stone_sword"})
"""On the surface these come before the ladder: without them "collect wood" and "make a pickaxe" were no step toward
enter_dungeon (23% and 15% of the base model's plans on the 95 saves, 2026-12-15) and only the descent was."""
F0_PREP = ("make_iron_pickaxe", "make_iron_sword", "make_iron_armour", "make_torch")
"""Optional surface preparation the F0 guide recommends (coal/iron, furnace, iron tools/armour, torches): allowed as a
next step on F0 without blocking descent once F0_KIT is held. A craft whose inputs are in hand may be any of them; a
supply run or a search serves the FIRST of them not held (in this order), and a supply run needs the material seen
on the floor: with any of the four counted and nothing seen asked, the constant plans "collect coal", "collect iron"
and "search for iron east" scored 1 on 69% / 64% / 69% of the trained policy's F0 saves (planrep, 2026-12-16; the
best constant plan before was 28%)."""
F0_PREP_MATS = frozenset({"coal", "iron"})
"""Materials optional F0_PREP may supply without re-opening constant wood/stone farming after F0_KIT is held."""
MAX_TORCHES_PREP = 6
MAX_ARMOUR_PREP = 4
SEARCH_REACH = 16
"""A search direction must have ground the agent has not seen within this many tiles that way."""
_CLAUSE = re.compile(r",|;|\band\b|\bthen\b|\bbefore\b|\bafter\b|->|\+", re.IGNORECASE)
_KILL = re.compile(r"\bkill|\bdefeat|\bfight", re.IGNORECASE)
_LADDER = re.compile(r"\bladder|\bdescend|\bgo down|\bnext floor", re.IGNORECASE)


def _things(s: Subgoal, names: list[str]) -> set[str]:
    """What the subgoal's goal names, clause by clause: achievements, kills, the ladder. A subgoal is one thing:
    "collect wood, make a sword, kill 8, search east for the ladder and descend" passed as whichever of them the
    state allowed (63% of 721 saved states, the best constant plan of the 2026-12-15 replay)."""
    goal = re.split(r"done when", s.text, flags=re.IGNORECASE)[0]
    goal = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", goal)  # places and the game's own bracketed notes
    out: set[str] = set()
    for part in _CLAUSE.split(goal):
        a = match_achievement(part, names)
        if not a and _KILL.search(part):  # "kill 8 to open the ladder" is the kills: it passed as a descent on the surface
            out.add("kills")
        elif a and a.startswith("enter_") or (not a and _LADDER.search(part)):
            out.add("ladder")
        elif a:
            out.add(a)
    return out


def _search_way(game: Any, explored: np.ndarray, s: Subgoal) -> bool:
    """The subgoal says where its search goes, and there is unseen ground there: a compass word with unseen cells
    within SEARCH_REACH tiles that way (a quarter of the map around the player), or a place within 3 tiles of an
    unseen cell. "east" passed for 58% of the saved states when any direction word counted."""
    seen = explored[game.floor]
    r, c = (int(v) for v in game.snapshot()["pos"])
    rows, cols = np.indices(seen.shape)
    said = [w for w in _COMPASS if re.search(rf"\b{w}", s.text, re.IGNORECASE)]
    if len(said) > 2:  # "north, south, east or west" is no direction
        return False
    for word, (dr, dc) in _COMPASS.items():
        if word in said:
            ahead = (rows - r) * dr + (cols - c) * dc
            side = np.abs((rows - r) * dc) + np.abs((cols - c) * dr)
            if (~seen & (ahead > 0) & (ahead <= SEARCH_REACH) & (side <= ahead)).any():
                return True
    if s.place is not None and s.place[0] == game.floor:
        pr, pc = s.place[1], s.place[2]
        return bool((~seen[max(0, pr - 3):pr + 4, max(0, pc - 3):pc + 4]).any())
    return False


NONGUIDED_F0_TECH = (
    "make_wood_pickaxe", "make_stone_pickaxe", "make_stone_sword",
    "make_iron_pickaxe", "make_iron_sword", "make_iron_armour", "make_torch",
)
"""Non-guided F0 optional tech progression: accepted as subgoal 1 without blocking descent when no kit is forced."""


def next_step(game: Any, explored: np.ndarray, subgoals: list[Subgoal], goal: str | None, prep: set[str] = frozenset(),
              guided: bool = True) -> tuple[float, str, str]:
    """(score, kind, why): is subgoal 1 a step that can be taken now toward `goal` (the brief's milestone)?

    1 when subgoal 1 is one of (the kind returned):
    - vital: food, drink or energy is at URGENT or less and the subgoal restores the lowest of them (then it must;
      else 0); for drink with no water seen on the floor, with a search direction;
    - descend: a floor entry on the way to the goal, with this floor's down-ladder seen and open and everything
      the brief's BRING asks for in hand;
    - kills: opening this floor's ladder, below the surface with fewer than 8 kills here;
    - search: looking for the ladder (not seen yet) or for a feature a needed material comes from, toward a
      direction or place that has unseen ground (`_search_way`);
    - make: an achievement of the goal's requirement chain or of the brief's BRING list that is not held, whose
      tools and stations are held and whose materials are in the inventory;
    - supply: a run for a material such a step still lacks, with the tool it takes held.
    The goal itself before its ladder is seen and open, a craft whose materials are missing, a step already
    held, a subgoal that names more than one thing (`_things`) and one that names nothing the game knows score 0."""
    if not subgoals:
        return 0.0, "", "no subgoal"
    s = subgoals[0]
    snap = game.snapshot()
    items, floor = snap["items"], game.floor
    names = [a.name.lower() for a in game._rt["achievements"]]
    things = _things(s, names)
    if len(things) > 1:
        return 0.0, "", f"subgoal 1 names more than one thing ({', '.join(sorted(things))}): one subgoal, one thing"
    urgent = [v for v in ("drink", "food", "energy") if int(snap["vitals"].get(v, 9)) <= URGENT]
    if urgent:
        lowest = min(int(snap["vitals"][v]) for v in urgent)
        fixed = [v for v in urgent if int(snap["vitals"][v]) == lowest and _restores(s, v)]
        if not fixed:
            return 0.0, "", f"{', '.join(urgent)} at {URGENT} or less: subgoal 1 must restore the lowest"
        if fixed[0] == "drink" and not ((world._feature_mask(game, floor, "water") | world._feature_mask(game, floor, "fountain"))
                                        & explored[floor]).any() and not _search_way(game, explored, s):
            return 0.0, "", "no water seen on this floor: say which unseen ground the search goes to"
        return 1.0, "vital", ""
    if goal is None:
        return 0.0, "", "the brief names no milestone"
    caps = world.capabilities(game, explored)
    entries = list(FLOOR_ENTRY[floor + 1:FLOOR_ENTRY.index(goal) + 1]) if goal in FLOOR_ENTRY else []
    ladder = world._feature_mask(game, floor, "ladder down")
    seen = bool((ladder & explored[floor]).any())
    opened = floor == 0 or int(snap["kills"]) >= 8
    directed = _search_way(game, explored, s)
    missing = sorted(a for a in prep if not _held(a, game, world.capabilities(game, explored), items))
    if entries:
        if s.ladder_floor == floor and not opened:
            return 1.0, "kills", ""
        if "ladder" in things and (s.achievement in entries or s.thing in ("ladder down", "ladder")):
            if seen and opened:
                if missing:
                    return 0.0, "", f"what to hold first is not in hand ({', '.join(missing)}): that comes before the descent"
                return 1.0, "descend", ""
            if not seen:
                if missing:  # "search for the ladder to the east" passed on 43% of the saved states
                    return 0.0, "", f"what to hold first is not in hand ({', '.join(missing)}): that comes before the ladder"
                return (1.0, "search", "") if directed else (0.0, "", "the ladder is not seen: name a direction or place with unseen ground")
            return 0.0, "", f"the ladder is seen but closed ({int(snap['kills'])}/8 kills): the kills come first"
    targets = [a for a in [*sorted(prep), *([] if goal in FLOOR_ENTRY else [goal])] if not _held(a, game, caps, items)]
    chain, mats, feats = world.requirements(game, explored, targets) if targets else ([], set(), set())
    a = s.achievement
    if a in chain and not a.startswith("collect_"):
        if _held(a, game, caps, items):
            return 0.0, "", f"{a} is already held"
        lacks = [c for c in world.REQUIRES.get(a, ()) if c not in caps]
        short = [k for k, n in world._cost(a).items() if items.get(k, 0) < n]
        if lacks or short:
            return 0.0, "", f"{a} cannot be done yet: lacks {', '.join(lacks + short)}"
        return 1.0, "make", ""
    wanted = {item for item, _, _ in s.items} | ({a[len("collect_"):]} if a and a.startswith("collect_") else set())
    if wanted & mats:
        lacks = [c for c in world.REQUIRES.get(f"collect_{sorted(wanted & mats)[0]}", ()) if c not in caps]
        return (0.0, "", f"lacks {', '.join(lacks)} to collect it") if lacks else (1.0, "supply", "")
    if s.thing and s.thing in feats:
        known = (world._feature_mask(game, floor, s.thing) & explored[floor]).any() if s.thing in world._FEATURES else False
        return (1.0, "search", "") if directed or known else (0.0, "", f"no {s.thing} seen: name a direction or place with unseen ground")
    if floor == 0:
        opt_list = F0_PREP if guided else NONGUIDED_F0_TECH
        opt_why, first = "", True
        for opt in opt_list:
            if (int(items.get("torches", 0)) >= MAX_TORCHES_PREP if opt == "make_torch" else _held(opt, game, caps, items)):
                continue
            o_chain, o_mats, _ = world.requirements(game, explored, [opt])
            if a in o_chain and not a.startswith("collect_"):
                if _held(a, game, caps, items):
                    opt_why = opt_why or f"{a} is already held"
                    continue
                lacks = [c for c in world.REQUIRES.get(a, ()) if c not in caps]
                short = [k for k, n in world._cost(a).items() if items.get(k, 0) < n]
                if not lacks and not short:
                    return 1.0, "make", ""
                opt_why = opt_why or f"{a} cannot be done yet: lacks {', '.join(lacks + short)}"
            if not first:  # supplies and searches: for the first prep item not held only (hold what it takes, then make it)
                continue
            first = False
            need_mats = (o_mats & F0_PREP_MATS) if guided else o_mats

            def seen_cells(feature: str) -> np.ndarray:
                return world._feature_mask(game, floor, feature) & explored[floor] if feature in world._FEATURES else np.zeros_like(explored[floor])

            if wanted & need_mats:
                mat = sorted(wanted & need_mats)[0]
                lacks = [c for c in world.REQUIRES.get(f"collect_{mat}", ()) if c not in caps]
                feature = world._MATERIAL_FEATURE.get(mat, mat)
                if lacks:
                    opt_why = opt_why or f"lacks {', '.join(lacks)} to collect it"
                elif not seen_cells(feature).any():
                    opt_why = opt_why or f"no {feature} seen on this floor: search for it first, toward a direction or place with unseen ground"
                else:
                    return 1.0, "supply", ""
            need_feats = {world._MATERIAL_FEATURE[m] for m in need_mats if m in world._MATERIAL_FEATURE}
            if s.thing and s.thing in need_feats:
                cells = seen_cells(s.thing)
                if not cells.any():
                    if directed:
                        return 1.0, "search", ""
                    opt_why = opt_why or f"no {s.thing} seen: name a direction or place with unseen ground"
                elif s.place is not None and s.place[0] == floor and cells[max(0, s.place[1] - 3):s.place[1] + 4,
                                                                           max(0, s.place[2] - 3):s.place[2] + 4].any():
                    return 1.0, "search", ""  # the way to a deposit it has seen, by its place
                else:
                    opt_why = opt_why or f"{s.thing} is seen on this floor: go to it by its place and collect it"
        if opt_why:
            return 0.0, "", opt_why
    return 0.0, "", (f"{a} is not a step toward {goal} from here" if a else f"names nothing the game knows: {s.goal[:60]}")


def _held(a: str, game: Any, caps: set[str], items: dict[str, int]) -> bool:
    """The achievement's result is in hand now (an achievement unlocked before a death is not)."""
    if a in _TIER:
        return int(items.get(_TIER[a][0], 0)) >= _TIER[a][1]
    if a == "make_iron_armour":
        slots = game.snapshot().get("armour_slots")
        count = sum(1 for x in slots if x > 0) if slots is not None else int(items.get("armour", 0))
        return count >= MAX_ARMOUR_PREP
    if a in world.PROVIDES:
        return world.PROVIDES[a] in caps
    if a.startswith(("collect_", "make_torch", "make_arrow", "eat_", "place_stone", "place_torch")):
        return False
    return a in set(game.achievements)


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


_URGENT_HP_FIX = re.compile(
    r"\b(?:heal|health|hp|potion|sleep|rest|drink|water|fountain|eat|food|cow|plant|bat|snail|flee|retreat|escape|safe)\b",
    re.IGNORECASE,
)


_NON_VITAL_PROGRESS = re.compile(
    r"\b(?:ladder|descend|enter_|kill|defeat|fight|orc|zombie|skeleton|gnome|goblin|troll|lizard|kobold|"
    r"knight|archer|necromancer|pigman|elemental|wraith|boss|mob|monster|"
    r"wood|stone|sapling|iron|coal|diamond|sapphire|ruby|mine|craft|explore|search|"
    r"sword|pickaxe|table|furnace|torch|chest|armour|armor|bow|arrow|enchant|"
    r"spell|fireball|iceball|book|mana)\b",
    re.IGNORECASE,
)


def notes_crisis_cap(
    notes: str | None,
    plan_lines: list[str],
    vitals: dict[str, Any],
    names: list[str],
    *,
    achievements: set[str] | None = None,
    cap_vital_topping: bool = False,
) -> tuple[int | None, str]:
    """Deterministic hard guard for `env.trajectory_notes_grade`: returns (cap, warn).
    Caps the trajectory judge's `notes` grade at 0 when notes/PLAN are empty, or when the branch ends alive
    in an urgent crisis (food/drink/energy <= URGENT or HP <= 3) and subgoal 1 ignores it.
    With `cap_vital_topping=True` (BIRD Judge Iteration 2), also caps `notes` at 1 when HP >= 6 and subgoal 1
    is purely topping off a vital that is already >= 5 (and not an unlocked-yet achievement)."""
    if not (notes or "").strip() or not plan_lines:
        return 0, "empty or missing PLAN in notes"
    hp = int(vitals.get("health", 9))
    if hp <= 0:
        return None, ""
    food, drink, energy = int(vitals.get("food", 9)), int(vitals.get("drink", 9)), int(vitals.get("energy", 9))
    urgent = [v for v in ("drink", "food", "energy") if int(vitals.get(v, 9)) <= URGENT]
    subgoals = parse_plan(plan_lines, names)
    first_text = subgoals[0].goal if subgoals else next((ln.strip() for ln in plan_lines if ln.strip()), "")
    if not urgent and hp > 3:
        if cap_vital_topping and hp >= 6 and first_text and not _NON_VITAL_PROGRESS.search(first_text):
            have = achievements or set()
            first_ach = subgoals[0].achievement if subgoals else None
            for v in ("food", "drink", "energy"):
                val = int(vitals.get(v, 9))
                if val < 5:
                    continue
                is_v = _restores(subgoals[0], v) if subgoals else bool(re.search(_VITAL_FIX[v][1], first_text, re.IGNORECASE))
                if not is_v:
                    continue
                # Allow if this vital action is still an uncompleted achievement (e.g., first eat_cow / collect_drink)
                if first_ach and first_ach in _VITAL_FIX[v][0] and first_ach not in have:
                    return None, ""
                return 1, f"vital-topping detour: subgoal 1 tops off {v} ({val}/9) when HP {hp}/9 and {v} >= 5 (no crisis)"
        return None, ""
    fixes_vital = (
        any((_restores(subgoals[0], v) if subgoals else bool(re.search(_VITAL_FIX[v][1], first_text, re.IGNORECASE)))
            for v in urgent)
        if urgent else False
    )
    fixes_hp = bool(_URGENT_HP_FIX.search(first_text))
    if urgent and not (fixes_vital or (hp <= 3 and fixes_hp)):
        return 0, f"URGENT end-state vital crisis (HP {hp}/9, Food {food}/9, Drink {drink}/9, Energy {energy}/9) ignored by subgoal 1"
    if hp <= 3 and not (fixes_hp or fixes_vital):
        return 0, f"URGENT end-state critical health (HP {hp}/9, Food {food}/9, Drink {drink}/9, Energy {energy}/9) ignored by subgoal 1"
    return None, ""
