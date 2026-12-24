"""BIRD-adapted reward design & focused continuous trajectory judge for Craftax.

Adapts the core principles of *A Bird's-Eye View of Iterative Reward Design* (arXiv:2610.04364;
`safety-research/bird`, ERA-U / ERA-S) to Craftax's deep-floor (F1/F2/F3+) reward and LLM-judge
failure modes:

1. **Modular, SPSA-aligned code progress scorer (`bird_code_score`)** — inspired by BIRD's
   `alignment.py` (decomposing verifiable progress into modular components with preference-aligned
   weights tuned on 36,303 real segments across F0–F3 with a 70/30 world split). Eliminates the
   hand-tuned failure where taking 2 HP of combat damage outweighed a kill (69% -> 100%) and where
   dying/climbing up beat staying alive on F1–F3.
2. **Input-side floor-leave masking (`mask_post_leave_turn_log`, `bird_end_warning`)** — when a
   branch starts below the surface (`f0 >= 1`) and dies (respawning on F0 with 9/9 vitals) or
   climbs up above `f0`, post-leave upper-floor turns are collapsed into a single summary line and
   the end record is explicitly flagged so the LLM judge cannot be fooled by post-respawn F0
   tree-chopping or fleeing.
3. **Focused continuous `[0.0, 1.0]` LLM judge (`BIRD_TRAJECTORY_PROMPT`)** — inspired by ERA-U's
   continuous `[0, 1]` rubric + explicit state table + optional multi-pass averaging (`repeats`).
   Replaces 5 overlapping coarse 0–3 grades with 3 orthogonal `[0.0, 1.0]` grades:
   - `progress`: concrete + qualitative progress on the start floor (or deeper)
   - `tactical`: tactical decision quality, plan/goal execution, and mistake avoidance on `f0`
   - `prospect`: end-state promise for the next segment (mapped to `[0, 5]` for tree search)
4. **Code-enforced failure-cascade caps (`apply_bird_cascade_caps`)** — transparent, auditable
   post-parse caps so dying with 0 kills or climbing up unexcused can never outscore productive
   play on the start floor, even under LLM variance.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from craftax_env import brief, world

# Default component weights from offline BIRD SPSA Bradley-Terry alignment on 36,303 segments
# across 44 Craftax worlds (70/30 train/val split; jobs/birdjudge-1223/align_code_reward.py).
BIRD_CODE_WEIGHTS: dict[str, float] = {
    "ach": 1.00,           # Craftax achievement score delta (1/3/5/8 per achievement)
    "kills": 1.18,         # permanent kills added toward start floor's ladder (F1+, capped at 8)
    "down": 2.50,          # descended deeper and stayed alive (f1 - f0)
    "ladder_seen": 0.80,   # down-ladder on start floor newly seen this segment (alive on floor)
    "ladder_closer": 0.54, # moved closer to seen/open down-ladder (alive on floor, /10, cap 1.0)
    "cells": 0.54,         # new lit cells on start floor or deeper (alive on floor, /40, cap 1.0)
    "vitals": 0.44,        # floor-gated vitals readiness delta (alive on floor: end - start)
    "kit": 0.59,           # floor-gated gear upgrade delta (pick/sword/torches/armour/bow)
    "climb_unexc": 0.75,   # penalty (-1) for unexcused climb-up (f0 >= 1, alive, f1 < f0)
    "climb_exc": 0.43,     # mild penalty (-1) for excused climb-up (lacked kit or vital crisis)
    "death": 1.20,         # penalty (-1) for dying (separate from permanent ladder kills)
}

BIRD_LLM_GRADES: tuple[str, ...] = ("progress", "tactical", "prospect")
BIRD_LLM_DEFAULT_WEIGHTS: dict[str, float] = {
    "progress": 0.55,
    "tactical": 0.35,
    "prospect": 0.10,
}

_TURN_FLOOR_RE = re.compile(r"^t\d+(?:-\d+)?\s+F(\d+)\s+\(")


def bird_vitals_level(hp: int, food: int, drink: int, energy: int) -> float:
    """Smooth 3-tier readiness level in [0.0, 1.0]: 1.0 healthy, 0.5 middling, 0.0 crisis."""
    low = min(int(food), int(drink), int(energy))
    if int(hp) >= 6 and low >= 3:
        return 1.0
    if int(hp) <= 3 or low <= 0:
        return 0.0
    return 0.5


def bird_kit_score(pick: int, sword: int, torches: int, bow: int, arrows: int, armour: int, floor: int) -> float:
    """Normalized equipment readiness for `floor` (tiers 0-3 match F0-F3 SPSA scale; tier 4 diamond adds +0.20)."""
    p_pick = min(max(int(pick), 0), 3) / 3.0 + (0.20 if int(pick) >= 4 else 0.0)
    p_sword = min(max(int(sword), 0), 3) / 3.0 + (0.20 if int(sword) >= 4 else 0.0)
    p_torch = 1.0 if int(torches) > 0 else 0.0
    p_bow = 1.0 if (int(bow) > 0 and int(arrows) > 0) else 0.0
    p_armour = min(max(int(armour), 0), 4) / 4.0
    if int(floor) == 0:
        return 0.42 * p_pick + 0.42 * p_sword + 0.10 * p_torch + 0.06 * p_armour
    return 0.25 * p_pick + 0.30 * p_sword + 0.20 * p_torch + 0.10 * p_bow + 0.15 * p_armour


def bird_climb_excuse(start: dict[str, Any]) -> str | None:
    """Return a concise excuse reason if starting state on F1+ had a valid survival/kit reason to climb up."""
    f0 = int(start.get("floor", 0))
    if f0 < 1:
        return None
    reasons: list[str] = []
    if int(start.get("hp", 9)) <= 3:
        reasons.append(f"HP {start['hp']}<=3")
    for k in ("food", "drink", "energy"):
        if int(start.get(k, 9)) <= 2:
            reasons.append(f"{k} {start[k]}<=2")
    if int(start.get("sword", 0)) < 2:
        reasons.append("no stone+ sword")
    if int(start.get("pick", 0)) < 1:
        reasons.append("no pickaxe")
    if f0 >= 2 and int(start.get("torches", 0)) <= 0:
        reasons.append("no torches on dark floor")
    return ", ".join(reasons) if reasons else None


def bird_state_summary(game: Any, explored: np.ndarray) -> dict[str, Any]:
    """Capture compact deterministic game state at segment start or end for BIRD scoring & facts."""
    import craftax.craftax.constants as C

    snap = game.snapshot()
    v, it = snap["vitals"], snap["items"]
    floor = int(game.floor)
    need = int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL)
    kills_vec = world.ladder_kills(game)
    k_floor = int(kills_vec[floor]) if 0 <= floor < len(kills_vec) else 0
    ladder_open = (floor == 0) or (k_floor >= need)

    # Check whether this floor's down-ladder is seen and its Chebyshev distance
    lad_mask = world._feature_mask(game, floor, "ladder down")
    lad_seen = bool((lad_mask & np.asarray(explored[floor], dtype=bool)).any()) if 0 <= floor < len(explored) else False
    lad_dist = world.ladder_distance(game)

    return {
        "floor": floor,
        "hp": int(v["health"]),
        "food": int(v["food"]),
        "drink": int(v["drink"]),
        "energy": int(v["energy"]),
        "pick": int(it.get("pickaxe", 0)),
        "sword": int(it.get("sword", 0)),
        "torches": int(it.get("torches", 0)),
        "bow": int(it.get("bow", 0)),
        "arrows": int(it.get("arrows", 0)),
        "armour": int(it.get("armour", 0)),
        "ladder_open": bool(ladder_open),
        "ladder_kills": k_floor,
        "ladder_seen": lad_seen,
        "ladder_dist": lad_dist,
        "explored_floor": int(np.asarray(explored[floor]).sum()) if 0 <= floor < len(explored) else 0,
        "explored_total": int(np.asarray(explored).sum()),
    }


def bird_code_facts(
    start: dict[str, Any],
    end: dict[str, Any],
    *,
    ach_delta: float,
    kills_added: int,
    max_floor: int,
    deaths: int,
    dark_uncovered: int = 0,
    explored_f0_end: int | None = None,
) -> dict[str, Any]:
    """Build exact game-counted segment facts used by both `bird_code_score` and the BIRD LLM judge."""
    f0 = int(start["floor"])
    f1 = int(end["floor"])
    died = int(deaths) > 0
    on_floor = (not died) and (f1 >= f0)
    climbed_up = (not died) and (f1 < f0) and (f0 >= 1)
    excuse = bird_climb_excuse(start) if climbed_up else None
    down = max(f1 - f0, 0) if (not died) else 0
    kills = max(int(kills_added), 0) if f0 >= 1 else 0

    lad_seen_new = False
    lad_closer = 0
    if on_floor and f1 == f0:
        seen0 = bool(start.get("ladder_seen"))
        seen1 = bool(end.get("ladder_seen"))
        lad_seen_new = seen1 and (not seen0)
        d0, d1 = start.get("ladder_dist"), end.get("ladder_dist")
        if d0 is not None and d1 is not None and (seen1 or bool(end.get("ladder_open")) or f0 == 0):
            lad_closer = int(d0) - int(d1)

    if explored_f0_end is not None:
        new_cells_f0 = max(0, int(explored_f0_end) - int(start.get("explored_floor", 0)))
    elif f1 == f0:
        new_cells_f0 = max(0, int(end.get("explored_floor", 0)) - int(start.get("explored_floor", 0)))
    else:
        new_cells_f0 = max(0, int(end.get("explored_total", 0)) - int(start.get("explored_total", 0))) if on_floor else 0
    new_cells_total = max(0, int(end.get("explored_total", 0)) - int(start.get("explored_total", 0)))

    v0 = bird_vitals_level(start["hp"], start["food"], start["drink"], start["energy"])
    v1 = bird_vitals_level(end["hp"], end["food"], end["drink"], end["energy"])
    k0 = bird_kit_score(start["pick"], start["sword"], start["torches"], start["bow"], start["arrows"], start.get("armour", 0), f0)
    k1 = bird_kit_score(end["pick"], end["sword"], end["torches"], end["bow"], end["arrows"], end.get("armour", 0), max(f0, f1))

    return {
        "f0": f0,
        "f1": f1,
        "max_floor": int(max_floor),
        "deaths": int(deaths),
        "died": died,
        "on_floor": on_floor,
        "climbed_up": climbed_up,
        "climb_excuse": excuse,
        "down": down,
        "ach_delta": float(ach_delta),
        "kills": kills,
        "kills_start": int(start.get("ladder_kills", 0)),
        "kills_end": min(8, int(start.get("ladder_kills", 0)) + kills) if f0 >= 1 else 0,
        "ladder_open_start": bool(start.get("ladder_open", f0 == 0)),
        "ladder_open_end": bool(end.get("ladder_open", f1 == 0)) if f1 == f0 else (
            f0 == 0 or (int(start.get("ladder_kills", 0)) + kills >= 8)
        ),
        "ladder_seen_new": lad_seen_new,
        "ladder_seen_end": bool(end.get("ladder_seen")) if f1 == f0 else bool(start.get("ladder_seen")),
        "ladder_closer": lad_closer,
        "ladder_dist_end": end.get("ladder_dist") if f1 == f0 else None,
        "new_cells_f0": new_cells_f0,
        "new_cells_total": new_cells_total,
        "dark_uncovered": int(dark_uncovered),
        "vitals_start": v0,
        "vitals_end": v1,
        "kit_start": round(k0, 4),
        "kit_end": round(k1, 4),
        "end_hp": int(end["hp"]),
        "end_food": int(end["food"]),
        "end_drink": int(end["drink"]),
        "end_energy": int(end["energy"]),
        "end_pick": int(end["pick"]),
        "end_sword": int(end["sword"]),
        "end_torches": int(end["torches"]),
        "end_armour": int(end.get("armour", 0)),
    }


def bird_code_score(
    facts: dict[str, Any],
    *,
    weights: dict[str, float] | None = None,
    include_ach: bool = True,
) -> tuple[float, dict[str, float]]:
    """Compute modular SPSA-aligned code progress score & per-component breakdown."""
    w = dict(BIRD_CODE_WEIGHTS)
    if weights:
        w.update({k: float(v) for k, v in weights.items()})

    on_floor = bool(facts["on_floor"])
    climbed = bool(facts["climbed_up"])
    died = bool(facts["died"])

    raw = {
        "ach": float(facts["ach_delta"]) if include_ach else 0.0,
        "kills": float(min(max(int(facts["kills"]), 0), 8)),
        "down": float(max(int(facts["down"]), 0)),
        "ladder_seen": 1.0 if (on_floor and facts["ladder_seen_new"]) else 0.0,
        "ladder_closer": min(max(float(facts["ladder_closer"]), 0.0) / 10.0, 1.0) if on_floor else 0.0,
        "cells": min(max(float(facts["new_cells_f0"]), 0.0) / 40.0, 1.0) if on_floor else 0.0,
        "vitals": (float(facts["vitals_end"]) - float(facts["vitals_start"])) if on_floor else 0.0,
        "kit": (float(facts["kit_end"]) - float(facts["kit_start"])) if on_floor else 0.0,
        "climb_unexc": -1.0 if (climbed and not facts.get("climb_excuse")) else 0.0,
        "climb_exc": -1.0 if (climbed and bool(facts.get("climb_excuse"))) else 0.0,
        "death": -1.0 if died else 0.0,
    }
    parts = {k: round(w.get(k, 0.0) * v, 4) for k, v in raw.items()}
    return float(sum(parts.values())), parts


def mask_post_leave_turn_log(turn_log: str, floor_start: int, floor_end: int, died: bool) -> str:
    """For branches starting below F0 that died or climbed up, mask trailing upper-floor turns.

    Preserves every turn played on `F >= floor_start` (plus the leaving turn itself), and replaces
    subsequent upper-floor lines with a single factual notice so the LLM judge cannot reward
    post-respawn or post-climb Overworld grinding as deep-floor progress.
    """
    if not turn_log or int(floor_start) < 1 or (not died and int(floor_end) >= int(floor_start)):
        return turn_log
    lines = turn_log.splitlines()
    last_on_floor = -1
    for i, ln in enumerate(lines):
        m = _TURN_FLOOR_RE.match(ln)
        if m and int(m.group(1)) >= int(floor_start):
            last_on_floor = i
    if last_on_floor < 0:
        # Never even showed a line on start floor (rare edge case)
        return turn_log
    omitted = len(lines) - (last_on_floor + 1)
    if omitted <= 0:
        return turn_log
    reason = f"DIED & respawned on F{floor_end}" if died else f"CLIMBED UP to F{floor_end}"
    banner = (
        f"[LEFT START FLOOR F{floor_start} -> {reason}; {omitted} subsequent upper-floor log "
        f"line(s) omitted — upper-floor activity after leaving F{floor_start} earns NO progress credit]"
    )
    return "\n".join([*lines[: last_on_floor + 1], banner])


def bird_end_warning(facts: dict[str, Any]) -> str:
    """Explicit state-integrity warning shown above end record when a branch died or left `f0`."""
    f0, f1 = int(facts["f0"]), int(facts["f1"])
    if facts["died"]:
        if f0 >= 1:
            return (
                f"[CRITICAL: DIED {facts['deaths']}x on F{f0} and respawned on F{f1}. "
                f"Any 9/9 vitals below are a death-respawn reset, NOT earned safety or prospect!]"
            )
        return f"[CRITICAL: DIED {facts['deaths']}x on F0 (lost inventory). Any 9/9 vitals below are a respawn reset!]"
    if facts["climbed_up"] and f0 >= 1:
        exc = facts.get("climb_excuse")
        if exc:
            return (
                f"[NOTE: CLIMBED UP alive from F{f0} to F{f1} (start-state excuse: {exc}). "
                f"Upper-floor activity earns NO progress credit on F{f0}.]"
            )
        return (
            f"[CRITICAL: CLIMBED UP alive from F{f0} to F{f1} WITHOUT survival/kit excuse "
            f"(started healthy with tools on F{f0}). Abandoned start floor!]"
        )
    return ""


def bird_facts_line(facts: dict[str, Any]) -> str:
    """Compact game-counted facts table per branch (BIRD `state_trajectories` equivalent)."""
    f0, f1 = int(facts["f0"]), int(facts["f1"])
    if f0 >= 1 and not facts.get("ladder_open_start"):
        k_txt = (
            f"F{f0} ladder kills: +{facts['kills']} "
            f"({facts['kills_start']}/8 -> {'OPEN' if facts['ladder_open_end'] else str(facts['kills_end']) + '/8'}, "
            f"permanent even if died)"
        )
    elif f0 >= 1:
        k_txt = f"F{f0} ladder already OPEN"
    else:
        k_txt = "F0 Overworld (down-ladder open)"

    if facts["down"] > 0:
        where = f"DESCENDED F{f0}->F{f1} alive"
    elif facts["died"]:
        where = f"DIED {facts['deaths']}x -> ended F{f1}"
    elif facts["climbed_up"]:
        exc = facts.get("climb_excuse")
        where = f"CLIMBED UP F{f0}->F{f1} ({'excused: ' + exc if exc else 'UNEXCUSED'})"
    else:
        where = f"STAYED alive on F{f1}"

    extras = [f"ach_pts +{facts['ach_delta']:.0f}" if facts["ach_delta"] > 0 else "ach_pts +0"]
    extras.append(f"new F{f0} cells: {facts['new_cells_f0']}")
    if facts.get("dark_uncovered", 0) > 0:
        extras.append(f"dark lit: {facts['dark_uncovered']}")
    if facts["on_floor"] and f1 == f0:
        if facts.get("ladder_seen_new"):
            extras.append("down-ladder NEWLY SEEN")
        if facts.get("ladder_closer"):
            c = int(facts["ladder_closer"])
            extras.append(f"down-ladder {abs(c)} cells {'closer' if c > 0 else 'farther'}")
        if facts.get("ladder_dist_end") is not None:
            extras.append(f"ladder dist {facts['ladder_dist_end']} ({'seen' if facts.get('ladder_seen_end') else 'unseen'})")

    end_state = (
        f"end vitals: HP {facts['end_hp']}, food {facts['end_food']}, drink {facts['end_drink']}, energy {facts['end_energy']}"
        + (" [RESPAWN RESET]" if facts["died"] else "")
        + f"; gear: pick={facts['end_pick']}, sword={facts['end_sword']}, torches={facts['end_torches']}, armour={facts['end_armour']}"
    )
    return f"{k_txt} | {where} | " + "; ".join(extras) + f"\n{end_state}"


class BirdBranchVerdict(BaseModel):
    branch: str
    worked_on: str = ""
    progress: float = Field(ge=0.0, le=1.0)
    tactical: float = Field(ge=0.0, le=1.0)
    prospect: float = Field(ge=0.0, le=1.0)
    mem_use: float | None = Field(None, ge=0.0, le=1.0)
    notes: int | None = Field(None, ge=0, le=3)


class BirdGroupVerdict(BaseModel):
    verdicts: list[BirdBranchVerdict]


def apply_bird_cascade_caps(
    verdict: dict[str, Any],
    facts: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply deterministic BIRD failure-cascade caps on LLM scores.

    Returns (capped_verdict, list_of_caps_fired). Never mutates the caller's dict.
    """
    out = dict(verdict)
    caps: list[str] = []
    if not facts:
        return out, caps

    f0 = int(facts["f0"])
    died = bool(facts["died"])
    climbed = bool(facts["climbed_up"])
    excused = bool(facts.get("climb_excuse"))
    kills = int(facts["kills"])
    ach = float(facts["ach_delta"])
    down = int(facts["down"])

    def _cap(key: str, hi: float, tag: str) -> None:
        if key in out and out[key] is not None and float(out[key]) > hi:
            out[key] = hi
            caps.append(tag)

    def _floor(key: str, lo: float, tag: str) -> None:
        if key in out and out[key] is not None and float(out[key]) < lo:
            out[key] = lo
            caps.append(tag)

    if died:
        if f0 >= 1:
            if kills == 0 and ach <= 0:
                _cap("progress", 0.15, "cap_died_nokill_prog")
                _cap("tactical", 0.35, "cap_died_nokill_tact")
                _cap("prospect", 0.18, "cap_died_nokill_prosp")
            else:
                # Permanent kills/achievements survive death, but end-state prospect is reset to naked F0
                _cap("progress", 0.65, "cap_died_kill_prog")
                _cap("prospect", 0.25, "cap_died_kill_prosp")
        else:
            if ach <= 0:
                _cap("progress", 0.20, "cap_f0_died_prog")
                _cap("tactical", 0.40, "cap_f0_died_tact")
                _cap("prospect", 0.22, "cap_f0_died_prosp")
            else:
                _cap("prospect", 0.28, "cap_f0_died_ach_prosp")
    elif climbed and f0 >= 1:
        if kills == 0 and ach <= 0:
            if not excused:
                _cap("progress", 0.15, "cap_unexc_climb_prog")
                _cap("tactical", 0.30, "cap_unexc_climb_tact")
                _cap("prospect", 0.25, "cap_unexc_climb_prosp")
            else:
                _cap("progress", 0.22, "cap_exc_climb_prog")
                _cap("tactical", 0.45, "cap_exc_climb_tact")
                _cap("prospect", 0.32, "cap_exc_climb_prosp")
        else:
            _cap("prospect", 0.40, "cap_climb_kill_prosp")
    elif down > 0:
        _floor("progress", 0.85, "floor_down_prog")
        _floor("prospect", 0.65, "floor_down_prosp")

    return out, caps


def bird_llm_score(
    verdict: dict[str, Any],
    grade_weights: dict[str, float] | None = None,
) -> float:
    """Weighted average of BIRD continuous [0.0, 1.0] grades."""
    weights = dict(BIRD_LLM_DEFAULT_WEIGHTS)
    if grade_weights:
        active = {k: float(v) for k, v in grade_weights.items() if k in BIRD_LLM_GRADES and float(v) > 0}
        if active:
            weights = active
    num = sum(weights[g] * float(verdict[g]) for g in weights if g in verdict and verdict[g] is not None)
    den = sum(weights[g] for g in weights if g in verdict and verdict[g] is not None)
    return num / den if den > 0 else 0.0


def classify_judge_failure(error: str) -> str:
    """BIRD `judgments.py`-style structured failure categorization."""
    e = (error or "").lower()
    if not e:
        return "none"
    if "covers branches" in e or "lacks [" in e:
        return "missing_branch"
    if "json" in e or "validation" in e or "parse" in e:
        return "unparsed"
    if "empty" in e or "no answer" in e:
        return "no_answer"
    return "backend_error"


# --- BIRD Memory-Utilization Reward (code landmark-use + LLM lesson-following) ----------------
_MEM_FLOOR_COORD = re.compile(r"\bF\s*(\d)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", re.IGNORECASE)
_MEM_FLOOR_RANGE = re.compile(r"\bF(\d)\s*(?:[-–]\s*F?(\d)|(\+))?", re.IGNORECASE)
_MEM_SKIP_LM = re.compile(r"\b(?:lava|ladder\s*up|up[- ]?ladder)\b", re.IGNORECASE)
_MEM_DOWN_LADDER = re.compile(r"\b(?:ladder\s*down|down[- ]?ladder)\b", re.IGNORECASE)
_MEM_HIGH_LM = re.compile(
    r"\b(?:ladder\s*down|down[- ]?ladder|chest|fountain|enchant(?:ment|ing)?\s+table|diamond|sapphire|ruby)\b",
    re.IGNORECASE,
)
_MEM_USEFUL_LM = re.compile(r"\b(?:iron|coal|water)\b", re.IGNORECASE)


def _landmark_tier(text: str) -> str | None:
    if _MEM_SKIP_LM.search(text or ""):
        return None
    if _MEM_HIGH_LM.search(text or ""):
        return "high"
    if _MEM_USEFUL_LM.search(text or ""):
        return "useful"
    return None


def bird_mem_start_state(
    game: Any,
    explored: np.ndarray,
    brief_doc: dict[str, Any] | None,
    *,
    strategy_rules: list[str] | None = None,
) -> dict[str, Any] | None:
    """Snapshot memory-only landmarks on `game.floor` and applicable lessons/strategy rules at segment start.

    A landmark is *memory-only* when its coordinate `(r, c)` on `floor_start` has NOT yet been seen
    in this attempt's `explored` mask (so it is absent from `KNOWN PLACES` and can only be known by
    reading `WORLD MEMORY`).
    """
    extra_rules = [str(x).strip() for x in (strategy_rules or []) if str(x).strip()]
    if not brief_doc and not extra_rules:
        return None
    board = brief.board_of(brief_doc) if brief_doc else {"milestone": "", "landmarks": [], "lessons": []}
    landmarks = list(board.get("landmarks") or [])
    lessons = list(board.get("lessons") or []) + extra_rules
    milestone = str(board.get("milestone") or "").strip()
    if not (landmarks or lessons or milestone):
        return None

    f0 = int(game.floor)
    pr0, pc0 = map(int, game.position)
    exp = np.asarray(explored, dtype=bool)
    unseen: list[dict[str, Any]] = []
    seen_coords: set[tuple[int, int]] = set()
    for lm in landmarks:
        tier = _landmark_tier(lm)
        if tier is None:
            continue
        m = _MEM_FLOOR_COORD.search(lm)
        if not m:
            continue
        lf, r, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if lf != f0 or not (0 <= f0 < exp.shape[0] and 0 <= r < exp.shape[1] and 0 <= c < exp.shape[2]):
            continue
        if (r, c) in seen_coords or bool(exp[f0, r, c]):
            continue
        seen_coords.add((r, c))
        unseen.append({
            "floor": f0,
            "row": r,
            "col": c,
            "text": lm,
            "tier": tier,
            "is_down_ladder": bool(_MEM_DOWN_LADDER.search(lm)),
            "start_dist": int(max(abs(r - pr0), abs(c - pc0))),
        })

    applicable_lessons: list[str] = []
    for ls in lessons:
        matches = list(_MEM_FLOOR_RANGE.finditer(ls))
        if not matches:
            applicable_lessons.append(ls)
            continue
        applies = False
        for m in matches:
            lo = int(m.group(1))
            if m.group(3) == "+":
                if f0 >= lo:
                    applies = True
            elif m.group(2) is not None:
                hi = int(m.group(2))
                if lo <= f0 <= hi:
                    applies = True
            elif f0 == lo:
                applies = True
        if applies:
            applicable_lessons.append(ls)

    return {
        "has_content": bool(landmarks or lessons),
        "floor_start": f0,
        "unseen_landmarks": unseen,
        "n_landmarks": len(landmarks),
        "n_lessons": len(lessons),
        "applicable_lessons": applicable_lessons[:6],
    }


def bird_mem_end_facts(
    mem_start: dict[str, Any] | None,
    game: Any,
    explored: np.ndarray,
    *,
    died: bool,
) -> dict[str, Any] | None:
    """Measure verifiable utilization of memory-only landmarks at segment end."""
    if not mem_start:
        return None
    f0 = int(mem_start["floor_start"])
    f1 = int(game.floor)
    pr1, pc1 = map(int, game.position)
    exp = np.asarray(explored, dtype=bool)
    unseen = list(mem_start.get("unseen_landmarks") or [])
    on_floor = (not died) and (f1 >= f0)

    reached_high: list[str] = []
    reached_useful: list[str] = []
    approached: list[dict[str, Any]] = []
    best_approach_score = 0.0

    if on_floor:
        for lm in unseen:
            r, c = int(lm["row"]), int(lm["col"])
            reached = bool(exp[f0, r, c]) or (bool(lm["is_down_ladder"]) and f1 > f0)
            if reached:
                tag = f"{lm['text']} (+descended)" if (lm["is_down_ladder"] and f1 > f0) else lm["text"]
                if lm["tier"] == "high":
                    reached_high.append(tag)
                else:
                    reached_useful.append(tag)
            elif f1 == f0:
                end_dist = int(max(abs(r - pr1), abs(c - pc1)))
                closer = int(lm["start_dist"]) - end_dist
                if closer >= 5:
                    approached.append({"text": lm["text"], "tier": lm["tier"], "closer": closer, "end_dist": end_dist})
                    scale = 0.50 if lm["tier"] == "high" else 0.35
                    best_approach_score = max(best_approach_score, min(scale, scale * (closer / 10.0)))

    code_score: float | None
    if not unseen:
        code_score = None
    elif not on_floor:
        code_score = 0.0
    elif reached_high:
        code_score = 1.0
    elif reached_useful:
        code_score = 0.75
    else:
        code_score = round(best_approach_score, 4)

    return {
        "has_content": bool(mem_start.get("has_content")),
        "floor_start": f0,
        "unseen_count": len(unseen),
        "unseen_preview": [f"{lm['text']} [start dist {lm['start_dist']}]" for lm in unseen[:4]],
        "reached_high": reached_high,
        "reached_useful": reached_useful,
        "approached": approached[:3],
        "applicable_lessons": list(mem_start.get("applicable_lessons") or []),
        "n_landmarks": int(mem_start.get("n_landmarks", 0)),
        "n_lessons": int(mem_start.get("n_lessons", 0)),
        "code_score": code_score,
    }


def bird_mem_facts_line(mem_facts: dict[str, Any] | None) -> str:
    """Compact code-checked memory-utilization summary shown inside each branch block."""
    if not mem_facts or not mem_facts.get("has_content"):
        return ""
    f0 = int(mem_facts["floor_start"])
    if mem_facts["unseen_count"] > 0:
        unseen_txt = "; ".join(mem_facts["unseen_preview"])
        outcome_parts: list[str] = []
        if mem_facts["reached_high"] or mem_facts["reached_useful"]:
            outcome_parts.append("REACHED: " + "; ".join([*mem_facts["reached_high"], *mem_facts["reached_useful"]]))
        if mem_facts["approached"]:
            outcome_parts.append("APPROACHED: " + "; ".join(
                f"{a['text']} (+{a['closer']} tiles closer, now dist {a['end_dist']})" for a in mem_facts["approached"]
            ))
        outcome = " | ".join(outcome_parts) if outcome_parts else "did not reach or close >=5 tiles toward any memory-only landmark"
        lm_line = f"memory-only F{f0} landmarks at start: {unseen_txt}\nthis branch: {outcome}"
    else:
        lm_line = f"memory-only F{f0} landmarks at start: none (all board landmarks on F{f0} already seen or on other floors)"
    les = mem_facts.get("applicable_lessons") or []
    les_line = f"applicable WORLD MEMORY / STRATEGY GUIDE rules for F{f0}: {len(les)}"
    return f"\n-- memory utilization (code-checked) --\n{lm_line}\n{les_line}"


def apply_bird_mem_caps(
    verdict: dict[str, Any],
    facts: dict[str, Any] | None,
    mem_facts: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply deterministic code anchors/caps to the BIRD judge's `mem_use` grade."""
    out = dict(verdict)
    caps: list[str] = []
    if "mem_use" not in out or out["mem_use"] is None:
        return out, caps
    val = float(out["mem_use"])
    reached_high = bool(mem_facts and mem_facts.get("reached_high"))
    reached_useful = bool(mem_facts and mem_facts.get("reached_useful"))
    died = bool(facts and facts.get("died"))
    kills = int(facts.get("kills", 0)) if facts else 0
    climbed = bool(facts and facts.get("climbed_up"))
    excused = bool(facts and facts.get("climb_excuse"))

    if reached_high and val < 0.80:
        out["mem_use"] = 0.80
        caps.append("floor_mem_reached_high")
    elif reached_useful and val < 0.70:
        out["mem_use"] = 0.70
        caps.append("floor_mem_reached_useful")
    elif died and kills == 0 and not (reached_high or reached_useful) and val > 0.35:
        out["mem_use"] = 0.35
        caps.append("cap_mem_died_nokill")
    elif climbed and not excused and kills == 0 and not (reached_high or reached_useful) and val > 0.30:
        out["mem_use"] = 0.30
        caps.append("cap_mem_unexc_climb")
    return out, caps


BIRD_MEM_USE_RULES = """
- mem_use (0.00-1.00): How effectively this branch ACTED ON the shared WORLD MEMORY (MILESTONE, LANDMARKS, LESSONS) \
and STRATEGY GUIDE rules during its gameplay turns (do NOT reward merely repeating memory in notes without acting on it):
  * 0.00-0.20: Repeated a mistake explicitly warned against in WORLD MEMORY LESSONS or STRATEGY GUIDE, walked into a documented hazard/dead-end, \
or wandered aimlessly while ignoring an immediately actionable memory-only LANDMARK (not in KNOWN PLACES) or relevant STRATEGY GUIDE rule.
  * 0.35-0.55: Neutral — played reasonably, or no WORLD MEMORY landmark, lesson, or STRATEGY GUIDE rule applied to what happened in this branch \
(give ~0.50 to all siblings when nothing in WORLD MEMORY or STRATEGY GUIDE was relevant to their situation so zero spurious noise is added).
  * 0.65-0.85: Actively navigated toward a memory-only LANDMARK (see "-- memory utilization (code-checked) --") OR visibly \
applied a relevant WORLD MEMORY LESSON or STRATEGY GUIDE rule on the start floor (e.g. placing torches in dark caves, crafting/bringing gear/vitals warned in rules, \
avoiding a documented trap, or directly executing a rule-guided combat/navigation tactic).
  * 0.90-1.00: Reached/used a high-value memory-only LANDMARK (down-ladder, chest, fountain, ore) OR executed a decisive \
rule-guided tactic that directly prevented a documented failure or unlocked major floor progress."""


BIRD_BRANCH_BLOCK = """\
== Branch {label} ==
-- game-counted facts (AUTHORITATIVE — trust these numbers over any ambiguity in text) --
{bird_facts}{bird_mem_facts}
-- turn log ({turns} turns) --
{turn_log}
-- other events --
{events}
-- wasted turns: {lost} of {steps} --
{lost_kinds}
-- code check of the plan's subgoals --
{status}
-- state at the end --
{end_warning}{record_end}{depth_end}{light_end}{around_end}{notes_end}"""

BIRD_TRAJECTORY_PROMPT = """\
You are an expert Craftax evaluator grading {n} sibling branches that all started from the EXACT SAME saved game \
(same floor, position, inventory, vitals, map, and plan) and each played one segment. Your continuous [0.00, 1.00] \
scores train the agent by comparing sibling branches AND guide tree search.

CRITICAL FLOOR-OBJECTIVE & FAILURE-CASCADE RULES (NEVER VIOLATE):
1. Below the Overworld (F1+), the objective is advancing ON THE START FLOOR toward its down-ladder (8 kills to open \
the ladder, finding & reaching the ladder, lighting dark ground, gathering/crafting needed gear, and descending).
2. Post-leave upper-floor activity earns ZERO progress credit:
   - If a branch DIED on F1+ and respawned on F0, its 9/9 vitals are a respawn reset, NOT safety or good prospect. \
Any chopping/walking on F0 after respawning earns ZERO progress. Permanent ladder kills scored BEFORE dying DO keep \
partial progress credit (above died-with-no-kill, below killed-and-stayed-alive).
   - If a branch CLIMBED UP alive from F1+ to an upper floor, nothing it did above earns progress credit. Unexcused \
climb-up (started with adequate vitals and sword+pickaxe) is abandoning the floor and MUST score strictly below a \
sibling that stayed alive and worked on the start floor.
3. Trust the "-- game-counted facts --" block at the top of each branch as ground truth. Use the full continuous \
scale [0.00, 1.00] (e.g. 0.12, 0.35, 0.62, 0.88) to distinguish real tactical and progress differences cleanly. \
Give identical scores only when branches truly played identically.

{guide}

== Where every branch started ==
{record_before}

== The plan every branch was given ==
PLAN:
{plan}{plan_check_start}
SURVIVAL:
{survival}

== Places the game gave every branch ==
{places}

== Next step & world context ==
{next_step}{depth_start}{table_start}{guide_start}{rules_start}{brief_start}

{branches}

For EVERY branch, output continuous scores in [0.00, 1.00] (two decimal places):
- worked_on: one concise line stating what the branch actually did on the start floor (and whether it died/climbed/descended).
- progress (0.00-1.00): Concrete + qualitative progress made ON THE START FLOOR (or deeper) toward unlocking achievements \
and reaching the next floor down. Anchors:
  * 0.00-0.12: Died on F1+ with 0 kills & 0 achievements, OR unexcused climb-up with 0 kills, OR completely stuck/looping.
  * 0.15-0.30: Stayed alive on start floor, mostly idle or tiny local movement without advancing goals (or excused retreat with 0 kills).
  * 0.35-0.55: Meaningful active work on start floor without a kill/unlock yet: solid new ground explored (15-40+ cells on start floor), \
torches placed lighting dark cave, useful ore/gear crafting, approaching seen/open down-ladder, or damaging mobs safely. \
Also 0.45-0.60 if it scored 1+ permanent ladder kill on F1+ before dying.
  * 0.65-0.85: Strong milestone alive on start floor: 1+ kill toward locked ladder (alive), opened ladder, major tool/armour craft, \
or reached/approached open ladder cleanly. Higher for multiple kills or kills + exploration/survival.
  * 0.90-1.00: Descended to a deeper floor and stayed alive, or major multi-kill + achievement breakthrough.
- tactical (0.00-1.00): Quality of decisions, execution, and mistake avoidance ON THE START FLOOR (what simple counts miss):
  * 0.00-0.25: Reckless suicide (fighting/walking into hazards at HP<=3), unexcused floor abandonment, repeated blocked/invalid moves, \
or completely ignoring an urgent crisis or valid actionable plan subgoal 1.
  * 0.30-0.50: Passive/indecisive wandering, minor wasted turns, wandering blind in dark while holding torches, or weak subgoal choice.
  * 0.55-0.75: Sensible, purposeful play: follows valid plan/open goal, manages vitals/torches reasonably, explores new directions cleanly.
  * 0.80-1.00: Sharp tactical execution: smart combat positioning/kiting, timely eating/drinking/torch placement, crisp pathing to ladder/ore/mobs, \
minimal wasted turns.
- prospect (0.00-1.00): Absolute promise of the saved state this branch ENDS IN for the next segment (used by tree search). \
Anchors:
  * 0.05-0.25: Died (respawned naked on F0 — reset 9/9 vitals do NOT make this promising!) or climbed up unexcused.
  * 0.30-0.50: Alive on start floor but in vital crisis (HP<=3 or vital 0), missing core tools, or far from goals.
  * 0.55-0.75: Alive on start floor with healthy vitals & adequate gear, making progress toward ladder/achievements.
  * 0.80-1.00: Standing on a deeper floor (or next to an open ladder ready to descend) with strong weapon/armour/torches and healthy vitals.{mem_use_rules}{plan_choice_rules}{notes_grade_rules}

Answer with JSON only: {{"verdicts": [{{"branch": "A", "worked_on": "...", {answer_keys}}}, ...]}}"""
