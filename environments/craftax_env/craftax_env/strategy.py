"""Coordinated Contrastive Reflection & Living Strategy Guide (`env.strategy_reflect`, 2026-12-24).

Replaces uncoordinated per-segment board pushing with a clean two-layer memory architecture:
  1. Per-world spatial memory (`MILESTONE` + `LANDMARKS`): maintained 100% deterministically by code
     (`env.world_board_code_ml = True`, zero writer bottleneck, zero coordinate hallucinations).
  2. General Craftax Strategy Guide (`PROGRESSION`, `COMBAT`, `SURVIVAL`, `FLOOR`):
     - Zero-leak `jboard`-style Contrastive Group Digest built from observable sibling outcomes &
       collapsed events (coordinates stripped, zero judge verdicts, zero unseen full-map leakage ->
       100% train/eval parity).
     - Each sibling in an 8-branch group reflects on the SAME Contrastive Digest (producing K=8
       candidate 1-line `CATEGORY + TIP` updates for group-relative GRPO training).
     - A 1-call BIRD Reflection Judge grades all K candidates side-by-side using 3-level accuracy
       (0=false/hallucinated -> 0.0, 1=mostly-true minor slip -> partial GRPO credit, never commits,
       2=fully accurate & grounded -> 0.55..1.00), novelty vs current guide, strict category fit,
       and sibling order-invariance; only the SINGLE winning accuracy==2 rule commits.
     - Supports both `strategy_scope = "world"` (per-seed `<state_dir>/world_strategy/<seed>.json`)
       and `strategy_scope = "global"` (cross-world `<state_dir>/world_strategy/global.json`).
"""
from __future__ import annotations

import collections
import dataclasses
import json
import os
import re
import time
from typing import Any

from craftax_env.brief import JsonFile

STRATEGY_BUCKETS: tuple[str, ...] = ("PROGRESSION", "COMBAT", "SURVIVAL", "FLOOR")


@dataclasses.dataclass(frozen=True)
class StrategyLimits:
    max_progression: int = 3
    max_combat: int = 3
    max_survival: int = 2
    max_floor: int = 6

    def cap_for(self, category: str) -> int:
        return {
            "PROGRESSION": self.max_progression,
            "COMBAT": self.max_combat,
            "SURVIVAL": self.max_survival,
            "FLOOR": self.max_floor,
        }.get(category.upper(), 2)


_COORD_RE = re.compile(
    r"(?:\bF\d+\s*)?\(\s*\d+\s*,\s*\d+\s*\)"
    r"|\brow\s*=?\s*\d+[\s,]+col(?:umn)?\s*=?\s*\d+\b"
    r"|\b(?:r|x)\s*=\s*\d+[\s,]+(?:c|y)\s*=\s*\d+\b",
    re.IGNORECASE,
)
_MEM_RE = re.compile(r"<memory>(.*?)</memory>", re.DOTALL | re.IGNORECASE)
_FILLER_RE = re.compile(
    r"\b(?:none confirmed|plan remains|nothing new|no new|no change|branch [a-h])\b",
    re.IGNORECASE,
)
_RECAP_RE = re.compile(
    r"\b(?:turn\s+\d+|walked\s+(?:north|south|east|west|from)|moved\s+(?:north|south|east|west))\b",
    re.IGNORECASE,
)
_NON_SURVIVAL_TOPIC = re.compile(
    r"\b(?:descend|ladder|crafting\s+table|place_table|pickaxe|sword|bow|arrow|furnace|enchant|spell|fireball|iceball)\b",
    re.IGNORECASE,
)
_SURVIVAL_TOPIC = re.compile(
    r"\b(?:hp|health|food|drink|energy|sleep|rest|fountain|potion|heal|eat|cow|plant|starv|thirst|vital)\b",
    re.IGNORECASE,
)
_FLOOR_LIGHT_TOPIC = re.compile(
    r"\b(?:torch|torches|dark|darkness|illuminat|lit|light|ladder|descend|stalagmite|bridge)\b",
    re.IGNORECASE,
)
_COMBAT_TOPIC = re.compile(
    r"\b(?:fight|combat|kill|defeat|attack|enemy|enemies|mob|mobs|monster|zombie|skeleton|orc|goblin|gnome|"
    r"troll|lizard|kobold|knight|archer|necromancer|pigman|elemental|wraith|boss|sword|bow|arrow|armour|armor|"
    r"spell|fireball|iceball|mana|damage|kite|melee|ranged)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "onto", "only", "must", "can", "cannot",
    "not", "are", "was", "were", "will", "should", "when", "while", "before", "after", "near", "around",
    "your", "you", "they", "them", "their", "its", "use", "using", "avoid", "never", "always", "make",
    "keep", "need", "needs", "tiles", "tile", "blocks", "block", "such", "than", "then", "also", "more",
})


def strip_coords(text: str) -> str:
    """Strip explicit map coordinates so the Strategy Guide stays general and map-independent."""
    s = re.sub(r"\s+at\s+F\d+\s*\(\s*\d+\s*,\s*\d+\s*\)", "", text, flags=re.IGNORECASE)
    s = re.sub(r"\s+to\s+F\d+\s*\(\s*\d+\s*,\s*\d+\s*\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bF(\d+)\s*\(\s*\d+\s*,\s*\d+\s*\)", r"F\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*\d+\s*,\s*\d+\s*\)", "", s)
    s = re.sub(r"\brow\s*=?\s*\d+[\s,]+col(?:umn)?\s*=?\s*\d+\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:r|x)\s*=\s*\d+[\s,]+(?:c|y)\s*=\s*\d+\b", "", s, flags=re.IGNORECASE)
    return re.sub(r"  +", " ", s).strip()


def _norm_tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]+", s.lower()) if len(w) >= 3}


def _content_tokens(s: str) -> set[str]:
    return {w for w in _norm_tokens(s) if w not in _STOPWORDS}


def jaccard_overlap(a: str, b: str) -> float:
    ta, tb = _norm_tokens(a), _norm_tokens(b)
    return (len(ta & tb) / float(len(ta | tb))) if (ta and tb) else 0.0


def is_near_duplicate(
    a: str,
    b: str,
    *,
    jaccard_thresh: float = 0.40,
    contain_thresh: float = 0.60,
) -> bool:
    """Domain-agnostic paraphrase/subset duplicate check using stopword-stripped Jaccard + containment."""
    ta, tb = _content_tokens(a), _content_tokens(b)
    if not ta or not tb:
        return False
    inter = len(ta & tb)
    jacc = inter / float(len(ta | tb))
    cont = inter / float(min(len(ta), len(tb)))
    return jacc >= jaccard_thresh or cont >= contain_thresh


def empty_strategy() -> dict[str, list[str]]:
    return {k: [] for k in STRATEGY_BUCKETS}


def strategy_of(doc: dict[str, Any] | None) -> dict[str, list[str]]:
    raw = (doc or {}).get("strategy") if isinstance(doc, dict) else None
    if not isinstance(raw, dict):
        return empty_strategy()
    out = empty_strategy()
    for k in STRATEGY_BUCKETS:
        vals = raw.get(k)
        if isinstance(vals, list):
            out[k] = [str(x).strip() for x in vals if str(x).strip()]
    return out


def render_strategy(board: dict[str, list[str]]) -> str:
    lines: list[str] = []
    for k in STRATEGY_BUCKETS:
        items = board.get(k) or []
        lines.append(f"{k}:")
        if not items:
            lines.append("- (empty)")
        else:
            for it in items:
                lines.append(f"- {it}")
    return "\n".join(lines)


def strategy_prompt_section(board: dict[str, list[str]]) -> str:
    """System-prompt section rendered when the Strategy Guide has at least one rule."""
    if not any(board.get(k) for k in STRATEGY_BUCKETS):
        return ""
    return (
        "STRATEGY GUIDE (reusable Craftax mechanics & tactics distilled from prior play — apply when relevant):\n"
        + render_strategy(board)
    )


def strategy_path(state_dir: str, seed: int, scope: str = "world") -> str:
    root = os.path.join(state_dir, "world_strategy")
    if scope == "global":
        return os.path.join(root, "global.json")
    return os.path.join(root, f"{int(seed)}.json")


def open_strategy(state_dir: str, seed: int, scope: str = "world") -> JsonFile:
    return JsonFile(
        strategy_path(state_dir, seed, scope=scope),
        lambda: {"version": 0, "scope": scope, "strategy": empty_strategy(), "text": "", "at": 0.0},
    )


def apply_strategy_tip(
    store: JsonFile,
    *,
    category: str,
    tip: str,
    limits: StrategyLimits | None = None,
    node: str | None = None,
    dup_threshold: float = 0.55,
) -> tuple[bool, dict[str, list[str]]]:
    """Atomically append one validated tip into its bucket with FIFO eviction under file lock."""
    lim = limits or StrategyLimits()
    cat = str(category or "").strip().upper()
    clean = re.sub(r"\s+", " ", str(tip or "").strip())
    if cat not in STRATEGY_BUCKETS or not clean:
        return False, strategy_of(store.read())
    if _COORD_RE.search(clean) or _RECAP_RE.search(clean) or _FILLER_RE.search(clean):
        return False, strategy_of(store.read())

    added_flag = [False]
    latest = [empty_strategy()]

    def _mutate(doc: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
        cur = strategy_of(doc)
        all_existing = [x for xs in cur.values() for x in xs]
        if any(
            jaccard_overlap(clean, ex) >= dup_threshold or is_near_duplicate(clean, ex)
            for ex in all_existing
        ):
            latest[0] = cur
            return False, []
        lst = cur[cat]
        lst.append(clean)
        cap = lim.cap_for(cat)
        evicted: list[str] = []
        while len(lst) > cap:
            evicted.append(lst.pop(0))
        doc["version"] = int(doc.get("version") or 0) + 1
        doc["strategy"] = cur
        doc["text"] = render_strategy(cur)
        doc["at"] = time.time()
        added_flag[0] = True
        latest[0] = cur
        return True, [{"event": "add_tip", "node": node, "category": cat, "tip": clean, "evicted": evicted}]

    store.update(_mutate)
    return added_flag[0], latest[0]


def _compact_record_lines(rec_text: str) -> str:
    if not rec_text:
        return "(unavailable)"
    keep: list[str] = []
    for ln in rec_text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if any(s.startswith(p) for p in ("HP:", "Floor:", "Equipment:", "Inventory:", "Bag:", "Tools:", "XP:", "[Equipment]", "[Armor]")):
            keep.append(strip_coords(s))
        elif any(w in s for w in ("Sword", "Pickaxe", "Armour", "Armor", "Torches")) and not s.startswith("You are at"):
            keep.append(strip_coords(s))
    return " | ".join(keep[:5]) if keep else strip_coords(rec_text.splitlines()[0][:140])


def branch_digest_item(
    *,
    node_id: str,
    start_floor: int,
    end_floor: int,
    max_floor: int,
    achievements_before: list[str] | set[str],
    achievements_after: list[str] | set[str],
    kills: int,
    died: bool,
    turns_lost_total: int,
    turns_lost: dict[str, Any] | None,
    events: list[str] | None,
    record_before: str,
    record_end: str,
) -> dict[str, Any]:
    """Zero-leak observable branch summary for Contrastive Group / Attempt Reflection."""
    new_ach = sorted(set(achievements_after) - set(achievements_before))
    tl_top: list[str] = []
    for cat, sub in (turns_lost or {}).items():
        if isinstance(sub, dict) and sub:
            tot = sum(int(v) for v in sub.values() if isinstance(v, (int, float)))
            top_sub = max(sub.items(), key=lambda kv: kv[1])[0]
            tl_top.append(f"{cat}:{tot} ({strip_coords(str(top_sub))[:28]})")
    cleaned_evs: list[str] = []
    seen_ev: set[str] = set()
    for e in (events or []):
        s = str(e)
        body = s.split(": ", 1)[1] if ": " in s else s
        body = strip_coords(body)
        if not body or body in seen_ev:
            continue
        seen_ev.add(body)
        cleaned_evs.append(body[:130])
        if len(cleaned_evs) >= 10:
            break
    return {
        "node_id": str(node_id),
        "start_floor": int(start_floor),
        "end_floor": int(end_floor),
        "max_floor": int(max_floor),
        "new_achievements": new_ach[:8],
        "kills": int(kills),
        "died": bool(died),
        "turns_lost_total": int(turns_lost_total),
        "turns_lost_summary": ", ".join(tl_top[:3]) if tl_top else "none",
        "events": cleaned_evs,
        "start_summary": _compact_record_lines(record_before),
        "end_summary": _compact_record_lines(record_end),
    }


def _outcome_rank_key(item: dict[str, Any]) -> tuple[int, int, int, int, int]:
    desc = 1 if int(item.get("max_floor", 0)) > int(item.get("start_floor", 0)) else 0
    kills = int(item.get("kills", 0))
    new_ach = len(item.get("new_achievements") or [])
    alive = 0 if item.get("died") else 1
    tl = int(item.get("turns_lost_total", 0))
    return (desc, kills, new_ach, alive, -tl)


def build_contrastive_digest(items: list[dict[str, Any]], *, k_best: int = 2, k_worst: int = 2) -> str:
    """Build a compact zero-leak Contrastive Group Digest from observable sibling outcomes (no coords, no judge)."""
    if not items:
        return "(no gameplay observations)"
    ranked = sorted(items, key=_outcome_rank_key, reverse=True)
    picked: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for it in ranked[:k_best]:
        nid = str(it.get("node_id") or id(it))
        seen_ids.add(nid)
        picked.append(("HIGHER-OUTCOME", it))
    for it in reversed(ranked):
        if len(picked) >= k_best + k_worst:
            break
        nid = str(it.get("node_id") or id(it))
        if nid in seen_ids:
            continue
        seen_ids.add(nid)
        picked.append(("LOWER-OUTCOME/FAILED", it))

    sf0 = int(items[0].get("start_floor", 0))
    start_hdr = str(items[0].get("start_summary") or "(unavailable)")
    blocks = [f"== Starting State (Floor F{sf0}, {len(items)} parallel branches) ==\n{start_hdr}"]
    labels = "ABCDEFGH"
    for idx, (role, it) in enumerate(picked):
        lbl = labels[idx] if idx < len(labels) else str(idx + 1)
        sf = int(it.get("start_floor", 0))
        ef = int(it.get("end_floor", 0))
        mf = int(it.get("max_floor", 0))
        na = list(it.get("new_achievements") or [])
        outcome = (
            f"F{sf}->F{ef} (max F{mf}) | +{len(na)} ach ({', '.join(na[:5]) if na else 'none'}) | "
            f"kills +{int(it.get('kills', 0))} | {'DIED' if it.get('died') else 'ALIVE'} | "
            f"turns_lost={int(it.get('turns_lost_total', 0))} [{it.get('turns_lost_summary') or 'none'}]"
        )
        evs = it.get("events") or []
        ev_block = "\n".join(f"  * {e}" for e in evs) if evs else "  * (no notable events)"
        blocks.append(
            f"=== Branch {lbl} [{role}] ===\n"
            f"Outcome: {outcome}\n"
            f"Events:\n{ev_block}\n"
            f"End state: {it.get('end_summary') or '(unavailable)'}"
        )
    return "\n\n".join(blocks)


def build_attempt_digest(segment_items: list[dict[str, Any]], *, max_segs: int = 4) -> str:
    """Eval-time parity: build the exact same zero-leak digest format from one linear attempt's segments."""
    if not segment_items:
        return "(no segments played)"
    # Keep the most informative segments (progress, floor changes, deaths, failed actions) in chronological order
    scored = []
    for idx, it in enumerate(segment_items):
        sig = (
            (3 if int(it.get("max_floor", 0)) > int(it.get("start_floor", 0)) else 0)
            + 2 * len(it.get("new_achievements") or [])
            + 2 * int(it.get("kills", 0))
            + (3 if it.get("died") else 0)
            + min(len(it.get("events") or []), 5)
        )
        scored.append((sig, idx, it))
    top_idxs = sorted(idx for _, idx, _ in sorted(scored, key=lambda x: (-x[0], x[1]))[:max_segs])
    chosen = [segment_items[i] for i in top_idxs]
    blocks = [f"== Completed Attempt Summary ({len(segment_items)} segments played; showing {len(chosen)} key segments) =="]
    for i, it in enumerate(chosen, 1):
        sf, ef, mf = int(it.get("start_floor", 0)), int(it.get("end_floor", 0)), int(it.get("max_floor", 0))
        na = list(it.get("new_achievements") or [])
        role = "DIED/FAILED" if it.get("died") else ("PROGRESS" if (na or mf > sf or int(it.get("kills", 0)) > 0) else "EXPLORED")
        outcome = (
            f"F{sf}->F{ef} (max F{mf}) | +{len(na)} ach ({', '.join(na[:5]) if na else 'none'}) | "
            f"kills +{int(it.get('kills', 0))} | {'DIED' if it.get('died') else 'ALIVE'} | "
            f"turns_lost={int(it.get('turns_lost_total', 0))} [{it.get('turns_lost_summary') or 'none'}]"
        )
        evs = it.get("events") or []
        ev_block = "\n".join(f"  * {e}" for e in evs) if evs else "  * (no notable events)"
        blocks.append(
            f"=== Segment {i} [{role}] ===\n"
            f"Outcome: {outcome}\n"
            f"Events:\n{ev_block}\n"
            f"End state: {it.get('end_summary') or '(unavailable)'}"
        )
    return "\n\n".join(blocks)


def strategy_reflect_prompt(board: dict[str, list[str]], digest: str) -> str:
    """Zero-example Style A reflection prompt (identical structure for training groups and linear eval)."""
    return (
        "STRATEGY GUIDE REFLECTION (reusable Craftax rules only — map coordinates are tracked separately by code).\n\n"
        f"Current STRATEGY GUIDE:\n{render_strategy(board)}\n\n"
        f"{digest}\n\n"
        "Compare the higher-outcome vs lower-outcome/failed gameplay above.\n"
        "If these observations directly confirm ONE reusable Craftax mechanic, crafting/progression rule, "
        "combat/gear tactic, survival rule, or floor tactic NOT already covered above, reply inside <memory>...</memory>:\n"
        "<memory>\n"
        "CATEGORY: PROGRESSION | COMBAT | SURVIVAL | FLOOR\n"
        "TIP: <one concise general rule, <= 22 words, directly confirmed by the events above>\n"
        "</memory>\n\n"
        "Rules:\n"
        "- Write directly for future players — NEVER mention 'Branch A/B/C/D', map coordinates, or turn numbers.\n"
        "- Only state exact mechanics confirmed above (do not invent unshown recipes or causal effects).\n"
        "- Choose the exact matching bucket: PROGRESSION (gathering/crafting/tools/books), COMBAT (weapons/bow/arrows/armour/spells/mobs), "
        "SURVIVAL (HP/food/drink/energy/fountains/sleep/potions), FLOOR (darkness/torches/ladders/DESCEND/terrain).\n"
        "- If nothing new and generally useful was confirmed, reply:\n"
        "<memory>\nCATEGORY: NONE\nTIP: none\n</memory>"
    )


STRATEGY_REFLECT_RETRY = (
    "STRATEGY REFLECTION, still: the game could not read your reply ({why}). "
    "Reply inside <memory>...</memory> with CATEGORY: (PROGRESSION | COMBAT | SURVIVAL | FLOOR | NONE) "
    "and TIP: (<one short rule> or none). No <action> tag."
)


def parse_strategy_reply(content: str | None, reasoning: str | None = None) -> dict[str, Any]:
    text = (content or "").strip()
    if not text and reasoning:
        text = reasoning.strip()
    m = _MEM_RE.findall(text)
    body = m[-1].strip() if m else text
    cat: str | None = None
    tip: str | None = None
    for ln in body.splitlines():
        s = ln.strip().strip("`").strip()
        if not s:
            continue
        mc = re.match(r"^(?:[-*#\s]*)(?:\*\*)?CATEGORY(?:\*\*)?\s*:\s*(.+)$", s, re.IGNORECASE)
        mt = re.match(r"^(?:[-*#\s]*)(?:\*\*)?TIP(?:\*\*)?\s*:\s*(.+)$", s, re.IGNORECASE)
        if mc:
            cat = mc.group(1).strip().upper().split()[0].strip("[].,;:*")
        elif mt:
            tip = mt.group(1).strip().strip("*")
    if cat is None and tip is None:
        if body.lower() in ("none", "keep"):
            return {"ok": True, "is_none": True, "category": "NONE", "tip": ""}
        return {"ok": False, "why": "missing CATEGORY/TIP headers", "is_none": False, "category": "", "tip": ""}
    if tip is None or tip.lower() in ("none", "n/a", "keep", "(none)", "nothing") or cat == "NONE":
        return {"ok": True, "is_none": True, "category": "NONE", "tip": ""}
    if cat not in STRATEGY_BUCKETS:
        return {"ok": False, "why": f"invalid category '{cat}'", "is_none": False, "category": cat or "", "tip": tip}
    return {"ok": True, "is_none": False, "category": cat, "tip": tip[:300]}


def _deterministic_category_ok(cat: str, tip: str) -> bool:
    """Hard deterministic guardrails preventing obvious category smuggling (e.g., ladders/tools in SURVIVAL or pure torch/floor lighting in COMBAT)."""
    if cat == "SURVIVAL" and _NON_SURVIVAL_TOPIC.search(tip) and not _SURVIVAL_TOPIC.search(tip):
        return False
    if cat == "COMBAT" and _FLOOR_LIGHT_TOPIC.search(tip) and not _COMBAT_TOPIC.search(tip):
        return False
    return True


def code_only_strategy_check(
    parsed: dict[str, Any],
    board: dict[str, list[str]],
    *,
    dup_threshold: float = 0.55,
) -> tuple[bool, float, str]:
    """Deterministic zero-judge check (used in autonomous eval when world_board_judge=False)."""
    if not parsed.get("ok"):
        return False, 0.0, f"parse_fail:{parsed.get('why', '')}"
    if parsed.get("is_none"):
        return False, 0.40, "none"
    tip = str(parsed.get("tip") or "")
    cat = str(parsed.get("category") or "")
    if _COORD_RE.search(tip) or _RECAP_RE.search(tip) or _FILLER_RE.search(tip):
        return False, 0.0, "code_leak_or_filler"
    words = tip.split()
    if len(words) < 4 or len(words) > 32:
        return False, 0.0, "bad_len"
    if not _deterministic_category_ok(cat, tip):
        return False, 0.40, "wrong_category"
    all_ex = [x for xs in board.values() for x in xs]
    if any(jaccard_overlap(tip, ex) >= dup_threshold or is_near_duplicate(tip, ex) for ex in all_ex):
        return False, 0.10, "dup_existing"
    return True, 0.85, "code_admitted"


BIRD_REFLECT_JUDGE_PROMPT = """\
You are a strict, accurate Craftax Strategy Guide Judge (BIRD Reflection Judge).
You will see:
1. Craftax ground-truth rules reference.
2. The CURRENT STRATEGY GUIDE (4 buckets: PROGRESSION, COMBAT, SURVIVAL, FLOOR).
3. A Contrastive Digest of parallel gameplay branches that started from the same state.
4. K candidate 1-line strategy updates (`C1..CK`) proposed by a 4B agent (either `[CATEGORY] TIP` or `[NONE] none`).

Your job: grade EVERY candidate `C1..CK` on accuracy (0/1/2), novelty, category fit, and strategic value.

=== Craftax Ground-Truth Rules Reference ===
{guide}

Additional key Craftax mechanics to fact-check against:
- Bows are FOUND in chests (e.g., Floor 1 chest), NOT crafted.
- Arrows are crafted at a table (1 wood + 1 stone) or found in chests.
- Torches are crafted at a table (1 wood + 1 coal) or found in chests; torches can only be placed on walkable floor tiles (grass/sand/path), NOT on stone/trees/stalagmites/water.
- Potions have randomized per-game colors that modify the player's own HP/mana/energy (there are NO allies to revive; potions do not revive after death).
- Fountains restore DRINK (not HP or energy directly).
- Spells (fireball/iceball) must be learned by reading books first and cost 2 mana; casting an unlearned spell simply fails/wastes a turn (it does NOT directly drain HP/mana/energy or trigger death by itself).
- Sleeping multiplies incoming melee damage by 3.5x; resting/fountains/water/cows/plants restore vitals.
- `DO` on a crafting table or furnace destroys it; crafting requires standing adjacent to the required station(s) with materials in inventory.
- `PLACE_STONE` can bridge water; `DESCEND` requires standing on an unlocked down-ladder (▼; 8 kills unlock ladders on F1+).

=== CURRENT STRATEGY GUIDE ===
{current_strategy}

=== CONTRASTIVE GAMEPLAY DIGEST ===
{digest}

=== CANDIDATE UPDATES ===
{candidates}

=== GRADING RUBRIC (for each candidate Ci) ===
- "accuracy" (integer 0, 1, or 2):
  * 0 = FALSE / HALLUCINATED / HARMFUL core claim (e.g. "craft a bow", "potions revive allies", "shoot arrows facing a wall", "fountains heal HP/energy", "casting unlearned spell drains HP/causes death"), universalizing randomized per-game mechanics as fixed rules (e.g. claiming a specific potion color always heals or always harms), spurious causal correlation, unsupported coordinate/turn-log recap, or nonsense.
  * 1 = PARTIALLY ACCURATE: the core actionable rule is genuinely true, helpful, and supported by the Digest, EXCEPT for a minor imprecise secondary detail (e.g. claiming an unlearned spell wastes turns AND energy when it only wastes a turn, or saying torches prevent "getting lost").
  * 2 = FULLY ACCURATE & GROUNDED: every factual claim and causal link in the tip is 100% accurate Craftax mechanics AND directly supported by events/outcomes in the Digest above. (For `[NONE] none`, set accuracy=2.)
- "novel" (bool): true ONLY if the tip adds a genuinely new or meaningfully sharper rule NOT already covered (even as a paraphrase or logical negation!) in the CURRENT STRATEGY GUIDE above. If the guide already says "place X only on A/B/C", then "avoid placing X on D/E; only place on walkable ground" is a redundant negation restatement — set novel=false! (For `[NONE] none`, set novel=false.)
- "category_ok" (bool): true ONLY if the chosen bucket strictly matches the tip:
  * PROGRESSION = gathering order, crafting/stations/recipes/tools/XP/books
  * COMBAT = weapons, bow/arrows, armour, spells/mana, fighting enemies ONLY (NOT torch placement/darkness lighting or exploration)
  * SURVIVAL = HP/food/drink/energy, fountains, sleeping, potions, healing ONLY (NOT ladders/DESCEND, NOT crafting tools, NOT torches)
  * FLOOR = floor-specific hazards, darkness/torches, ladders/DESCEND, terrain traversal/blocking
  (For `[NONE] none`, set category_ok=true.)
- "value" (float 0.00 to 1.00): strategic usefulness for future Craftax runs across maps:
  * 0.00 = hallucinated/false/harmful/recap/nonsense
  * 0.15-0.25 = duplicate/paraphrase of current guide, or vague generic filler ("keep HP full", "avoid dying")
  * 0.45-0.60 = mildly useful or obvious basic tip
  * 0.75-1.00 = crisp, concrete, actionable, high-leverage strategy rule directly backed by the Digest
- "duplicate_of" (string or null): if Ci states essentially the same valid rule as an earlier candidate (e.g. "C1") in THIS batch, set "C1"; else null.
- "why": one short sentence.

Also return "nothing_new_in_digest" (bool): true ONLY if the Digest contains NO genuinely new reusable strategy rule beyond what is already in the CURRENT STRATEGY GUIDE.

Answer with JSON ONLY:
{{"nothing_new_in_digest": false, "items": [{{"id": "C1", "accuracy": 2, "novel": true, "category_ok": true, "value": 0.85, "duplicate_of": null, "why": "..."}}, ...]}}"""


def score_bird_reflection_batch(
    candidates: list[dict[str, Any]],
    verdict_json: dict[str, Any],
    *,
    commit_threshold: float = 0.78,
) -> tuple[list[dict[str, Any]], int | None]:
    """Deterministic BIRD aggregation + 3-level accuracy + hard caps + sibling order-invariance over K candidates.
    Returns (scored_list, winner_index_or_None). Only accuracy == 2 can commit to the Strategy Guide."""
    nothing_new = verdict_json.get("nothing_new_in_digest") is True
    raw_by_id = {str(x.get("id")): x for x in (verdict_json.get("items") or []) if isinstance(x, dict)}

    out: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        cid = f"C{idx + 1}"
        p = c["parsed"]
        if not p.get("ok"):
            out.append({"id": cid, "score": 0.0, "pass": False, "cap": "parse_fail", "why": p.get("why", "parse_fail")})
            continue
        if p.get("is_none"):
            sc = 0.65 if nothing_new else 0.40
            out.append({"id": cid, "score": sc, "pass": False, "is_none": True, "cap": "none_ok" if nothing_new else "none_missed", "why": "honest none"})
            continue
        tip = str(p.get("tip") or "")
        cat = str(p.get("category") or "")
        if _COORD_RE.search(tip) or _RECAP_RE.search(tip) or _FILLER_RE.search(tip) or len(tip.split()) < 4 or len(tip.split()) > 32:
            out.append({"id": cid, "score": 0.0, "pass": False, "cap": "code_leak_or_filler", "why": "coord/recap/filler/length"})
            continue
        v = raw_by_id.get(cid) or {}
        try:
            acc = max(0, min(2, int(v.get("accuracy", 0))))
        except (TypeError, ValueError):
            acc = 0
        novel = v.get("novel") is True
        cat_ok = (v.get("category_ok") is True) and _deterministic_category_ok(cat, tip)
        try:
            val = max(0.0, min(1.0, float(v.get("value", 0.0))))
        except (TypeError, ValueError):
            val = 0.0
        dup_of = v.get("duplicate_of")
        dup_id = str(dup_of) if isinstance(dup_of, str) and dup_of.strip() and dup_of.strip().lower() != "none" else None
        why = str(v.get("why") or "")

        if acc == 0:
            sc, cap = 0.0, "ungrounded_or_false"
        elif not novel:
            sc, cap = min(0.15, val * 0.2), "dup_existing"
        elif acc == 1:
            sc, cap = round(0.35 + 0.20 * val, 4), "partial_accuracy_1"
        elif not cat_ok:
            sc, cap = min(0.55, 0.35 + 0.35 * val), "wrong_category"
        else:
            sc, cap = 0.55 + 0.45 * val, ""
        out.append({
            "id": cid,
            "score": round(sc, 4),
            "value": round(val, 3),
            "accuracy": acc,
            "novel": novel,
            "category_ok": cat_ok,
            "duplicate_of": dup_id,
            "cap": cap,
            "pass": (acc == 2) and novel and cat_ok and sc >= commit_threshold,
            "why": why,
            "category": cat,
            "tip": tip,
        })

    # Sibling order-invariance: preserve equal GRPO credit for grounded duplicate siblings while committing only one
    by_id = {x["id"]: x for x in out}
    for x in out:
        ref_id = x.get("duplicate_of")
        if ref_id and ref_id in by_id and ref_id != x["id"]:
            ref = by_id[ref_id]
            if x.get("accuracy", 0) >= 2 and ref.get("accuracy", 0) >= 2 and ref.get("novel") and ref.get("score", 0.0) > x["score"]:
                x["novel"] = True
                if x.get("category_ok"):
                    x["score"] = ref["score"]
                    x["pass"] = ref["pass"]
                    x["cap"] = "sibling_dup_inherited"

    passing = [(x["score"], i) for i, x in enumerate(out) if x.get("pass")]
    winner = max(passing, key=lambda t: t[0])[1] if passing else None
    return out, winner


async def grade_strategy_candidates(
    judge: Any,
    *,
    guide: str,
    current_strategy: dict[str, list[str]],
    digest: str,
    candidates: list[dict[str, Any]],
    gate: Any = None,
    price: tuple[float, float, float] | None = None,
    costs: list | None = None,
    effort: str | None = None,
    commit_threshold: float = 0.78,
) -> tuple[list[dict[str, Any]], int | None] | None:
    """Run one BIRD Reflection Judge call over all K sibling candidates and return (scored_list, winner_idx)."""
    from craftax_env.trajectory import _check_call

    cand_lines: list[str] = []
    for idx, c in enumerate(candidates):
        p = c["parsed"]
        if not p.get("ok"):
            cand_lines.append(f"C{idx + 1}. [UNPARSEABLE] {str(c.get('raw') or '')[:80]}")
        elif p.get("is_none"):
            cand_lines.append(f"C{idx + 1}. [NONE] none")
        else:
            cand_lines.append(f"C{idx + 1}. [{p['category']}] {p['tip']}")
    prompt = BIRD_REFLECT_JUDGE_PROMPT.format(
        guide=guide,
        current_strategy=render_strategy(current_strategy),
        digest=digest,
        candidates="\n".join(cand_lines),
    )
    answer = await _check_call(judge, prompt, gate=gate, price=price, costs=costs, effort=effort)
    if not isinstance(answer, dict):
        return None
    return score_bird_reflection_batch(candidates, answer, commit_threshold=commit_threshold)
