"""GlyphBench's full Craftax, without the GlyphBench package.

Ported from GlyphBench (https://github.com/VmaxAI/glyphbench, MIT, at 6cc45a4):
``envs/craftaxfull/fork.py`` (the game wrapper and its HUD),
``verifiers_integration/prompting.py`` (system prompt blocks and the per-turn
user message) and ``protocol.py`` / ``core/action.py`` (action parsing). The
game, the Unicode renderer and the action table come from the Craftax fork
GlyphBench pins (roger-creus/Craftax at ef0cd47), so observations are the
ones GlyphBench's models saw. The GlyphBench package itself pins its own
verifiers revision and Python 3.12 only, so it is not a dependency.

JAX runs on CPU: a game step is ~1.5 ms and a render ~20 ms there, and the
eval process must not take GPU memory from the inference server.
"""

from __future__ import annotations

from craftax_env.guide import GUIDE_PROMPT

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from craftax.craftax import glyphbench_api as api

ENV_ID = "glyphbench/craftaxfull-v0"
ACTION_NAMES: tuple[str, ...] = api.ACTION_NAMES
ACTION_DESCRIPTIONS: tuple[str, ...] = api.ACTION_DESCRIPTIONS
NOOP = ACTION_NAMES.index("NOOP")
MAX_RETURN = 226.0
"""Sum of Craftax's per-achievement rewards (1/3/5/8 by tier, 67 achievements):
GlyphBench's "% of max reward" is 100 * return / 226."""
FAST_FORWARD_MAX_TICKS = 10000
RECIPES: dict[str, tuple[dict[str, int], tuple[str, ...], tuple[str, int] | None]] = {
    "MAKE_WOOD_PICKAXE": ({"wood": 1}, ("table",), ("pickaxe", 1)),
    "MAKE_STONE_PICKAXE": ({"wood": 1, "stone": 1}, ("table",), ("pickaxe", 2)),
    "MAKE_IRON_PICKAXE": ({"wood": 1, "stone": 1, "iron": 1, "coal": 1}, ("table", "furnace"), ("pickaxe", 3)),
    "MAKE_DIAMOND_PICKAXE": ({"wood": 1, "diamond": 3}, ("table",), ("pickaxe", 4)),
    "MAKE_WOOD_SWORD": ({"wood": 1}, ("table",), ("sword", 1)),
    "MAKE_STONE_SWORD": ({"wood": 1, "stone": 1}, ("table",), ("sword", 2)),
    "MAKE_IRON_SWORD": ({"wood": 1, "stone": 1, "iron": 1, "coal": 1}, ("table", "furnace"), ("sword", 3)),
    "MAKE_DIAMOND_SWORD": ({"wood": 1, "diamond": 2}, ("table",), ("sword", 4)),
    "MAKE_IRON_ARMOR": ({"iron": 3, "coal": 3}, ("table", "furnace"), None),
    "MAKE_DIAMOND_ARMOR": ({"diamond": 3}, ("table",), None),
    "MAKE_ARROW": ({"wood": 1, "stone": 1}, ("table",), None),
    "MAKE_TORCH": ({"wood": 1, "coal": 1}, ("table",), None),
}
"""Craftax's ``do_crafting``: item costs, stations within one step (8 neighbours), and the
tool level a craft only upgrades to. Feeds the action feedback for a craft that failed."""
PLACEMENTS: dict[str, dict[str, int]] = {
    "PLACE_TABLE": {"wood": 2},
    "PLACE_FURNACE": {"stone": 1},
    "PLACE_STONE": {"stone": 1},
    "PLACE_TORCH": {"torches": 1},
    "PLACE_PLANT": {"sapling": 1},
}
"""Craftax's ``place_block`` costs. A placement with them also needs the right cell ahead (PLACE_CELLS)."""
PLACED = {"PLACE_TABLE": "a crafting table", "PLACE_FURNACE": "a furnace", "PLACE_STONE": "stone",
          "PLACE_TORCH": "a torch", "PLACE_PLANT": "a sapling"}
PLACE_CELLS = {
    "PLACE_TABLE": "the cell you face must be free (no solid block and nothing on it; water and lava count as free)",
    "PLACE_FURNACE": "the cell you face must be free (no solid block and nothing on it; water and lava count as free)",
    "PLACE_STONE": "the cell you face must be free (no solid block and nothing on it); water and lava take it too, "
                   "which bridges water or covers lava",
    "PLACE_TORCH": "the cell you face must be grass, sand or path with nothing on it",
    "PLACE_PLANT": "the cell you face must be grass with nothing on it",
}
"""Which cell each placement takes, from Craftax's ``place_block`` (a creature in the cell does not stop it)."""
TORCH_CELLS = ("grass", "sand", "path", "fire grass", "ice grass")
MINE_LEVEL = {"stone": 1, "coal": 1, "stalagmite": 1, "iron": 2, "diamond": 3, "sapphire": 4, "ruby": 4}
"""The pickaxe level Craftax's DO needs per block (stalagmite gives stone, like stone)."""
PICKAXE_NAMES = {1: "a wood pickaxe", 2: "a stone pickaxe", 3: "an iron pickaxe", 4: "a diamond pickaxe"}
POTION_COLOURS = ("red", "green", "blue", "pink", "cyan", "yellow")
"""inventory.potions order; DRINK_POTION_<COLOUR> drinks one of that colour (effects are shuffled per game)."""
SPELLS = ("fireball", "iceball")
ATTRIBUTES = {"LEVEL_UP_STRENGTH": "strength", "LEVEL_UP_DEXTERITY": "dexterity", "LEVEL_UP_INTELLIGENCE": "intelligence"}
MOVE_DIRECTIONS = {"MOVE_LEFT": 1, "MOVE_RIGHT": 2, "MOVE_UP": 3, "MOVE_DOWN": 4}
ENCHANT_ITEMS = {"ENCHANT_SWORD": "sword", "ENCHANT_BOW": "bow", "ENCHANT_ARMOR": "armour"}
ENDLESS_TIMESTEPS = 1_000_000_000
"""The game's own time limit when a game has no turn limit (int32, out of reach)."""
def place(floor: int, pos) -> str:
    """THE way every env-written text names a place: ``F<floor> (row,col)``, e.g. ``F0 (19,29)``.
    The HUD prints the same numbers as ``Floor: 0 ... Pos: (19,29)``; row grows downward
    (MOVE_DOWN adds 1), col grows to the right (MOVE_RIGHT adds 1). The game record, the
    timeline, the death and respawn messages, the action feedback, the notes format and every
    judge input use this, so the policy and the judge see one convention."""
    r, c = (int(v) for v in pos)
    return f"F{int(floor)} ({r},{c})"


TABLE_BLOCK, FURNACE_BLOCK = 11, 12
"""Craftax's BlockType.CRAFTING_TABLE and FURNACE (checked against the enum in ``_load``)."""
FLOOR_NAMES = (
    "Overworld",
    "Dungeon",
    "Gnomish Mines",
    "Sewers",
    "Vaults",
    "Troll Mines",
    "Fire Realm",
    "Ice Realm",
    "Graveyard",
)
LAST_FLOOR = len(FLOOR_NAMES) - 1
"""Craftax's last floor (num_levels - 1): it has no ladder down, so its kills open nothing."""


def kills_note(floor: int, kills: int, need: int) -> str:
    """The kills toward a floor's down-ladder, for floors where they matter (1 .. LAST_FLOOR - 1; the
    Overworld's ladder is open from the start)."""
    if floor < 1 or floor >= LAST_FLOOR:
        return ""
    return f" (kills on this floor: {kills}/{need}{', its ladder down is open' if kills >= need else ''})"

_runtime: dict[str, Any] = {}
_runtime_lock = threading.Lock()


def _load(max_timesteps: int) -> tuple[Any, Any, Any]:
    """One Craftax env per process: its step is jitted with the env as a static
    argument, so a new instance per episode would recompile (seconds) every time."""
    with _runtime_lock:
        if "env" not in _runtime:
            import jax
            from craftax.craftax import ascii_renderer
            from craftax.craftax.constants import Achievement
            from craftax.craftax.envs.craftax_symbolic_env import CraftaxSymbolicEnvNoAutoReset

            _runtime.update(
                jax=jax,
                env=CraftaxSymbolicEnvNoAutoReset(),
                renderer=ascii_renderer,
                achievements=tuple(Achievement),
                values=api.action_values(),
                params={},
            )
            from craftax.craftax import constants as C
            from craftax.craftax.util import game_logic_utils as U
            from craftax.craftax.world_gen.world_gen import get_new_empty_inventory

            blocked = [C.BlockType.WATER.value, C.BlockType.LAVA.value]
            _runtime["block_names"] = {b.value: b.name.lower().replace("_", " ") for b in C.BlockType}
            _runtime["directions"] = np.asarray(C.DIRECTIONS)
            _runtime["table"], _runtime["furnace"] = C.BlockType.CRAFTING_TABLE.value, C.BlockType.FURNACE.value
            assert (_runtime["table"], _runtime["furnace"]) == (TABLE_BLOCK, FURNACE_BLOCK)
            _runtime["ladder_down"] = {C.ItemType.LADDER_DOWN.value, C.ItemType.LADDER_DOWN_BLOCKED.value}
            _runtime["ladder_up"] = C.ItemType.LADDER_UP.value
            _runtime["item_names"] = {C.ItemType.TORCH.value: "a torch", C.ItemType.LADDER_DOWN.value: "the ladder down",
                                      C.ItemType.LADDER_UP.value: "the ladder up",
                                      C.ItemType.LADDER_DOWN_BLOCKED.value: "the ladder down (closed)"}
            _runtime["solid_names"] = {_runtime["block_names"][b] for b in C.SOLID_BLOCKS}
            _runtime["kills_required"] = int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL)
            _runtime.update(
                weights=np.asarray(C.ACHIEVEMENT_REWARD_MAP, dtype=float),
                not_walkable=np.asarray(C.SOLID_BLOCK_MAPPING) | np.isin(np.arange(len(C.BlockType)), blocked),
                max_vitals=U,
                empty_inventory=get_new_empty_inventory,
            )
        params = _runtime["params"]
        if max_timesteps not in params:
            from craftax.craftax.craftax_state import EnvParams

            params[max_timesteps] = EnvParams(max_timesteps=int(max_timesteps))
        return _runtime["env"], params[max_timesteps], _runtime


# --- system prompt (GlyphBench's build_system_prompt, no memory mode) ---

_MECHANICS = (
    "CRAFTAX MECHANICS\n"
    "Craftax mechanics means the upstream Craftax rules from the bundled "
    "Craftax submodule: movement and facing, DO interactions, walkability, "
    "blocking and collision, HP, food, drink, energy, mana, day/night, mobs, "
    "combat, projectiles, drops, resources, crafting, placement, plants, "
    "water, lava, inventory/equipment state, achievements, rewards, floor "
    "transitions and gates, bows/arrows, books, spells, potions, enchantments, "
    "bosses, and terminal conditions. Registered glyphbench/craftax-* tasks "
    "use the universal Craftax action menu; actions that are irrelevant or "
    "blocked by a focused TASK/SCENARIO setup remain part of the action space "
    "and are unavailable only because of that scenario state, not because this "
    "is a separate Craftax variant."
)


def _actions_block() -> str:
    lines = ["[Actions]", "Pick exactly one per turn:"]
    lines += [f"  {name} — {desc}" for name, desc in zip(ACTION_NAMES, ACTION_DESCRIPTIONS, strict=True)]
    return "\n".join(lines)


GAME_PROMPT = (
    f"You are playing {ENV_ID}, the full Craftax roguelike from "
    "the project submodule.\n\n"
    "TASK\n"
    "Survive, explore, craft equipment, clear floors, and defeat the "
    "necromancer. Rewards are the upstream Craftax rewards: newly "
    "unlocked achievements give positive reward, and changes in health "
    "also affect reward. The episode terminates on death, on defeating "
    "the boss, or at the turn limit.\n\n"
    f"{_MECHANICS}\n\n"
    "OBSERVATION\n"
    "The grid comes from the fork's stable Unicode local renderer. "
    "The view is the 9x11 visible window centered on you; the "
    "HUD carries inventory, equipment, vitals, floor, absolute position, "
    "facing, spell knowledge, ladder progress, and achievements. "
    "Directional arrows mark your current facing. To interact with a "
    "tree, ore, mob, water, chest, fountain, or edible passive creature, "
    "face that cell and use DO. Absolute position is included because "
    "Craftax is long-horizon and navigation-relevant.\n\n"
    "CORE MECHANICS\n"
    "Food, drink, energy, mana, and HP are persistent resources. Food, "
    "drink, and energy decay over time; HP can recover when food, drink, "
    "and energy are positive. Mine trees for wood, place a table, craft "
    "pickaxes and swords, mine stone and ores, place a furnace, then "
    "progress to stronger equipment. Underground floors may need "
    "torches. Kill enough monsters on a floor to open its ladder, then "
    "stand on the ladder and DESCEND. Use ASCEND on upward ladders. "
    "Books teach fireball or iceball. Potions have color-shuffled "
    "effects per run.\n\n"
    "MOVEMENT\n"
    "MOVE_LEFT, MOVE_RIGHT, MOVE_UP, and MOVE_DOWN are absolute moves. "
    "If the target cell is blocked, the move still turns you to face "
    "that direction. DO always applies to the cell you face, not "
    "necessarily the cell you occupy.\n\n" + _actions_block()
)

OBSERVATION_CONVENTIONS = (
    "OBSERVATION CONVENTIONS\n"
    "Each turn you receive a [Grid] (Unicode text) and a [Legend] mapping each "
    "glyph to its meaning for this turn. You may also receive a [HUD] "
    "block with complementary state that cannot be read from the grid "
    "(for example turn budget, HP, inventory, score, velocity, cooldowns, "
    "or facing only when the glyph itself is not directional), plus "
    "optionally a [Message] block with one-shot env feedback (last action "
    "result, etc.). Treat the "
    "[Grid] as authoritative for spatial state and the [Legend] as "
    "authoritative for glyph meaning; do not expect the HUD to repeat "
    "positions, visible enemy locations, or facing already encoded by a "
    "directional glyph. The full action list is in this system prompt "
    "and does not repeat per turn."
)

VISIBLE_CONVENTION = (
    "After the [Grid] comes a [Visible] block: every non-ground thing on your screen by kind, "
    "nearest first (at most 4 per kind), with its absolute map position F<floor> (row,col), the "
    "same numbers as the HUD's Floor and Pos (rows grow south, cols grow east). Copy positions "
    "from it instead of counting cells in the grid."
)
"""The system-prompt note for `visible_list` (appended to OBSERVATION_CONVENTIONS)."""

_REASONING_FORMAT = (
    "RESPONSE FORMAT\n"
    "Reason before acting. {budget} Inspect the observation, "
    "track relevant state, compare plausible moves, and choose a plan before "
    "committing to an action. Always preserve room for the closing action tag. "
    "For models without a native thinking "
    "mode, write the reasoning in plain assistant text before the action. For models with "
    "a native thinking mode, use that mode normally. "
    "Your reasoning will be stored and replayed as part of the conversation on later turns.\n"
    "\n"
    "After reasoning, end your response with exactly one final action tag on "
    "its own line. Put the exact chosen action name between the tags; for "
    "example, if MOVE_FORWARD is listed and you choose it, write:\n"
    "  <action>MOVE_FORWARD</action>\n"
    "\n"
    "The action name must be one of the names in the [Actions] list. Do not emit "
    "an <action> tag until the final line; if you discuss candidate actions "
    "during reasoning, write their names as plain text or in backticks instead "
    "of XML tags. Read the grid directly — when the player glyph is "
    "directional, it shows your orientation. The evaluator parses the final "
    "complete <action> tag as your committed move and stores the preceding "
    "reasoning in the conversation transcript.\n"
    "\n"
    "Failure modes: {truncation}If the final <action> tag is missing or "
    "contains an unknown name, the turn is also forfeited the same way."
)

_ACTION_ONLY_FORMAT = (
    "RESPONSE FORMAT\n"
    "Valid action names for this task are: {valid}.\n"
    "Reply with exactly one XML action tag and no other text:\n"
    "  <action>NOOP</action>\n"
    "\n"
    "Replace NOOP with the exact action name you choose. "
    "Do not include reasoning, explanations, markdown, code fences, extra XML, "
    "or text before or after the action tag. The evaluator parses the final "
    "complete <action> tag as your committed move.\n"
    "\n"
    "{budget}If the final <action> tag is missing "
    "or contains an unknown name, the turn is also forfeited the same way."
)

_FORFEIT = {
    "freeze": "env state unchanged, turn counter still advances, reward 0",
    "noop": (
        "the env applies its NOOP/fallback action, dynamics advance "
        "normally, and reward comes from that fallback step"
    ),
}


_TERMINATION = (
    "The episode terminates on death, on defeating "
    "the boss, or at the turn limit."
)
_CONTINUOUS = (
    "Death does not end the episode: you respawn on the Overworld near the "
    "spawn point with full health, food, drink, energy and mana, and unlocked "
    "achievements stay unlocked. There is no turn limit; the episode ends on "
    "defeating the boss or when the session's time runs out."
)


_MULTI = (
    "MULTIPLE ACTIONS (active for this run)\n"
    "You may play up to {n} actions in one reply. This replaces the single final "
    "action tag above: end your response with 1 to {n} action tags, one per line, "
    "in the order to play them, for example:\n"
    "  <action>MOVE_LEFT</action>\n"
    "  <action>MOVE_LEFT</action>\n"
    "  <action>DO</action>\n"
    "The evaluator plays the final run of consecutive <action> tags in order (at most "
    "{n}; any beyond that are dropped), then shows you the new observation. Each action "
    "is one game step: mobs move, the day advances and food, drink and energy drain "
    "after every one, and you do not see the grid in between. The sequence stops at "
    "the first unknown action name and on death. Chain actions for routine work you "
    "can plan from the current grid (walking a clear path, hitting the same tree or "
    "rock, crafting at a table); act one step at a time near enemies, lava or deep "
    "water. A reply with no valid action tag is forfeited as above."
)


# action_example = True (opt-in; off keeps GlyphBench's text byte for byte): GlyphBench's shared
# format block shows MOVE_FORWARD, which Craftax has no action of, and the per-turn line never
# shows the tag. Replies like "Action: MOVE_LEFT" (no tags) were 26% of forfeits in job 11497243.
EXAMPLE_ACTION = "MOVE_LEFT"
_GENERIC_EXAMPLE = (
    "Put the exact chosen action name between the tags; for "
    "example, if MOVE_FORWARD is listed and you choose it, write:\n"
    "  <action>MOVE_FORWARD</action>\n"
)
_CRAFTAX_EXAMPLE = (
    "Put the exact chosen action name between the tags; for "
    f"example, if you choose {EXAMPLE_ACTION}, the last line of your reply is:\n"
    f"  <action>{EXAMPLE_ACTION}</action>\n"
    f"Only the tag counts: a line such as `Action: {EXAMPLE_ACTION}` or `**{EXAMPLE_ACTION}**` "
    "without the <action></action> tags is not an action and forfeits the turn.\n"
)


# recipes = True (opt-in; off keeps GlyphBench's text byte for byte): the crafting rules the game never
# states. Rescue test 11629237: from a full kit the step-120 policy made the iron pickaxe in 0/120
# children without this block and 19/120 with it.
RECIPES_PROMPT = (
    "RECIPES (the game's exact rules)\n"
    f"- PLACE_TABLE: uses 2 wood; {PLACE_CELLS['PLACE_TABLE']}.\n"
    f"- PLACE_FURNACE: uses 1 stone; {PLACE_CELLS['PLACE_FURNACE']}.\n"
    f"- PLACE_STONE: uses 1 stone; {PLACE_CELLS['PLACE_STONE']}.\n"
    "- MAKE_WOOD_PICKAXE: uses 1 wood, with a table within one step of you.\n"
    "- MAKE_STONE_PICKAXE: uses 1 wood and 1 stone, with a table within one step of you.\n"
    "- MAKE_IRON_PICKAXE: uses 1 wood, 1 stone, 1 coal and 1 iron, with a table AND a furnace both "
    "within one step of you (the 8 cells around you).\n"
    "- Stone and coal need a wood pickaxe to mine, iron needs a stone pickaxe, diamond needs an iron pickaxe.\n"
    "- Making a pickaxe or sword you already hold at that level or better does nothing.\n"
    "- A craft or placement that fails says why in the next [Message]."
)


VITALS_PROMPT = (
    "VITALS (the game's exact rules)\n"
    "- Drink falls by 1 about every 21 steps, food every 26, energy every 31.\n"
    "- While food, drink or energy is at 0 you lose 1 health about every 16 steps (energy at 0 does not count "
    "while you sleep).\n"
    "- Health grows back by 1 about every 26 steps, and only while food, drink and energy are all above 0.\n"
    "- Food: DO facing a cow, bat, snail or ripe plant. Drink: DO facing water or a fountain. Energy: SLEEP "
    "(monsters can still hit you while you sleep)."
)
"""taskset.vitals_rule: what an empty vital costs and how each is raised, said once in the system prompt
(Craftax's game_logic.update_player_intrinsics; the turn's "Low:" line of env.vitals_info only names the vitals)."""


def system_prompt(
    reasoning: bool, max_output_tokens: int | None, forfeit_mode: str, respawn: bool = False, max_actions: int = 1,
    action_example: bool = False, visible_list: bool = False, recipes: bool = False, vitals_rule: bool = False,
    guide: bool = False,
) -> str:
    forfeit = _FORFEIT[forfeit_mode]
    if reasoning:
        if max_output_tokens is None:
            budget = (
                "No explicit output-token cap is imposed: use the model's native "
                "reasoning budget and take as much reasoning as is useful."
            )
            truncation = ""
        else:
            budget = f"You may use up to {max_output_tokens} output tokens total for reasoning plus the final action."
            truncation = (
                f"If your full response exceeds {max_output_tokens} tokens before "
                f"the closing </action> tag, the action is discarded and the turn is forfeited ({forfeit}). "
            )
        fmt = _REASONING_FORMAT.format(budget=budget, truncation=truncation)
        if action_example:
            fmt = fmt.replace(_GENERIC_EXAMPLE, _CRAFTAX_EXAMPLE)
    else:
        if max_output_tokens is None:
            budget = "No explicit output-token cap is imposed, but a valid response is only the short action tag. "
        else:
            budget = (
                f"The output budget is {max_output_tokens} tokens, but a valid "
                "response should be only the short action tag. If the full response "
                f"exceeds {max_output_tokens} tokens before the closing </action> "
                f"tag, the action is discarded and the turn is forfeited ({forfeit}). "
            )
        fmt = _ACTION_ONLY_FORMAT.format(valid=", ".join(ACTION_NAMES), budget=budget)
    game = GAME_PROMPT.replace(_TERMINATION, _CONTINUOUS) if respawn else GAME_PROMPT
    conventions = f"{OBSERVATION_CONVENTIONS} {VISIBLE_CONVENTION}" if visible_list else OBSERVATION_CONVENTIONS
    # guide: GlyphBench Pro's game guide (guide.GUIDE_PROMPT), which holds every recipe, in place of the RECIPES block
    blocks = [game] + ([GUIDE_PROMPT] if guide else [RECIPES_PROMPT] if recipes else []) + ([VITALS_PROMPT] if vitals_rule else []) + [conventions, fmt] + ([_MULTI.format(n=max_actions)] if max_actions > 1 else [])
    return "\n\n---\n".join(blocks)


# --- action parsing (GlyphBench's parse_action_response + ActionSpec.index_of) ---

_XML_ACTION = re.compile(r"<\s*action\s*>(.*?)<\s*/\s*action\s*>", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE = re.compile(r"<\s*/\s*think\s*>", re.IGNORECASE)
_NOOP_FAMILY = ("NOOP", "WAIT", "DONE", "PASS", "SKIP")


def action_index(name: str) -> int | None:
    stripped = name.strip()
    if stripped in ACTION_NAMES:
        return ACTION_NAMES.index(stripped)
    folded = stripped.casefold()
    matches = [i for i, n in enumerate(ACTION_NAMES) if n.casefold() == folded]
    if len(matches) == 1:
        return matches[0]
    target = api.ACTION_ALIASES.get(stripped) or api.ACTION_ALIASES.get(stripped.upper())
    if target:
        return ACTION_NAMES.index(target)
    if folded.upper() in _NOOP_FAMILY:
        return NOOP
    return None


def parse_action(reply: str) -> tuple[int | None, str | None]:
    """The last complete <action> tag after the last </think>: (index, None), or
    (None, "no_action_tag" / "unknown_name")."""
    text = reply or ""
    closes = list(_THINK_CLOSE.finditer(text))
    region = text[closes[-1].end() :] if closes else text
    found = _XML_ACTION.findall(region)
    if not found or not found[-1].strip():
        return None, "no_action_tag"
    index = action_index(found[-1])
    return (index, None) if index is not None else (None, "unknown_name")


_TRAILING_TAGS = re.compile(r"(?:<action>[^<]*</action>\s*)+$")


def trailing_actions(reasoning: str | None) -> str | None:
    """The <action> tag(s) a reasoning ENDS with, else None: a reply whose thinking closes on its
    final tag and whose content holds none (11518276: 59 of 148 forfeits, every one a single tag
    at the very end). A tag mentioned earlier in the reasoning does not count."""
    match = _TRAILING_TAGS.search(reasoning or "")
    return match.group(0) if match else None


def parse_actions(reply: str, max_actions: int) -> tuple[list[int], str | None, int]:
    """Up to ``max_actions`` actions from the final run of consecutive <action> tags after
    the last </think> (only whitespace between them): (indices, failure, dropped). The run
    is cut at its first unknown name; with one action allowed this is ``parse_action``."""
    if max_actions <= 1:
        index, failure = parse_action(reply)
        return ([index] if index is not None else []), failure, 0
    text = reply or ""
    closes = list(_THINK_CLOSE.finditer(text))
    region = text[closes[-1].end() :] if closes else text
    found = list(_XML_ACTION.finditer(region))
    if not found or not found[-1].group(1).strip():
        return [], "no_action_tag", 0
    run = [found[-1]]
    for m in reversed(found[:-1]):
        if region[m.end() : run[0].start()].strip():
            break
        run.insert(0, m)
    played, dropped = run[:max_actions], max(0, len(run) - max_actions)
    indices = []
    for m in played:
        index = action_index(m.group(1))
        if index is None:
            break
        indices.append(index)
    if not indices:
        return [], "unknown_name", 0
    return indices, None, dropped + len(played) - len(indices)


# --- the game (GlyphBench's CraftaxForkEnv) ---


@dataclass
class Step:
    reward: float
    done: bool
    unlocked: list[str]
    fast_forward_ticks: int


def _failed_build(name: str, before: dict) -> str:
    """Why a craft or placement changed nothing, from the game's own rules."""
    items = before["items"]
    if name in RECIPES:
        cost, stations, upgrade = RECIPES[name]
        if upgrade is not None and items[upgrade[0]] >= upgrade[1]:
            return f"nothing made: you already have an equal or better {upgrade[0]}"
        needs = [f"{n} {k} (you have {items[k]})" for k, n in cost.items() if items[k] < n]
        needs += [f"a {s} within one step" for s in stations if not before[f"near_{s}"]]
        if needs:
            return "nothing made: needs " + ", ".join(needs)
        slots = before.get("armour_slots")
        if name in ("MAKE_IRON_ARMOR", "MAKE_DIAMOND_ARMOR") and slots is not None:
            level = 1 if name == "MAKE_IRON_ARMOR" else 2
            if all(x >= level for x in slots):
                return f"nothing made: all 4 armour pieces are already {'iron' if level == 1 else 'diamond'} or better"
        if name in ("MAKE_ARROW", "MAKE_TORCH"):
            key = "arrows" if name == "MAKE_ARROW" else "torches"
            if items[key] >= 99:
                return f"nothing made: you carry the most {key} you can (99)"
        return "nothing made"
    needs = [f"{n} {k} (you have {items[k]})" for k, n in PLACEMENTS[name].items() if items[k] < n]
    if needs:
        return "nothing placed: needs " + ", ".join(needs)
    block, item = before["ahead"], before.get("item_ahead")
    if block == "the map edge":
        return "nothing placed: you face the map edge"
    if item:
        return f"nothing placed: the cell ahead ({block}) has {item} on it; {PLACE_CELLS[name]}"
    if name == "PLACE_PLANT" and block != "grass":
        return f"nothing placed: a sapling only goes on grass, the cell ahead is {block}"
    if name == "PLACE_TORCH" and block not in TORCH_CELLS:
        return f"nothing placed: a torch only goes on grass, sand or path, the cell ahead is {block}"
    if block in _runtime.get("solid_names", ()):
        return f"nothing placed: the cell ahead ({block}) is solid; {PLACE_CELLS[name]}"
    return f"nothing placed: the cell ahead ({block}) can't take it; {PLACE_CELLS[name]}"


def achievement_names() -> list[str]:
    """The game's achievement names, lower case (collect_wood, ..., enter_graveyard), in the game's order."""
    from craftax.craftax.constants import Achievement

    return [a.name.lower() for a in Achievement]


class CraftaxGame:
    dark_info = False  # env.dark_info: the game says which cells of the view have no light and what a torch lit
    torch_hint = False  # env.torch_hint: on a mostly dark view the unlit line names the torches held and PLACE_TORCH
    vitals_info = False  # env.vitals_info: the game says when health was lost to an empty vital, and names low vitals
    oracle_ladder = False  # env.oracle_ladder (test only): every observation names this floor's down-ladder
    goal_lanes = False  # env.open_goals: world.critical_path gives the three open goals, not the next ladder step
    """Full Craftax from the pinned fork, with GlyphBench's HUD, message and
    sleep/rest fast-forward. ``turn`` counts model turns (forfeits included);
    the game ends at ``max_turns`` (None: never), on death or on the boss's defeat,
    unless a death is undone with ``respawn``."""

    def __init__(self, seed: int, max_turns: int | None = 10000) -> None:
        self.max_turns = int(max_turns) if max_turns else None
        self._env, self._params, self._rt = _load(self.max_turns or ENDLESS_TIMESTEPS)
        jax = self._rt["jax"]
        self._key = jax.random.PRNGKey(int(seed))
        self._key, reset_key = jax.random.split(self._key)
        _obs, self.state = self._env.reset(reset_key, self._params)
        self.turn = 0
        self.message = ""
        self.achievements = self._achievement_names()
        self.spawn = self.position

    # --- segments: save and restore the whole game ---------------------------------
    def save(self) -> dict:
        """Everything a later segment needs to continue this exact game: the upstream
        state (as numpy), the RNG key, the turn counter, the spawn point and the message.
        A restored game steps bit-identically (tests/test_segments.py)."""
        jax = self._rt["jax"]
        return {"state": jax.device_get(self.state), "key": np.asarray(self._key), "turn": self.turn,
                "spawn": list(self.spawn), "message": self.message}

    @classmethod
    def restore(cls, saved: dict, max_turns: int | None) -> "CraftaxGame":
        game = cls.__new__(cls)
        game.max_turns = int(max_turns) if max_turns else None
        game._env, game._params, game._rt = _load(game.max_turns or ENDLESS_TIMESTEPS)
        jax = game._rt["jax"]
        game.state = jax.tree.map(jax.numpy.asarray, saved["state"])
        game._key = jax.numpy.asarray(saved["key"])
        game.turn = int(saved["turn"])
        game.spawn = tuple(int(v) for v in saved["spawn"])
        game.message = saved.get("message", "")
        game.achievements = game._achievement_names()
        return game

    def light_all(self) -> None:
        """env.oracle_light (test only): every cell of every floor gets full light. Below the Overworld only a
        placed torch changes the light map, so this holds for the rest of the segment."""
        jnp = self._rt["jax"].numpy
        self.state = self.state.replace(light_map=jnp.ones_like(self.state.light_map))

    def visible(self) -> tuple[int, np.ndarray]:
        """(floor, mask): the cells of the current floor the observation shows right now,
        i.e. inside the 9x11 window and lit (light > 0.05, the renderer's own rule)."""
        floor = self.floor
        light = np.asarray(self.state.light_map[floor])
        rows, cols = light.shape
        r, c = self.position
        mask = np.zeros_like(light, dtype=bool)
        r0, r1, c0, c1 = max(0, r - 4), min(rows, r + 5), max(0, c - 5), min(cols, c + 6)
        mask[r0:r1, c0:c1] = light[r0:r1, c0:c1] > 0.05
        return floor, mask

    def view_lit_dark(self) -> tuple[int, np.ndarray, np.ndarray]:
        """(floor, lit, dark): the 9x11 view's cells of the current floor split by the renderer's light rule
        (lit: light > 0.05, what `visible` returns; dark: on screen but unlit, shown blank)."""
        floor = self.floor
        light = np.asarray(self.state.light_map[floor])
        rows, cols = light.shape
        r, c = self.position
        lit = np.zeros_like(light, dtype=bool)
        dark = np.zeros_like(light, dtype=bool)
        r0, r1, c0, c1 = max(0, r - 4), min(rows, r + 5), max(0, c - 5), min(cols, c + 6)
        lit[r0:r1, c0:c1] = light[r0:r1, c0:c1] > 0.05
        dark[r0:r1, c0:c1] = light[r0:r1, c0:c1] <= 0.05
        return floor, lit, dark

    def view_light(self) -> tuple[int, int]:
        """(lit, on the map): the cells of the 9x11 view that are on the map, and how many of them have light."""
        light = np.asarray(self.state.light_map[self.floor])
        rows, cols = light.shape
        r, c = self.position
        r0, r1, c0, c1 = max(0, r - 4), min(rows, r + 5), max(0, c - 5), min(cols, c + 6)
        window = light[r0:r1, c0:c1]
        return int((window > 0.05).sum()), int(window.size)

    def unlit(self) -> list[tuple[int, int]]:
        """The cells of the 9x11 view that are on the map but have no light (the grid shows them
        blank whatever they hold); (row, col) offsets from the player. Empty on a lit floor."""
        light = np.asarray(self.state.light_map[self.floor])
        rows, cols = light.shape
        r, c = self.position
        r0, r1, c0, c1 = max(0, r - 4), min(rows, r + 5), max(0, c - 5), min(cols, c + 6)
        dark = np.argwhere(light[r0:r1, c0:c1] <= 0.05)
        return [(int(a) + r0 - r, int(b) + c0 - c) for a, b in dark]

    def block_ahead(self) -> tuple[tuple[int, int], int]:
        """The cell the player faces and its block type id."""
        r, c = self.position
        dr, dc = self._rt["directions"][int(np.asarray(self.state.player_direction))]
        cell = (r + int(dr), c + int(dc))
        game_map = np.asarray(self.state.map[self.floor])
        inside = 0 <= cell[0] < game_map.shape[0] and 0 <= cell[1] < game_map.shape[1]
        return cell, int(game_map[cell]) if inside else -1

    def hud(self) -> str:
        """The HUD block alone, as the observation shows it."""
        return self.render()[2]

    # state accessors
    @property
    def health(self) -> float:
        return float(np.asarray(self.state.player_health))

    @property
    def floor(self) -> int:
        return int(np.asarray(self.state.player_level))

    @property
    def timestep(self) -> int:
        """The game's own clock: model turns plus fast-forwarded sleep/rest ticks."""
        return int(np.asarray(self.state.timestep))

    @property
    def position(self) -> tuple[int, int]:
        r, c = np.asarray(self.state.player_position).tolist()
        return int(r), int(c)

    @property
    def out_of_turns(self) -> bool:
        return self.max_turns is not None and max(self.turn, self.timestep) >= self.max_turns

    @property
    def achievement_score(self) -> float:
        """Craftax's reward for the unlocked achievements alone (no health term), out of 226."""
        got = np.asarray(self.state.achievements, dtype=bool)
        return float(self._rt["weights"][got].sum())

    def respawn(self, death_inventory: str, safe_radius: int | None = None) -> tuple[int, int]:
        """Undo a death: back on the Overworld at the free cell nearest the world's spawn
        point, vitals at their maximum, sleep/rest and the vitals' counters reset, the
        inventory per ``death_inventory`` ("drop_all": everything, enchantments included;
        "drop_materials": materials and consumables, tools and armour kept; "keep").
        Achievements, XP, attributes, learned spells and the world itself stay. With
        ``safe_radius``, the nearest free cell with no hostile mob or mob projectile within
        that many tiles (a square around it), else the nearest free cell."""
        jnp = self._rt["jax"].numpy
        st, U = self.state, self._rt["max_vitals"]
        at = self._free_cell(self.spawn, safe_radius=safe_radius)
        inventory, extra = st.inventory, {}
        if death_inventory == "drop_all":
            inventory = self._rt["empty_inventory"]()
            extra = {
                "sword_enchantment": jnp.zeros_like(st.sword_enchantment),
                "bow_enchantment": jnp.zeros_like(st.bow_enchantment),
                "armour_enchantments": jnp.zeros_like(st.armour_enchantments),
            }
        elif death_inventory == "drop_materials":
            zero = {k: jnp.zeros_like(getattr(st.inventory, k)) for k in (
                "wood", "stone", "coal", "iron", "diamond", "sapling", "ruby", "sapphire",
                "arrows", "torches", "books", "potions",
            )}
            inventory = st.inventory.replace(**zero)
        self.state = st.replace(
            inventory=inventory,
            player_level=jnp.asarray(0, dtype=jnp.int32),
            player_position=jnp.asarray(at, dtype=st.player_position.dtype),
            player_health=jnp.asarray(U.get_max_health(st), dtype=jnp.float32),
            player_food=jnp.asarray(U.get_max_food(st), dtype=jnp.int32),
            player_drink=jnp.asarray(U.get_max_drink(st), dtype=jnp.int32),
            player_energy=jnp.asarray(U.get_max_energy(st), dtype=jnp.int32),
            player_mana=jnp.asarray(U.get_max_mana(st), dtype=jnp.int32),
            player_recover=jnp.asarray(0.0, dtype=jnp.float32),
            player_hunger=jnp.asarray(0.0, dtype=jnp.float32),
            player_thirst=jnp.asarray(0.0, dtype=jnp.float32),
            player_fatigue=jnp.asarray(0.0, dtype=jnp.float32),
            player_recover_mana=jnp.asarray(0.0, dtype=jnp.float32),
            is_sleeping=False,
            is_resting=False,
            **extra,
        )
        return at

    def hostiles(self, floor: int = 0) -> list[tuple[int, int]]:
        """Positions of the live hostile mobs (melee and ranged) and mob projectiles on
        ``floor`` (0: the Overworld)."""
        st, out = self.state, []
        for mobs in (st.melee_mobs, st.ranged_mobs, st.mob_projectiles):
            positions, alive = np.asarray(mobs.position[floor]), np.asarray(mobs.mask[floor])
            out += [(int(p[0]), int(p[1])) for p, live in zip(positions, alive) if live]
        return out

    def hostile_near(self, cell: tuple[int, int], distance: int, floor: int = 0) -> bool:
        """A hostile mob or mob projectile within ``distance`` tiles of ``cell`` (a square)."""
        r0, c0 = cell
        return any(max(abs(r - r0), abs(c - c0)) <= distance for r, c in self.hostiles(floor))

    def _free_cell(self, target: tuple[int, int], radius: int = 16, safe_radius: int | None = None) -> tuple[int, int]:
        """The walkable, mob-free Overworld cell nearest ``target`` (ring by ring). With
        ``safe_radius``, the nearest such cell with no hostile within ``safe_radius`` tiles,
        else the nearest free cell (as without it)."""
        level = np.asarray(self.state.map[0])
        mobs = np.asarray(self.state.mob_map[0])
        blocked = self._rt["not_walkable"][level] | mobs
        hostiles = self.hostiles(0) if safe_radius else []
        r0, c0 = target
        fallback = None
        for d in range(radius + 1):
            for r in range(r0 - d, r0 + d + 1):
                for c in range(c0 - d, c0 + d + 1):
                    if max(abs(r - r0), abs(c - c0)) != d:
                        continue
                    if 0 <= r < level.shape[0] and 0 <= c < level.shape[1] and not blocked[r, c]:
                        if not hostiles or all(max(abs(r - hr), abs(c - hc)) > safe_radius for hr, hc in hostiles):
                            return r, c
                        fallback = fallback or (r, c)
        return fallback or target

    def snapshot(self) -> dict:
        """What an action can change, for ``feedback``."""
        st, rt = self.state, self._rt
        inv = st.inventory
        level = self.floor
        r, c = self.position
        dr, dc = rt["directions"][int(np.asarray(st.player_direction))]
        tr, tc = r + int(dr), c + int(dc)
        game_map = np.asarray(st.map[level])
        inside = 0 <= tr < game_map.shape[0] and 0 <= tc < game_map.shape[1]
        near = game_map[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2]
        return {
            "items": {k: int(np.asarray(getattr(inv, k))) for k in (
                "wood", "stone", "coal", "iron", "diamond", "sapphire", "ruby", "sapling",
                "arrows", "torches", "books", "pickaxe", "sword", "bow",
            )} | {"potions": int(np.asarray(inv.potions).sum()), "armour": int(np.asarray(inv.armour).sum())},
            "vitals": {
                "health": int(np.asarray(st.player_health)), "food": int(np.asarray(st.player_food)),
                "drink": int(np.asarray(st.player_drink)), "energy": int(np.asarray(st.player_energy)),
                "mana": int(np.asarray(st.player_mana)),
            },
            "pos": (r, c), "floor": level, "facing": int(np.asarray(st.player_direction)),
            "ahead": rt["block_names"].get(int(game_map[tr, tc]), "?") if inside else "the map edge",
            "mob_ahead": bool(np.asarray(st.mob_map[level, tr, tc])) if inside else False,
            "item_ahead": rt["item_names"].get(int(np.asarray(st.item_map[level, tr, tc]))) if inside else None,
            "cell_ahead": (tr, tc),
            "near_table": bool((near == rt["table"]).any()), "near_furnace": bool((near == rt["furnace"]).any()),
            "achievements": len(self.achievements),
            "under": int(np.asarray(st.item_map[level, r, c])), "kills": int(np.asarray(st.monsters_killed[level])),
            "unlit": len(self.unlit()),
            "max": {"health": int(8 + st.player_strength), "food": int(7 + 2 * st.player_dexterity),
                    "drink": int(7 + 2 * st.player_dexterity), "energy": int(7 + 2 * st.player_dexterity),
                    "mana": int(6 + 3 * st.player_intelligence)},
            "xp": int(np.asarray(st.player_xp)),
            "recover": float(np.asarray(st.player_recover)), "asleep": bool(np.asarray(st.is_sleeping)),
            "attributes": {"strength": int(np.asarray(st.player_strength)), "dexterity": int(np.asarray(st.player_dexterity)),
                           "intelligence": int(np.asarray(st.player_intelligence))},
            "spells": [bool(x) for x in np.asarray(st.learned_spells)],
            "potion_colours": [int(x) for x in np.asarray(inv.potions)],
            "armour_slots": [int(x) for x in np.asarray(inv.armour)],
            "projectiles": int(np.asarray(st.player_projectiles.mask[level]).sum()),
            "mobs_near": {d: (bool(np.asarray(st.mob_map[level, r + int(rt["directions"][d][0]), c + int(rt["directions"][d][1])]))
                              if 0 <= r + int(rt["directions"][d][0]) < game_map.shape[0]
                              and 0 <= c + int(rt["directions"][d][1]) < game_map.shape[1] else False)
                          for d in (1, 2, 3, 4)},
        }

    def _ladder_why(self, name: str, before: dict) -> str:
        """Why DESCEND or ASCEND left the player on the same floor (upstream main 5905f25c9)."""
        rt, under = self._rt, before["under"]
        if name == "DESCEND":
            if before["floor"] >= LAST_FLOOR:
                return f"this is the last floor ({FLOOR_NAMES[LAST_FLOOR]}): it has no ladder down"
            if under in rt["ladder_down"]:
                left = rt["kills_required"] - before["kills"]
                return f"the ladder down here is closed: kill {left} more monster{'s' if left != 1 else ''} on this floor to open it"
            if under == rt["ladder_up"]:
                return "you are on the ladder up (△), which only goes up (ASCEND); the ladder down (▼) is a different cell on this floor"
            return "you are not on a ladder down (▼): stand on its cell, then DESCEND"
        if before["floor"] == 0:
            return "there is no floor above the Overworld"
        if under in rt["ladder_down"]:
            return "you are on the ladder down (▼), which only goes down (DESCEND); the ladder up (△) is a different cell on this floor"
        return "you are not on a ladder up (△): stand on its cell, then ASCEND"

    def feedback(self, action: int, before: dict, after: dict) -> str:
        """One sentence on what ``action`` did, from snapshots taken around it."""
        name = ACTION_NAMES[action]
        gained = {k: after["items"][k] - v for k, v in before["items"].items() if after["items"][k] != v}
        changes = [f"{k} {'+' if d > 0 else ''}{d} (now {after['items'][k]})" for k, d in gained.items()]
        vitals = [f"{k} {before['vitals'][k]}→{v}" for k, v in after["vitals"].items() if v != before["vitals"][k]]
        facing = {1: "left", 2: "right", 3: "up", 4: "down"}.get(after["facing"], "?")
        if after["floor"] != before["floor"]:
            fl = after["floor"]
            what = f"moved to floor {fl} ({FLOOR_NAMES[fl] if fl < len(FLOOR_NAMES) else fl}), now at {place(fl, after['pos'])}"
        elif name.startswith("MOVE_"):
            mob = after["mob_ahead"] or before.get("mobs_near", {}).get(MOVE_DIRECTIONS[name], False)
            what = (f"moved to {place(after['floor'], after['pos'])}" if after["pos"] != before["pos"]
                    else f"blocked by {'a creature' if mob else after['ahead']}; now facing {facing}")
        elif name == "DO":
            target = "a creature" if before["mob_ahead"] else before["ahead"]
            # drinking (water, fountain) and eating (plants, cows, snails, bats) raise a vital, not an item
            fed = [k for k in ("food", "drink") if after["vitals"][k] > before["vitals"][k]]
            if changes:
                what = f"used on {target}: " + ", ".join(changes)
            elif fed:
                what = f"{'ate' if 'food' in fed else 'drank from'} {'the creature in front of you' if before['mob_ahead'] else target}"
            elif before["mob_ahead"]:
                killed = after.get("kills", 0) > before.get("kills", 0) and after["floor"] == before["floor"]
                what = "killed the creature in front of you" if killed else "hit the creature in front of you"
                if killed:
                    what += kills_note(after["floor"], after["kills"], self._rt["kills_required"])
            else:
                block, now = before["ahead"], after["ahead"]
                full = before.get("max", {})
                if block in MINE_LEVEL and before["items"]["pickaxe"] < MINE_LEVEL[block]:
                    what = f"nothing collected: {block} needs {PICKAXE_NAMES[MINE_LEVEL[block]]}"
                elif block == "grass":
                    what = "nothing collected from grass (it drops a sapling 10% of the time)"
                elif block in ("crafting table", "furnace") and now != block:
                    what = f"broke the {block}: DO on a table or furnace removes it (the cell is {now} now)"
                elif block == "chest" and now != block:
                    what = "opened the chest; it held nothing"
                elif block == "ripe plant" and now != block:
                    what = "ate the ripe plant (food was already full)"
                elif block in ("water", "fountain") and full and before["vitals"]["drink"] >= full["drink"]:
                    what = f"no effect on {block}: drink is already full ({before['vitals']['drink']}/{full['drink']})"
                elif block == "plant":
                    what = "no effect on plant: it is not ripe yet (it can be eaten once it shows as a ripe plant)"
                else:
                    what = f"no effect on {target}"
        elif name in ("DESCEND", "ASCEND"):
            what = f"no effect: {self._ladder_why(name, before)}"
        elif name in PLACEMENTS and changes and all(
                before["items"][k] - after["items"][k] == n for k, n in PLACEMENTS[name].items()):
            cell = before.get("cell_ahead")
            at = f" at {place(before['floor'], cell)}" if cell else ""
            on = f" (on {before['ahead']})" if before["ahead"] not in ("grass", "path", "?") else ""
            what = f"placed {PLACED[name]} in front of you{at}{on}: " + ", ".join(changes)
        elif name in ("SLEEP", "REST") and "max" in before:
            key = "energy" if name == "SLEEP" else "health"
            if before["vitals"][key] < before["max"][key]:
                what = "slept" if name == "SLEEP" else "rested"
            else:
                what = (f"no effect: {key} is already full ({before['vitals'][key]}/{before['max'][key]}); "
                        f"{name} only starts below that")
        elif name in ATTRIBUTES and "xp" in before:
            attr = ATTRIBUTES[name]
            b, a = before["attributes"][attr], after["attributes"][attr]
            if a > b:
                what = f"{attr} {b}→{a}, XP {before['xp']}→{after['xp']}"
            elif before["xp"] < 1:
                what = f"no effect: needs 1 XP (you have {before['xp']}); you get 1 XP the first time you reach each new floor"
            else:
                what = f"no effect: {attr} is already at its maximum ({b})"
        elif name in ("CAST_FIREBALL", "CAST_ICEBALL") and "spells" in before:
            spell = "fireball" if name == "CAST_FIREBALL" else "iceball"
            if after["vitals"]["mana"] < before["vitals"]["mana"]:
                what = f"cast a {spell} in the direction you face"
            elif not before["spells"][SPELLS.index(spell)]:
                what = f"no effect: you have not learned {spell} (READ_BOOK with a book teaches a spell you lack)"
            elif before["vitals"]["mana"] < 2:
                what = f"no effect: needs 2 mana (you have {before['vitals']['mana']})"
            else:
                what = f"no effect: {before['projectiles']} of your projectiles are still flying (at most 3 at once)"
        elif name.startswith("DRINK_POTION_") and "potion_colours" in before:
            colour = name.removeprefix("DRINK_POTION_").lower()
            i = POTION_COLOURS.index(colour)
            b, a = before["potion_colours"][i], after["potion_colours"][i]
            what = (f"drank a {colour} potion ({a} {colour} left)" if a < b
                    else f"no effect: you have no {colour} potion")
        elif name == "READ_BOOK" and "spells" in before:
            new = [s for i, s in enumerate(SPELLS) if after["spells"][i] and not before["spells"][i]]
            if new:
                what = f"read a book and learned {new[0]} (CAST_{new[0].upper()}, 2 mana)" + (f": {', '.join(changes)}" if changes else "")
            elif before["items"]["books"] < 1:
                what = "no effect: needs a book (you have 0)"
            elif changes:
                what = "read a book: " + ", ".join(changes)
            else:
                what = "no effect: you already know both spells"
        elif name == "SHOOT_ARROW" and "projectiles" in before:
            if changes:
                what = "shot an arrow in the direction you face: " + ", ".join(changes)
            elif before["items"]["bow"] < 1:
                what = "no effect: needs a bow"
            elif before["items"]["arrows"] < 1:
                what = "no effect: needs arrows (you have 0; MAKE_ARROW at a table)"
            else:
                what = f"no effect: {before['projectiles']} of your projectiles are still flying (at most 3 at once)"
        elif name in ENCHANT_ITEMS:
            item = ENCHANT_ITEMS[name]
            if changes or after["vitals"]["mana"] < before["vitals"]["mana"]:
                what = f"enchanted your {item}" + (f": {', '.join(changes)}" if changes else "")
            else:
                table = before["ahead"] if before["ahead"].startswith("enchantment table") else None
                needs = []
                if table is None:
                    needs.append("to face an enchantment table (a fire one takes 1 ruby, an ice one 1 sapphire)")
                else:
                    gem = "ruby" if table.endswith("fire") else "sapphire"
                    if before["items"][gem] < 1:
                        needs.append(f"1 {gem} (you have 0)")
                if before["vitals"]["mana"] < 9:
                    needs.append(f"9 mana (you have {before['vitals']['mana']})")
                if (before["items"]["armour"] if item == "armour" else before["items"][item]) < 1:
                    needs.append(f"a {item}" if item != "armour" else "some armour")
                what = "no effect: needs " + ", ".join(needs) if needs else "no effect"
        elif changes:
            what = ", ".join(changes)
        elif name in RECIPES or name in PLACEMENTS:
            what = _failed_build(name, before)
        else:
            what = "no visible effect"
        extra = after.get("kills", 0) - before.get("kills", 0)
        if extra > 0 and after["floor"] == before["floor"] and not what.startswith("killed"):
            what += (f"; your projectile killed {'a monster' if extra == 1 else f'{extra} monsters'}"
                     + kills_note(after["floor"], after["kills"], self._rt["kills_required"]))
        lit = before.get("unlit", 0) - after.get("unlit", 0)
        if self.dark_info and name == "PLACE_TORCH" and changes and lit > 0:
            what += f"; {lit} cell{'s' if lit != 1 else ''} of your view that had no light {'are' if lit != 1 else 'is'} now lit"
        if self.vitals_info:
            cause = starved_tick(before, after)
            if cause:
                vitals = [f"{v} (1 lost because {cause} at 0)" if v.startswith("health ") else v for v in vitals]
        if vitals:
            what += "; " + ", ".join(vitals)
        return f"{name}: {what}."

    def _achievement_names(self) -> set[str]:
        got = np.asarray(self.state.achievements)
        return {a.name.lower() for a in self._rt["achievements"] if bool(got[int(a.value)])}

    def _step_upstream(self, value: int) -> tuple[float, bool]:
        self._key, step_key = self._rt["jax"].random.split(self._key)
        _obs, self.state, reward, done, _info = self._env.step(step_key, self.state, value, self._params)
        return float(np.asarray(reward)), bool(np.asarray(done))

    def _resting(self) -> bool:
        return bool(np.asarray(self.state.is_sleeping)) or bool(np.asarray(self.state.is_resting))

    def step(self, action: int) -> Step:
        self.turn += 1
        values = self._rt["values"]
        before = self.achievements
        reward, done = self._step_upstream(values[action])
        ticks, capped = 0, False
        # A sleep or rest runs to its end in one turn (GlyphBench): NOOP ticks until it stops.
        while not done and self._resting():
            if ticks >= FAST_FORWARD_MAX_TICKS:
                capped = True
                break
            extra, done = self._step_upstream(values[NOOP])
            reward += extra
            ticks += 1
        self.achievements = self._achievement_names()
        unlocked = sorted(self.achievements - before)
        note = f" Fast-forwarded {ticks} sleep/rest tick{'s' if ticks != 1 else ''}." if ticks else ""
        if capped:
            note += " Fast-forward cap reached; state may still be asleep/resting."
        name, upstream = ACTION_NAMES[action], api.UPSTREAM_ACTION_NAMES[action]
        self.message = f"Last action {name} ({upstream}) yielded reward {reward:+.3f}.{note}"
        if unlocked:
            self.message += f" New achievements: {', '.join(unlocked)}."
        return Step(reward, done or self.out_of_turns, unlocked, ticks)

    def forfeit(self) -> bool:
        """GlyphBench's "freeze": the turn counts, the world does not move. True if
        that was the last turn."""
        self.turn += 1
        return self.out_of_turns

    def render(self) -> tuple[str, str, str, str]:
        """(legend, grid, hud, message) of the current state."""
        rendered = api.render_craftax_unicode_grid_local(self.state)
        return rendered.legend, rendered.grid, self._hud(np.asarray(rendered.status_data)), self.message

    def _hud(self, sd: np.ndarray) -> str:
        R = self._rt["renderer"]
        floor = int(sd[R.S_FLOOR])
        floor_name = FLOOR_NAMES[floor] if 0 <= floor < len(FLOOR_NAMES) else f"Floor {floor}"
        facing = {0: "none", 1: "left", 2: "right", 3: "up", 4: "down"}.get(int(sd[R.S_DIRECTION]), "none")
        light = float(sd[R.S_LIGHT_LEVEL])
        light_name = "Night" if light < 0.3 else "Dusk" if light < 0.6 else "Day"
        flags = [
            f"Sleeping: {'yes' if sd[R.S_IS_SLEEPING] > 0.5 else 'no'}",
            f"Resting: {'yes' if sd[R.S_IS_RESTING] > 0.5 else 'no'}",
            f"Fireball: {'learned' if sd[R.S_LEARNED_FIRE] > 0.5 else 'no'}",
            f"Iceball: {'learned' if sd[R.S_LEARNED_ICE] > 0.5 else 'no'}",
        ]
        kills, required = int(sd[R.S_MONSTERS_KILLED]), int(sd[R.S_MONSTERS_REQUIRED])
        ladder = ("none (last floor)" if floor >= LAST_FLOOR else "OPEN" if kills >= required
                  else f"CLOSED {kills}/{required}")
        boss = "VULNERABLE" if sd[R.S_BOSS_VULNERABLE] > 0.5 else "no"
        inventory = " ".join(
            f"{label}:{int(sd[getattr(R, f'S_INV_{label.upper()}')])}"
            for label in ("Wood", "Stone", "Coal", "Iron", "Diamond", "Sapphire", "Ruby", "Sapling")
        )
        potions = " ".join(
            f"{label}:{int(sd[R.S_POTION_START + i])}"
            for i, label in enumerate(("Red", "Green", "Blue", "Pink", "Cyan", "Yellow"))
        )
        material = {0: "None", 1: "Wood", 2: "Stone", 3: "Iron", 4: "Diamond"}
        enchant = {0: "None", 1: "Fire", 2: "Ice"}
        sword_lvl = int(sd[R.S_INV_SWORD])
        sword = f"{material.get(sword_lvl, 'None')} Sword" if sword_lvl > 0 else "No Sword"
        if sword_lvl > 0 and int(sd[R.S_SWORD_ENCH]) > 0:
            sword += f"({enchant.get(int(sd[R.S_SWORD_ENCH]), 'None')})"
        bow = "Bow" if int(sd[R.S_INV_BOW]) > 0 else "No Bow"
        if bow == "Bow" and int(sd[R.S_BOW_ENCH]) > 0:
            bow += f"({enchant.get(int(sd[R.S_BOW_ENCH]), 'None')})"
        equipment = " | ".join(
            [
                f"{material.get(int(sd[R.S_INV_PICKAXE]), 'None')} Pickaxe",
                sword,
                bow,
                f"Arrows:{int(sd[R.S_INV_ARROWS])}",
                f"Torches:{int(sd[R.S_INV_TORCHES])}",
                f"Books:{int(sd[R.S_INV_BOOKS])}",
            ]
        )
        armor_parts = []
        for i, slot in enumerate(("Helm", "Chest", "Legs", "Boots")):
            level, ench = int(sd[R.S_ARMOR_START + i]), int(sd[R.S_ARMOR_ENCH_START + i])
            if level <= 0:
                continue
            part = f"{ {1: 'Iron', 2: 'Diamond'}.get(level, 'None')} {slot}"
            if ench > 0:
                part += f"({enchant.get(ench, 'None')})"
            armor_parts.append(part)
        return "\n".join(
            [
                (f"Step: {self.turn} / {self.max_turns}" if self.max_turns else f"Step: {self.turn}")
                + f"    Upstream timestep: {int(sd[R.S_TIMESTEP])}",
                f"HP: {int(sd[R.S_HEALTH])}/{int(sd[R.S_MAX_HEALTH])}    "
                f"Food: {int(sd[R.S_FOOD])}/{int(sd[R.S_MAX_FOOD])}    "
                f"Drink: {int(sd[R.S_DRINK])}/{int(sd[R.S_MAX_DRINK])}    "
                f"Energy: {int(sd[R.S_ENERGY])}/{int(sd[R.S_MAX_ENERGY])}    "
                f"Mana: {int(sd[R.S_MANA])}/{int(sd[R.S_MAX_MANA])}",
                f"XP: {int(sd[R.S_XP])}    Str: {int(sd[R.S_STR])}    Dex: {int(sd[R.S_DEX])}    Int: {int(sd[R.S_INT])}",
                f"Floor: {floor} ({floor_name})    Pos: ({int(sd[R.S_POS_ROW])},{int(sd[R.S_POS_COL])})    "
                f"Facing: {facing}    Light: {light_name}",
                "[Inventory] " + inventory,
                "[Equipment] " + equipment,
                "[Armor] " + (" | ".join(armor_parts) if armor_parts else "None"),
                "[Potions] " + potions,
                "[Status] " + " | ".join(flags) + f" | Ladder: {ladder} | Boss: {boss} | "
                f"Achievements: {len(self.achievements)}/{len(self._rt['achievements'])}",
            ]
        )


# --- the per-turn user message (GlyphBench's render_user_turn, no history frames) ---


GROUND = ("grass", "path", "sand", "you", "player", "darkness", "floor", "wall")
"""Legend names (prefixes) the [Visible] block leaves out: the ground and the player."""


def visible(legend: str, grid: str, floor: int, position: tuple[int, int], per_kind: int = 4) -> str:
    """What is on screen, by kind, nearest first (Chebyshev, as KNOWN PLACES), with map places:
    ``tree F0 (27,14), F0 (25,13); stone F0 (26,12)``. Ground tiles and the player are left out.
    Ported from Emiliano's kv-streams/multi-cluster (glyph.visible), with ``place`` positions so a
    copied place carries its floor and is never read as a view-frame cell (world.parse_places)."""
    names = {}
    for line in legend.splitlines():
        if " — " in line:
            glyph_, name = line.split(" — ", 1)
            names[glyph_.strip()] = name.strip()
    rows = grid.rstrip("\n").split("\n")
    pr, pc = (int(v) for v in position)
    r0, c0 = pr - len(rows) // 2, pc - max(len(row) for row in rows) // 2
    seen: dict[str, list[tuple[int, int, int]]] = {}
    for i, row in enumerate(rows):
        for j, ch in enumerate(row):
            name = names.get(ch)
            if not name or any(name.lower().startswith(g) for g in GROUND):
                continue
            r, c = r0 + i, c0 + j
            seen.setdefault(name, []).append((max(abs(r - pr), abs(c - pc)), r, c))
    parts = []
    for name, cells in sorted(seen.items(), key=lambda kv: min(kv[1])):
        cells.sort()
        first = ", ".join(place(floor, (r, c)) for _, r, c in cells[:per_kind])
        parts.append(f"{name} {first}" + (" ..." if len(cells) > per_kind else ""))
    return "; ".join(parts) if parts else "nothing but ground"


VITAL_LOW = 3
"""env.vitals_info: food, drink or energy below this is named in the turn's message."""
VITAL_RAISE = {"food": "Food: DO facing a cow, bat, snail or ripe plant.", "drink": "Drink: DO facing water or a fountain.",
               "energy": "Energy: SLEEP (monsters can still hit you while you sleep)."}
"""How each vital is raised, as Craftax plays it."""
"""Craftax's health rule (game_logic.update_player_intrinsics): while food, drink or energy is 0 (energy does not
count while asleep) a counter falls by 1 a step and takes 1 health each time it passes -15; with all three above
0 it rises by 1 a step and gives 1 health back each time it passes 25."""


def _are(names: list[str]) -> str:
    return (names[0] + " is") if len(names) == 1 else (", ".join(names[:-1]) + " and " + names[-1] + " are")


def starved_tick(before: dict, after: dict) -> str | None:
    """env.vitals_info: "drink is" / "food and drink are" when this action's health loss includes the 1 health an
    empty vital costs (the game's counter passed -15 and was reset), else None. A sleep or rest that ran many
    ticks is not read: its counter was reset an unknown number of times."""
    if "recover" not in before or "recover" not in after or after["vitals"]["health"] >= before["vitals"]["health"]:
        return None
    empty = [k for k in ("food", "drink", "energy") if before["vitals"][k] == 0 and not (k == "energy" and before.get("asleep"))]
    step = 0.5 if before.get("asleep") else 1.0
    if not empty or after["recover"] != 0.0 or before["recover"] - step >= -15:
        return None
    return _are(empty)


def vitals_note(vitals: dict, full: dict | None = None) -> str | None:
    """env.vitals_info: the line a turn's message ends with while food, drink or energy is below VITAL_LOW: which
    are low and how each is raised (None when none is low). What one at 0 costs is a rule, said once in the
    system prompt (VITALS_PROMPT, taskset.vitals_rule)."""
    low = [k for k in ("food", "drink", "energy") if vitals[k] < VITAL_LOW]
    if not low:
        return None
    levels = ", ".join(f"{k} {vitals[k]}" + (f"/{full[k]}" if full else "") for k in low)
    return f"Low: {levels}. " + " ".join(VITAL_RAISE[k] for k in low)


UNLIT_NOTE = "what they hold is hidden"


def unlit_line(game: CraftaxGame) -> str | None:
    """env.dark_info: how many cells of the view have no light and on which side most of them are
    (None on a lit view). The [Grid] itself is GlyphBench's and stays as it is: blank cells."""
    cells = game.unlit()
    if not cells:
        return None
    sides = {"north": sum(r < 0 for r, _ in cells), "south": sum(r > 0 for r, _ in cells),
             "west": sum(c < 0 for _, c in cells), "east": sum(c > 0 for _, c in cells)}
    top = max(sides.values())
    most = [k for k, v in sides.items() if v >= 0.8 * top]
    where = "on every side" if len(most) == 4 else "most to the " + " and ".join(most)
    n = len(cells)
    line = f"unlit: {n} cell{'s' if n != 1 else ''} of your view {'have' if n != 1 else 'has'} no light ({where}); {UNLIT_NOTE}"
    return line + torch_hint(game, n)


TORCH_HINT_UNLIT = 50
"""env.torch_hint: the hint shows from this many unlit cells (more than half of the 99-cell view)."""


def torch_hint(game: CraftaxGame, unlit: int) -> str:
    """env.torch_hint: what the unlit line adds on a mostly dark view while the player holds torches; "" otherwise."""
    torches = int(game.state.inventory.torches)
    if not game.torch_hint or unlit < TORCH_HINT_UNLIT or torches <= 0:
        return ""
    return (f"; you carry {torches} torch{'es' if torches != 1 else ''}: PLACE_TORCH puts one on the cell you face "
            f"(grass, sand or path with nothing on it) and lights the cells around it")


def _view_cells(game: CraftaxGame, pos: tuple[int, int]) -> int:
    """The cells of the 9x11 view around `pos` that are on the map."""
    rows, cols = np.asarray(game.state.light_map[game.floor]).shape
    r, c = pos
    return (min(rows, r + 5) - max(0, r - 4)) * (min(cols, c + 6) - max(0, c - 5))


def torch_note(game: CraftaxGame, before: dict | None, after: dict, none: bool = False) -> str:
    """env.torch_feedback: what an action's feedback adds when it took a player who holds torches into the dark;
    "" otherwise. Two events, read from the snapshots around the action (`before` None: the start of a
    segment): the view became more than half unlit (TORCH_HINT_UNLIT; arriving on another floor counts), or
    every cell of it became unlit. It names PLACE_TORCH and its rule and nothing about the cells around: what an
    unlit cell holds stays hidden, and a try that places nothing gets its reason from ``feedback`` as before.
    `none` (env.torch_feedback_none): the same two events tell a player who holds NO torch what a torch would do
    and how torches are got (``torch_need``'s recipe line); without it such a player is told nothing."""
    torches = after["items"]["torches"]
    if torches <= 0 and not none:
        return ""
    dark = lambda s: s["unlit"] >= TORCH_HINT_UNLIT
    black = lambda s: s["unlit"] >= _view_cells(game, s["pos"])
    entered = dark(after) and (before is None or not dark(before) or before["floor"] != after["floor"])
    went_black = black(after) and before is not None and not black(before)
    if not (entered or went_black):
        return ""
    where = "Every cell you can see is dark" if black(after) else "It is dark here"
    if torches <= 0:
        cost, stations, _ = RECIPES["MAKE_TORCH"]
        recipe = " and ".join(f"{n} {k}" for k, n in cost.items())
        return (f" {where} and you have no torch: a torch placed with PLACE_TORCH lights the unlit area. Torches are "
                f"made with MAKE_TORCH at a {stations[0]} with {recipe}, or found in chests.")
    return (f" {where} and you have {torches} torch{'es' if torches != 1 else ''}: you can use PLACE_TORCH to light "
            f"the unlit area. It puts a torch on the cell you face, which must be grass, sand or path with nothing "
            f"on it.")


NO_TORCH = "needs 1 torches (you have 0)"
"""``feedback``'s reason for a PLACE_TORCH with no torch held."""


def torch_need(text: str) -> str:
    """env.torch_feedback: the reason of a PLACE_TORCH played with no torch held also says how torches are got
    (the recipe from RECIPES, or chests), as the bow's reason does for arrows. Other feedback is returned as is."""
    cost, stations, _ = RECIPES["MAKE_TORCH"]
    recipe = " and ".join(f"{n} {k}" for k, n in cost.items())
    return text.replace(NO_TORCH, f"needs 1 torch (you have 0; MAKE_TORCH at a {stations[0]} with {recipe}, or find "
                                  f"torches in chests)")


_TORCH_CELL = re.compile(r"nothing placed: a torch only goes on grass, sand or path, the cell ahead is ([^;.]+)")


def torch_retry(text: str) -> str:
    """env.torch_retry: the feedback of a PLACE_TORCH that placed nothing because of the cell faced says what
    that cell is, the rule, and to try another cell. Players read the game's reason and then walked on without a
    second try (Mila torch chain, 2026-12-09: a torch placed later in the segment after 4 of 61 such failures).
    A try with no torch held, and other feedback, is returned as is."""
    if not text.startswith("PLACE_TORCH: nothing placed") or "nothing placed: needs" in text:
        return text
    text = _TORCH_CELL.sub(lambda m: f"nothing placed: you cannot place a torch on {m[1]}, only on grass, sand or path", text)
    return f"{text} Try another cell."


WATER_CROSS = "Water can be crossed: PLACE_STONE on it, then mine the stone."
_WATER_BUMP = re.compile(r"^MOVE_[A-Z]+: blocked by water; ")


def water_cross(text: str, stone: int) -> str:
    """env.water_feedback: the feedback of a move that water blocked also says how water is crossed, when the player
    holds stone. The game's text reads like a wall's ("blocked by water; now facing right"): on floor 3 a trained
    player faced water with ~30 stone in hand on 1,956 turns and placed a stone on 19 of them, and walked into the
    water 887 times (Lynx wmguide40 40162-64, 2026-12-15). A player with no stone, and other feedback, get the
    game's text as it is. Lava is left alone."""
    return f"{text} {WATER_CROSS}" if stone > 0 and _WATER_BUMP.match(text) else text


def oracle_ladder_line(game: CraftaxGame) -> str | None:
    """env.oracle_ladder (test only): where this floor's down-ladder is and whether it is open (None: no down-ladder)."""
    import craftax.craftax.constants as C
    from craftax_env.world import direction

    floor = game.floor
    items = np.asarray(game.state.item_map[floor])
    cells = np.argwhere((items == C.ItemType.LADDER_DOWN.value) | (items == C.ItemType.LADDER_DOWN_BLOCKED.value))
    if not len(cells):
        return None
    (r, c), (pr, pc) = (int(v) for v in cells[0]), game.position
    dist = max(abs(r - pr), abs(c - pc))
    need, kills = int(C.MONSTERS_KILLED_TO_CLEAR_LEVEL), int(np.asarray(game.state.monsters_killed[floor]))
    state = ("open: stand on it and DESCEND" if floor == 0 or kills >= need
             else f"closed until {need} kills on this floor ({kills}/{need} so far)")
    where = "you are on it" if dist == 0 else f"{dist} tiles {direction(r - pr, c - pc)} of you"
    return f"[Ladder] this floor's down-ladder is at {place(floor, (r, c))}, {where}; {state}"


def user_turn(game: CraftaxGame, reasoning: bool, max_actions: int = 1, closing: bool = True,
              action_example: bool = False, aid: str | None = None, visible_list: bool = False) -> str:
    """The per-turn message; `closing = False` leaves out the closing request for an
    action (the notes turn shows the last observation without it). `action_example`: the
    closing request shows the exact tag format (see EXAMPLE_ACTION). `aid`: a block shown after
    the observation (GlyphBench's [Exploration Aid], env.exploration_aid). `visible_list`: a
    [Visible] block after the [Grid] (taskset.visible_list)."""
    legend, grid, hud, message = game.render()
    parts = []
    if legend:
        parts.append(f"[Legend]\n{legend}")
    current = [f"[Current Observation — turn {game.turn}]", f"[Grid]\n{grid.rstrip()}"]
    if visible_list:
        seen = visible(legend, grid, game.floor, game.position)
        dark = unlit_line(game) if game.dark_info else None
        current.append("[Visible] (absolute positions, nearest first)\n" + (f"{seen}\n{dark}" if dark else seen))
    oracle = oracle_ladder_line(game) if game.oracle_ladder else None
    if oracle:
        current.append(oracle)
    if hud:
        current.append(f"[HUD]\n{hud.strip()}")
    if message:
        current.append(f"[Message]\n{message.strip()}")
    parts.append("\n".join(current))
    if aid:
        parts.append(aid)
    if not closing:
        return "\n\n".join(parts)
    if action_example:
        parts.append(closing_request(reasoning, max_actions))
        return "\n\n".join(parts)
    if max_actions > 1:
        parts.append(
            f"Now reason as much as useful, then end with 1 to {max_actions} <action> tags, one per "
            "line, each containing one action name from the system prompt's action list."
        )
    elif reasoning:
        parts.append(
            "Now reason as much as useful, then end with a final <action> tag containing "
            "exactly one action name from the system prompt's action list."
        )
    else:
        parts.append(
            "Reply now with exactly one <action>...</action> tag containing "
            "one action name from the system prompt's action list, and no "
            "other text."
        )
    return "\n\n".join(parts)


def closing_request(reasoning: bool, max_actions: int = 1) -> str:
    """The per-turn request for an action with the exact tag format (action_example = True)."""
    tag = f"<action>{EXAMPLE_ACTION}</action>"
    if max_actions > 1:
        return (f"Now reason as much as useful, then end with 1 to {max_actions} action tags, one per line, "
                f"each holding one action name from the system prompt's action list, for example:\n{tag}\n<action>DO</action>")
    if reasoning:
        return (f"Now reason as much as useful, then end with one final line holding exactly one action tag "
                f"with an action name from the system prompt's action list, in this exact format:\n{tag}")
    return (f"Reply now with exactly one action tag holding one action name from the system prompt's "
            f"action list, in this exact format, and no other text:\n{tag}")
