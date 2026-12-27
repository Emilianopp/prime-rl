"""craftax-env — GlyphBench's full Craftax (glyphbench/craftaxfull-v0) as a v1 taskset.

The game, the Unicode glyph observation (legend, 9x11 local grid, HUD, message), the
system prompt and the action parsing are GlyphBench's (see ``craftax_env.glyph``), so
returns compare with the paper's Craftax numbers. The harness is ours: GlyphBench shows
the model only the system prompt and the current observation each turn; here the env
plays the user of one multi-turn conversation, so KV-Streams, segments and the
renderer's thinking modes apply as they do to crafter-env.

Reward: the episode's Craftax return / 226 (GlyphBench's "% of max reward" / 100), or
with ``reward = "achievements"`` the unlocked achievements' Craftax reward / 226 (no
health term, which a respawning game would pay again on every death). Episodes end on
death (unless ``on_death = "respawn"``: continuous play, as crafter-env's), on the
boss's defeat, at ``max_episode_steps`` model turns (0: none), on
``max_episode_seconds`` or at a turn/token limit of the player.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import random
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator, model_validator

import verifiers.v1 as vf

from craftax_env import glyph
from craftax_env.forfeits import ForfeitTracker, classify, reply_parts
from craftax_env.segments import (
    CONTINUATION_HEADER,
    NOTES_RETRY_REASONS,
    Timeline,
    attempt_record,
    TurnsLost,
    count_findings,
    NOTES_OPENER,
    SUMMARY_PROMPT,
    SUMMARY_RETRY,
    MEMORY_PROMPT,
    MEMORY_PROMPT_LESSONS,
    MEMORY_TURN_NOTE,
    MEMORY_TURN_NOTE_LESSONS,
    PLAN_PROMPT,
    PLAN_PROMPT_NO_FINDINGS,
    PLAN_RETRY,
    PLAN_RETRY_NO_FINDINGS,
    plan_prompt_next,
    plan_prompt_no_direction,
    PLAN_SECTIONS,
    SECTIONS,
    STATE_SECTIONS,
    STATE_SECTIONS_NO_FINDINGS,
    notes_request_state,
    read_board_write,
    read_write,
    BOARD_EXAMPLE_BELOW,
    BOARD_EXAMPLE_F0,
    BOARD_EXAMPLE_LESSON_BELOW,
    BOARD_EXAMPLE_LESSON_F0,
    BOARD_WRITE_RETRY,
    BOARD_WRITE_RETRY_LESSONS_ONLY,
    board_write_request,
    WRITE_EXAMPLE_BRIEF,
    WRITE_EXAMPLE_RULE,
    WRITE_RETRY,
    write_request,
    event_log,
    continuation_prompt,
    extract_notes,
    floor_name,
    game_record,
    notes_format,
    notes_of_summary,
    standing_stations,
    notes_problem,
    parse_notes,
    summary_text,
    with_memory_request,
    with_notes_protocol,
)
from craftax_env import brief, guide, guide_check, rulebook, strategy, turn_log, world
from craftax_env.adherence import FLOOR_ENTRY, AdherenceTracker, parse_plan
from craftax_env.navigation import ExplorationTracker, exploration_aid, observe_game
from craftax_env.plan_check import check_plan, fix_plan_places, notes_crisis_cap
from craftax_env.memory_check import check_memory
from craftax_env.rules import ConfirmedRules
from craftax_env.judge import (
    CraftaxAdherenceJudge,
    CraftaxGroupAdherenceJudge,
    CraftaxGroupNotesJudge,
    CraftaxNotesJudge,
    apply_adherence,
    apply_verdict,
    code_adherence_verdict,
    target_adherence_verdict,
    group_adherence_verdicts,
    group_key,
    group_verdicts,
    judge_adherence,
    judge_adherence_group,
    judge_notes,
    judge_notes_group,
    skip_adherence,
    skip_verdict,
    code_only_verdict,
)
from craftax_env import bird
from craftax_env.trajectory import (
    PROSPECT_NEUTRAL,
    CraftaxBirdTrajectoryJudge,
    CraftaxLessonWriter,
    CraftaxMemoryWriter,
    CraftaxTrajectoryJudge,
    apply_trajectory,
    condition_of,
    group_trajectory_verdicts,
    judge_trajectory_group,
    DEATH_NOTE,
    skip_trajectory,
    turn_log_text,
)
# Shared with crafter-env (Crafter jobs are retired; these move to a shared module later).
from crafter_env.capi import CrafterJudgeConfig
from crafter_env.judge import GroupRendezvous, scale_cost, usage_cost
from crafter_env.state_store import StateStore, open_store, retry_io
from verifiers.v1.memory import _OP as _MEMORY_TAG
from verifiers.v1.configs.agent import MemoryConfig
from verifiers.v1.memory import Memory
from verifiers.v1.memory import tokens as memory_tokens
from crafter_env.taskset import (_read_beam, _turn_sampling, _write_beam, mask_notes_from_loss, notes_node_indexes,
                                 rebase_allocation, request_term_routing, select_children)

logger = logging.getLogger(__name__)


ACTION_RETRY = ("Your last reply had {why}, so no action was played and the world has not moved. "
                "Reply now with only the action, on one line: <action>NAME</action>, with NAME from the action list.")
"""action_retry's follow-up request; {why} names what the reply lacked."""


def _retry_why(failure: str | None, finish: str | None) -> str:
    if failure == "unknown_name":
        return "an action name that is not in the action list"
    return "no <action> tag before the output limit" if finish == "length" else "no <action> tag"


def _see(game: Any, explored: Any, dark_seen: Any) -> int:
    """Mark the view: lit cells into `explored`, unlit ones into `dark_seen` until they are seen lit. Returns the
    cells below the Overworld that were seen dark before and are lit now (light_weight's `dark_uncovered`)."""
    floor, lit, dark = game.view_lit_dark()
    uncovered = int((lit & dark_seen[floor]).sum()) if floor >= 1 else 0
    explored[floor] |= lit
    dark_seen[floor] = (dark_seen[floor] | dark) & ~explored[floor]
    return uncovered


def _target_progress(start: dict[str, Any] | None, game: Any, explored: Any, before: list[str]) -> dict[str, Any] | None:
    """adherence_mode = "target": the parent target's pieces at the start and the end of the segment, and the score."""
    if start is None:
        return None
    unlocked = start["target"] in set(game.achievements) - set(before)
    end = world.requirement_units(game, explored, start["target"])
    score = 1.0 if unlocked else (max(0.0, (start["units"] - end) / start["units"]) if start["units"] > 0 else 0.0)
    return {**start, "units_end": end, "unlocked": unlocked, "score": float(score)}


class CraftaxData(vf.TaskData):
    info: dict
    """The episode's world seed and prompt settings."""


class CraftaxTask(vf.Task[CraftaxData]):
    pass


class CraftaxConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "train"
    num_examples: int = Field(5000, ge=1)
    seed: int = 42
    """Episode i of the train split uses world seed ``seed + i`` (eval: ``seed + 1_000_000 + i``)."""
    enable_reasoning: bool = True
    """GlyphBench's reasoning response format (reason, then a final <action> tag); off:
    its action-only format."""
    max_output_tokens: int | None = Field(None, ge=1)
    """The per-reply token budget the system prompt states (match the sampling cap;
    None: "no explicit cap")."""
    forfeit_mode: Literal["freeze", "noop"] = "freeze"
    """What a reply without a valid action does, as the system prompt states (match the env's)."""
    max_actions_per_turn: int = Field(1, ge=1)
    """Actions the model may chain in one reply (1: GlyphBench's single final action tag).
    Above 1 the system prompt explains it and the env plays the reply's final run of
    <action> tags in order; turns (replies) and actions (game steps) are counted apart."""
    action_example: bool = False
    """Show the exact action-tag format with a real Craftax action (<action>MOVE_LEFT</action>) in
    the system prompt's RESPONSE FORMAT and in every turn's closing request, and name the format in
    the forfeit feedback. Off: GlyphBench's text (its example is MOVE_FORWARD, not a Craftax action)."""
    recipes: bool = False
    """Add a RECIPES block to the system prompt (table / furnace placement, the three pickaxes, which
    tool mines what) and, when a craft or placement changes nothing, say why in the next [Message]
    (what is missing, or which station is not within one step). Off: GlyphBench's text."""
    vitals_rule: bool = False
    """The system prompt gets a VITALS block (``glyph.VITALS_PROMPT``): what food, drink or energy at 0 costs
    (1 health about every 16 steps), when health grows back, and how each vital is raised. The rule is said
    once here; the env's ``vitals_info`` puts the cause on a health loss and a short "Low:" line in the turn's
    message. False: GlyphBench's prompt as it is ("HP can recover when food, drink, and energy are positive")."""
    guide: bool = False
    """GlyphBench Pro's game guide in the system prompt (``guide.GUIDE_PROMPT``, in place of the RECIPES block): every
    recipe and station, attributes, potions, enchanting, Pro's overall strategy and starting plan, its deep-floor
    survival advice and combat tips, with the facts checked in the craftax package (guide.py's docstring). The
    ``recipes`` knob keeps only its failure messages. False: GlyphBench's Basic prompt."""
    visible_list: bool = False
    """Add a [Visible] block after every observation's [Grid] (also on the notes turn): what is on screen by
    kind, nearest first, with map places F<floor> (row,col) (glyph.visible), and say so in the system prompt.
    Off: GlyphBench's observation. From Emiliano's env.visible_list (remembered positions 57% exact vs 7%)."""
    respawn: bool = False
    """State GlyphBench's TASK block for continuous play: a death respawns the player and
    there is no turn limit (match the env's ``on_death`` and ``max_episode_steps = 0``)."""


class CraftaxEnvConfig(vf.EnvConfig):
    player: vf.AgentConfig = vf.AgentConfig(harness={"id": "inline-chat"})
    max_episode_steps: int = Field(10000, ge=0)
    """Model turns before the episode is cut off (GlyphBench's craftaxfull default); also
    the game's own time limit and the HUD's "Step: t / max". 0: no limit (continuous
    play, cut off only by `max_episode_seconds`, a death without respawn, the boss's
    defeat or a turn/token limit of the player)."""
    max_episode_seconds: float | None = Field(None, gt=0)
    """Wall-clock budget per episode: the episode ends (``ended_by`` = ``time_limit``) at
    the first turn after this many seconds, the capped turn's action not played."""
    episode_deadline: float | None = None
    """Unix time at which every episode ends (``ended_by`` = ``deadline``), checked like
    `max_episode_seconds`: the job's wall clock, so episodes started late (N > concurrency)
    are logged instead of killed with the job. They are cut short, so summaries keep them apart."""
    forfeit_mode: Literal["freeze", "noop"] = "freeze"
    """A reply without a valid action: "freeze" (GlyphBench's default) counts the turn
    without moving the world; "noop" plays NOOP."""
    on_death: Literal["end", "respawn"] = "end"
    """`end`: death ends the episode, as in Craftax and GlyphBench. `respawn`: the player
    comes back on the Overworld at the free cell nearest the world's spawn point with
    full vitals, in the same world and trace, achievements, XP and attributes kept."""
    death_inventory: Literal["drop_all", "drop_materials", "keep"] = "drop_all"
    """What a death takes: every item (enchantments too), the materials and consumables
    but not the tools and armour, or nothing."""
    respawn_safe: bool = False
    """Opt-in, as in crafter-env: respawn at the free cell nearest the spawn point with no
    hostile mob or mob projectile within `respawn_safe_radius` tiles (else the nearest free
    cell). Off: the nearest free cell, as upstream."""
    respawn_safe_radius: int = Field(2, ge=1)
    """With respawn_safe: how far (in tiles, a square around the cell) no hostile may be."""
    death_penalty: float = Field(0.0, ge=0.0)
    """Subtracted from the episode reward per death (the reward is out of 1: 1/226 is one
    tier-1 achievement)."""
    reward: Literal["return", "achievements"] = "return"
    """`return`: Craftax return / 226, GlyphBench's metric. `achievements`: the unlocked
    achievements' reward / 226, without the health term (use with respawn)."""
    action_feedback: bool = False
    """Say in the [Message] block what each action did (moved or blocked by what, what DO
    collected or what tool the block needs, what a craft or placement changed, vitals that
    moved) and when a reply was forfeited. Off: GlyphBench's message (reward only)."""
    episode_log: str | None = None
    """Append one JSON line per finished episode (wall-clock start/end, return, achievements) to this file."""
    turn_log: bool = True
    """With episode_log: also write every turn (observation, reasoning, reply, actions played,
    position) of each episode or segment to turns/<node_id>.json.gz beside it, for
    scripts/craftax/lineage_replay.py (craftax_env/turn_log.py)."""
    # Segments (docs/craftax-segments-judge.md): the game continues across episodes. A
    # segment restores the game its parent saved, plays until the cut, writes notes in the
    # same session and saves the game; the next one starts from the game's record of the
    # state plus those notes. Reward: the segment's Craftax achievement reward (1/3/5/8,
    # no health term) as the `progress` term. Set max_episode_steps = 0 (no game clock).
    segment_turns: int | None = Field(None, ge=1)
    """Model turns per segment (100 in the design)."""
    segment_tokens: int | None = Field(None, ge=1)
    """Logical positions per segment (`trace.num_total_tokens`, evicted tokens included):
    the safety cut that leaves room for the notes turn under the model's limit."""
    segment_tokens_play: bool = False
    """`segment_tokens` counts the play only (2026-11-25): tokens after the segment's first prompt (the system
    prompt with the record, the parent's notes and the memory, plus the first observation). False: the whole
    trace, so a longer record, notes or memory leaves fewer play turns."""
    summary_max_tokens: int | None = Field(32768, ge=1)
    """Output cap for the notes turn only (cut to what the context still holds)."""
    summary_prompt: str | None = None
    """Overrides the default notes request (segments.SUMMARY_PROMPT)."""
    action_from_reasoning: bool = False
    """Play the action tag(s) a reply's reasoning ends with when its content holds no tag (the
    model closed its thinking on the final tag). False: such a turn is forfeited (GlyphBench reads
    the content only). Counted as `actions_from_reasoning`."""
    action_retry: int = Field(0, ge=0, le=3)
    """Re-ask after a reply with no valid action (no <action> tag, an unknown name, or a reply cut at
    the output cap): up to this many short follow-up requests (ACTION_RETRY) in the same trace, each
    capped at `action_retry_tokens`, before the turn is forfeited per `forfeit_mode`. The world does
    not move during a retry; the failed reply stays in the context and is trained like any other.
    Counted as `action_retries` / `action_retry_rescued`; `first_try_forfeits` keeps the kinds of
    the replies as first written. 0: off (forfeit at once, as before)."""
    action_retry_tokens: int = Field(64, ge=8)
    """Output cap of each action_retry request."""
    forfeit_penalty: float = Field(0.0, ge=0.0)
    """Per-reply credit for a reply with no valid action (no <action> tag, an unknown name, or cut at the
    output cap; a failed action_retry reply too): its tokens get ``min(advantage, 0) - forfeit_penalty``
    (prime_rl ``node_penalties``, applied after the group's advantages), so a forfeit is never
    reinforced, however good its segment. Not normalized within the group; the other terms are
    untouched. Logged as ``forfeit_penalized``. 0: off."""
    valid_action_bonus: float = Field(0.0, ge=0.0)
    """Per-reply credit for a game turn that played at least one action: its tokens get
    ``advantage + valid_action_bonus`` (prime_rl ``node_bonuses``; upstream main's turn_rewards
    ``valid_action``, 0.25 in its format run). With ``forfeit_penalty`` alone the format is only
    pushed away from the failures seen; this pulls every game turn toward a reply that plays.
    Not normalized within the group. Logged as ``valid_action_rewarded``. 0: off."""
    valid_action_bonus_effective: bool = False
    """Pay ``valid_action_bonus`` only to a reply with at least one action that did something: a
    reply whose every action was a blocked move, a turn in place the next action did not use, a DO
    with no effect, a failed craft or placement, or a NOOP gets no bonus (the game's own feedback,
    segments.TurnsLost; a move back to a visited cell still counts as a move). Without it the flat
    bonus is the largest signal on the action turns whenever a sibling group ties, and it pays for
    turns that change nothing (run 687764, steps 76-83). Logged as ``valid_action_unrewarded``."""
    valid_action_bonus_per_action: bool = False
    """Pay ``valid_action_bonus`` per action that did something: a reply gets ``valid_action_bonus *
    useful / max_actions_per_turn``, useful = its played actions minus the ones that did nothing (as
    ``valid_action_bonus_effective``, which this implies; a move back to a visited cell still counts as a
    move). Four useful actions earn the same in one reply or in four, so the bonus counts useful play, not
    replies, and extra actions that do nothing add nothing. Logged as ``valid_action_useful`` (useful actions)
    and ``valid_action_bonus_total``."""
    valid_action_bonus_useful_share: bool = False
    """Pay ``valid_action_bonus`` by the share of a reply's played actions that did something: ``bonus *
    useful / played`` (useful as in ``valid_action_bonus_effective``, which this implies). A reply earns the
    full bonus with 1 useful action of 1 or 4 of 4, so the most a reply can earn does not grow with the number
    of actions (user, 2026-11-30: one or four actions, the same maximum; ``valid_action_bonus_per_action``
    paid up to 4x more for 4 actions and the model learned to write 100-tag action lists). Wins over
    ``valid_action_bonus_per_action`` when both are set."""
    missing_notes_penalty: float = Field(0.0, ge=0.0)
    """Segments: per-reply credit for a notes reply that the notes check refuses (an action tag, no
    <notes> tag, under 80 characters), the retry's reply too: ``min(advantage, 0) -
    missing_notes_penalty`` on its tokens, as ``forfeit_penalty`` (upstream main's turn_rewards
    ``missing_summary``). Only bites when the notes turn is trained. Logged as ``notes_penalized``. 0: off."""
    death_weight: float = Field(0.0, ge=0.0)
    """Segments: weight of a ``deaths`` reward term = minus the deaths in this segment, so under
    per-term GRPO a branch that died ranks below its siblings that did not, whatever the tools it
    lost (the ``state`` term only sees those). 0.25 makes one death cost a quarter of a tier-1
    achievement in the trace reward, upstream main's 0.05 on its points/5 scale. 0: off
    (``death_penalty`` is not used in segments)."""
    state_surface_only: bool = False
    """Segments: record the ``state`` term (the tools held at the cut) only for a segment that STARTS on floor 0.
    Below the Overworld nothing can be crafted, so among siblings the term only tells who died and lost the
    inventory: a second death penalty at weight 1 (2026-12-23 review: death explained 31-51% of the advantage
    variance inside sibling groups, the progress counts 11-22%, and a branch that made a kill and died ranked
    below an idle survivor in 88-91% of F1 pairs). True: on F1+ a death is counted once, by ``death_weight``."""
    state_value_delta: bool = False
    """Segments: pay the ``state`` term on positive tool/station upgrades (`max(0, state_end - state_start)`) rather
    than absolute end state, so dying and losing existing tools never acts as a second death penalty on any floor."""
    depth_weight: float = Field(0.0, ge=0.0)
    """Segments: weight of a ``depth`` reward term counted by the game (world.depth_points): the kills this segment
    that raised a floor's count toward its down-ladder (floors 1+, up to the 8 that open it; they stay after a
    death), plus ``depth_descent_points`` per floor the segment ENDS below its start floor, plus
    ``depth_reach_points`` per floor it reached below its start but did not end on (it died or climbed back).
    So the small steps toward the next floor are paid whatever the judge reads, and going down is not a net loss
    when the new floor kills the branch. In RL (``advantage_mode = "per_term"``) give it a std floor (0.5: one
    kill in a group of 8 is then +1.75). 0: off."""
    depth_descent_points: float = Field(4.0, ge=0.0)
    depth_reach_points: float = Field(2.0, ge=0.0)
    depth_ladder_points: float = Field(0.0, ge=0.0)
    """Segments: optional bonus (up to this many depth points, scaled by `min(1, delta_dist / 10)`) for ending closer
    to an open, seen down-ladder on `floor_start` when still alive on that floor. 0: off."""
    vitals_info: bool = False
    """The game says what an empty vital costs, in the feedback the player already reads (2026-12-02, fir 7438337:
    at HP <= 3 with a vital at 0 the replies named the risk in 4% of turns, and a health loss from thirst read
    "health 4→3" with no cause): a health loss that includes the 1 health an empty vital costs says so
    ("health 4→3 (1 lost because drink is at 0)"), and while food, drink or energy is below 3 the turn's message
    ends with a "Low: ..." line naming them and how each is raised (``glyph.vitals_note``). The rule itself
    (what a vital at 0 costs) is said once, in the system prompt: the taskset's ``vitals_rule``.
    Needs ``action_feedback`` for the first part. False: the messages as before."""
    dark_info: bool = False
    """The game says where the view has no light, outside GlyphBench's [Grid] (which stays as it is: an
    unlit cell is blank, as the void between dungeon rooms is, and the legend never names the blank):
    an "unlit: N cells of your view have no light" line in the [Visible] block (needs
    taskset.visible_list) and in KNOWN PLACES, "N cells ... are now lit" in a placed torch's action
    feedback, and that count in the torch's CONFIRMED RULES line (code_rules). Nothing names the torch
    as the answer before the player places one."""
    torch_hint: bool = False
    """With dark_info: while more than half of the view has no light and the player holds torches, the
    turn's unlit line also says how many it carries and what PLACE_TORCH does (``glyph.torch_hint``). Players
    on floor 2 held 3+ torches on most turns and placed almost none (Lynx 5284/5287, 2026-12-05), so the
    feedback of a placed torch never came. False: the unlit line as dark_info alone."""
    torch_feedback: bool = False
    """The feedback of the action that takes a player holding torches into the dark names PLACE_TORCH
    (``glyph.torch_note``): once when the view becomes more than half unlit (a segment that starts there
    gets it in its first message), and once when every cell of the view becomes unlit. It says nothing about
    the cells around: a try that places nothing gets its reason from the action feedback, and a try with no
    torch held is told how torches are got (``glyph.torch_need``: MAKE_TORCH's recipe, or chests). An event,
    where ``torch_hint`` repeats a description on every dark turn:
    with that hint on, players below the surface tried PLACE_TORCH in 2-6% of segments and most tries faced
    a cell that takes none (Lynx 7775-10283, 2026-12-08). Needs ``action_feedback``. False: nothing added."""
    torch_feedback_none: bool = False
    """``torch_feedback``'s two events (the view becomes more than half unlit, or fully unlit) also speak to a player
    who holds NO torch: "It is dark here and you have no torch: a torch placed with PLACE_TORCH lights the unlit
    area. Torches are made with MAKE_TORCH at a table with 1 wood and 1 coal, or found in chests." Without it such
    a player is told nothing unless it tries PLACE_TORCH: the world that opened the floor-2 ladder held no torch
    in any save, never tried one, and explored 1 new cell per segment (Mila chain-vittorch, 2026-12-10). It says
    nothing about the cells around. Needs ``torch_feedback``. False: the note only with torches held."""
    torch_retry: bool = False
    """A PLACE_TORCH that placed nothing because of the cell faced is told what the cell is, the rule, and to try
    another cell (``glyph.torch_retry``): "nothing placed: you cannot place a torch on stalagmite, only on grass,
    sand or path. Try another cell." The player's feedback only; the judge's turn log keeps the game's text.
    False: the game's reason alone."""
    water_feedback: bool = False
    """A move that water blocked is also told how water is crossed, when the player holds stone
    (``glyph.water_cross``): "MOVE_RIGHT: blocked by water; now facing right. Water can be crossed: PLACE_STONE on
    it, then mine the stone." The rule is in the floor-3 guide only, and the game's text reads like a wall's. The
    player's feedback only; the judge's turn log keeps the game's text. Needs ``action_feedback``. False: the
    game's text alone."""
    plan_places: bool = False
    """The game corrects the places of the PLAN before the notes are handed to the next segment
    (``plan_check.fix_plan_places``): the place of a collect_* or enter_* subgoal, or of one that names a ladder,
    must have a SEEN cell of that resource or ladder next to it; otherwise the game writes the nearest one the
    agent saw on that floor, or that none was seen yet. KNOWN PLACES are the game's, but the plan is the model's
    text and its places were inherited unchecked: with the floor-2 ladder open and never seen, 81 of 248 plans
    of one world named the same made-up ladder place, 20 rows from the real one (Mila chain-vittorch,
    2026-12-10). Only seen cells are used. The row keeps what the model wrote (``notes_written``) and the
    replacements (``plan_places_fixed``). Needs ``code_facts``. False: the plan is handed on as written."""
    plan_no_default_direction: bool = False
    """The notes request names no compass direction in its example, and asks that the direction to search for
    something never seen be toward ground not seen yet, and a different one when the last search that way found
    nothing (``segments.plan_prompt_no_direction``). The example said "south" twice: 92% of the direction words of
    3,840 plans were "south", and a world standing at the south edge of its floor kept planning "search south" for
    a ladder 20 rows north (Mila chain-vittorch, 2026-12-10). Needs ``code_facts``. False: the request as it was."""
    floor_guide: bool = False
    """GlyphBench Pro's per-floor guide (``guide.FLOOR_GUIDES``, Pro's [Focus]): the floor the segment starts on in the
    system prompt, which KV eviction never drops; on any other floor, in the turn message after the floor change and
    again every ``floor_guide_every`` turns while the agent stays there. Never the next floor's guide."""
    floor_guide_every: int = 16
    """floor_guide: how many turns apart the guide of a floor the system prompt does not hold is shown again. Keep it
    below the eviction window's max_turns (r20-1 in the runs) so one copy is always live."""
    rule_book: bool = False
    """The rule book (rulebook.py, docs/craftax-judge-memory.md): rules the judge compiled from sibling branches,
    one book for every world of the run (``<state_dir>/rule_book``). The game checks every live rule's trigger at
    each observation and shows an active rule on the turn its trigger becomes true, on `rule_show_share` of those
    occasions; it then watches whether the rule's consequence comes within its turns. With the trajectory judge on,
    the judge sees which rules fired in each branch, and a second call after the grades (the memory writer,
    `judge_write_share`) may add one rule."""
    rule_show_share: float = Field(0.5, ge=0.0, le=1.0)
    """rule_book: the chance an active rule is shown on an occasion its trigger fires. The hidden occasions are
    what a rule is kept or dropped by, and where the policy is paid for acting with no rule shown."""
    rule_form: Literal["rule", "advice", "outcome"] = "rule"
    """rule_book: how the active rules reach the policy. "rule": the line shown on the turn the trigger becomes
    true (the default). The other two are the replay test's comparison arms: nothing is shown at the trigger and
    the system prompt lists every active rule once, "advice" as `When <when>: <do>`, "outcome" as its `why` line
    (what earlier branches showed, with no instruction). The triggers are tracked the same in all three."""
    rule_book_frozen: bool = False
    """rule_book: read the book and never write to it: no counts, no status change (a replay test or an evaluation
    that must show the same rules from its first segment to its last)."""
    rule_weight: float = Field(0.0, ge=0.0)
    """rule_book: weight of the `rules` reward, the share of the segment's closed occasions of active and learned
    rules whose consequence came, shown or not. No term for a segment in which none closed."""
    world_brief: bool = False
    """The world brief (brief.py): the judge's MILESTONE / BLOCKERS / BRING lines for one world, shared by every
    branch of its tree (``<state_dir>/world_brief/<seed>.json``) and read in the system prompt. The trajectory
    judge's sibling-group call may replace it. Needs trajectory_weight > 0."""
    world_brief_words: int = Field(120, ge=20)
    """world_brief: a longer brief is refused."""
    world_brief_mode: Literal["brief", "board"] = "brief"
    """world_brief: ``brief`` is the 3-line MILESTONE/BLOCKERS/BRING full-rewrite brief; ``board`` is the additive
    single-world collaborative memory (MILESTONE + LANDMARKS + LESSONS), asked at every segment end and filtered by
    the judge's 0-3 quality score (`world_board_min_score`)."""
    world_board_min_score: int = Field(2, ge=1, le=3)
    """world_brief_mode = "board": minimum judge quality score (0-3) for a grounded, new, useful entry to enter the
    world's shared memory."""
    world_board_max_landmarks: int = Field(6, ge=1)
    """world_brief_mode = "board": maximum LANDMARKS kept per world (oldest shallow-floor landmark evicted first)."""
    world_board_max_lessons: int = Field(6, ge=1)
    """world_brief_mode = "board": maximum LESSONS kept per world (oldest out first, never the one just added)."""
    world_board_judge_skip: str = ""
    """world_brief_mode = "board": judge backends the board check never uses, comma-separated (e.g. "openai"). The
    write term is absolute, so its level follows the judge that answers; in tr-mem40-v2 the Gemini fallback passed 28%
    of lessons against 9% (Haiku) and 6% (Codex). A check that has no judge left is "unjudged": score 0, not stored."""
    world_board_judge: bool = True
    """world_brief_mode = "board": call the LLM judge (`check_board`) to filter proposed updates; when False,
    admit candidates that pass deterministic `brief.py` checks without any LLM judge call (autonomous eval mode)."""
    world_board_code_ml: bool = False
    """world_brief_mode = "board": code deterministically maintains MILESTONE and LANDMARKS from all branches' seen
    maps (`brief.apply_code_board_updates`), while the policy writes LESSONS only."""
    world_board_freeze_lessons: bool = False
    """world_brief_mode = "board": skip the policy's board-write turn and leave LESSONS untouched (useful with
    `world_board_code_ml=True` for code-landmarks-only or pre-seeded oracle-lesson reader ceiling evals)."""
    strategy_reflect: bool = False
    """Coordinated Contrastive Reflection (strategy.py): replaces uncoordinated per-segment board lesson pushing
    with a group-level zero-leak Contrastive Digest reflected on by all siblings (`CATEGORY + TIP`), graded by
    a 1-call BIRD Reflection Judge (3-level accuracy 0/1/2, group-relative GRPO, top accuracy==2 winner commits)."""
    strategy_scope: Literal["world", "global"] = "world"
    """strategy_reflect: 'world' keeps Strategy Guide per seed (<state_dir>/world_strategy/<seed>.json);
    'global' shares one cross-world Strategy Guide (<state_dir>/world_strategy/global.json)."""
    strategy_commit_threshold: float = Field(0.78, ge=0.0, le=1.0)
    """strategy_reflect: minimum BIRD Reflection Judge score (with accuracy==2, novel, category_ok) to commit."""
    trajectory_plan_choice: bool = False
    """trajectory judge: show whether the parent plan's subgoal 1 was valid at segment start (`plan_next`), and
    calibrate the `choice` rubric to reward following a valid plan (and acting on WORLD MEMORY) rather than overriding
    it with the full-view table."""
    trajectory_notes_grade: bool = False
    """trajectory judge: grade each branch's end-of-segment `<notes>` (PLAN + STATE) 0-3 inside the existing
    trajectory group judge call, routing the normalized `notes` reward (notes / 3) exclusively to `<notes>` tokens
    instead of running a separate `_grade_notes` call. Deterministic code guards still clamp empty notes or ignored
    urgent vital/HP crises to 0, and `notes` never enters `trajectory_score`."""
    notes_state: bool = False
    """code_facts: the notes are PLAN and STATE (segments.notes_request_state): the policy writes no `if ... then`
    SURVIVAL rules; STATE is what only this branch knows (work left half done, what failed here, why it left the plan)."""
    plan_brief: bool = False
    """world_brief: the plan check holds the PLAN to the brief (plan_check.against_brief). The notes reward's
    on_track becomes on_goal, whether the first subgoal works toward the achievement the brief's MILESTONE names,
    and a plan that leaves food, drink or energy at 2 or less out of subgoal 1 keeps half. The writer's brief
    must then name an achievement in its MILESTONE."""
    judge_write_share: float = Field(0.25, ge=0.0, le=1.0)
    """rule_book / world_brief: the share of graded sibling groups that get the memory writer's call (a second judge
    call that proposes a rule and the world's brief; `trajectory.CraftaxMemoryWriter`). A group whose world has no
    brief yet always gets it."""
    judge_write_effort: str = "high"
    memory_writer: Literal["judge", "policy"] = "judge"
    """rule_book / world_brief: who writes them. ``policy`` (2026-12-15): the playing model, in one more reply after
    its notes (segments.write_request): at most one RULE for the book and, on `judge_write_share` of the saved games
    (always while the world has none), the world's BRIEF. The game checks each (a rule: readable, new by
    rulebook.same_rule, with a purpose, with room in recent play; a brief: its places, an open milestone, not the
    brief it read) and the judge checks what passes against the full view (trajectory.check_rules / pick_brief).
    Only a line that earns +1 enters. The reply is paid by the ``write`` term, the sum of its two scores, which
    is not compared within the sibling group (the algorithm's ``absolute_terms``): "none" and "keep" are 0
    whatever the siblings wrote. In wmguide40 a line that repeated the list scored 0 and sat above a group mean
    pulled down by false lines, and repeats grew from 12% to 25% of the lines."""
    write_weight: float = Field(0.5, ge=0.0)
    """memory_writer = "policy": the weight of the ``write`` term."""
    write_judge_calls: int = Field(2, ge=1, le=3)
    """memory_writer = "policy": how many times the judge is asked about the written rules; +1 needs every call
    (the judge agreed with itself on 10 of 16 real rules, 2026-12-15)."""
    write_penalty: float = Field(1.0, ge=0.0, le=1.0)
    """memory_writer = "policy": what a -1 outcome (unreadable after the retry, or false by the game's or the judge's
    check) costs. 1.0 as designed. At step 0 a reply earns +1 in 2% and -1 in 18% (base model) to 50% (trained
    without memory) of its briefs, so writing is worth less than "none" / "keep" (0) until it improves: lower
    this if the policy stops writing."""
    write_repeat_penalty: float = Field(0.0, ge=0.0, le=1.0)
    """memory_writer = "policy", world_brief_mode = "board": small penalty for a non-empty slot that is rejected as a
    repeat, paraphrase, trivial/mob/station landmark, or low-value filler (score 1 / new=false, not contradicted).
    Keeps honest `keep`/`none` (0.0) strictly above repeat spam (-write_repeat_penalty) and both above hallucinated /
    contradicted writes (-write_penalty)."""
    write_retry: bool = True
    """memory_writer = "policy": a memory reply the game cannot read (-1) gets one more try with the reason; the
    second reply is the one scored. 13% of the base model's first replies were unreadable (2026-12-15)."""
    write_max_tokens: int = Field(1024, ge=64)
    """memory_writer = "policy": the memory reply's cap."""
    trajectory_keep: bool = False
    """The trajectory judge's inputs (the turn log, the start and end records) are made and written to the episode
    log with no judge in the run: an offline replay grades them later (and checks what `memory_writer = "policy"`
    wrote)."""
    plan_next: bool = False
    """code_facts: the notes' plan score is whether subgoal 1 is a step that can be taken now toward the brief's
    milestone (plan_check.next_step), and nothing else. The on_track / on_goal scores paid a plan for where it
    leads: nmguide's plans became one "enter the next floor" subgoal (98.9% scored 1) that the next segment
    reached in 0.0% of cases."""
    """The Codex backend's reasoning effort for the writer's call (the grading keeps CODEX_JUDGE_EFFORT); "" for
    the same effort."""
    exploration_aid: bool = False
    """Show GlyphBench's [Exploration Aid] (navigation.py: visits, recent route, frontiers, last-seen
    features on this floor, computed from the observations) after every observation, as its Pro harness
    does. False (GlyphBench's Basic condition): it appears only in the code_facts facts at a segment's end."""
    code_facts: bool = False
    """Split the notes between code and the model: the game writes the KNOWN PLACES (world.known_places,
    from every cell seen on the floor) and the EVENT LOG (the segment's timeline) into the notes request
    and into the next segment's start, and the model writes only FINDINGS / PLAN / SURVIVAL
    (segments.PLAN_PROMPT); its MAP claims are no longer graded. False: the model writes all four sections."""
    findings_weight: float = Field(0.3, ge=0.0, le=1.0)
    """code_facts, notes_judge = "verdict": the notes reward is (1 - w) x plan + w x findings, where plan = the
    code check (plan_check: feasible, first subgoal on the critical path) raised by the judge's verdict on a
    departure from that path, and findings = the judge's lesson score (dropped when the judge fails)."""
    notes_judge: Literal["verdict", "rank", "code"] = "rank"
    """code_facts: how the LLM grades the notes. `rank` (2026-11-04): one comparative call per parent ranks
    the siblings' notes (judge.CF_RANK_PROMPT) and marks false findings; notes = (1 - judge_weight) x
    plan + judge_weight x rank score - false_finding_penalty x (false findings / findings), where plan =
    mean(feasible, on_track) by code (plan_check). A branch with no siblings in one call gets the code
    half alone. `verdict`: the 2026-11-03 per-finding verdict (truth / lesson / applied, waste, deviation)
    with plan = mean(feasible, on_path raised by deviation); see docs/craftax-reward-code-facts.md.
    `code`: no LLM call for the notes: notes = plan = mean(feasible, on_track) by code alone."""
    judge_weight: float = Field(0.5, ge=0.0, le=1.0)
    """notes_judge = "rank": the rank score's weight in the notes reward."""
    false_finding_penalty: float = Field(0.2, ge=0.0, le=1.0)
    """notes_judge = "rank": taken off the notes reward per false finding (as a fraction of the findings;
    "unsupported" costs nothing). The notes request asks for at most 2 findings and allows "none"."""
    progress_weight: float = Field(1.0, ge=0.0)
    """Segments: weight of the `progress` reward (the segment's Craftax achievement reward). 0 with
    state_weight 0 and beam_cumulative false: the beam ranks by the notes (and adherence) alone."""
    state_weight: float = Field(1.0, ge=0.0)
    """Segments: weight of the `state` reward, the achievement points of what the player holds at the cut
    (world.state_value: pickaxe and sword tier, a table or furnace standing on a seen cell). Under the
    drop-everything respawn it tells a lineage that kept its tools from one that died (progress alone
    cannot, and in the 2026-11-04 judged beam held tools predicted the children's progress where the
    judge did not). 0: off. In RL (`advantage_mode = "per_term"`) give it a std floor like progress."""
    beam_cumulative: bool = True
    """The in-env beam ranks branches by the lineage's total achievement score (progress so far) plus the
    segment's other terms, so a lineage ahead on achievements is never dropped for a lower notes or
    adherence score. False: by the segment's reward alone (the 2026-11-03 runs)."""
    summary_retry: bool = True
    """Ask once more (segments.SUMMARY_RETRY) when the notes reply holds no <notes> of 80+ characters."""
    train_on_notes: bool = False
    notes_reward_on_actions: bool = True
    """With train_on_notes False the notes turn is masked and the notes term has no tokens of its own, so the
    orchestrator adds it to the segment's action tokens (its actions are credited for its own notes). False:
    the notes term trains nothing (term routing to no node); it still counts in the trace reward and the beam."""
    """Segments: train on the notes turn (and its retry). False: those replies, and any earlier reply
    that holds <notes>, keep their tokens as context but leave the loss (crafter_env's
    `mask_notes_from_loss`); the notes are still graded and still reach the next segment."""
    record_stations: bool = True
    """List the tables and furnaces the player placed in the game record."""
    state_dir: str | None = None
    """Where saved games live (one pickle per segment; unset: in memory, one process only)."""
    tree_depth: int = Field(0, ge=0)
    """> 0: the episode is a whole frozen beam inside the env (eval arm A0): `branches`
    segments per node, the `keep` best continue, down to this depth. 0: one segment per
    episode (the RL pipeline's tree sampler drives the search)."""
    branches: int = Field(4, ge=1)
    keep: int = Field(2, ge=1)
    keep_per_parent: int | None = Field(None, ge=1)
    """Cap on the kept children of one parent (see crafter_env.taskset.select_children)."""
    root_branches: int | None = Field(None, ge=1)
    """Branches of the root (default branches x keep)."""
    beam_select: Literal["topk", "rebase"] = "topk"
    """How the in-env beam picks the next level. `topk`: the `keep` best branches, `branches` children
    each. `rebase` (REward BAlanced SEarch, Wu et al. 2024): every continuing branch gets
    Round(width x softmax(beam_score / rebase_temperature)) children, width = root_branches (or
    branches x keep); branches rounded to 0 are dropped. Softer than top-k: a lineage a few points
    behind keeps a child or two, which lets the beam explore (the 2026-11-05 w16 progress+notes beam
    never found the dungeon ladder because its top-4 kept converging on the same safe lineages)."""
    rebase_temperature: float = Field(1.0, gt=0)
    """beam_select = "rebase": the softmax temperature, in beam-score units (achievement points under
    beam_cumulative; a lineage 1 point behind gets exp(-1/T) of the leader's share)."""
    # The notes judge (Milestone 2): an LLM grades the notes' findings and plan, code checks
    # their MAP lines; the `notes` reward is 0.5 x (0.6 map_check + 0.4 findings) + 0.5 x plan.
    judge: CrafterJudgeConfig | None = None
    """The judge's client (backend "openai" incl. Gemini's endpoint, or "capi"); None: no notes reward."""
    notes_weight: float = Field(0.5, ge=0.0)
    """Weight of the `notes` reward next to `progress` (1.0)."""
    judge_mode: Literal["single", "group"] = "single"
    """`single`: each segment's notes are graded alone as it ends. `group`: the branches of one
    node in one comparative call once the last ends (RL: they meet in `<state_dir>/judge_groups`)."""
    judge_concurrency: int = Field(8, ge=1)
    """Concurrent judge calls per env worker."""
    judge_group_size: int = Field(4, ge=1)
    """Branches per node in group mode in the RL pipeline (the orchestrator's group_size; 1 for single-branch eval)."""
    judge_group_timeout_s: float = Field(1800.0, gt=0)
    """How long a finished branch waits for its siblings before it is graded alone."""
    judge_price: tuple[float, float, float] | None = None
    """USD per 1M tokens (input, output, cached input) for the cost metrics; unset: crafter_env.judge.PRICES."""
    judge_world_radius: int = Field(24, ge=0)
    """The judge's nearest-features list covers this many tiles around the player (privileged)."""
    map_claim_tolerance: int = Field(1, ge=0)
    """A MAP line is correct when a seen cell of its feature is within this many tiles (Chebyshev)."""
    # Adherence (Milestone 3, arm C): an LLM grades, on a code-built digest (adherence.py), how
    # a segment worked on the PLAN its parent wrote. Reward `adherence` = the parent's plan
    # score (the gate) x the adherence score, on the child's trace only.
    adherence_weight: float = Field(0.0, ge=0.0)
    """Weight of the `adherence` reward (0: off; arm C: 0.25). `judge_mode` applies as for the notes when
    `adherence_mode` is "judge". The digest is logged whenever a segment has a parent PLAN."""
    adherence_mode: Literal["judge", "code", "target"] = "code"
    """`code` (2026-11-04): the statuses come from the digest alone (judge.code_adherence_verdict: done by
    code, attempted = came within 2 tiles of the subgoal's place, else ignored; subgoals code cannot check
    are not scored), no LLM call and no gate. `judge`: the LLM status list gated by the parent's plan score.
    `target` (2026-11-09): progress toward the parent plan's target, its first subgoal for an achievement not yet
    unlocked: the fraction of world.requirement_units removed in the segment (1.0 when the target unlocks, 0 when
    the plan names no new achievement); judge.target_adherence_verdict, no LLM call."""
    notes_findings: bool = True
    memory_weight: float = Field(0.0, ge=0.0)
    """Segments with player.memory: weight of the `memory` reward term, the code check of the lines this
    segment added to the memory (memory_check: (right - wrong) / checked recipe and mining claims, 0 when
    none could be checked), routed to the notes turn like the notes term. 0: no term (the check is still logged)."""
    code_rules: bool = False
    """`code_facts`: the game writes CONFIRMED RULES (craftax_env.rules) into the facts block: the crafts,
    placements and mining rules this lineage did or was told, saved with the game and inherited by every
    child. With player.memory the memory then holds LESSONS only (MEMORY_PROMPT_LESSONS): facts by code,
    lessons by the model."""
    """`code_facts`: ask for FINDINGS in the notes (segments.PLAN_PROMPT). False (2026-11-09): PLAN and SURVIVAL
    only (PLAN_PROMPT_NO_FINDINGS); the game already writes the event log and the turns lost."""
    adherence_gated: bool = False
    """`code` mode: gate the adherence reward by the parent's plan score as `judge` mode does (reward = plan score x
    adherence score; 0.5 when the parent has no plan score), so following a plan pays in proportion to its quality."""
    trajectory_weight: float = Field(0.0, ge=0.0)
    """Weight of the `trajectory` reward (trajectory.py): one comparative judge call per sibling group grades
    what each branch did with its turns, from the game's account of every action (advance, choice, waste,
    0-3 each; the term is their sum / 9), trained on the action turns. Needs `judge`; the branches of a node
    meet in one call (`<state_dir>/judge_groups_trajectory` in the RL pipeline, whatever `judge_mode`; the in-env
    beam needs `judge_mode = "group"`). A branch without a verdict gets no term. 0: off."""
    trajectory_condition: float = Field(0.0, ge=0.0)
    """A fourth trajectory grade, made by the game: the state the branch hands to the next segment (0-3 from health,
    food, drink, energy at the cut and deaths in the segment; trajectory.condition_grade). The term becomes
    (advance + choice + waste + trajectory_condition x condition) / 9, and the judge is shown each branch's
    condition and told to use it in `choice` only (trajectory.CONDITION_RULES). 0.5 makes ending at grade 3
    instead of 0-1 worth about what a death costs in the `deaths` term (jobs/cond-1203). Needs
    `trajectory_weight` > 0. 0: off."""
    trajectory_depth: bool = False
    """The trajectory judge also grades the way down: it is given the down-ladder's state on each branch's floor at
    the start and the end (kills toward opening it, where it is, from the game's state), the deepest floor reached
    and the new cells seen, and its anchors credit work toward the next floor that unlocks nothing
    (trajectory.DEPTH_RULES). The agent is shown none of it."""
    light_weight: float = Field(0.0, ge=0.0)
    """Segments: weight of the `light` reward, a code-side counterpart of `trajectory_light` that pays for turning
    dark space into seen space: the cells below the Overworld (floors 1+) that the player had on screen UNLIT
    (blank) and that it sees lit later in this segment. The dark-seen mask is kept with the saved game (`dark`),
    so a cell seen dark in an earlier segment counts when a torch lights it now. Below the Overworld a cell's light
    only changes when a torch is placed (lava is static), so this is ~0 on bright floors (F1) and for walking in
    the dark, and grows with torches placed where the view was dark. Per-term GRPO normalises it within the
    sibling group (kve-summary.toml std floor: light = 10 cells). 0: off. (`lit_new_below`, new lit cells below
    the Overworld, is logged too: 1c9c06613 rewarded that, which mostly paid floor-1 walking.)"""
    trajectory_light: bool = False
    """The trajectory judge is also told how well each branch could see: the share of its view that was lit
    (average over its replies, and the share of replies with more than half of the view dark), the torches it
    placed, and the new cells it saw lit this segment; its anchors grade higher a branch that kept its view lit
    and saw more new ground (trajectory.LIGHT_RULES). Shown only when some branch of the group played with part
    of its view dark (below the Overworld, or at night). Part of the judge's grades, not a term of its own.
    Needs `trajectory_weight` > 0."""
    trajectory_full: bool = False
    """The trajectory judge is told the whole game: every achievement the lineage lacks with what it still takes
    and the true places on the floor (world.goal_table), where each branch stands at the end from the game's state
    (world.surroundings), how far it ended from the down-ladder against the start and the new cells of its floor it
    saw lit (world.way_down), and the floors' mobs, ore and rules from the game's code (trajectory.FULL_GUIDE). It
    then grades advance, choice, waste and safety (the four of the term, over 12) and `prospect`, an absolute
    0-5 grade of the saved game a branch ends in. Below the Overworld its advance grade ranks the siblings by the
    way-down line (trajectory.FULL_RULES). The agent is shown none of it. Needs `trajectory_weight` > 0."""
    trajectory_guide: bool = False
    """For the guided arms (taskset.guide, env.floor_guide): the trajectory judge also grades against the game guide the
    agent read. It is shown the guide's progression, survival discipline and combat tips and the guide of the floor the
    group starts on (guide_check.judge_guide), and under each branch a FLOOR GUIDE CHECK written by code from the true
    state: that floor's items as the guide names them, start -> end, what the branch held when it went down, how it lay
    down to sleep, XP left to spend (guide_check.check_text). It grades a fifth reward grade, ``guide`` (0-3: how much
    of its floor's guide the branch got done; going down is an item of it, 3 with the floor guide's whole kit; going
    back down unarmed after having been below, or sleeping exposed, caps it at 1), so the term is
    (advance + choice + waste + safety + guide) / 15. A descent is graded against the guide in ``guide`` alone
    (trajectory.GUIDE_RULES, DEPTH_RULES_GUIDE; offline check jobs/guide-1211/judge-guide). User 2026-12-12. Needs
    `trajectory_full`."""
    trajectory_guide_strict: bool = False
    """The stricter guide arm (user 2026-12-12: going down prepared should score higher): going down counts toward
    ``guide`` only with what the floor guide asks for before going down, and any descent short of it caps ``guide`` at
    1 (trajectory.GUIDE_RULES_STRICT). Needs `trajectory_guide`."""
    trajectory_choice_weight: float = Field(1.0, gt=0.0)
    """The choice grade of the trajectory judge (was what the branch worked on the right thing) counts this many
    times in the `trajectory` term, the other reward grades once: with the full view and 3, the term is
    (advance + 3 x choice + waste + safety) / 18, so choice is half of it instead of a quarter. The judge's
    prompt and grades do not change. 1: every grade counts once. Needs `trajectory_weight` > 0."""
    trajectory_grade_weights: dict[str, float] | None = None
    """Explicit per-grade weights for the `trajectory` term, e.g. `{"advance": 2.0, "choice": 1.0, "waste": 0.25,
    "safety": 0.0, "prospect": 1.0}`. Each grade is normalized to [0, 1] by its max (5 for `prospect`, 3 for others);
    0 drops the grade from the RL reward while still logging it. Offline audit over 4,441 expanded sibling pairs
    (2026-12-16): `safety` (0.450 overall, 0.375 F2+) and high `waste` (2 vs 3 = 0.500, max-floor 0.378) were
    anti-predictive while `advance`, `choice`, and `prospect` predicted downstream child progress."""
    trajectory_waste_cap: int | None = Field(None, ge=1, le=3)
    """Cap the `waste` grade at this level before scoring (e.g. 1: `waste` separates stuck branches `0` from `>=1`
    without rewarding cautious `2`/`3` play over combat/exploration). Needs `trajectory_weight` > 0."""
    bird_code_weight: float = Field(0.0, ge=0.0)
    """BIRD modular SPSA-aligned code progress reward term (`bird.bird_code_score`): combines achievements,
    permanent floor kills, descent, ladder discovery/approach, floor-gated exploration/vitals/kit, and
    failure-cascade death/climb-up penalties in one calibrated unit. 0: off."""
    bird_code_include_ach: bool = True
    """Include achievement score delta inside `bird_code` so it never conflicts with `progress` when a branch
    unlocks an achievement instead of exploring."""
    bird_code_weights: dict[str, float] | None = None
    """Optional override for `bird.BIRD_CODE_WEIGHTS`."""
    trajectory_bird: bool = False
    """Use the BIRD-adapted focused continuous [0.0, 1.0] trajectory judge (`CraftaxBirdTrajectoryJudge`):
    shows authoritative game-counted facts, masks post-leave upper-floor turns on F1+, scores 3 orthogonal
    continuous grades (`progress`, `tactical`, `prospect`), and applies code failure-cascade caps."""
    trajectory_bird_mask_leave: bool = True
    """With `trajectory_bird`: mask post-leave upper-floor turn log lines when a branch starting on F1+ died
    or climbed up, preventing the judge from crediting F0 respawn/retreat grinding."""
    trajectory_bird_caps: bool = True
    """With `trajectory_bird`: apply deterministic post-parse failure-cascade caps (`bird.apply_bird_cascade_caps`)."""
    trajectory_repeats: int = Field(1, ge=1, le=4)
    """Number of independent trajectory judge calls to average per sibling group (BIRD ERA-U `repeats: 2`)."""
    bird_mem_use_weight: float = Field(0.0, ge=0.0)
    """Code-verifiable memory-utilization reward (`bird_mem_use`): pays action tokens for uncovering/reaching
    or navigating >=5 cells closer to memory-only WORLD MEMORY landmarks (absent from KNOWN PLACES at segment start).
    Skipped (None) when no unseen landmarks exist on `floor_start`. 0: off."""
    trajectory_bird_mem_use: bool = False
    """With `trajectory_bird` + `world_brief`: show code-checked memory-utilization facts per branch and grade
    continuous `[0.0, 1.0]` `mem_use` (acting on WORLD MEMORY landmarks & lessons) when WORLD MEMORY is non-empty."""
    trajectory_mem_use_weight: float = Field(0.0, ge=0.0)
    """Action-token RL weight for the BIRD LLM judge's `mem_use` grade (only recorded when WORLD MEMORY is non-empty)."""
    judge_search_weight: float = Field(0.0, ge=0.0)
    """`trajectory_full`: the search value (`puct`) of a branch is its code value plus this weight x the judge's
    `prospect` grade, so the judge takes part in picking which saved game is played next and which branches of an
    expansion are kept. A branch without a verdict counts with trajectory.PROSPECT_NEUTRAL. 0: the judge only rewards."""
    open_goals: bool = False
    """The game names up to three goals at once, with no order between them (world.open_goals: the next step of
    the tool ladder, the next floor down, the nearest other craft or gem), where it named one next ladder step
    (which put the Dungeon after the diamond). KNOWN PLACES opens with an OPEN GOALS block and marks the places
    any of them needs, the notes' first subgoal may be any of them, and the plan check's path, the judges' next
    step and the search value read the same three."""
    search_depth_weight: float = Field(0.0, ge=0.0)
    """Added to the search value (`puct`): this weight x world.standing_depth (the floor the saved game stands
    on, plus under one for the kills toward that floor's ladder), so the search prefers the game furthest down."""
    search_explore_weight: float = Field(0.0, ge=0.0)
    """Added to the search value (`puct`): this weight x the cells the lineage has seen lit on floors 1 to the one
    it stands on, per 100 cells (world.explored_below; a death counts none). Floor-2 games re-expanded the same saves and saw 9-16% of the floor in
    600+ turns, the down-ladder 5-10 tiles past what they had seen (2026-12-07); with this, a branch that uncovers
    more of a floor outranks a sibling that stayed in the seen part, and a world's best rises while it explores.
    The training reward is unchanged. 0: off."""
    search_vitals_weight: float = Field(0.0, ge=0.0)
    """Taken off the search value (`puct`): this weight x world.vitals_deficit, the saved game's condition grade
    turned into 0 (health >= 7, food / drink / energy >= 3) to 1 (health <= 2 with one of them at 0). The value had
    only a 0.01 x health tie-break, so a floor-2 game at health 1 with drink and energy at 0 ranked with a healthy one
    and was drawn again and again (six such saves re-expanded up to 7 times, 2026-12-02; 34% of the floor-2 saves
    of the step-310 archive hold a vital at 0, 10% are healthy). With `search_depth_weight` 2 and this at 3: a
    healthy floor-1 game outranks a fully drained floor-2 game, and a drained floor-2 game still outranks a healthy
    surface game. A penalty, never a bonus: a world's best value does not rise by resting. The training reward is
    unchanged. 0: off."""
    oracle_ladder: bool = False
    """TEST ONLY (frozen oracle test, never for training): every observation names the current floor's
    down-ladder, its direction and distance and whether it is open (glyph.oracle_ladder_line)."""
    oracle_light: bool = False
    """TEST ONLY (frozen oracle test, never for training): every floor is fully lit from the segment's start, so
    the view shows every cell of the 9x11 window."""
    lesson: bool = False
    """After a sibling group's trajectory grades, one more call of the judge model writes a lesson for the next
    tries from the same saved game (trajectory.LESSON_PROMPT: what went wrong, what worked, what to do), under
    `lesson` in the segment info. The tree sampler (`lesson_key = "lesson"`) keeps it on that saved game and its
    next expansion reads it after the notes. Needs `trajectory_weight` > 0. The agent that played the segment
    sees none of it, and nothing is trained on the lesson's text."""
    lesson_max_chars: int = Field(1600, ge=100)
    attempt_record: bool = False
    """The segment's info says how the segment went (segments.attempt_record: died where and in what state, or
    the floor it ended on; what it unlocked), under `attempt`. The tree sampler (`attempt_key = "attempt"`)
    shows it to the later tries from the same saved game. The agent that played the segment sees none of it."""
    state_any_floor: bool = False
    """`state` (and the search value) count a table / furnace seen on any floor, not only on the player's: going
    down a ladder then keeps the stations' points."""

    @field_validator("judge", mode="before")
    @classmethod
    def _judge_config(cls, value):
        if isinstance(value, vf.JudgeConfig) and not isinstance(value, CrafterJudgeConfig):
            return value.model_dump()
        return value

    @model_validator(mode="after")
    def _check_segments(self):
        if self.tree_depth > 0 and self.segment_turns is None and self.segment_tokens is None:
            raise ValueError("tree_depth needs segments: set segment_turns and/or segment_tokens")
        if self.adherence_weight > 0 and self.adherence_mode == "judge" and self.judge is None:
            raise ValueError("adherence_weight > 0 with adherence_mode = 'judge' needs a judge")
        if self.trajectory_weight > 0 and self.judge is None:
            raise ValueError("trajectory_weight > 0 needs a judge")
        if self.light_weight > 0 and self.segment_turns is None and self.segment_tokens is None:
            raise ValueError("light_weight needs segments: set segment_turns and/or segment_tokens")
        if self.depth_weight > 0 and self.segment_turns is None and self.segment_tokens is None:
            raise ValueError("depth_weight needs segments: set segment_turns and/or segment_tokens")
        if self.trajectory_light and (self.trajectory_weight <= 0) and not self.trajectory_keep:
            raise ValueError("trajectory_light needs trajectory_weight > 0")
        if self.trajectory_full and (self.trajectory_weight <= 0) and not self.trajectory_keep:
            raise ValueError("trajectory_full needs trajectory_weight > 0")
        if self.trajectory_guide and not self.trajectory_full:
            raise ValueError("trajectory_guide needs trajectory_full")
        if self.trajectory_guide_strict and not self.trajectory_guide:
            raise ValueError("trajectory_guide_strict needs trajectory_guide")
        if self.judge_search_weight > 0 and not (self.trajectory_full or self.trajectory_bird):
            raise ValueError("judge_search_weight > 0 needs trajectory_full or trajectory_bird (the prospect grade)")
        if self.bird_code_weight > 0 and self.segment_turns is None and self.segment_tokens is None:
            raise ValueError("bird_code_weight needs segments: set segment_turns and/or segment_tokens")
        if self.trajectory_bird and (self.trajectory_weight <= 0) and not self.trajectory_keep:
            raise ValueError("trajectory_bird needs trajectory_weight > 0")
        if self.bird_mem_use_weight > 0 and not self.world_brief:
            raise ValueError("bird_mem_use_weight > 0 needs world_brief")
        if self.trajectory_bird_mem_use and not (self.trajectory_bird and self.world_brief):
            raise ValueError("trajectory_bird_mem_use needs trajectory_bird and world_brief")
        if self.rule_book and not (self.state_dir and (self.segment_turns is not None or self.segment_tokens is not None)):
            raise ValueError("rule_book needs segments and state_dir (the book is a file under it)")
        if self.notes_state and not self.code_facts:
            raise ValueError("notes_state needs code_facts")
        if self.world_brief_mode == "board" and not self.world_brief:
            raise ValueError('world_brief_mode = "board" needs world_brief')
        if self.world_board_code_ml and not (self.world_brief and self.world_brief_mode == "board"):
            raise ValueError('world_board_code_ml needs world_brief and world_brief_mode = "board"')
        if self.strategy_reflect and not (self.world_brief and self.world_brief_mode == "board" and self.memory_writer == "policy" and not self.rule_book):
            raise ValueError('strategy_reflect needs world_brief, world_brief_mode = "board", memory_writer = "policy", and rule_book = False')
        if self.trajectory_plan_choice and (self.trajectory_weight <= 0) and not self.trajectory_keep:
            raise ValueError("trajectory_plan_choice needs trajectory_weight > 0")
        if self.trajectory_notes_grade and (self.trajectory_weight <= 0) and not self.trajectory_keep:
            raise ValueError("trajectory_notes_grade needs trajectory_weight > 0")
        if self.plan_brief and not (self.world_brief and self.code_facts):
            raise ValueError("plan_brief needs world_brief and code_facts (the code plan check reads the brief)")
        board_only = self.world_brief and self.world_brief_mode == "board" and self.memory_writer == "policy" and not self.rule_book
        if board_only and self.world_board_judge and self.judge is None and not self.trajectory_keep:
            raise ValueError('world_brief_mode = "board" with world_board_judge = True needs a judge (or set world_board_judge = False)')
        if self.memory_writer == "policy" and not board_only and not ((self.rule_book or self.world_brief) and (self.trajectory_weight > 0 or self.trajectory_keep)):
            raise ValueError('memory_writer = "policy" needs rule_book or world_brief, and trajectory_weight > 0 (the judge checks '
                             "what is written) or trajectory_keep (an offline replay does)")
        if self.plan_next and not self.code_facts:
            raise ValueError("plan_next needs code_facts (the code plan check)")
        if self.rule_weight > 0 and not self.rule_book:
            raise ValueError("rule_weight > 0 needs rule_book")
        if self.world_brief and not self.state_dir:
            raise ValueError("world_brief needs state_dir")
        if self.world_brief and not board_only and not (self.trajectory_weight > 0 or self.trajectory_keep):
            raise ValueError("world_brief needs state_dir and trajectory_weight > 0 (the trajectory judge writes it)")
        if self.torch_hint and not self.dark_info:
            raise ValueError("torch_hint needs dark_info (the hint is part of the unlit line)")
        if self.torch_feedback and not self.action_feedback:
            raise ValueError("torch_feedback needs action_feedback (the note is part of an action's feedback)")
        if self.water_feedback and not self.action_feedback:
            raise ValueError("water_feedback needs action_feedback (the note is part of an action's feedback)")
        if self.torch_feedback_none and not self.torch_feedback:
            raise ValueError("torch_feedback_none needs torch_feedback (it is the same note for a player without torches)")
        if self.trajectory_choice_weight != 1.0 and self.trajectory_weight <= 0:
            raise ValueError("trajectory_choice_weight needs trajectory_weight > 0")
        if self.trajectory_waste_cap is not None and self.trajectory_weight <= 0:
            raise ValueError("trajectory_waste_cap needs trajectory_weight > 0")
        if self.trajectory_grade_weights is not None:
            from craftax_env.trajectory import GRADE_MAX
            if self.trajectory_weight <= 0:
                raise ValueError("trajectory_grade_weights needs trajectory_weight > 0")
            bad = sorted(k for k in self.trajectory_grade_weights if k not in GRADE_MAX)
            if bad:
                raise ValueError(f"trajectory_grade_weights has unknown grades: {', '.join(bad)}")
            if any(float(v) < 0 for v in self.trajectory_grade_weights.values()):
                raise ValueError("trajectory_grade_weights values must be >= 0")
            if not any(float(v) > 0 for v in self.trajectory_grade_weights.values()):
                raise ValueError("trajectory_grade_weights needs at least one positive weight")
            if (self.trajectory_grade_weights.get("prospect", 0) > 0 or self.trajectory_grade_weights.get("safety", 0) > 0) and not self.trajectory_full:
                raise ValueError("trajectory_grade_weights with prospect/safety needs trajectory_full")
            if self.trajectory_grade_weights.get("guide", 0) > 0 and not self.trajectory_guide:
                raise ValueError("trajectory_grade_weights with guide needs trajectory_guide")
        if self.trajectory_condition > 0 and self.trajectory_weight <= 0:
            raise ValueError("trajectory_condition > 0 needs trajectory_weight > 0")
        if self.plan_no_default_direction and not self.code_facts:
            raise ValueError("plan_no_default_direction needs code_facts (it rewords the code_facts notes request)")
        if self.plan_places and not self.code_facts:
            raise ValueError("plan_places needs code_facts (the plan takes its places from the game's KNOWN PLACES)")
        if self.code_rules and not (self.code_facts and (self.segment_turns is not None or self.segment_tokens is not None)):
            raise ValueError("code_rules needs segments with code_facts (the rules are part of the facts block)")
        return self

    @model_validator(mode="after")
    def _tree_memory_prompt(self):
        """player.memory in segments: the tree's memory prompt (RULES and LESSONS; places and the plan
        stay with the game and the notes) where the config leaves verifiers' default."""
        memory = self.player.memory
        if memory is not None and (self.segment_turns is not None or self.segment_tokens is not None):
            default = MemoryConfig()
            update = {}
            if memory.prompt == default.prompt:
                update["prompt"] = MEMORY_PROMPT_LESSONS if self.code_rules else MEMORY_PROMPT
            if memory.turn_note == default.turn_note:
                update["turn_note"] = MEMORY_TURN_NOTE_LESSONS if self.code_rules else MEMORY_TURN_NOTE
            if update:
                self.player = self.player.model_copy(update={"memory": memory.model_copy(update=update)})
        return self


def request_node_credits(trace: Any, key: str, ordinals: list[int], value: float) -> int:
    """Name these sampled replies (1-based ordinals among the trace's sampled nodes, counted when
    each reply came back) under ``trace.info[key]`` as ``[[node index, value], ...]``, added to what
    the key already lists. Returns how many nodes it named."""
    info = getattr(trace, "info", None)
    if not isinstance(info, dict) or value <= 0:
        return 0
    wanted, out, k = set(ordinals), [], 0
    for index, n in enumerate(getattr(trace, "nodes", None) or []):
        if getattr(n, "sampled", False):
            k += 1
            if k in wanted:
                out.append([index, float(value)])
    if out:
        info[key] = [*(info.get(key) or []), *out]
    return len(out)


def request_node_penalties(trace: Any, ordinals: list[int], penalty: float) -> int:
    """Ask the orchestrator to penalize these sampled replies: ``trace.info["node_penalties"]``
    (prime_rl.orchestrator.algo.routing.apply_node_penalties)."""
    return request_node_credits(trace, "node_penalties", ordinals, penalty)


def request_node_bonuses(trace: Any, ordinals: list[int], bonus: float) -> int:
    """Ask the orchestrator to add ``bonus`` to these sampled replies' advantages:
    ``trace.info["node_bonuses"]`` (prime_rl.orchestrator.algo.routing.apply_node_bonuses)."""
    return request_node_credits(trace, "node_bonuses", ordinals, bonus)


def valid_action_bonuses(replies: list[int], played: dict[int, int], lost_by: dict[int, int], bonus: float,
                         max_actions: int, per_action: bool, useful_share: bool = False) -> dict[int, float]:
    """The valid-action bonus of each reply that played (1-based sampled ordinals) under
    ``valid_action_bonus_effective``: replies whose actions all did nothing get none; the others get
    ``bonus``, with ``useful_share`` ``bonus * useful / played``, or with ``per_action``
    ``bonus * useful / max_actions`` (useful = played - lost)."""
    out = {}
    for r in replies:
        n = played.get(r, 0)
        useful = max(n - lost_by.get(r, 0), 0)
        if useful > 0:
            if useful_share:
                out[r] = bonus * min(useful, n) / n
            else:
                out[r] = bonus * min(useful, max_actions) / max(max_actions, 1) if per_action else bonus
    return out


def strip_memory_tags(text: str) -> str:
    """The text without the player's memory tags (player.memory): they are edits, not notes."""
    return _MEMORY_TAG.sub("", text or "").strip()


def memory_metrics(memory: Memory | None, before: dict[str, str]) -> dict[str, float]:
    """The segment's memory use: entries and their size at the cut, the tags that changed
    something, the reads, the tags that did nothing, and whether the entries differ from the start."""
    if memory is None:
        return {}
    ok = sum(n for k, n in memory.stats.items() if k.endswith((" ok", " entry")) and not k.startswith("read"))
    reads = memory.stats.get("read ok", 0)
    return {
        "memory_keys": float(len(memory.entries)),
        "memory_tokens": float(sum(memory_tokens(v) for v in memory.entries.values())),
        "memory_edits": float(ok),
        "memory_reads": float(reads),
        "memory_failed": float(sum(memory.stats.values()) - ok - reads),
        "memory_changed": 1.0 if memory.entries != before else 0.0,
    }


def _new_game(seed: int, max_turns: int | None) -> glyph.CraftaxGame:
    return glyph.CraftaxGame(seed, max_turns)


_BUILDS = frozenset(glyph.RECIPES) | frozenset(glyph.PLACEMENTS)
"""Crafts and placements: with env.recipes a failed one says why in the next message."""
_PLACE_STATIONS = {glyph.ACTION_NAMES.index("PLACE_TABLE"): ("table", glyph.TABLE_BLOCK),
                   glyph.ACTION_NAMES.index("PLACE_FURNACE"): ("furnace", glyph.FURNACE_BLOCK)}
_SLEEP = glyph.ACTION_NAMES.index("SLEEP")
_DO = glyph.ACTION_NAMES.index("DO")
_LOGGED_PREFIXES = ("MAKE_", "PLACE_", "ENCHANT_", "DRINK_", "READ_", "LEVEL_UP_", "CAST_")


def _logs_feedback(index: int) -> bool:
    """Actions whose effect (or failure, and why) goes on the judge's timeline."""
    name = glyph.ACTION_NAMES[index]
    return name.startswith(_LOGGED_PREFIXES) or name in ("DO", "DESCEND", "ASCEND", "SHOOT_ARROW")


def _notable_do(text: str) -> bool:
    """A DO worth a timeline line: a collection blocked for a tool, a chest, a fountain."""
    return "needs" in text or "chest" in text or "fountain" in text


def _node_of(task: vf.Task) -> dict[str, Any]:
    node = dict(task.data.info.get("node") or {})
    node.setdefault("id", f"{task.data.info.get('seed')}-root")
    node.setdefault("depth", 0)
    node.setdefault("parent", None)
    node.setdefault("state_path", None)
    node.setdefault("summary", None)
    return node


def child_task(task: vf.Task, node: dict[str, Any]) -> vf.Task:
    """The task of a segment that continues `node` (the in-env beam mints it; the tree
    sampler builds the same prompt): the root task with the record and notes after the
    base system prompt and the node in the info."""
    base = task.data.info.get("base_system_prompt") or task.data.system_prompt or ""
    info = {**task.data.info, "base_system_prompt": base, "node": node}
    if int(node.get("depth", 0)) == 0:
        return task.with_data(system_prompt=base, info=info)
    name = f"{task.data.info.get('root_name') or task.data.name}/d{node.get('depth', 0)}/{node.get('id')}"
    return task.with_data(system_prompt=continuation_prompt(base, node.get("summary")), prompt=None, info=info, name=name)


class CraftaxEnv(vf.Env[CraftaxEnvConfig]):
    # --- resources ---------------------------------------------------------------
    def _store(self) -> StateStore:
        store = self.__dict__.get("_state_store")
        if store is None:
            store = self.__dict__["_state_store"] = open_store(self.config.state_dir)
        return store

    def segmented(self) -> bool:
        return self.config.segment_turns is not None or self.config.segment_tokens is not None

    def _judge_gate(self) -> asyncio.Semaphore:
        gate = self.__dict__.get("_judge_semaphore")
        if gate is None:
            gate = self.__dict__["_judge_semaphore"] = asyncio.Semaphore(max(1, self.config.judge_concurrency))
        return gate

    def _rendezvous(self) -> GroupRendezvous:
        rv = self.__dict__.get("_judge_rendezvous")
        if rv is None:
            if not self.config.state_dir:
                raise ValueError("judge_mode = 'group' in the RL pipeline needs state_dir (the branches meet on disk)")
            rv = self.__dict__["_judge_rendezvous"] = GroupRendezvous(
                os.path.join(self.config.state_dir, "judge_groups"), self.config.judge_group_size, self.config.judge_group_timeout_s)
        return rv

    def adhering(self) -> bool:
        cfg = self.config
        return cfg.adherence_weight > 0 and (cfg.adherence_mode in ("code", "target") or cfg.judge is not None)

    def _adherence_rendezvous(self) -> GroupRendezvous:
        rv = self.__dict__.get("_adherence_rendezvous_obj")
        if rv is None:
            if not self.config.state_dir:
                raise ValueError("judge_mode = 'group' in the RL pipeline needs state_dir (the branches meet on disk)")
            rv = self.__dict__["_adherence_rendezvous_obj"] = GroupRendezvous(
                os.path.join(self.config.state_dir, "judge_groups_adherence"), self.config.judge_group_size,
                self.config.judge_group_timeout_s)
        return rv

    def trajectory_on(self) -> bool:
        return self.config.trajectory_weight > 0 and self.config.judge is not None

    def board_writes_on(self) -> bool:
        cfg = self.config
        return bool(cfg.world_brief and cfg.world_brief_mode == "board" and cfg.memory_writer == "policy" and not cfg.rule_book)

    def _trajectory_rendezvous(self) -> GroupRendezvous:
        rv = self.__dict__.get("_trajectory_rendezvous_obj")
        if rv is None:
            if not self.config.state_dir:
                raise ValueError("trajectory_weight > 0 in the RL pipeline needs state_dir (the branches meet on disk)")
            rv = self.__dict__["_trajectory_rendezvous_obj"] = GroupRendezvous(
                os.path.join(self.config.state_dir, "judge_groups_trajectory"), self.config.judge_group_size,
                self.config.judge_group_timeout_s)
        return rv

    def _reflect_rendezvous(self) -> GroupRendezvous:
        rv = self.__dict__.get("_reflect_rendezvous_obj")
        if rv is None:
            if not self.config.state_dir:
                raise ValueError("strategy_reflect needs state_dir (the branches meet on disk)")
            rv = self.__dict__["_reflect_rendezvous_obj"] = GroupRendezvous(
                os.path.join(self.config.state_dir, "reflect_groups"),
                self.config.judge_group_size,
                min(float(self.config.judge_group_timeout_s), 120.0),
                poll_s=0.25,
            )
        return rv

    def _plan_score_path(self, node_id: str | None) -> str | None:
        if not self.config.state_dir or not node_id:
            return None
        return os.path.join(self.config.state_dir, "plan_scores", f"{node_id}.json")

    @staticmethod
    def _plan_score(trace: Any) -> float | None:
        """The notes judge's plan score of a graded segment (0 when its notes were skipped)."""
        j = (trace.info.get("craftax") or {}).get("judge") or {}
        if j.get("skipped"):
            return 0.0
        return float(j["plan"]) if j.get("plan") is not None else None

    def _save_plan_score(self, trace: Any) -> None:
        """The RL pipeline: the children read their gate from `<state_dir>/plan_scores/<node>.json`
        (the tree sampler hands them only the summary)."""
        info = trace.info.get("craftax") or {}
        path, plan = self._plan_score_path(info.get("node_id")), self._plan_score(trace)
        if path is None or plan is None or not info.get("continues"):
            return

        def write():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump({"plan": plan, "failed": bool((info.get("judge") or {}).get("failed")), "at": time.time()}, f)
            os.replace(tmp, path)

        retry_io(write, what=f"writing {path}")

    def _parent_plan_score(self, node: dict[str, Any]) -> float | None:
        if node.get("plan_score") is not None:  # the in-env beam carries it on the node
            return float(node["plan_score"])
        path = self._plan_score_path(node.get("id"))
        try:
            with open(path) as f:
                return float(json.load(f)["plan"])
        except (TypeError, OSError, ValueError, KeyError):
            return None

    async def _grade_notes(self, trace: Any, *, rendezvous: bool) -> None:
        cfg = self.config
        info = trace.info.get("craftax") or {}
        if not info.get("notes"):
            skip_verdict(trace, weight=cfg.notes_weight, reason="no notes", episode_log=cfg.episode_log)
        elif cfg.code_facts and cfg.notes_judge == "code":
            apply_verdict(trace, code_only_verdict(info, "notes_judge = code"), weight=cfg.notes_weight,
                          timing={"call_s": 0.0, "wait_s": 0.0}, episode_log=cfg.episode_log, mode="code",
                          cost=usage_cost(None, cfg.judge.model))
        elif rendezvous and cfg.judge_mode == "group" and info.get("parent"):
            await judge_notes_group(self._rendezvous(), CraftaxNotesJudge(cfg.judge), CraftaxGroupNotesJudge(cfg.judge), trace,
                                    weight=cfg.notes_weight, gate=self._judge_gate(), episode_log=cfg.episode_log, price=cfg.judge_price)
        else:
            await judge_notes(CraftaxNotesJudge(cfg.judge), trace, weight=cfg.notes_weight, gate=self._judge_gate(),
                              episode_log=cfg.episode_log, price=cfg.judge_price)

    async def _grade_adherence(self, trace: Any, *, rendezvous: bool) -> None:
        """A segment with a parent PLAN (depth 2+): its adherence; none for the root's children."""
        cfg = self.config
        info = trace.info.get("craftax") or {}
        digest = info.get("adherence_digest")
        if not self.adhering() or digest is None or "adherence_judge" in info:
            return
        if not digest.get("subgoals"):
            skip_adherence(trace, weight=cfg.adherence_weight, reason="no parent plan", episode_log=cfg.episode_log)
        elif cfg.adherence_mode in ("code", "target"):
            verdict = target_adherence_verdict(info) if cfg.adherence_mode == "target" else code_adherence_verdict(info)
            apply_adherence(trace, verdict, weight=cfg.adherence_weight, timing={"call_s": 0.0},
                            episode_log=cfg.episode_log, mode=cfg.adherence_mode, gated=cfg.adherence_gated)
        elif rendezvous and cfg.judge_mode == "group" and info.get("parent"):
            await judge_adherence_group(self._adherence_rendezvous(), CraftaxAdherenceJudge(cfg.judge),
                                        CraftaxGroupAdherenceJudge(cfg.judge), trace, weight=cfg.adherence_weight,
                                        gate=self._judge_gate(), episode_log=cfg.episode_log, price=cfg.judge_price)
        else:
            await judge_adherence(CraftaxAdherenceJudge(cfg.judge), trace, weight=cfg.adherence_weight, gate=self._judge_gate(),
                                  episode_log=cfg.episode_log, price=cfg.judge_price)

    async def _grade_trajectory(self, trace: Any) -> None:
        """The RL pipeline: this branch's trajectory grades from its node's one comparative call (or, when
        trajectory grading is off in eval mode, merges policy-written board updates via group rendezvous / directly)."""
        cfg = self.config
        info = trace.info.get("craftax") or {}
        if not self.trajectory_on():
            if self.board_writes_on():
                await self._finalize_board_only(trace)
            return
        if info.get("trajectory") is None or "trajectory_judge" in info:
            return
        traj_judge = CraftaxBirdTrajectoryJudge(cfg.judge) if cfg.trajectory_bird else CraftaxTrajectoryJudge(cfg.judge)
        await judge_trajectory_group(self._trajectory_rendezvous(), traj_judge, trace,
                                     weight=cfg.trajectory_weight, gate=self._judge_gate(), episode_log=cfg.episode_log,
                                     price=cfg.judge_price, lesson=CraftaxLessonWriter(cfg.judge) if cfg.lesson else None,
                                     lesson_max_chars=cfg.lesson_max_chars, condition_weight=cfg.trajectory_condition,
                                     search_weight=cfg.judge_search_weight, choice_weight=cfg.trajectory_choice_weight,
                                     grade_weights=cfg.trajectory_grade_weights, waste_cap=cfg.trajectory_waste_cap,
                                     writer=(CraftaxMemoryWriter(cfg.judge) if (cfg.rule_book or cfg.world_brief)
                                             and cfg.memory_writer == "judge" else None),
                                     write_wanted=self._write_wanted, writes=self._judge_writes,
                                     writer_words=cfg.world_brief_words, writer_effort=cfg.judge_write_effort or None,
                                     written=self._check_writes if cfg.memory_writer == "policy" else None,
                                     notes_weight=cfg.notes_weight if cfg.trajectory_notes_grade else 0.0,
                                     mem_use_weight=cfg.trajectory_mem_use_weight if cfg.trajectory_bird_mem_use else 0.0,
                                     repeats=cfg.trajectory_repeats)
        self._pay_write(trace)

    async def _finalize_board_only(self, trace: Any) -> None:
        """No-trajectory-judge mode (eval): merge policy-written board updates via sibling rendezvous (or directly for
        single-branch rollouts), using either `check_board` (`world_board_judge=True`) or code-only checks
        (`world_board_judge=False`)."""
        cfg = self.config
        info = trace.info.get("craftax") or {}
        if not self.board_writes_on() or info.get("trajectory") is None or "write_score" in info:
            return
        key = str(info.get("group_key") or "")
        member = str(info.get("node_id") or "")
        gate = self._judge_gate() if cfg.world_board_judge and cfg.judge is not None else None

        async def _call(infos: list[dict[str, Any]]):
            t0 = time.monotonic()
            costs: list = []
            verdicts = await self._check_writes(infos, gate=gate, price=cfg.judge_price, costs=costs)
            dt = time.monotonic() - t0
            if verdicts is None:
                verdicts = [{"mode": "board", "slots": {}, "score": 0.0} for _ in infos]
            return verdicts, dt, None, (costs[0] if costs else None)

        verdict = None
        if key and member and cfg.state_dir and cfg.tree_depth == 0 and cfg.judge_group_size > 1:
            verdict, _ = await self._trajectory_rendezvous().meet(key, member, info, _call)
        if verdict is None:
            verdicts, _, _, _ = await _call([info])
            verdict = verdicts[0]
        info.setdefault("trajectory_judge", {})["written"] = verdict
        self._pay_write(trace)
        if cfg.episode_log:
            with open(cfg.episode_log, "a") as f:
                f.write(json.dumps({
                    "kind": "board_write", "at": time.time(), "node_id": member, "group_key": key,
                    "seed": info.get("seed"), "world_board_judge": cfg.world_board_judge,
                    "written": verdict, "write_score": info.get("write_score"),
                }) + "\n")

    def _pay_write(self, trace: Any) -> None:
        """memory_writer = "policy": the ``write`` term of a branch whose memory reply the group call scored, sent to
        that reply's tokens only (no term when the reply was not asked or the call gave no verdict)."""
        cfg = self.config
        info = trace.info.get("craftax") or {}
        wrote, verdict = info.get("write"), (info.get("trajectory_judge") or {}).get("written")
        if cfg.memory_writer != "policy" or not wrote or "write_score" in info:
            return
        if wrote.get("mode") == "strategy_reflect":
            if not verdict:
                verdict = {"mode": "strategy_reflect", "score": 0.0, "pass": False, "entered": False, "unjudged": True}
            score = float(verdict.get("score") or 0.0)
            info["write_score"] = score
            info["written"] = verdict
            trace.record_reward("write", score, cfg.write_weight)
            if wrote.get("nodes"):
                request_term_routing(trace, {"write": list(wrote["nodes"])})
            acc = verdict.get("accuracy")
            trace.record_metrics({
                "write_score": score,
                "write_reflect_pass": float(bool(verdict.get("pass"))),
                "write_reflect_entered": float(bool(verdict.get("entered"))),
                "write_reflect_none": float(bool(verdict.get("is_none"))),
                "write_reflect_parse_fail": float(verdict.get("cap") == "parse_fail"),
                "write_reflect_acc0": float(acc == 0),
                "write_reflect_acc1": float(acc == 1),
                "write_reflect_acc2": float(acc == 2),
                "strategy_rules_count": float(verdict.get("strategy_rules_count") or 0),
            })
            trace.info["craftax"] = info
            return
        if wrote.get("mode") == "board":
            if not verdict:  # no group verdict (lone branch / failed call): score only unreadable or local checks
                b_info = wrote.get("board") or {}
                if b_info.get("state") == "unreadable":
                    verdict = {"mode": "board", "board": dict(b_info), "score": -float(cfg.write_penalty), "unjudged": True}
                else:
                    verdict = {"mode": "board", "slots": {k: dict(v) for k, v in (wrote.get("slots") or {}).items()},
                               "score": 0.0, "unjudged": True}
            score = float(verdict["score"])
            info["write_score"] = score
            info["written"] = verdict
            trace.record_reward("write", score, cfg.write_weight)
            if wrote.get("nodes"):
                request_term_routing(trace, {"write": list(wrote["nodes"])})
            slots = verdict.get("slots") or {}
            unreadable = (verdict.get("board") or {}).get("state") == "unreadable"
            all_keep = (not unreadable) and all((slots.get(k) or {}).get("state") in ("keep", "none")
                                                for k in ("milestone", "landmark", "lesson"))
            trace.record_metrics({
                "write_score": score,
                "write_board_unreadable": float(unreadable),
                "write_board_keep": float(all_keep),
                "write_board_plus": float(score > 0),
                "write_board_minus": float(score < 0),
                **{f"write_board_{k}_entered": float(bool((slots.get(k) or {}).get("entered")))
                   for k in ("milestone", "landmark", "lesson")},
                **{f"write_board_{k}_plus": float(float((slots.get(k) or {}).get("score") or 0) > 0)
                   for k in ("milestone", "landmark", "lesson")},
                **{f"write_board_{k}_minus": float(float((slots.get(k) or {}).get("score") or 0) < 0)
                   for k in ("milestone", "landmark", "lesson")},
            })
            trace.info["craftax"] = info
            return
        if not verdict:  # no group verdict (a lone branch, a failed call): what this branch's own checks said
            verdict = {k: {x: v for x, v in wrote[k].items() if x != "rule"} for k in ("rule", "brief") if wrote.get(k)}
            verdict["score"] = float(sum(p if p >= 0 else p * cfg.write_penalty for p in (int(v.get("score") or 0) for v in verdict.values())))
            verdict["unjudged"] = True
        info["write_score"] = float(verdict["score"])
        info["written"] = verdict
        trace.record_reward("write", float(verdict["score"]), cfg.write_weight)
        if wrote.get("nodes"):
            request_term_routing(trace, {"write": list(wrote["nodes"])})
        parts = {k: (verdict.get(k) or {}) for k in ("rule", "brief")}
        trace.record_metrics({"write_score": float(verdict["score"]),
                              **{f"write_{k}_{name}": float(parts[k].get("score") == v)
                                 for k in parts for name, v in (("plus", 1), ("minus", -1))},
                              "write_rule_none": float(parts["rule"].get("state") == "none"),
                              "write_brief_keep": float(parts["brief"].get("state") == "keep")})
        trace.info["craftax"] = info


    def _board_judge_config(self):
        """The judge config of the board check: `judge` without the backends in `world_board_judge_skip`."""
        config = self.config.judge
        skip = {b.strip() for b in self.config.world_board_judge_skip.split(",") if b.strip()}
        if not skip or config is None:
            return config
        tiers = [(getattr(config, "backend", "openai"), config.model),
                 (getattr(config, "fallback_backend", None), getattr(config, "fallback_model", None)),
                 (getattr(config, "fallback2_backend", None), getattr(config, "fallback2_model", None))]
        kept = [(b, m) for b, m in tiers if b and b not in skip]
        if not kept:
            raise ValueError(f"world_board_judge_skip = {self.config.world_board_judge_skip!r} leaves the board check no judge")
        kept += [(None, None)] * (3 - len(kept))
        return config.model_copy(update={
            "backend": kept[0][0], "model": kept[0][1] or config.model,
            "fallback_backend": kept[1][0], "fallback_model": kept[1][1],
            "fallback2_backend": kept[2][0], "fallback2_model": kept[2][1],
        })

    async def _check_board_writes(
        self,
        infos: list[dict[str, Any]],
        writes: list[dict[str, Any]],
        *,
        gate: Any,
        price: Any,
        costs: list | None,
    ) -> list[dict[str, Any]]:
        """memory_writer = "policy", world_brief_mode = "board": score each branch's MILESTONE/LANDMARK/LESSON
        deltas by code + one judge call, filter by `world_board_min_score`, and merge accepted items into the world
        board under lock."""
        from craftax_env.adherence import FLOOR_ENTRY
        from craftax_env.trajectory import check_board

        cfg, shared = self.config, infos[0]["trajectory"]
        judge = CraftaxMemoryWriter(self._board_judge_config()) if (cfg.world_board_judge and cfg.judge is not None) else None
        node = str(infos[0].get("node_id"))
        effort = cfg.judge_write_effort or None
        seed = int(shared["seed"])
        briefs_file = brief.open_briefs(cfg.state_dir, seed)
        live_doc = await asyncio.to_thread(briefs_file.read)
        cur_board = brief.board_of(live_doc)
        cur_text = brief.render_board(cur_board)
        names = glyph.achievement_names()
        floor_entries = tuple(a for a in FLOOR_ENTRY if a)
        limits = brief.BoardLimits(max_landmarks=cfg.world_board_max_landmarks, max_lessons=cfg.world_board_max_lessons)

        seen = "\n".join([
            shared["places"], shared["brief"]["text"], cur_text, str(infos[0].get("record_before") or ""),
            *(f"{i['trajectory']['turn_log']}\n{i['trajectory']['record_end']}" for i in infos),
            *(str(w.get("places") or "") for w in writes),
        ])
        furthest = max(writes, key=lambda w: (int(w.get("floor") or 0), len(w.get("achievements") or [])))
        reached = set(furthest.get("achievements") or [])
        sample_examples = (
            (BOARD_EXAMPLE_LESSON_F0, BOARD_EXAMPLE_LESSON_BELOW) if cfg.world_board_code_ml
            else (BOARD_EXAMPLE_F0, BOARD_EXAMPLE_BELOW)
        )
        sample_places = set().union(*(set(brief._PLACE.findall(ex)) for ex in sample_examples))
        sample_ms = tuple(
            v for ex in sample_examples
            if (v := brief._line(ex, "MILESTONE").strip()) and v.lower() not in ("keep", "none")
        )
        sample_ls = tuple(
            v for ex in sample_examples
            if (v := brief._line(ex, "LESSON").strip()) and v.lower() not in ("keep", "none")
        )
        code_obs_list = [o for i in infos if isinstance((o := i.get("code_board_obs")), dict)] if cfg.world_board_code_ml else []
        seen_places = set(brief._PLACE.findall(seen))
        played = max(int(i.get("turns_lost_of") or 0) for i in infos) or 10 ** 6
        game_text = "\n".join([
            shared["places"],
            *(str(i["trajectory"].get(k) or "") for i in infos for k in ("depth", "depth_end", "table", "around_end", "way_down")),
        ])

        out: list[dict[str, Any]] = []
        ask_items: list[tuple[str, int, str, str]] = []
        counts = {"milestone": 0, "landmark": 0, "lesson": 0}
        prefix = {"milestone": "M", "landmark": "L", "lesson": "S"}
        active_kinds = ("lesson",) if cfg.world_board_code_ml else ("milestone", "landmark", "lesson")
        for b, w in enumerate(writes):
            if not w or w.get("mode") != "board":
                out.append({"mode": "board", "slots": {}, "score": 0.0})
                continue
            b_info = w.get("board") or {}
            if b_info.get("state") == "unreadable":
                out.append({"mode": "board", "board": dict(b_info), "slots": {}, "score": -float(cfg.write_penalty)})
                continue
            slots_in = w.get("slots") or {}
            slots_out: dict[str, dict[str, Any]] = {}
            branch_floor = int(w.get("floor") or 0)
            for kind in ("milestone", "landmark", "lesson"):
                if kind not in active_kinds:
                    slots_out[kind] = {"state": "keep" if kind == "milestone" else "none", "score": 0}
                    continue
                r = slots_in.get(kind) or {"state": "keep" if kind == "milestone" else "none", "score": 0}
                res = {k: r.get(k) for k in ("state", "score", "why", "text") if r.get(k) is not None}
                if r.get("state") == "candidate":
                    txt = str(r.get("text") or "")
                    if kind == "milestone":
                        clean, rej_score, why = brief.check_board_milestone(
                            txt, cur_board["milestone"], seen, reached, floor_entries, game_text, names,
                            sample_places, seen_places, limits, sample_ms)
                    elif kind == "landmark":
                        clean, rej_score, why = brief.check_board_landmark(
                            txt, cur_board["landmarks"], seen, game_text, branch_floor,
                            sample_places, seen_places, limits)
                    else:
                        clean, rej_score, why = brief.check_board_lesson(
                            txt, cur_board["lessons"], seen, game_text, played,
                            sample_places, seen_places, limits, sample_ls)
                    if clean is None:
                        slot_sc = -float(cfg.write_penalty) if rej_score < 0 else -float(cfg.write_repeat_penalty)
                        res.update(state="refused", score=slot_sc, why=why)
                    else:
                        counts[kind] += 1
                        iid = f"{prefix[kind]}{counts[kind]}"
                        res.update(text=clean, id=iid)
                        ask_items.append((iid, b, kind, clean))
                slots_out[kind] = res
            out.append({"mode": "board", "slots": slots_out, "score": 0.0})

        win_ms: str | None = None
        win_lms: list[str] = []
        win_lss: list[str] = []
        if ask_items:
            if not cfg.world_board_judge:
                win_ms_id: str | None = None
                entered_ids: set[str] = set()
                for iid, _, kind, clean in ask_items:
                    if kind == "milestone" and win_ms is None:
                        win_ms, win_ms_id = clean, iid
                lm_cands = sorted(
                    ((not brief._is_pinned_landmark(clean), -brief._landmark_floor(clean), idx, iid, clean)
                     for idx, (iid, _, kind, clean) in enumerate(ask_items) if kind == "landmark"),
                )
                for _, _, _, iid, clean in lm_cands:
                    if len(win_lms) >= 2:
                        break
                    if brief._landmark_dup(clean, win_lms):
                        continue
                    if brief._over_floor_cap(clean, win_lms):
                        continue
                    win_lms.append(clean)
                    entered_ids.add(iid)
                ls_cands = sorted(
                    ((idx, iid, clean)
                     for idx, (iid, _, kind, clean) in enumerate(ask_items) if kind == "lesson"),
                )
                for _, iid, clean in ls_cands:
                    if len(win_lss) >= 2:
                        break
                    if not brief._lesson_dup(clean, win_lss, share=0.45):
                        win_lss.append(clean)
                        entered_ids.add(iid)
                for iid, b, kind, _ in ask_items:
                    entered = (iid == win_ms_id) if kind == "milestone" else (iid in entered_ids)
                    out[b]["slots"][kind].update(
                        state="code_admitted", score=0.5, entered=entered, passes=True,
                        why="admitted by deterministic code checks (world_board_judge=false)",
                    )
            else:
                checked = await check_board(judge, infos, ask_items, cur_text, min_score=cfg.world_board_min_score,
                                            gate=gate, price=price, costs=costs, effort=effort)
                if checked is None:
                    for iid, b, kind, _ in ask_items:
                        out[b]["slots"][kind].update(state="unjudged", score=0.0, why="the judge's check failed")
                else:
                    by_id, best_ms_id = checked
                    # Select highest-quality distinct landmarks/lessons to persist (at most 2 per kind per group call so
                    # one step of similar sibling branches cannot flood all 6 slots at once). All passing siblings still
                    # receive their full order-invariant reward below.
                    lm_cands = sorted(
                        ((by_id[iid]["quality"], iid, clean) for iid, _, kind, clean in ask_items
                         if kind == "landmark" and by_id[iid]["passes"] and by_id[iid]["duplicate_of"] is None),
                        key=lambda x: -x[0],
                    )
                    entered_ids = set()
                    for _, iid, clean in lm_cands:
                        if len(win_lms) >= 2:
                            break
                        if not brief._landmark_dup(clean, win_lms) and not brief._over_floor_cap(clean, win_lms):
                            win_lms.append(clean)
                            entered_ids.add(iid)
                    ls_cands = sorted(
                        ((by_id[iid]["quality"], iid, clean) for iid, _, kind, clean in ask_items
                         if kind == "lesson" and by_id[iid]["passes"] and by_id[iid]["duplicate_of"] is None),
                        key=lambda x: -x[0],
                    )
                    for _, iid, clean in ls_cands:
                        if len(win_lss) >= 2:
                            break
                        if not brief._lesson_dup(clean, win_lss, share=0.45):
                            win_lss.append(clean)
                            entered_ids.add(iid)
                    for iid, b, kind, clean in ask_items:
                        v = by_id[iid]
                        res = out[b]["slots"][kind]
                        if v["passes"]:
                            slot_score = 1.0 if v["quality"] >= 3 else 0.5
                            if kind == "milestone" and iid == best_ms_id:
                                win_ms = clean
                                entered = True
                            else:
                                entered = iid in entered_ids
                            res.update(state="judged", score=slot_score, entered=entered, **v)
                        elif v["contradicted"] or v["quality"] == 0:
                            res.update(state="judged", score=-float(cfg.write_penalty), entered=False, **v)
                        else:
                            res.update(state="judged", score=-float(cfg.write_repeat_penalty), entered=False, **v)

        if cfg.world_board_code_ml:
            if code_obs_list or win_lss:
                await asyncio.to_thread(
                    brief.apply_code_board_updates, briefs_file,
                    obs_list=code_obs_list, lessons=win_lss, limits=limits, node=node,
                )
        elif win_ms or win_lms or win_lss:
            await asyncio.to_thread(
                brief.apply_board_updates, briefs_file,
                milestone=win_ms, landmarks=win_lms, lessons=win_lss,
                reached=reached, names=names, limits=limits, node=node,
            )

        for row in out:
            if (row.get("board") or {}).get("state") == "unreadable":
                continue
            vals = [float((row["slots"].get(k) or {}).get("score") or 0.0) for k in ("milestone", "landmark", "lesson")]
            raw_sum = sum(vals)
            row["score"] = float(max(-2.0 * cfg.write_penalty, min(1.0, raw_sum)))
        return out

    async def _check_strategy_writes(
        self,
        infos: list[dict[str, Any]],
        writes: list[dict[str, Any]],
        *,
        gate: Any,
        price: Any,
        costs: list | None,
    ) -> list[dict[str, Any]]:
        """strategy_reflect: update code MILESTONE/LANDMARKS (if world_board_code_ml), grade all K sibling
        Strategy Guide reflection candidates in ONE BIRD Reflection Judge call (or deterministic code check when
        world_board_judge=False), and commit ONLY the single highest-scoring accuracy==2 winner."""
        from craftax_env.trajectory import CF_GUIDE

        cfg, shared = self.config, infos[0]["trajectory"]
        seed = int(shared["seed"])
        node = str(infos[0].get("node_id") or "")

        # 1. Maintain deterministic code MILESTONE + LANDMARKS in world_brief/<seed>.json
        if cfg.world_board_code_ml:
            code_obs_list = [o for i in infos if isinstance((o := i.get("code_board_obs")), dict)]
            if code_obs_list:
                briefs_file = brief.open_briefs(cfg.state_dir, seed)
                limits_b = brief.BoardLimits(max_landmarks=cfg.world_board_max_landmarks, max_lessons=cfg.world_board_max_lessons)
                await asyncio.to_thread(
                    brief.apply_code_board_updates, briefs_file, obs_list=code_obs_list, lessons=[], limits=limits_b, node=node,
                )

        # 2. Collect Strategy Guide reflection candidates
        store = strategy.open_strategy(cfg.state_dir, seed, scope=cfg.strategy_scope)
        live_doc = await asyncio.to_thread(store.read)
        cur_strategy = strategy.strategy_of(live_doc)
        total_rules = sum(len(v) for v in cur_strategy.values())

        cand_indices = [i for i, w in enumerate(writes) if w and w.get("mode") == "strategy_reflect"]
        out: list[dict[str, Any]] = [
            {"mode": "strategy_reflect", "score": 0.0, "pass": False, "entered": False, "strategy_rules_count": total_rules}
            for _ in infos
        ]
        if not cand_indices:
            return out

        candidates = [{"raw": str(writes[i].get("raw") or ""), "parsed": writes[i].get("parsed") or {"ok": False, "why": "missing"}} for i in cand_indices]
        digest = next((str(writes[i].get("digest") or "") for i in cand_indices if writes[i].get("digest")), "")
        if not digest:
            items = [
                strategy.branch_digest_item(
                    node_id=str(inf.get("node_id") or idx),
                    start_floor=int(inf.get("start_floor") or 0),
                    end_floor=int(inf.get("floor") or 0),
                    max_floor=int(inf.get("max_floor") or 0),
                    achievements_before=inf.get("achievements_before") or [],
                    achievements_after=inf.get("achievements") or [],
                    kills=int((inf.get("depth_parts") or {}).get("kills") or 0),
                    died=bool(inf.get("deaths")),
                    turns_lost_total=int(inf.get("turns_lost_total") or 0),
                    turns_lost=inf.get("turns_lost") or {},
                    events=inf.get("events") or [],
                    record_before=str(inf.get("record_before") or ""),
                    record_end=str(inf.get("record") or ""),
                )
                for idx, inf in enumerate(infos)
            ]
            digest = strategy.build_contrastive_digest(items)

        judge = CraftaxMemoryWriter(self._board_judge_config()) if (cfg.world_board_judge and cfg.judge is not None) else None
        effort = cfg.judge_write_effort or None
        floor_r = next((w.get("floor") for w in writes if isinstance(w, dict) and w.get("floor") is not None), None)
        if floor_r is None and infos and infos[0].get("start_floor") is not None:
            floor_r = int(infos[0]["start_floor"])

        scored: list[dict[str, Any]] | None = None
        winner_local: int | None = None
        if judge is not None:
            graded = await strategy.grade_strategy_candidates(
                judge,
                guide=CF_GUIDE,
                current_strategy=cur_strategy,
                digest=digest,
                candidates=candidates,
                gate=gate,
                price=price,
                costs=costs,
                effort=effort,
                commit_threshold=cfg.strategy_commit_threshold,
                floor=floor_r,
            )
            if graded is not None:
                scored, winner_local = graded
        else:
            scored = []
            for idx_c, c in enumerate(candidates):
                ok_c, sc_c, why_c = strategy.code_only_strategy_check(c["parsed"], cur_strategy, floor=floor_r)
                p = c["parsed"]
                scored.append({
                    "id": f"C{idx_c + 1}",
                    "score": sc_c,
                    "pass": ok_c,
                    "is_none": bool(p.get("is_none")),
                    "accuracy": 2 if ok_c else 0,
                    "cap": "" if ok_c else why_c,
                    "why": why_c,
                    "category": p.get("category") or "",
                    "tip": p.get("tip") or "",
                })
                if ok_c and winner_local is None:
                    winner_local = idx_c

        if scored is None:
            for i in cand_indices:
                out[i].update(unjudged=True, cap="judge_failed")
            return out

        committed = False
        if winner_local is not None:
            w_row = scored[winner_local]
            committed, updated_board = await asyncio.to_thread(
                strategy.apply_strategy_tip,
                store,
                category=str(w_row.get("category") or ""),
                tip=str(w_row.get("tip") or ""),
                node=node,
                floor=floor_r,
            )
            total_rules = sum(len(v) for v in updated_board.values())

        for local_i, b_idx in enumerate(cand_indices):
            s = scored[local_i]
            out[b_idx] = {
                "mode": "strategy_reflect",
                **s,
                "entered": bool(committed and local_i == winner_local),
                "strategy_rules_count": total_rules,
            }
        return out

    async def _check_writes(self, infos: list[dict[str, Any]], *, gate: Any, price: Any, costs: list | None
                            ) -> list[dict[str, Any]] | None:
        """memory_writer = "policy": the leader of a sibling-group call scores what each branch wrote. Per branch
        {"rule": {...}, "brief": {...}, "score": the two scores added}; None when no branch was asked."""
        from craftax_env.adherence import FLOOR_ENTRY
        from craftax_env.trajectory import check_rules, pick_brief

        cfg, shared = self.config, infos[0]["trajectory"]
        writes = [i.get("write") or {} for i in infos]
        if not any(writes) and not (cfg.world_board_code_ml and any(i.get("code_board_obs") for i in infos)):
            return None
        if cfg.strategy_reflect and cfg.world_brief and cfg.world_brief_mode == "board" and not cfg.rule_book:
            return await self._check_strategy_writes(infos, writes, gate=gate, price=price, costs=costs)
        if cfg.world_brief and cfg.world_brief_mode == "board" and "brief" in shared and not cfg.rule_book:
            return await self._check_board_writes(infos, writes, gate=gate, price=price, costs=costs)
        judge, limits, node = CraftaxMemoryWriter(cfg.judge), rulebook.Limits(), str(infos[0].get("node_id"))
        out: list[dict[str, Any]] = [{} for _ in infos]
        effort = cfg.judge_write_effort or None

        # the rules: what the game can tell first, then the judge on what is left
        if cfg.rule_book:
            book = await asyncio.to_thread(self._rule_book().read)
            recent = rulebook.JsonFile(os.path.join(cfg.state_dir, "rule_book", "recent_facts.json"), lambda: {"segments": []})
            own = [w["facts"] for w in writes if w.get("facts")]
            segments = own + (await asyncio.to_thread(recent.read))["segments"]
            ask: list[tuple[int, dict[str, Any]]] = []
            for b, w in enumerate(writes):
                r = w.get("rule")
                if not r:
                    continue
                res = {k: r.get(k) for k in ("state", "score", "why", "line", "rule") if r.get(k) is not None}
                if r["state"] == "candidate":
                    old = rulebook.known_as(book, r["rule"], loose=True)
                    test = rulebook.backtest(r["rule"], segments)
                    ok, why = rulebook.needed(test, limits)
                    res["test"] = test
                    if old is not None:
                        res.update(state="refused", why=f"the book has it as {old['id']} ({old['status']})")
                    elif not ok:
                        res.update(state="refused", why=why)
                    else:
                        ask.append((b, r["rule"]))
                out[b]["rule"] = res
            if own:  # the recent play a later rule is tested on: the last 48 segments
                await asyncio.to_thread(recent.update, lambda doc: (doc.update(segments=(own + doc["segments"])[:48]), []))
            if ask:
                said = await check_rules(judge, infos, ask, gate=gate, price=price, costs=costs,
                                         calls=cfg.write_judge_calls, effort=effort)
                entered: list[tuple[dict[str, Any], str]] = []  # this call's own entries: a sibling's same rule keeps its +1
                for n, (b, rule) in enumerate(ask):
                    res = out[b]["rule"]
                    if said is None:
                        res.update(state="unjudged", why="the judge's check failed")
                        continue
                    res.update(state="judged", score=said[n]["score"], calls=said[n]["calls"])
                    if said[n]["score"] == 1:
                        twin = next((rid for other, rid in entered if rulebook.same_rule(other, rule)), None)
                        if twin is None:
                            def enter(doc: dict[str, Any], rule: dict[str, Any] = rule) -> tuple[tuple[str | None, str], list[dict[str, Any]]]:
                                got = rulebook.propose(doc, rule, limits, {"seed": shared.get("seed"), "node": node, "by": "policy"},
                                                       loose=True, displace=True)
                                return got, [{"rule": got[0], "entered": rule, "by": "policy"}] if got[0] else []
                            rid, why = await asyncio.to_thread(self._rule_book().update, enter)
                            if rid is None:  # entered by another group meanwhile: only what enters is paid
                                res.update(score=0, state="refused", why=why)
                            else:
                                entered.append((rule, rid))
                                res["id"] = rid
                        else:
                            res["id"] = twin

        # the brief: the game's checks, then the judge's pick among what is left
        if cfg.world_brief and "brief" in shared:
            names = glyph.achievement_names()
            current = shared["brief"]["text"]
            seen = "\n".join([shared["places"], current, str(infos[0].get("record_before") or ""),
                              *(f"{i['trajectory']['turn_log']}\n{i['trajectory']['record_end']}" for i in infos),
                              *(str(w.get("places") or "") for w in writes)])  # and what each branch had seen by its end
            furthest = max(writes, key=lambda w: (int(w.get("floor") or 0), len(w.get("achievements") or [])))
            reached = set(furthest.get("achievements") or [])
            sample_places, seen_places = set(brief._PLACE.findall(WRITE_EXAMPLE_BRIEF)), set(brief._PLACE.findall(seen))
            # game turns, not replies: a reply plays up to max_actions_per_turn of them (40 replies were 134 turns live)
            played = max(int(i.get("turns_lost_of") or 0) for i in infos) or 10 ** 6  # not counted (no code_facts): no check
            game_text = "\n".join([shared["places"], *(str(i["trajectory"].get(k) or "") for i in infos
                                                                for k in ("depth", "depth_end", "table", "around_end", "way_down"))])
            ask_b: list[tuple[int, str]] = []
            for b, w in enumerate(writes):
                r = w.get("brief")
                if not r:
                    continue
                res = {k: r.get(k) for k in ("state", "score", "why", "text") if r.get(k) is not None}
                copied = [p for p in brief._PLACE.findall(str(r.get("text") or "")) if p in sample_places and p not in seen_places]
                if r["state"] == "candidate" and copied:  # like a rule that is the request's example: no claim of its own
                    res.update(state="refused", why="the place of the request's example")
                elif r["state"] == "candidate":
                    text, why = brief.check_brief(r["text"], seen, cfg.world_brief_words, names=names, reach=brief.VIEW_REACH)
                    if text is None:  # unreadable, or a place far from all the branches saw: counted against it; too long: nothing
                        res.update(state="refused", why=why, score=0 if why.startswith("over ") else -1)
                    else:
                        ok, why = brief.milestone_open(brief.goal_of(text, names), reached, tuple(a for a in FLOOR_ENTRY if a))
                        if not ok:
                            res.update(state="refused", why=why)
                        elif not brief.says_enough(text, brief.goal_of(text, names) or "", names):
                            res.update(state="refused", why="says nothing beyond its milestone")
                        elif wrong := brief.ladders_wrong(text, game_text):
                            res.update(state="refused", score=-1, why=f"says a ladder at {', '.join(wrong[:2])}: the game has none there")
                        elif not brief.names_place(text):
                            res.update(state="refused", why="names no place of this world")
                        elif brief.turns_claimed(text) > played:
                            res.update(state="refused", why=f"says {brief.turns_claimed(text)} turns: the segment had {played}")
                        elif current and not brief.news(text, current, reached, game_text, names)[0]:
                            res.update(state="refused", why=brief.news(text, current, reached, game_text, names)[1])
                        elif current and (brief.same_brief(text, current) or not brief.says_more(text, current, names)):
                            res.update(state="refused", why="the brief it read, in other words")
                        else:
                            res["text"] = text
                            ask_b.append((b, text))
                out[b]["brief"] = res
            if ask_b:
                said = await pick_brief(judge, infos, ask_b, current, gate=gate, price=price, costs=costs, effort=effort)
                for n, (b, text) in enumerate(ask_b):
                    res = out[b]["brief"]
                    if said is None:
                        res.update(state="unjudged", why="the judge's check failed")
                        continue
                    res.update(state="judged", **said[n])
                    if said[n]["score"] == 1:
                        done = await asyncio.to_thread(brief.write, brief.open_briefs(cfg.state_dir, int(shared["seed"])), text,
                                                       int(shared["brief"]["version"]), node)
                        if not done:  # another saved game of this world wrote one meanwhile
                            res.update(score=0, state="refused", why="a newer brief was written meanwhile")
        for res in out:
            parts = [int((res.get(k) or {}).get("score") or 0) for k in ("rule", "brief")]
            res["score"] = float(sum(p if p >= 0 else p * cfg.write_penalty for p in parts))
        return out

    def _rule_book(self) -> rulebook.JsonFile:
        book = self.__dict__.get("_rule_book_obj")
        if book is None:
            book = self.__dict__["_rule_book_obj"] = rulebook.open_book(self.config.state_dir)
        return book

    def _write_wanted(self, infos: list[dict[str, Any]]) -> bool:
        """Whether this graded group gets the memory writer's call: always while its world has no brief, else
        `judge_write_share` of the groups (drawn from the node id: every branch of the group agrees)."""
        cfg, shared = self.config, infos[0]["trajectory"]
        if cfg.world_brief and "brief" in shared and not shared["brief"]["text"]:
            return True
        return random.Random(f"write:{infos[0].get('node_id')}").random() < cfg.judge_write_share

    def _judge_writes(self, infos: list[dict[str, Any]], proposed: dict[str, Any]) -> dict[str, Any]:
        """What the leader of a sibling-group call does with the writer's rule and brief: check, then store. Returns
        what happened to each (the verdict's ``writes``); a refusal carries its reason."""
        cfg, out = self.config, {}
        shared = infos[0]["trajectory"]
        node = str(infos[0].get("node_id"))
        if cfg.rule_book and proposed.get("rule") is not None:
            limits = rulebook.Limits()
            rule, why = rulebook.check_rule(proposed["rule"], limits)
            rid = None
            if rule is not None:
                def enter(doc: dict[str, Any]) -> tuple[tuple[str | None, str], list[dict[str, Any]]]:
                    got = rulebook.propose(doc, rule, limits, {"seed": shared.get("seed"), "node": node})
                    return got, [{"rule": got[0], "entered": rule}] if got[0] else []
                rid, why = self._rule_book().update(enter)
            out["rule"] = {"id": rid, "refused": why, "proposed": proposed["rule"]}
        if cfg.world_brief and proposed.get("brief") is not None and "brief" in shared:
            seen = "\n".join([shared["places"], shared["brief"]["text"], str(infos[0].get("record_before") or ""),
                              *(f"{i['trajectory']['turn_log']}\n{i['trajectory']['record_end']}" for i in infos)])
            text, why = brief.check_brief(proposed["brief"], seen, cfg.world_brief_words,
                                          names=glyph.achievement_names() if cfg.plan_brief else None)
            written = text is not None and brief.write(brief.open_briefs(cfg.state_dir, int(shared["seed"])), text,
                                                       int(shared["brief"]["version"]), node)
            out["brief"] = {"written": bool(written), "refused": why or ("" if written else "a newer brief was written meanwhile"),
                            "proposed": proposed["brief"]}
        return out

    def _judged(self, result: dict[str, Any]) -> None:
        trace = result["trace"]
        result["reward"], result["plan_score"] = float(trace.reward), self._plan_score(trace)
        result["beam_score"] = self._beam_score(result)

    def _beam_score(self, result: dict[str, Any]) -> float:
        """What the in-env beam ranks by: the segment's reward (every term) plus, with
        `beam_cumulative`, the achievement score the lineage had before this segment."""
        before = float(result.get("achievement_score_before") or 0.0) if self.config.beam_cumulative else 0.0
        return float(result["trace"].reward) + before

    def _group_meets(self) -> bool:
        """The RL pipeline's group judges meet on disk (a branch of a node waits for its siblings)."""
        cfg = self.config
        return bool(cfg.state_dir) and cfg.tree_depth == 0 and cfg.judge is not None and cfg.judge_mode == "group"

    def _mark_gone(self, task, member: str) -> None:
        """A branch that brings no judge inputs (it failed, or its episode was cancelled): tell the
        node's other branches so they are judged without it instead of waiting out the timeout."""
        cfg = self.config
        key = group_key((task.data.info or {}).get("node") or {})
        if not key:
            return
        try:
            if self._group_meets():
                if not cfg.trajectory_notes_grade:
                    self._rendezvous().mark_gone(key, member)
                if self.adhering() and cfg.adherence_mode == "judge":
                    self._adherence_rendezvous().mark_gone(key, member)
            if (self.trajectory_on() or self.board_writes_on()) and cfg.state_dir and cfg.tree_depth == 0:
                self._trajectory_rendezvous().mark_gone(key, member)
            if cfg.strategy_reflect and cfg.state_dir and cfg.tree_depth == 0:
                self._reflect_rendezvous().mark_gone(key, member)
        except OSError as exc:
            logger.warning("could not mark branch %s of node %s gone: %s", member, key, exc)

    async def finalize(self, task, episode) -> None:
        """The RL pipeline's judges: grade each segment the run left ungraded (notes, and
        adherence when on) and leave its plan score for its children. The in-env beam grades
        its branches as they close, so this is a no-op there."""
        cfg = self.config
        if cfg.judge is None and not self.adhering() and not self.board_writes_on():
            return
        for trace in episode.traces:
            info = trace.info.get("craftax") or {}
            if not info or not getattr(trace, "ok", True) or "node_id" not in info:
                self._mark_gone(task, str(info.get("node_id") or getattr(trace, "id", None) or uuid.uuid4().hex))
                continue
            jobs = [self._grade_adherence(trace, rendezvous=True), self._grade_trajectory(trace)]
            if cfg.judge is not None and "judge" not in info and not cfg.trajectory_notes_grade:
                jobs.append(self._grade_notes(trace, rendezvous=True))
            await asyncio.gather(*jobs)
            self._save_plan_score(trace)

    async def _judge_branch(self, result: dict[str, Any]) -> None:
        """The beam's single mode: grade one finished branch (notes, and adherence when on)
        and refresh its reward and plan score."""
        if (self.config.judge is None and not self.adhering()) or result.get("trace") is None:
            return
        trace = result["trace"]
        jobs = [self._grade_adherence(trace, rendezvous=False)]
        if self.config.judge is not None and not self.config.trajectory_notes_grade:
            jobs.append(self._grade_notes(trace, rendezvous=False))
        await asyncio.gather(*jobs)
        self._judged(result)

    async def _judge_group(self, results: list[dict[str, Any]]) -> None:
        """The beam's group mode: the branches of one node in one comparative call per
        judge; a branch a call does not cover is graded alone."""
        if self.config.judge is None and not self.adhering():
            return
        done = [r for r in results if r.get("trace") is not None]
        await asyncio.gather(self._notes_group(done), self._adherence_group(done), self._trajectory_group(done))
        for r in done:
            self._judged(r)

    async def _notes_group(self, done: list[dict[str, Any]]) -> None:
        cfg = self.config
        if cfg.judge is None or cfg.trajectory_notes_grade:
            return
        with_notes = [r for r in done if (r["trace"].info.get("craftax") or {}).get("notes")]
        for r in done:
            if r not in with_notes:
                skip_verdict(r["trace"], weight=cfg.notes_weight, reason="no notes", episode_log=cfg.episode_log)
        if len(with_notes) <= 1 or (cfg.code_facts and cfg.notes_judge == "code"):
            for r in with_notes:
                await self._grade_notes(r["trace"], rendezvous=False)
            return
        infos = [{k: v for k, v in r["trace"].info["craftax"].items() if k not in ("judge", "adherence_judge")} for r in with_notes]
        started, costs = time.time(), []
        verdicts, call_s, error = await group_verdicts(CraftaxGroupNotesJudge(cfg.judge), infos, trace=with_notes[0]["trace"],
                                                       gate=self._judge_gate(), price=cfg.judge_price, costs=costs)
        share = scale_cost(costs[0], 1.0 / len(with_notes)) if costs else usage_cost(None, cfg.judge.model)
        for i, r in enumerate(with_notes):
            tr = r["trace"]
            if verdicts is None:
                await self._grade_notes(tr, rendezvous=False)
                continue
            timing = {"group_wait_s": started - float(tr.info["craftax"].get("ended_at") or started) + call_s,
                      "call_s": call_s, "group_size": float(len(with_notes)), "group_fallback": 0.0}
            apply_verdict(tr, verdicts[i], weight=cfg.notes_weight, timing=timing, episode_log=cfg.episode_log, mode="group", cost=share)

    async def _adherence_group(self, done: list[dict[str, Any]]) -> None:
        cfg = self.config
        if not self.adhering():
            return
        graded = [r for r in done if (r["trace"].info.get("craftax") or {}).get("adherence_digest") is not None]
        with_plan = [r for r in graded if r["trace"].info["craftax"]["adherence_digest"].get("subgoals")]
        if cfg.adherence_mode in ("code", "target") or len(with_plan) <= 1 or len(with_plan) < len(graded):  # siblings share the plan
            for r in graded:
                await self._grade_adherence(r["trace"], rendezvous=False)
            return
        infos = [{k: v for k, v in r["trace"].info["craftax"].items() if k not in ("judge", "adherence_judge")} for r in with_plan]
        costs: list = []
        verdicts, call_s, error = await group_adherence_verdicts(CraftaxGroupAdherenceJudge(cfg.judge), infos,
                                                                 trace=with_plan[0]["trace"], gate=self._judge_gate(),
                                                                 price=cfg.judge_price, costs=costs)
        share = scale_cost(costs[0], 1.0 / len(with_plan)) if costs else usage_cost(None, cfg.judge.model)
        for i, r in enumerate(with_plan):
            if verdicts is None:
                await self._grade_adherence(r["trace"], rendezvous=False)
                continue
            timing = {"call_s": call_s, "group_size": float(len(with_plan)), "group_fallback": 0.0}
            apply_adherence(r["trace"], verdicts[i], weight=cfg.adherence_weight, timing=timing, episode_log=cfg.episode_log,
                            mode="group", cost=share)

    async def _trajectory_group(self, done: list[dict[str, Any]]) -> None:
        """The in-env beam: the branches of one node in one trajectory call."""
        cfg = self.config
        graded = [r for r in done if (r["trace"].info.get("craftax") or {}).get("trajectory") is not None]
        if not self.trajectory_on() or not graded:
            return
        if len(graded) < 2:
            skip_trajectory(graded[0]["trace"], reason="no sibling to compare with", episode_log=cfg.episode_log)
            return
        costs: list = []
        traj_judge = CraftaxBirdTrajectoryJudge(cfg.judge) if cfg.trajectory_bird else CraftaxTrajectoryJudge(cfg.judge)
        verdicts, call_s, error = await group_trajectory_verdicts(
            traj_judge, [r["trace"].info["craftax"] for r in graded], gate=self._judge_gate(),
            price=cfg.judge_price, costs=costs, repeats=cfg.trajectory_repeats)
        share = scale_cost(costs[0], 1.0 / len(graded)) if costs else usage_cost(None, cfg.judge.model)
        timing = {"call_s": call_s, "group_size": float(len(graded))}
        for i, r in enumerate(graded):
            if verdicts is None:
                skip_trajectory(r["trace"], reason=f"judge failed: {error}", timing=timing, episode_log=cfg.episode_log, cost=share)
            else:
                apply_trajectory(r["trace"], verdicts[i], weight=cfg.trajectory_weight, timing=timing,
                                 episode_log=cfg.episode_log, cost=share, condition_weight=cfg.trajectory_condition,
                                 search_weight=cfg.judge_search_weight, choice_weight=cfg.trajectory_choice_weight,
                                 grade_weights=cfg.trajectory_grade_weights, waste_cap=cfg.trajectory_waste_cap,
                                 notes_weight=cfg.notes_weight if cfg.trajectory_notes_grade else 0.0,
                                 mem_use_weight=cfg.trajectory_mem_use_weight if cfg.trajectory_bird_mem_use else 0.0)

    # --- one episode -------------------------------------------------------------
    async def run(self, task, agents):
        if self.config.tree_depth > 0:
            await self._run_tree(task, agents)
            return
        try:
            await self.play_segment(task, agents.player)
        except asyncio.CancelledError:  # the orchestrator dropped the group or cut the pool: finalize never runs
            self._mark_gone(task, f"cancelled-{uuid.uuid4().hex}")
            raise

    # --- the frozen beam inside one run (arm A0 of docs/craftax-segments-judge.md) ---
    async def _run_tree(self, task, agents) -> None:
        """`branches` segments per node, the `keep` best by reward continue, down to
        `tree_depth`. Each branch's reward is its progress plus, with a judge, the notes
        reward (graded as the branch ends, or per node in group mode). Resumes from
        `<state_dir>/beam/<seed>.json`."""
        cfg = self.config
        store = self._store()
        seed = int(task.data.info["seed"])
        beam = [{"id": f"{seed}-root", "parent": None, "depth": 0, "state_path": None, "summary": None}]
        root_fanout = cfg.root_branches or cfg.branches * cfg.keep
        beam_file = os.path.join(cfg.state_dir, "beam", f"{seed}.json") if cfg.state_dir else None
        start_depth, depth = 1, 0
        saved = _read_beam(beam_file)
        if saved:
            if saved.get("done") and not (saved["done"] == "tree_depth" and int(saved.get("depth") or 0) < cfg.tree_depth):
                logger.info("seed %d: the beam already ended (%s) at depth %s", seed, saved["done"], saved.get("depth"))
                return
            nodes = [n for n in saved.get("beam") or [] if n.get("state_path") and os.path.exists(n["state_path"])]
            if nodes:
                beam, start_depth = nodes, int(saved["depth"]) + 1
                logger.info("seed %d: resuming the beam from depth %d with %d nodes", seed, saved["depth"], len(nodes))
        if start_depth > cfg.tree_depth:  # already past this run's cap (a chunked run): leave the checkpoint as it is
            logger.info("seed %d: the beam is at depth %d, at or past tree_depth %d", seed, start_depth - 1, cfg.tree_depth)
            return
        found, last_level_s = None, None
        for depth in range(start_depth, cfg.tree_depth + 1):
            level_started = time.time()
            # A level the job's deadline would cut is not started: the checkpoint stays at the
            # last full level, and the next job (STATE_DIR, RESUME_FROM) goes on from there.
            if cfg.episode_deadline is not None and last_level_s is not None and level_started + 1.1 * last_level_s > cfg.episode_deadline:
                logger.info("seed %d: depth %d would not finish before the deadline (the last level took %.1f min); "
                            "the beam stays at depth %d for a resume", seed, depth, last_level_s / 60, depth - 1)
                return
            fanout = root_fanout if depth == 1 else cfg.branches

            def width_of(node: dict[str, Any]) -> int:  # rebase: the node's own allocation
                return int(node.get("fanout") or fanout)

            jobs = [(node, b) for node in beam for b in range(width_of(node))]

            async def node_branches(node: dict[str, Any]) -> list[Any]:
                outs = await asyncio.gather(*(self.play_segment(child_task(task, {**node, "branch": b}), agents.player)
                                              for b in range(width_of(node))), return_exceptions=True)
                await self._judge_group([o for o in outs if not isinstance(o, BaseException)])
                return list(outs)

            async def branch(node: dict[str, Any], b: int) -> dict[str, Any]:
                out = await self.play_segment(child_task(task, {**node, "branch": b}), agents.player)
                await self._judge_branch(out)
                return out

            if cfg.judge is not None and cfg.judge_mode == "group":
                per_node = await asyncio.gather(*(node_branches(node) for node in beam))
                outcomes = [o for outs in per_node for o in outs]
            else:
                outcomes = await asyncio.gather(*(branch(node, b) for node, b in jobs), return_exceptions=True)
            if any(not isinstance(o, BaseException) and o.get("ended_by") == "deadline" for o in outcomes):
                # The deadline cut this level: its branches are partial, so none of them is a child.
                # Drop them and keep the parents' states and the checkpoint of the last full level.
                for o in outcomes:
                    if not isinstance(o, BaseException) and o.get("state_path"):
                        store.delete(o["state_path"])
                logger.info("seed %d: the deadline cut depth %d; dropped its branches, the beam stays at depth %d "
                            "for a resume", seed, depth, depth - 1)
                return
            for node in beam:  # every branch restored it; the beam never revisits
                if node.get("state_path"):
                    store.delete(node["state_path"])
            results = []
            for (node, b), out in zip(jobs, outcomes):
                if isinstance(out, BaseException):
                    logger.warning("branch %s/%d at depth %d failed: %s", node["id"], b, depth, out)
                    continue
                results.append(out)
            reached = [r for r in results if r.get("final_goal_reached")]
            if reached:
                found = max(reached, key=lambda r: float(r.get("reward", 0.0)))
                for r in results:
                    if r.get("state_path"):
                        store.delete(r["state_path"])
                break
            for r in results:
                r.setdefault("beam_score", self._beam_score(r))
            if cfg.beam_select == "rebase":
                live = [r for r in results if r.get("continues")]
                widths = rebase_allocation([float(r["beam_score"]) for r in live], root_fanout, cfg.rebase_temperature)
                kept = [r for r, w in zip(live, widths) if w > 0]
                for r, w in zip(live, widths):
                    r["fanout"] = w
            else:
                kept = select_children(results, cfg.keep, cfg.keep_per_parent)
                for r in kept:
                    r["fanout"] = cfg.branches
            kept_paths = {r.get("state_path") for r in kept}
            for r in results:
                if r.get("state_path") and r["state_path"] not in kept_paths:
                    store.delete(r["state_path"])
            beam = [{"id": r["node_id"], "parent": r["parent"], "depth": depth, "state_path": r["state_path"],
                     "state_sha256": r.get("state_sha256"), "summary": r.get("summary"), "plan_score": r.get("plan_score"),
                     "fanout": r["fanout"]}
                    for r in kept]
            logger.info("seed %d depth %d: %d branches, kept %d (best beam score %.3f, achievements %s, children %s), %.1f min",
                        seed, depth, len(results), len(kept), max((float(r.get("beam_score", 0.0)) for r in kept), default=float("nan")),
                        max((len(r.get("achievements") or []) for r in kept), default=0),
                        sorted((r["fanout"] for r in kept), reverse=True), (time.time() - level_started) / 60)
            _write_beam(beam_file, {"seed": seed, "depth": depth, "beam": beam, "done": None, "at": time.time()})
            last_level_s = time.time() - level_started
            gc.collect()
            gc.freeze()  # finished levels stay in the episode; keep the cyclic GC off them
            if not beam:
                break
        done = "final_goal" if found is not None else ("exhausted" if not beam else "tree_depth")
        if done != "tree_depth" or not beam_file:  # at the cap, the nodes stay on disk for a deeper run
            for node in beam:
                if node.get("state_path"):
                    store.delete(node["state_path"])
            beam = []
        _write_beam(beam_file, {"seed": seed, "depth": found["depth"] if found is not None else min(depth, cfg.tree_depth),
                                "beam": beam, "done": done, "at": time.time()})

    # --- one segment (or a whole game when segments are off) ------------------------
    async def play_segment(self, task, agent) -> dict[str, Any]:
        cfg = self.config
        segmented = self.segmented()
        node = _node_of(task)
        seed = int(task.data.info["seed"])
        reasoning = bool(task.data.info.get("reasoning", True))
        max_actions = int(task.data.info.get("max_actions", 1))
        example = bool(task.data.info.get("action_example", False))
        show_visible = bool(task.data.info.get("visible_list", False))
        feedback = cfg.action_feedback
        recipes = bool(task.data.info.get("recipes", False))
        started = time.time()
        deadline = started + cfg.max_episode_seconds if cfg.max_episode_seconds else None
        store = self._store() if segmented else None
        max_turns = cfg.max_episode_steps or None
        saved = None
        if node.get("state_path"):
            saved = await asyncio.to_thread(store.get, node["state_path"], node.get("state_sha256"))
            game = await asyncio.to_thread(glyph.CraftaxGame.restore, saved["game"], max_turns)
            # A station destroyed in an earlier segment (DO facing it, an arrow) is dropped here.
            explored, stations = saved["explored"], standing_stations(game, list(saved.get("stations") or []))
            nav = saved.get("nav")
            dark_seen = saved.get("dark")  # light_weight: cells seen unlit and not seen lit since (older saves: none)
        else:
            game = await asyncio.to_thread(_new_game, seed, max_turns)
            explored, stations, nav = None, [], None
            dark_seen = None
        game.goal_lanes = cfg.open_goals
        game.dark_info = cfg.dark_info
        game.torch_hint = cfg.torch_hint
        game.vitals_info = cfg.vitals_info
        if cfg.torch_feedback:  # a segment that starts in the dark: the note opens its first message
            game.message = f"{game.message}{glyph.torch_note(game, None, game.snapshot(), cfg.torch_feedback_none)}".strip()
        game.oracle_ladder = cfg.oracle_ladder
        if cfg.oracle_light:
            game.light_all()
        # player.memory: the model's own entries (verifiers.v1.memory), saved with the game, so every
        # child starts from its own copy of what its parent's segment left (edit results and reads too).
        memory = None
        if cfg.player.memory is not None:
            kept = (saved or {}).get("memory") or {}
            memory = Memory(kept.get("entries"))
            memory.results, memory.reads = list(kept.get("results") or []), list(kept.get("reads") or [])
        memory_before = dict(memory.entries) if memory is not None else {}
        findings = cfg.notes_findings and memory is None  # under player.memory, RULES and LESSONS take FINDINGS' place
        plan_prompt = PLAN_PROMPT if findings else PLAN_PROMPT_NO_FINDINGS
        if cfg.plan_no_default_direction:
            plan_prompt = plan_prompt_no_direction(plan_prompt)
        if cfg.open_goals:
            marked = 'Subgoal 1 is the step that is marked "needed next" unless'
            assert marked in plan_prompt
            plan_prompt = plan_prompt.replace(marked, "Subgoal 1 is one of the OPEN GOALS, whichever you can reach best, unless")
        plan_retry = PLAN_RETRY if findings else PLAN_RETRY_NO_FINDINGS
        if cfg.plan_next:
            plan_prompt = plan_prompt_next(plan_prompt)
        if cfg.notes_state:
            plan_prompt = notes_request_state(plan_prompt, has_rule_book=cfg.rule_book)
            plan_retry = notes_request_state(plan_retry, has_rule_book=cfg.rule_book)
        if memory is not None:
            plan_prompt = with_memory_request(plan_prompt, lessons_only=cfg.code_rules)
        # code_rules: what this lineage confirmed so far, inherited from the parent's save
        rules = ConfirmedRules((saved or {}).get("rules")) if segmented and cfg.code_rules else None
        rules_before = len(rules.lines()) if rules is not None else 0
        if segmented:
            task = task.with_data(system_prompt=with_notes_protocol(task.data.system_prompt))
            if explored is None:
                explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
            if dark_seen is None:
                dark_seen = np.zeros_like(explored)
            _see(game, explored, dark_seen)
        dark_uncovered = 0  # light_weight: cells below the Overworld turned from seen-dark to seen-lit in this segment
        lit_below_start = int(explored[1:].sum()) if segmented else 0  # light_weight: lit cells known below the Overworld
        if segmented and (cfg.code_facts or cfg.exploration_aid):  # the route and visits carry across segments
            nav = nav or ExplorationTracker()
            await asyncio.to_thread(observe_game, nav, game)
        else:
            nav = None

        # floor_guide: the start floor's guide goes in the system prompt (protected from eviction); another floor's
        # goes in the turn message after the change and every floor_guide_every turns while the agent stays there.
        guide_floor = game.floor if cfg.floor_guide else None
        if cfg.floor_guide and (section := guide.floor_guide_section(game.floor)):
            task = task.with_data(system_prompt=f"{task.data.system_prompt}\n\n{section}")
        floor_noted: dict[str, Any] = {"floor": None, "turn": 0, "at": 0, "shown": 0}
        # rule_book: the live rules as this segment starts (a rule entered meanwhile waits for the next segment)
        rule_tracker, rules_start, rule_lines = None, [], 0
        seg_facts: list[dict[str, Any]] = []
        book_start: dict[str, Any] = {"rules": []}
        if segmented and cfg.rule_book:
            book_start = await asyncio.to_thread(self._rule_book().read)
            rules_start = rulebook.live(book_start)
            cued = cfg.rule_form == "rule"
            rule_tracker = rulebook.Tracker(rules_start, cfg.rule_show_share if cued else 0.0, random.Random())
            note = (rulebook.SYSTEM_NOTE if cfg.rule_show_share > 0 else "") if cued else rulebook.static_block(rules_start, cfg.rule_form)
            if note:
                task = task.with_data(system_prompt=f"{task.data.system_prompt}\n\n{note}")
        # world_brief: this world's long-term goal / collaborative board, the same text for every branch of its tree
        brief_start = None
        strategy_start: dict[str, list[str]] | None = None
        strategy_start_rules: list[str] = []
        map_start = item_map_start = None
        if segmented and cfg.world_brief:
            brief_start = await asyncio.to_thread(brief.open_briefs(cfg.state_dir, seed).read)
            if brief_start["text"]:
                tpl = (brief.BOARD_BLOCK_CODE_ML if cfg.world_board_code_ml else brief.BOARD_BLOCK) if cfg.world_brief_mode == "board" else brief.BLOCK
                task = task.with_data(system_prompt=f"{task.data.system_prompt}\n\n{tpl.format(text=brief_start['text'])}")
            if cfg.world_brief_mode == "board" and cfg.world_board_code_ml:
                map_start = np.array(game.state.map, copy=True)
                item_map_start = np.array(game.state.item_map, copy=True)
            if cfg.strategy_reflect:
                strategy_doc = await asyncio.to_thread(strategy.open_strategy(cfg.state_dir, seed, scope=cfg.strategy_scope).read)
                strategy_start = strategy.strategy_of(strategy_doc)
                strategy_start_rules = strategy.visible_rules_for_floor(strategy_start, floor=game.floor)
                sec = strategy.strategy_prompt_section(strategy_start, floor=game.floor)
                if sec:
                    task = task.with_data(system_prompt=f"{task.data.system_prompt}\n\n{sec}")

        def rules_fire(reply: int) -> list[str]:
            """rule_book: the rules whose trigger just became true and that this branch is shown, added to the
            game's message (what the next observation carries)."""
            if rule_tracker is None:
                return []
            now = rulebook.facts(game, explored)
            if cfg.memory_writer == "policy":  # what a written rule is tested on (rulebook.backtest), as JSON
                seg_facts.append({**now, "counts": {k: int(v) for k, v in now["counts"].items()}, "near": sorted(now["near"])})
            lines = rule_tracker.observe(now, reply)
            if lines:
                game.message = " ".join([game.message, *lines]).strip()
            return lines

        def aid() -> str | None:
            blocks = [exploration_aid(nav, game.floor) if nav is not None and cfg.exploration_aid else None]
            if cfg.floor_guide:
                floor_noted["turn"] += 1
                if game.floor == guide_floor:
                    floor_noted["floor"] = None
                elif floor_noted["floor"] != game.floor or floor_noted["turn"] - floor_noted["at"] >= cfg.floor_guide_every:
                    blocks.append(guide.floor_note(game.floor))
                    floor_noted.update(floor=game.floor, at=floor_noted["turn"], shown=floor_noted["shown"] + 1)
            return "\n\n".join(b for b in blocks if b) or None

        first_turn, floor_start, first_death = game.turn, game.floor, None
        kills_start = world.ladder_kills(game)  # depth_weight: each floor's kills toward its down-ladder at the start
        bird_start = bird.bird_state_summary(game, explored) if (segmented and (cfg.bird_code_weight > 0 or cfg.trajectory_bird)) else None
        bird_mem_start = (
            bird.bird_mem_start_state(game, explored, brief_start, strategy_rules=strategy_start_rules)
            if (segmented and (brief_start is not None or strategy_start_rules) and (cfg.bird_mem_use_weight > 0 or cfg.trajectory_bird_mem_use))
            else None
        )
        state_before = world.state_value(game, explored, cfg.state_any_floor)[0] if segmented else 0.0
        ladder_dist_start = world.open_seen_ladder_dist(game, explored, floor_start) if segmented else None
        record_before = game_record(game, stations=stations, record_stations=cfg.record_stations, depth=int(node.get("depth", 0)),
                                    first_turn=first_turn, deaths=[], death_inventory=cfg.death_inventory, previous=False) if segmented else None
        score_before = game.achievement_score
        achievements_before = sorted(game.achievements)
        # The parent's PLAN, tracked for the adherence judge (segments below the root's children).
        adherence = parent_plan_score = target_start = None
        if segmented and int(node.get("depth", 0)) > 0:
            names = [a.name.lower() for a in game._rt["achievements"]]
            # The parent wrote its PLAN in the view of this segment's first observation.
            subgoals = parse_plan(parse_notes(notes_of_summary(node.get("summary")))["PLAN"], names, game.floor,
                                  view=(game.floor, *map(int, game.position)))
            adherence = AdherenceTracker(subgoals, game, achievements_before, explored, cfg.map_claim_tolerance)
            parent_plan_score = self._parent_plan_score(node)
            if cfg.adherence_mode == "target":  # the parent's target, checked on the state the parent ended in
                plan_check = check_plan(game, explored, parse_notes(notes_of_summary(node.get("summary")))["PLAN"],
                                        view=(game.floor, *map(int, game.position)))
                if plan_check.target:
                    target_start = {"target": plan_check.target, "on_track": plan_check.on_track,
                                    "units": world.requirement_units(game, explored, plan_check.target)}
        # The trajectory judge: what every sibling starts from, and one (turn, place, health, what happened) row per reply.
        traj_rows: list[tuple[int, str, int, str]] | None = None
        guide_track: dict[str, Any] | None = None  # trajectory_guide: the floor guide check's start, descents, sleeps
        traj_start: dict[str, str] = {}
        if segmented and (self.trajectory_on() or cfg.trajectory_keep or self.board_writes_on()):
            traj_rows = []
            parent_notes = parse_notes(notes_of_summary(node.get("summary")))
            traj_start = {"plan": "\n".join(parent_notes["PLAN"]) or "(none)",
                          "survival": "\n".join(parent_notes["STATE" if cfg.notes_state else "SURVIVAL"]) or "(none)",
                          **({"notes_state": True} if cfg.notes_state else {}),
                          "places": world.known_places(game, explored), "next_step": world.next_step(game, stations, explored)}
            if cfg.trajectory_depth or self.board_writes_on():
                traj_start["depth"] = world.depth_status(game, explored)
            if cfg.trajectory_full:
                traj_start["table"] = world.goal_table(game, explored)
                traj_way = (game.floor, world.ladder_distance(game), int(explored[game.floor].sum()))
            if cfg.trajectory_guide:  # the floor guide check: the start, then each descent and sleep as it happens
                traj_start["guide"] = guide_check.judge_guide(game.floor)
                if cfg.trajectory_guide_strict:
                    traj_start["guide_strict"] = True
                guide_track = {"floor": game.floor, "start": guide_check.state(game), "descents": [], "sleeps": []}
            if rule_tracker is not None:
                traj_start["rules"] = "\n".join(rulebook.rule_row(r) for r in rules_start
                                                if r.get("floor") in (None, game.floor)) or "(none yet)"
            if brief_start is not None:
                b_txt = brief_start["text"]
                if strategy_start is not None:
                    sec = strategy.strategy_prompt_section(strategy_start, floor=game.floor)
                    if sec:
                        b_txt = f"{b_txt}\n\n{sec}" if b_txt else sec
                traj_start["brief"] = {"text": b_txt, "version": int(brief_start["version"]),
                                       "mode": cfg.world_brief_mode}
            if cfg.trajectory_plan_choice:
                if parent_notes["PLAN"]:
                    is_guided = bool(getattr(cfg.taskset, "guide", False)) or cfg.floor_guide
                    pchk = check_plan(
                        game, explored, parent_notes["PLAN"], view=(game.floor, *map(int, game.position)),
                        brief=brief_start["text"] if (cfg.plan_brief and brief_start and brief_start["text"]) else None,
                        next_check=True, guided=is_guided,
                    )
                    if pchk.next == 1.0:
                        pline = f"game check at segment start: subgoal 1 is VALID and actionable now ({pchk.next_kind})"
                    else:
                        pline = (f"game check at segment start: subgoal 1 is NOT actionable as written ({pchk.next_why}); "
                                 "branches may deviate to the best open progress")
                    traj_start["plan_choice"] = {"valid": bool(pchk.next == 1.0), "kind": pchk.next_kind, "why": pchk.next_why, "line": pline}
                else:
                    traj_start["plan_choice"] = {"valid": False, "kind": "", "why": "no parent plan",
                                                 "line": "game check at segment start: no parent plan yet; grade choice on best open progress"}
            traj_start["seed"] = seed
            traj_cells = int(explored.sum())
            traj_light: list[float] = []  # trajectory_light: the share of the view lit after each reply
            traj_torches = 0
        rule_lines += len(await asyncio.to_thread(rules_fire, 0))
        opening = await asyncio.to_thread(glyph.user_turn, game, reasoning, max_actions, True, example, aid(), show_visible)
        total, done, end = 0.0, False, "terminated"  # terminated: the run stopped answering
        forfeits: Counter[str] = Counter()
        first_try: Counter[str] = Counter()  # forfeit kinds of the replies as first written (before action_retry)
        retries = retry_saved = 0  # action_retry requests sent / turns they saved
        from_reasoning = 0  # action_from_reasoning: turns played from the tag the reasoning ended with
        actions: Counter[str] = Counter()
        turns = 0  # model replies; each plays up to max_actions actions (game steps)
        per_turn: Counter[int] = Counter()  # actions played per reply
        unlocked_at: dict[str, int] = {}
        deaths: list[dict] = []  # one entry per respawned death: turn, floor, position, where it came back
        timeline = Timeline()  # the segment's events for the judge: unlocks, floors, stations, crafts, sleeps, deaths
        max_floor = game.floor
        tracker = ForfeitTracker()  # forfeit kinds, streaks and collapse onset
        notes, retry_reason, notes_retried, continues = None, None, False, False
        facts: str | None = None  # code_facts: the known places + event log the notes turn showed
        wasted = TurnsLost() if segmented and cfg.code_facts else None  # code_facts: turns that changed nothing
        effective_bonus = cfg.valid_action_bonus > 0 and (cfg.valid_action_bonus_effective or cfg.valid_action_bonus_per_action
                                                           or cfg.valid_action_bonus_useful_share)
        lost_turns = wasted if wasted is not None else (TurnsLost() if effective_bonus else None)
        played_counts: dict[int, int] = {}  # valid_action_bonus_effective: reply ordinal -> actions played
        sampled_before_notes = None  # sampled nodes before the notes request (train_on_notes = False)
        write_info: dict[str, Any] | None = None  # memory_writer = "policy": what the memory reply held, checked as far as one branch can
        failed_replies: list[int] = []  # forfeit_penalty: ordinals (1-based, among sampled nodes) of replies with no valid action
        played_replies: list[int] = []  # valid_action_bonus: ordinals of the replies whose action(s) were played
        bad_notes_replies: list[int] = []  # missing_notes_penalty: ordinals of notes replies the notes check refused

        def last_sampled() -> int:
            return sum(1 for n in (getattr(interaction.trace, "nodes", None) or []) if getattr(n, "sampled", False))
        observation = opening
        logging_turns = bool(cfg.episode_log and cfg.turn_log)
        turn_rows: list[dict[str, Any]] = []  # turn_log: one row per model turn
        notes_rows: list[dict[str, Any]] = []  # turn_log: the notes request(s) and reply(ies)
        start_hash = turn_log.state_hash(game) if logging_turns else None
        reflect_met = False
        reflect_id = ""
        async with agent.interaction(task, **({"memory": memory} if memory is not None else {})) as interaction:
            reflect_id = getattr(interaction.trace, "id", None) or uuid.uuid4().hex
            segment = await interaction.turn(opening)
            # segment_tokens_play: what the first prompt took (the first call's input) is not play
            prompt_tokens = interaction.trace.num_input_tokens if cfg.segment_tokens_play else 0
            while not segment.terminated:
                if deadline is not None and time.time() >= deadline:
                    end = "time_limit"
                    break
                if cfg.episode_deadline is not None and time.time() >= cfg.episode_deadline:
                    end = "deadline"
                    break
                turns += 1
                traj_at = (game.turn, glyph.place(game.floor, game.position), int(game.health))
                traj_what: list[str] = []
                indices, failure, dropped = glyph.parse_actions(segment.last_reply, max_actions)
                if not indices and cfg.action_from_reasoning:
                    tail = glyph.trailing_actions(reply_parts(segment, interaction.trace)[1])
                    if tail:
                        rescued = glyph.parse_actions(tail, max_actions)
                        if rescued[0]:
                            indices, failure, dropped = rescued
                            from_reasoning += 1
                first = reply_parts(segment, interaction.trace)  # the reply as first written: logs, adherence
                retry_rows: list[dict[str, Any]] = []
                if not indices:
                    first_try[classify(*first, failure)] += 1
                    if cfg.forfeit_penalty > 0:
                        failed_replies.append(last_sampled())
                    limit = cfg.player.max_total_tokens
                    for _ in range(cfg.action_retry):
                        cap = cfg.action_retry_tokens
                        if limit is not None:
                            cap = min(cap, limit - interaction.trace.num_total_tokens - 256)
                        if cap < 8:
                            break
                        why = _retry_why(failure, reply_parts(segment, interaction.trace)[2])
                        async with _turn_sampling(interaction, cap):
                            segment = await interaction.turn(ACTION_RETRY.format(why=why))
                        retries += 1
                        if segment.terminated:
                            break
                        indices, failure, dropped = glyph.parse_actions(segment.last_reply, max_actions)
                        retry_rows.append({"content": segment.last_reply, "finish": reply_parts(segment, interaction.trace)[2],
                                           "ok": bool(indices)})
                        if indices:
                            retry_saved += 1
                            break
                        if cfg.forfeit_penalty > 0:
                            failed_replies.append(last_sampled())
                    if segment.terminated:
                        break  # the player stopped answering during a retry (end stays "terminated")
                if adherence is not None:
                    adherence.reply(*first[:2])
                row: dict[str, Any] | None = None
                if logging_turns:
                    content, thinking, finish = first
                    row = {"i": turns, "turn": game.turn, "obs": observation, "reasoning": thinking,
                           "content": content if content is not None else segment.last_reply, "finish": finish,
                           "acts": [], "forfeit": None if indices else failure, "_before": set(game.achievements),
                           **({"retry": retry_rows} if retry_rows else {})}
                if not indices:
                    traj_what.append(f"no action played ({failure})")
                    forfeits[failure] += 1
                    tracker.update(classify(*reply_parts(segment, interaction.trace), failure))
                else:
                    tracker.update(None)
                if not indices and lost_turns is not None:
                    lost_turns.forfeit("no <action> tag" if failure == "no_action_tag" else "an unknown action name")
                if not indices and cfg.forfeit_mode == "freeze":
                    done = game.forfeit()
                    per_turn[0] += 1
                    if row is not None:
                        row["frozen"] = True
                    if feedback:
                        why = "no <action> tag" if failure == "no_action_tag" else "an unknown action name"
                        game.message = f"Your last reply had {why}, so the turn was forfeited: the world did not move."
                        if example:
                            game.message += f" End your reply with one line such as <action>{glyph.EXAMPLE_ACTION}</action>."
                else:
                    counted = bool(indices)  # a forfeit's NOOP is already counted as a forfeit
                    bonus_reply = last_sampled() if counted and cfg.valid_action_bonus > 0 else None
                    if bonus_reply is not None:
                        played_replies.append(bonus_reply)
                    indices = indices or [glyph.NOOP]
                    lines, reward_sum, unlocked, played = [], 0.0, [], 0
                    for index in indices:
                        played += 1
                        actions[glyph.ACTION_NAMES[index]] += 1
                        if row is not None:
                            row["acts"].append(int(index))
                        logged = segmented and _logs_feedback(index)
                        why_failed = recipes and not feedback and glyph.ACTION_NAMES[index] in _BUILDS
                        ruled = rules is not None and counted and (index == _DO or glyph.ACTION_NAMES[index] in _BUILDS)
                        before = (game.snapshot() if feedback or logged or why_failed or lost_turns is not None
                                  or traj_rows is not None or ruled else None)
                        floor_before = game.floor
                        ahead = game.block_ahead() if segmented and index in _PLACE_STATIONS else None
                        # The cell a DO hits, to tell the agent's own DO from an arrow when a station goes.
                        do_cell = game.block_ahead()[0] if segmented and index == _DO and stations else None
                        slept_probe = (guide_check.sleep_probe(game) if guide_track is not None
                                       and glyph.ACTION_NAMES[index] == "SLEEP" else None)  # how it lies down (guide check)
                        try:
                            step = await asyncio.to_thread(game.step, index)
                        except Exception as exc:  # a broken step must not kill the rollout
                            logger.warning("Craftax step error: %s", exc)
                            step = glyph.Step(0.0, False, [], 0)
                            if row is not None:
                                row.setdefault("step_errors", []).append(len(row["acts"]) - 1)
                        if slept_probe is not None and step.fast_forward_ticks:
                            guide_track["sleeps"].append(guide_check.sleep(game.turn, slept_probe))
                        if guide_track is not None and before is not None and game.floor > floor_before:
                            guide_track["descents"].append(guide_check.descent(game.turn, floor_before, game.floor, before,
                                                                               guide_check.first_time(step.unlocked)))
                        total += step.reward
                        reward_sum += step.reward
                        unlocked += step.unlocked
                        done = step.done
                        for name in step.unlocked:
                            unlocked_at.setdefault(name, game.turn)
                        max_floor = max(max_floor, game.floor)
                        if ruled:  # a failure's reason counts only when the player was shown it
                            rules.observe(glyph.ACTION_NAMES[index], before, game.snapshot(), game.turn, told=feedback or why_failed, dark=cfg.dark_info)
                        if lost_turns is not None and counted:
                            after = game.snapshot()
                            lost_turns.observe(glyph.ACTION_NAMES[index], game.feedback(index, before, after), before, after,
                                               owner=bonus_reply)
                        if traj_rows is not None and counted:
                            after_snap = game.snapshot()
                            traj_what.append(game.feedback(index, before, after_snap).rstrip("."))
                            if glyph.ACTION_NAMES[index] == "PLACE_TORCH" and after_snap["items"]["torches"] < before["items"]["torches"]:
                                traj_torches += 1
                        if segmented:
                            for name in step.unlocked:
                                timeline.add(game.turn, f"unlocked {name}")
                            if game.floor != floor_before:
                                timeline.add(game.turn, f"moved to floor {game.floor} ({floor_name(game.floor)}), now at {glyph.place(game.floor, game.position)}")
                            elif logged:
                                text = game.feedback(index, before, game.snapshot())
                                if glyph.ACTION_NAMES[index] != "DO" or _notable_do(text):
                                    timeline.add(game.turn, text.rstrip("."))
                            if ahead is not None:
                                (cell, block_before), (kind, block) = ahead, _PLACE_STATIONS[index]
                                now = int(np.asarray(game.state.map[floor_before])[cell]) if block_before >= 0 else -1
                                if now == block and block_before != block:
                                    stations.append({"kind": kind, "floor": floor_before, "pos": [int(cell[0]), int(cell[1])], "turn": game.turn})
                                    timeline.add(game.turn, f"placed a {kind} at {glyph.place(floor_before, cell)}")
                            if stations and any(s["floor"] == floor_before for s in stations):
                                standing = {id(s) for s in standing_stations(game, stations, floor=floor_before)}
                                for s in [s for s in stations if s["floor"] == floor_before and id(s) not in standing]:
                                    stations.remove(s)
                                    how = "your DO facing it" if do_cell is not None and tuple(s["pos"]) == tuple(do_cell) else "an arrow or another projectile"
                                    timeline.add(game.turn, f"the {s['kind']} at {glyph.place(s['floor'], s['pos'])} was destroyed by {how} (it is path now)")
                            if index == _SLEEP and step.fast_forward_ticks:
                                timeline.add(game.turn, f"slept {step.fast_forward_ticks} ticks at {glyph.place(game.floor, game.position)}")
                            dark_uncovered += _see(game, explored, dark_seen)
                        if why_failed:
                            after = game.snapshot()
                            text = game.feedback(index, before, after)
                            if cfg.torch_feedback:
                                text = glyph.torch_need(text)
                            if cfg.torch_retry:
                                text = glyph.torch_retry(text)
                            if ": nothing made" in text or ": nothing placed" in text:  # the game's reason for a failed build
                                game.message = f"{game.message} {text}".strip()
                        if feedback:
                            note = f" Fast-forwarded {step.fast_forward_ticks} sleep/rest ticks." if step.fast_forward_ticks else ""
                            after_fb = game.snapshot()
                            torch = glyph.torch_note(game, before, after_fb, cfg.torch_feedback_none) if cfg.torch_feedback else ""
                            text = game.feedback(index, before, after_fb)
                            text = glyph.torch_need(text) if cfg.torch_feedback else text
                            if cfg.water_feedback:
                                text = glyph.water_cross(text, after_fb["items"].get("stone", 0))
                            lines.append((glyph.torch_retry(text) if cfg.torch_retry else text) + note + torch)
                        if done:
                            break
                    per_turn[played] += 1
                    if bonus_reply is not None:
                        played_counts[bonus_reply] = played
                    if unlocked:
                        traj_what.append("UNLOCKED " + ", ".join(unlocked))
                    if len(indices) > 1 or feedback or dropped:
                        head = (f"Played {played} of {len(indices)} actions" if played < len(indices) else
                                f"Played {played} action{'s' if played != 1 else ''}") + f", reward {reward_sum:+.3f}."
                        body = " ".join(f"{k + 1}. {line}" for k, line in enumerate(lines)) if feedback else (
                            "Actions: " + ", ".join(glyph.ACTION_NAMES[i] for i in indices[:played]) + ".")
                        game.message = " ".join(filter(None, [
                            head, body,
                            f"New achievements: {', '.join(unlocked)}." if unlocked else "",
                            f"{dropped} more action tag{'s were' if dropped != 1 else ' was'} not played "
                            f"(at most {max_actions} per reply, and a run stops at an unknown name)." if dropped else "",
                        ]))
                died = game.health <= 0
                if done and died and first_death is None:
                    r0, c0 = game.position
                    first_death = {"turn": game.turn, "turns_in": game.turn - first_turn, "floor": game.floor,
                                   "place": glyph.place(game.floor, game.position),
                                   **{k: game.snapshot()["vitals"][k] for k in ("food", "drink", "energy")},
                                   "hostiles": sum(max(abs(r - r0), abs(c - c0)) <= 3 for r, c in game.hostiles(game.floor))}
                if done and died and not game.out_of_turns and cfg.on_death == "respawn":
                    where = {"turn": game.turn, "floor": game.floor, "pos": list(game.position)}
                    safe_radius = cfg.respawn_safe_radius if cfg.respawn_safe else None
                    at = await asyncio.to_thread(game.respawn, cfg.death_inventory, safe_radius)
                    # a hostile within 8 tiles of the respawn cell, whatever the strategy (as crafter-env logs it)
                    deaths.append({**where, "respawn": list(at), "respawn_hostile": game.hostile_near(at, 8)})
                    if rule_tracker is not None:
                        rule_tracker.died(turns)
                    if segmented:
                        timeline.add(where["turn"], f"died at {glyph.place(where['floor'], where['pos'])}; respawned at {glyph.place(0, at)}")
                    if adherence is not None:
                        adherence.died(where["turn"], glyph.place(where["floor"], where["pos"]))
                    traj_what.append(f"DIED at {glyph.place(where['floor'], where['pos'])}, respawned at "
                                     f"{glyph.place(0, at)}, {DEATH_NOTE[cfg.death_inventory]}")
                    lost = {
                        "drop_all": "lost your inventory",
                        "drop_materials": "lost your materials (tools and armour kept)",
                        "keep": "kept your inventory",
                    }
                    game.message = (
                        f"{game.message} You died (death {len(deaths)}) at {glyph.place(where['floor'], where['pos'])}. "
                        f"You respawned on the Overworld at {glyph.place(0, at)} with full health, food, drink, energy and "
                        f"mana, and {lost[cfg.death_inventory]}. Unlocked achievements stay unlocked."
                    )
                    done = False
                    if row is not None:
                        row["death"] = deaths[-1]
                elif done and died:
                    traj_what.append("DIED (the game ended)")
                if cfg.vitals_info and not done:  # after a respawn the vitals are full again: nothing to say
                    snap = game.snapshot()
                    low = glyph.vitals_note(snap["vitals"], snap["max"])
                    if low:
                        game.message = f"{game.message} {low}".strip()
                if traj_rows is not None:
                    traj_rows.append((*traj_at, "; ".join(traj_what)))
                    if cfg.trajectory_light:
                        lit, cells = game.view_light()
                        traj_light.append(lit / cells if cells else 1.0)
                if row is not None:
                    new = sorted(game.achievements - row.pop("_before"))
                    row.update({"pos": turn_log.where(game), "timestep": game.timestep, "health": game.health,
                                "message": game.message, **({"new": new} if new else {})})
                    turn_rows.append(row)
                if adherence is not None:
                    adherence.observe(game, unlocked_at)
                if done:
                    if died:
                        end = "died"
                    elif game.out_of_turns:
                        end = "max_episode_steps"  # the game's clock also counts fast-forwarded sleep
                    else:
                        end = "won"
                    break
                if nav is not None:
                    await asyncio.to_thread(observe_game, nav, game)
                shown_rules = await asyncio.to_thread(rules_fire, turns)
                if shown_rules:
                    rule_lines += len(shown_rules)
                    if turn_rows:
                        turn_rows[-1]["rules"] = shown_rules
                observation = await asyncio.to_thread(glyph.user_turn, game, reasoning, max_actions, True, example, aid(), show_visible)
                # The cut comes before the next action is sampled: the last observation goes
                # to the model with the notes request instead.
                if segmented and cfg.segment_turns is not None and turns >= cfg.segment_turns:
                    end = "segment_turns"
                    break
                if segmented and cfg.segment_tokens is not None and interaction.trace.num_total_tokens - prompt_tokens >= cfg.segment_tokens:
                    end = "segment_tokens"
                    break
                segment = await interaction.turn(observation)
            continues = segmented and end in {"segment_turns", "segment_tokens"}
            if continues:
                shown = await asyncio.to_thread(glyph.user_turn, game, reasoning, max_actions, False, visible_list=show_visible)
                # The observation first, the request last: what the model reads last is what it answers.
                # NOTES_OPENER first (the system prompt's NOTES_PROTOCOL names it), the observation,
                # then the request last: what the model reads last is what it answers.
                # The HUD shows only a count: name the unlocked ones, so the PLAN does not repeat them.
                unlocked = ", ".join(sorted(game.achievements)) or "none"
                if cfg.code_facts:  # the game's facts sit between the observation and the request
                    facts = await asyncio.to_thread(
                        lambda: (f"{world.known_places(game, explored)}\n\n"
                                 + (f"{rules.text()}\n\n" if rules is not None else "")
                                 + f"{exploration_aid(nav, game.floor)}\n\n"
                                 f"{wasted.text(sum(actions.values()))}\n\n{event_log(timeline.lines())}"))
                    message = (f"{NOTES_OPENER}\n\nThe state at the end of the segment:\n\n{shown}\n\n{facts}\n\n"
                               f"[Achievements already unlocked]\n{unlocked}\n\n{cfg.summary_prompt or plan_prompt}")
                else:
                    message = (f"{NOTES_OPENER}\n\nThe state at the end of the segment:\n\n{shown}\n\n"
                               f"[Achievements already unlocked]\n{unlocked}\n\n{cfg.summary_prompt or SUMMARY_PROMPT}")

                def notes_cap() -> int | None:
                    # summary_max_tokens, cut to what the context still holds: SGLang refuses a
                    # request whose logical length plus max_new_tokens passes the model's limit.
                    limit = cfg.player.max_total_tokens
                    if limit is None:
                        return cfg.summary_max_tokens
                    # The request message (observation, known places, event log, unlocked list) was up to
                    # ~1,650 tokens in long games: a 1,024 reserve overflowed the context and the segment was lost.
                    room = limit - interaction.trace.num_total_tokens - 4096  # the request message itself
                    return max(1, min(cfg.summary_max_tokens or room, room))

                sampled_before_notes = sum(1 for n in (getattr(interaction.trace, "nodes", None) or []) if getattr(n, "sampled", False))
                async with _turn_sampling(interaction, notes_cap()):
                    reply = await interaction.turn(message)
                if logging_turns and not reply.terminated:
                    content, thinking, _ = reply_parts(reply, interaction.trace)
                    notes_rows.append({"obs": message, "reasoning": thinking, "content": content})
                if not reply.terminated:
                    content, thinking, _ = reply_parts(reply, interaction.trace)
                    notes = strip_memory_tags(extract_notes(content, thinking))
                    retry_reason = notes_problem(content, thinking, notes)
                    if retry_reason is not None and cfg.missing_notes_penalty > 0:
                        bad_notes_replies.append(last_sampled())
                    cap = notes_cap()
                    if cfg.summary_retry and retry_reason is not None and (cap is None or cap >= 256):
                        notes_retried = True
                        async with _turn_sampling(interaction, cap):
                            reply = await interaction.turn(plan_retry if cfg.code_facts else SUMMARY_RETRY)
                        if not reply.terminated:
                            content, thinking, _ = reply_parts(reply, interaction.trace)
                            if logging_turns:
                                notes_rows.append({"obs": plan_retry if cfg.code_facts else SUMMARY_RETRY,
                                                   "reasoning": thinking, "content": content})
                            again = strip_memory_tags(extract_notes(content, thinking))
                            if cfg.missing_notes_penalty > 0 and notes_problem(content, thinking, again) is not None:
                                bad_notes_replies.append(last_sampled())
                            notes = again or notes
                if reply.terminated:
                    end = "terminated_at_summary"
                elif cfg.world_board_freeze_lessons and cfg.world_brief and cfg.world_brief_mode == "board" and not cfg.rule_book:
                    pass  # lessons frozen (e.g., code-landmarks-only or eval attempt-end reflection); skip per-segment write turn
                elif cfg.strategy_reflect and cfg.memory_writer == "policy" and cfg.world_brief and cfg.world_brief_mode == "board" and not cfg.rule_book:
                    # Coordinated Contrastive Reflection: siblings meet to build ONE shared zero-leak Contrastive Digest,
                    # then each sibling samples one Style A `<memory>CATEGORY/TIP</memory>` reflection for K-way GRPO!
                    gkey_r = group_key(node)
                    depth_r = int(node.get("depth", 0)) + 1
                    end_rec_r = game_record(
                        game, stations=stations, record_stations=cfg.record_stations, depth=depth_r,
                        first_turn=first_turn, deaths=deaths, death_inventory=cfg.death_inventory,
                        previous=False,
                    )
                    kills_end_r = world.ladder_kills(game)
                    k_end_val = int(kills_end_r[floor_start]) if 0 <= floor_start < len(kills_end_r) else 0
                    k_start_val = int(kills_start[floor_start]) if 0 <= floor_start < len(kills_start) else 0
                    kills_delta_r = max(0, k_end_val - k_start_val)
                    digest_item = strategy.branch_digest_item(
                        node_id=reflect_id,
                        start_floor=floor_start,
                        end_floor=game.floor,
                        max_floor=max_floor,
                        achievements_before=achievements_before,
                        achievements_after=sorted(game.achievements),
                        kills=kills_delta_r,
                        died=bool(deaths) or (end == "died"),
                        turns_lost_total=int(wasted.total) if wasted is not None else 0,
                        turns_lost=wasted.as_dict() if wasted is not None else {},
                        events=timeline.lines(),
                        record_before=record_before or "",
                        record_end=end_rec_r,
                    )
                    cur_strat_r = strategy_start if strategy_start is not None else strategy.empty_strategy()
                    shared_digest = ""
                    if gkey_r and cfg.state_dir and cfg.tree_depth == 0 and cfg.judge_group_size > 1:
                        async def _build_group_digest(items_list: list[dict[str, Any]]):
                            t_d = time.monotonic()
                            d_txt = strategy.build_contrastive_digest(items_list)
                            live_s = strategy.strategy_of(
                                await asyncio.to_thread(strategy.open_strategy(cfg.state_dir, seed, scope=cfg.strategy_scope).read)
                            )
                            payload = {"digest": d_txt, "strategy": live_s}
                            return [payload for _ in items_list], time.monotonic() - t_d, None, None

                        reflect_met = True
                        met_payload, _ = await self._reflect_rendezvous().meet(gkey_r, reflect_id, digest_item, _build_group_digest)
                        if isinstance(met_payload, dict) and met_payload.get("digest"):
                            shared_digest = str(met_payload["digest"])
                            cur_strat_r = met_payload.get("strategy") or cur_strat_r
                    if not shared_digest:
                        shared_digest = strategy.build_contrastive_digest([digest_item])
                    request = strategy.strategy_reflect_prompt(cur_strat_r, shared_digest, floor=floor_start)
                    limit = cfg.player.max_total_tokens
                    room = None if limit is None else limit - interaction.trace.num_total_tokens - len(request) // 3 - 256
                    if room is None or room >= 128:
                        sampled_before_write = last_sampled()
                        cap_w = min(cfg.write_max_tokens, 256) if room is None else min(cfg.write_max_tokens, 256, room)
                        async with _turn_sampling(interaction, max(64, cap_w)):
                            reply = await interaction.turn(request)
                        if reply.terminated:
                            end = "terminated_at_summary"
                        else:
                            content, thinking, _ = reply_parts(reply, interaction.trace)
                            if logging_turns:
                                notes_rows.append({"obs": request, "reasoning": thinking, "content": content})
                            parsed_r = strategy.parse_strategy_reply(content, thinking, floor=floor_start)
                            write_info = {
                                "mode": "strategy_reflect",
                                "floor": floor_start,
                                "raw": (content or "")[:1000],
                                "parsed": parsed_r,
                                "digest": shared_digest,
                                "from": sampled_before_write,
                            }
                            limit = cfg.player.max_total_tokens
                            room = None if limit is None else limit - interaction.trace.num_total_tokens - 256
                            if cfg.write_retry and not parsed_r.get("ok") and (room is None or room >= 128):
                                again = strategy.strategy_reflect_retry(parsed_r.get("why", "unreadable"), floor=floor_start)
                                async with _turn_sampling(interaction, max(64, min(256, room) if room is not None else 256)):
                                    reply = await interaction.turn(again)
                                if reply.terminated:
                                    end = "terminated_at_summary"
                                else:
                                    content, thinking, _ = reply_parts(reply, interaction.trace)
                                    if logging_turns:
                                        notes_rows.append({"obs": again, "reasoning": thinking, "content": content})
                                    parsed_again = strategy.parse_strategy_reply(content, thinking, floor=floor_start)
                                    write_info = {
                                        **write_info,
                                        "raw": (content or "")[:1000],
                                        "parsed": parsed_again,
                                        "retried": [parsed_r.get("why", "unreadable")],
                                        "first": write_info["raw"][:400],
                                    }
                elif cfg.memory_writer == "policy" and cfg.world_brief and cfg.world_brief_mode == "board" and brief_start is not None and not cfg.rule_book:
                    # additive single-world collaborative board: asked at EVERY segment end
                    cur_board = brief.board_of(brief_start)
                    request = board_write_request(
                        brief_start["text"],
                        has_milestone=bool(cur_board["milestone"]),
                        next_floor=next((a for a in FLOOR_ENTRY[1:] if a not in game.achievements), None),
                        open_tools=brief.open_main_steps(game.achievements),
                        code_ml=cfg.world_board_code_ml,
                    )
                    limit = cfg.player.max_total_tokens
                    room = None if limit is None else limit - interaction.trace.num_total_tokens - len(request) // 3 - 256
                    if room is None or room >= 256:
                        sampled_before_write = last_sampled()
                        async with _turn_sampling(interaction, cfg.write_max_tokens if room is None else min(cfg.write_max_tokens, room)):
                            reply = await interaction.turn(request)
                        if reply.terminated:
                            end = "terminated_at_summary"
                        else:
                            content, thinking, _ = reply_parts(reply, interaction.trace)
                            if logging_turns:
                                notes_rows.append({"obs": request, "reasoning": thinking, "content": content})

                            def parse_board(content: str | None, thinking: str | None) -> dict[str, Any]:
                                got = read_board_write(content, thinking, lessons_only=cfg.world_board_code_ml)
                                base = {"mode": "board", "asked": {"board": True}, "raw": (content or "")[:2000],
                                        "from": sampled_before_write}
                                if got is None:
                                    why = "no LESSON header" if cfg.world_board_code_ml else "no MILESTONE, LANDMARK, or LESSON header"
                                    return {**base, "board": {"state": "unreadable", "score": -1, "why": why},
                                            "slots": {}}
                                slots = {}
                                for k in ("milestone", "landmark", "lesson"):
                                    v = got.get(k) or ""
                                    if not v:
                                        slots[k] = {"state": "keep" if k == "milestone" else "none", "score": 0}
                                    else:
                                        slots[k] = {"state": "candidate", "score": 0, "text": v[:500]}
                                return {**base, "board": {"state": "ok"}, "slots": slots}

                            write_info = parse_board(content, thinking)
                            limit = cfg.player.max_total_tokens
                            room = None if limit is None else limit - interaction.trace.num_total_tokens - 512
                            if cfg.write_retry and write_info["board"].get("state") == "unreadable" and (room is None or room >= 256):
                                retry_tpl = BOARD_WRITE_RETRY_LESSONS_ONLY if cfg.world_board_code_ml else BOARD_WRITE_RETRY
                                again = retry_tpl.format(why=write_info["board"]["why"])
                                async with _turn_sampling(interaction, cfg.write_max_tokens if room is None else min(cfg.write_max_tokens, room)):
                                    reply = await interaction.turn(again)
                                if reply.terminated:
                                    end = "terminated_at_summary"
                                else:
                                    content, thinking, _ = reply_parts(reply, interaction.trace)
                                    if logging_turns:
                                        notes_rows.append({"obs": again, "reasoning": thinking, "content": content})
                                    again_info = parse_board(content, thinking)
                                    write_info = {**again_info, "retried": [write_info["board"]["why"]], "first": write_info["raw"][:600]}
                elif cfg.memory_writer == "policy" and (rule_tracker is not None or brief_start is not None):
                    # one more reply: the rule and the brief this segment leaves to other games
                    ask_rule = rule_tracker is not None
                    ask_brief = brief_start is not None and brief.update_due(
                        brief_start["text"], game, explored, glyph.achievement_names())
                    if ask_rule or ask_brief:
                        request = write_request(
                            rulebook.writer_rules(book_start) if ask_rule else None,
                            brief_start if ask_brief else None, rulebook.CONDITION_HELP, cfg.world_brief_words,
                            next_floor=next((a for a in FLOOR_ENTRY[1:] if a not in game.achievements), None),
                            open_tools=brief.open_main_steps(game.achievements))
                        limit = cfg.player.max_total_tokens
                        room = None if limit is None else limit - interaction.trace.num_total_tokens - len(request) // 3 - 256
                        if room is None or room >= 256:
                            sampled_before_write = last_sampled()
                            async with _turn_sampling(interaction, cfg.write_max_tokens if room is None else min(cfg.write_max_tokens, room)):
                                reply = await interaction.turn(request)
                            if reply.terminated:
                                end = "terminated_at_summary"
                            else:
                                content, thinking, _ = reply_parts(reply, interaction.trace)
                                if logging_turns:
                                    notes_rows.append({"obs": request, "reasoning": thinking, "content": content})
                                def written(content: str | None, thinking: str | None) -> dict[str, Any]:
                                    got = read_write(content, thinking)
                                    out = {"asked": {"rule": ask_rule, "brief": ask_brief}, "raw": (content or "")[:2000],
                                           "from": sampled_before_write}
                                    if ask_rule:
                                        out["rule"] = rulebook.written_rule(got["rule"], book_start, WRITE_EXAMPLE_RULE)
                                    if ask_brief:
                                        out["brief"] = ({"state": "unreadable", "score": -1, "why": "no BRIEF part"} if got["brief"] is None
                                                        else {"state": "keep", "score": 0} if not got["brief"]
                                                        else {"state": "candidate", "score": 0, "text": got["brief"][:1200]})
                                        if out["brief"]["state"] == "candidate":  # its form, here: the retry can mend it
                                            _, why = brief.check_brief(got["brief"], got["brief"], 10 ** 6, names=glyph.achievement_names())
                                            if why:
                                                out["brief"] = {"state": "unreadable", "score": -1, "why": why, "text": got["brief"][:1200]}
                                    return out

                                write_info = written(content, thinking)
                                unread = [(k.upper(), write_info[k].get("why", "")) for k in ("rule", "brief")
                                          if (write_info.get(k) or {}).get("state") == "unreadable"]
                                limit = cfg.player.max_total_tokens
                                room = None if limit is None else limit - interaction.trace.num_total_tokens - 512
                                if cfg.write_retry and unread and (room is None or room >= 256):
                                    again = WRITE_RETRY.format(part=unread[0][0], why=unread[0][1])
                                    async with _turn_sampling(interaction, cfg.write_max_tokens if room is None else min(cfg.write_max_tokens, room)):
                                        reply = await interaction.turn(again)
                                    if reply.terminated:
                                        end = "terminated_at_summary"
                                    else:
                                        content, thinking, _ = reply_parts(reply, interaction.trace)
                                        if logging_turns:
                                            notes_rows.append({"obs": again, "reasoning": thinking, "content": content})
                                        again_info = written(content, thinking)
                                        for k in ("rule", "brief"):  # a part the first reply had right is kept (the retry often drops it)
                                            if (again_info.get(k) or {}).get("state") == "unreadable" and k in write_info \
                                                    and write_info[k].get("state") != "unreadable":
                                                again_info[k] = write_info[k]
                                        write_info = {**again_info, "retried": [u[1] for u in unread], "first": write_info["raw"][:600]}
        trace = interaction.trace
        if cfg.strategy_reflect and not reflect_met and cfg.state_dir and cfg.tree_depth == 0 and cfg.judge_group_size > 1:
            gkey_miss = group_key(node)
            if gkey_miss:
                self._reflect_rendezvous().mark_gone(gkey_miss, reflect_id or getattr(trace, "id", None) or uuid.uuid4().hex)
        rules_done = rule_tracker.finish() if rule_tracker is not None else None
        if rules_done is not None and rules_done["tally"] and not cfg.rule_book_frozen:  # this segment's counts, and any rule they settle
            await asyncio.to_thread(self._rule_book().update,
                                    lambda doc: (None, rulebook.record(doc, rules_done["tally"], rulebook.Limits())))
        notes_masked = {"turn": 0, "mid": 0, "tokens": 0}
        if segmented and not cfg.train_on_notes:
            notes_masked = mask_notes_from_loss(trace, sampled_before_notes if sampled_before_notes is not None else 10**9)
            if not cfg.notes_reward_on_actions and isinstance(getattr(trace, "info", None), dict):
                # route the notes term to no node: per-term GRPO then gives the action tokens the other terms only
                trace.info["term_routing"] = {**(trace.info.get("term_routing") or {}), "notes": [],
                                              **({"memory": []} if memory is not None and cfg.memory_weight > 0 else {})}
        elif segmented:  # per-term routing: the notes term trains the notes turn, the others the action turns
            notes_nodes = notes_node_indexes(trace, sampled_before_notes if sampled_before_notes is not None else 10**9)
            if write_info is not None:  # the memory reply is paid by the write term alone (self._pay_write routes it)
                sampled = [i for i, n in enumerate(trace.nodes) if getattr(n, "sampled", False)]
                write_info["nodes"] = sampled[write_info["from"]:]
                notes_nodes = [i for i in notes_nodes if i not in write_info["nodes"]]
            request_term_routing(trace, {"notes": notes_nodes, **({"memory": notes_nodes} if memory is not None and cfg.memory_weight > 0 else {})})
        memory_checked = check_memory(memory.entries, memory_before) if memory is not None else None  # this segment's lines
        forfeit_penalized = request_node_penalties(trace, failed_replies, cfg.forfeit_penalty) if failed_replies else 0
        notes_penalized = request_node_penalties(trace, bad_notes_replies, cfg.missing_notes_penalty) if bad_notes_replies else 0
        valid_action_unrewarded, valid_action_useful, valid_action_total = 0, 0, 0.0
        if effective_bonus:  # a reply whose every action did nothing gets no bonus; per_action: pay per useful action
            pay = valid_action_bonuses(played_replies, played_counts, lost_turns.lost_by, cfg.valid_action_bonus,
                                       max_actions, cfg.valid_action_bonus_per_action, cfg.valid_action_bonus_useful_share)
            valid_action_unrewarded = len(played_replies) - len(pay)
            valid_action_useful = sum(max(played_counts.get(r, 0) - lost_turns.lost_by.get(r, 0), 0) for r in played_replies)
            valid_action_rewarded = sum(request_node_bonuses(trace, [r], b) for r, b in pay.items())
            valid_action_total = float(sum(pay.values()))
        else:
            valid_action_rewarded = request_node_bonuses(trace, played_replies, cfg.valid_action_bonus) if played_replies else 0
            valid_action_total = valid_action_rewarded * cfg.valid_action_bonus
        trace_id = reflect_id or getattr(trace, "id", None) or uuid.uuid4().hex
        depth = int(node.get("depth", 0)) + 1 if segmented else 0
        record = summary = state_path = state_sha = None
        state_bytes = 0
        notes_written, plan_fixes = None, []
        if segmented and cfg.plan_places and notes:  # before the child, the judge and the plan check read them
            fixed, plan_fixes = fix_plan_places(game, explored, notes)
            if plan_fixes:
                notes_written, notes = notes, fixed
        if continues:
            record = game_record(game, stations=stations, record_stations=cfg.record_stations, depth=depth,
                                 first_turn=first_turn, deaths=deaths, death_inventory=cfg.death_inventory)
            summary = summary_text(record, notes, facts)
            saved = {"game": game.save(), "explored": explored, "dark": dark_seen, "stations": stations, "seed": seed, "depth": depth, "nav": nav}
            if memory is not None:
                saved["memory"] = {"entries": dict(memory.entries), "results": list(memory.results), "reads": list(memory.reads)}
            if rules is not None:
                saved["rules"] = rules.dump()
            state_path, state_sha, state_bytes = await asyncio.to_thread(store.put, trace_id, saved)
        sections = parse_notes(notes or "")
        events = timeline.lines()
        judge_inputs: dict[str, Any] = {}
        if segmented:
            view = (game.floor, *map(int, game.position))  # where the notes turn's [Grid] was centred
            claims = world.check_map_claims(game, sections["MAP"], explored, tolerance=cfg.map_claim_tolerance, view=view)
            judge_inputs = {
                "record_before": record_before,
                "map_ascii": world.ascii_map(game, explored),
                "nearest": world.nearest(game, explored, cfg.judge_world_radius),
                "next_step": world.next_step(game, stations, explored),
                "map_claims": "(MAP written by the game: not graded)" if cfg.code_facts else claims.text(),
                "notes_view": world.view_note(view),
                "map_check": claims.score,
                "map_claim_counts": {"correct": claims.correct, "wrong": claims.wrong, "invented": claims.invented,
                                     "unchecked": claims.unchecked},
            }
            if cfg.code_facts:
                is_guided = bool(getattr(cfg.taskset, "guide", False)) or cfg.floor_guide
                check = check_plan(game, explored, sections["PLAN"], view=view,
                                   brief=brief_start["text"] if cfg.plan_brief and brief_start and brief_start["text"] else None,
                                   next_check=cfg.plan_next, guided=is_guided)
                judge_inputs.update({"plan_on_goal": check.on_goal, "plan_goal": check.goal, "plan_vital_first": check.vital_first,
                                     **({"plan_next": check.next, "plan_next_kind": check.next_kind, "plan_next_why": check.next_why}
                                        if cfg.plan_next else {}),
                                     "plan_feasible": check.feasible, "plan_on_path": check.on_path,
                                     "plan_on_track": check.on_track, "plan_target": check.target,
                                     "critical_path": check.critical, "plan_check": check.text(),
                                     "notes_judge": cfg.notes_judge, "judge_weight": cfg.judge_weight,
                                     "false_finding_penalty": cfg.false_finding_penalty,
                                     "findings_weight": cfg.findings_weight, "findings_count": count_findings(sections["FINDINGS"]),
                                     "turns_lost": wasted.as_dict() if wasted is not None else {},
                                     "turns_lost_total": wasted.total if wasted is not None else 0,
                                     "turns_lost_of": wasted.steps(sum(actions.values())) if wasted is not None else 0})
        achievements = sorted(game.achievements)
        delta = game.achievement_score - score_before  # Craftax's 1/3/5/8 reward of this segment's unlocks
        score = total if cfg.reward == "return" else game.achievement_score
        state_points, state_parts = (world.state_value(game, explored, cfg.state_any_floor) if segmented else (0.0, {}))
        # on_death = "end": the death that ended the segment is a death like a respawned one, and the game is
        # over, so nothing it held is worth state points (else dying would cost nothing in these two terms)
        ended_dead = segmented and end == "died"
        if ended_dead:
            state_points, state_parts = 0.0, {k: 0.0 for k in state_parts}
        state_reward = max(0.0, state_points - state_before) if cfg.state_value_delta else state_points
        ladder_delta = 0.0
        if segmented and not ended_dead and cfg.depth_ladder_points > 0.0 and ladder_dist_start is not None:
            ladder_dist_end = world.open_seen_ladder_dist(game, explored, floor_start)
            if ladder_dist_end is not None:
                ladder_delta = float(ladder_dist_start - ladder_dist_end)
        kills_end = world.ladder_kills(game)
        depth_points, depth_parts = (world.depth_points(kills_start, kills_end, floor_start, game.floor, max_floor,
                                                        cfg.depth_descent_points, cfg.depth_reach_points,
                                                        ladder_delta=ladder_delta, ladder_points=cfg.depth_ladder_points)
                                     if segmented else (0.0, {}))
        bird_facts: dict[str, Any] | None = None
        bird_code_val: float = 0.0
        bird_code_parts: dict[str, float] = {}
        if segmented and bird_start is not None:
            bird_end = bird.bird_state_summary(game, explored)
            f0_kills_added = (max(0, int(kills_end[floor_start]) - int(kills_start[floor_start]))
                              if 0 < floor_start < len(kills_end) else 0)
            f0_exp_end = int(np.asarray(explored[floor_start]).sum()) if 0 <= floor_start < len(explored) else None
            bird_facts = bird.bird_code_facts(
                bird_start, bird_end, ach_delta=float(delta), kills_added=f0_kills_added,
                max_floor=max_floor, deaths=len(deaths) + int(ended_dead),
                dark_uncovered=dark_uncovered, explored_f0_end=f0_exp_end,
            )
            bird_code_val, bird_code_parts = bird.bird_code_score(
                bird_facts, weights=cfg.bird_code_weights, include_ach=cfg.bird_code_include_ach,
            )
        bird_mem_facts = (
            bird.bird_mem_end_facts(bird_mem_start, game, explored, died=bool(deaths) or ended_dead)
            if (segmented and bird_mem_start is not None)
            else None
        )
        if segmented:
            reward = delta
            trace.record_reward("progress", reward, cfg.progress_weight)
            if cfg.bird_code_weight > 0 and bird_facts is not None:
                trace.record_reward("bird_code", bird_code_val, cfg.bird_code_weight)
            if cfg.bird_mem_use_weight > 0 and bird_mem_facts is not None and bird_mem_facts["code_score"] is not None:
                trace.record_reward("bird_mem_use", float(bird_mem_facts["code_score"]), cfg.bird_mem_use_weight)
            if cfg.state_weight > 0 and not (cfg.state_surface_only and floor_start > 0):
                trace.record_reward("state", state_reward, cfg.state_weight)
            if cfg.depth_weight > 0:
                trace.record_reward("depth", depth_points, cfg.depth_weight)
            if cfg.death_weight > 0:
                trace.record_reward("deaths", -float(len(deaths) + ended_dead), cfg.death_weight)
            if cfg.light_weight > 0:
                trace.record_reward("light", float(dark_uncovered), cfg.light_weight)
            if cfg.memory_weight > 0 and memory_checked is not None:
                trace.record_reward("memory", memory_checked.score, cfg.memory_weight)
            if cfg.rule_weight > 0 and rules_done is not None and rules_done["score"] is not None:
                trace.record_reward("rules", rules_done["score"], cfg.rule_weight)
        else:
            reward = score / glyph.MAX_RETURN - cfg.death_penalty * len(deaths)
            trace.record_reward(f"craftax_{cfg.reward}", reward, 1.0)
        trace.record_metrics(
            {
                "achievements_unlocked": float(len(achievements)),
                "total_env_reward": total,
                "achievement_score": game.achievement_score,
                "deaths": float(len(deaths)),
                **({"rules_live": float(len(rules_start)), "rules_fired": float(sum(t["fired"] for t in rules_done["tally"].values())),
                    "rules_shown": float(rules_done["shown"]), "rule_lines": float(rule_lines),
                    "rules_closed": float(len(rules_done["occasions"])),
                    **({"rules_score": float(rules_done["score"])} if rules_done["score"] is not None else {})}
                   if rules_done is not None else {}),
                **({"world_brief_version": float(brief_start["version"]),
                    **({"world_board_landmarks": float(len(brief.board_of(brief_start)["landmarks"])),
                        "world_board_lessons": float(len(brief.board_of(brief_start)["lessons"]))}
                       if cfg.world_brief_mode == "board" else {})} if brief_start is not None else {}),
                "forfeits": float(sum(forfeits.values())),
                "first_try_forfeits": float(sum(first_try.values())),
                "forfeit_penalized": float(forfeit_penalized),
                "notes_penalized": float(notes_penalized),
                "valid_action_rewarded": float(valid_action_rewarded),
                "valid_action_unrewarded": float(valid_action_unrewarded),
                "valid_action_useful": float(valid_action_useful),
                "valid_action_bonus_total": float(valid_action_total),
                **memory_metrics(memory, memory_before),
                **({"floor_guide_notes": float(floor_noted["shown"])} if cfg.floor_guide else {}),
                **({"rules_lines": float(len(rules.lines())), "rules_new": float(len(rules.lines()) - rules_before),
                    "rules_done": float(len(rules.done))} if rules is not None else {}),
                **({"memory_claims_ok": float(memory_checked.ok), "memory_claims_wrong": float(memory_checked.wrong),
                    "memory_check": memory_checked.score, "memory_place_lines": float(memory_checked.place_lines),
                    "memory_repeated_lines": float(memory_checked.repeated_lines)} if memory_checked is not None else {}),
                "action_retries": float(retries),
                "action_retry_rescued": float(retry_saved),
                "actions_from_reasoning": float(from_reasoning),
                "survived": 1.0 if game.health > 0 else 0.0,
                "max_floor": float(max_floor),
                "turns": float(turns),
                "actions": float(sum(actions.values())),
                "game_steps": float(game.turn),
                **tracker.metrics(),
                **({
                    "depth": float(depth),
                    "continues": float(continues),
                    "achievement_reward_delta": float(delta),
                    "state_value": float(state_points),
                    "segment_achievements": float(len(set(achievements) - set(achievements_before))),
                    "notes_chars": float(len(notes or "")),
                    "notes_masked_replies": float(notes_masked["turn"] + notes_masked["mid"]),
                    "notes_masked_mid": float(notes_masked["mid"]),
                    "notes_masked_tokens": float(notes_masked["tokens"]),
                    "notes_retried": float(notes_retried),
                    "plan_places_fixed": float(len(plan_fixes)),
                    **{f"notes_retry_{r}": float(notes_retried and retry_reason == r) for r in NOTES_RETRY_REASONS},
                    "notes_format": notes_format(
                        sections,
                        (STATE_SECTIONS if findings else STATE_SECTIONS_NO_FINDINGS) if cfg.notes_state
                        else (PLAN_SECTIONS if findings else ("PLAN", "SURVIVAL")) if cfg.code_facts else SECTIONS,
                    ),
                    "explored_cells": float(explored.sum()),
                    "lit_new_below": float(int(explored[1:].sum()) - lit_below_start),
                    "dark_uncovered": float(dark_uncovered),
                    **({"bird_code_score": float(bird_code_val),
                        **{f"bird_code_{k}": float(v) for k, v in bird_code_parts.items()}}
                       if bird_facts is not None else {}),
                    **({"bird_mem_unseen": float(bird_mem_facts["unseen_count"]),
                        "bird_mem_reached": float(len(bird_mem_facts["reached_high"]) + len(bird_mem_facts["reached_useful"])),
                        "bird_mem_approached": float(len(bird_mem_facts["approached"])),
                        **({"bird_mem_code_score": float(bird_mem_facts["code_score"])}
                           if bird_mem_facts["code_score"] is not None else {})}
                       if bird_mem_facts is not None else {}),
                    "map_check": float(judge_inputs.get("map_check", 0.0)),
                    "map_claims_correct": float(judge_inputs["map_claim_counts"]["correct"]),
                    "map_claims_invented": float(judge_inputs["map_claim_counts"]["invented"]),
                } if segmented else {}),
            }
        )
        if write_info is not None:
            # places: the KNOWN PLACES and event log its notes turn showed (what a brief of this branch may name)
            write_info.update(facts=seg_facts, achievements=sorted(game.achievements), floor=int(game.floor), places=facts or "")
        code_board_obs = (
            brief.extract_code_board_obs(game, explored, map_before=map_start, item_map_before=item_map_start)
            if (segmented and self.board_writes_on() and cfg.world_board_code_ml and explored is not None)
            else None
        )
        info = {
            **({"rules": rules_done} if rules_done is not None else {}),
            **({"write": write_info} if write_info is not None else {}),
            **({"code_board_obs": code_board_obs} if code_board_obs is not None else {}),
            "achievements": achievements,
            "unlocked_at": unlocked_at,
            "turns": turns,
            "actions": sum(actions.values()),
            "game_steps": game.turn,
            "ended_by": end,
            "seed": seed,
            "max_floor": max_floor,
            "deaths": deaths,
        }
        if segmented:
            search_code = world.search_value(game, explored, game.achievement_score, cfg.state_any_floor, cfg.search_depth_weight,
                                             cfg.search_explore_weight, cfg.search_vitals_weight)
            info.update({
                # the segment's place in the search (what the tree sampler reads)
                "node_id": trace_id, "parent": node.get("id"), "depth": depth, "branch": node.get("branch"),
                "group_key": group_key(node), "continues": continues, "final_goal_reached": end == "won",
                "state_path": state_path, "state_sha256": state_sha, "state_bytes": state_bytes,
                "summary": summary, "record": record, "notes": notes, "notes_sections": sections,
                **({"notes_written": notes_written, "plan_places_fixed": plan_fixes} if plan_fixes else {}),
                "notes_retry_reason": retry_reason if notes_retried else None,
                "notes_masked": notes_masked, "train_on_notes": cfg.train_on_notes,
                "code_facts": cfg.code_facts, "facts": facts,
                # what the judges compare against (docs/craftax-segments-judge.md)
                "first_turn": first_turn, "achievements_before": achievements_before,
                "achievement_reward_delta": delta, "achievement_score_before": float(score_before),
                "state_value": float(state_points), "state_parts": state_parts,
                "depth_points": float(depth_points), "depth_parts": depth_parts,
                **({"bird_code_score": float(bird_code_val), "bird_code_parts": bird_code_parts,
                    "bird_facts": bird_facts} if bird_facts is not None else {}),
                **({"bird_mem_facts": bird_mem_facts} if bird_mem_facts is not None else {}),
                "search_value": search_code + cfg.judge_search_weight * PROSPECT_NEUTRAL,
                "search_value_code": search_code,
                "explored_below": world.explored_below(explored, game.floor),
                "depth_progress": world.depth_progress(game, explored),
                "events": events[:80], "stations": stations,
                "floor": game.floor, "position": list(game.position), "actions_hist": dict(actions),
                "start_floor": floor_start,
                "lesson_before": node.get("lesson"),  # the lesson of the earlier tries, in this branch's system prompt
                # the earlier tries from this saved game that the tree sampler put into the system prompt
                "tries_shown": sum(map(len, node.get("attempts") or ())) + sum((node.get("attempt_tally") or {}).values()),
                **({"attempt": attempt_record(
                    floor_start=floor_start, floor_end=game.floor, turns=turns, death=first_death,
                    deaths=len(deaths) + ended_dead, events=timeline.items,
                    unlocked=sorted(set(achievements) - set(achievements_before)))} if cfg.attempt_record or cfg.lesson else {}),
                "forfeit_kinds": dict(tracker.kinds), "ended_at": time.time(), **judge_inputs,
                "adherence_digest": adherence.digest() if adherence is not None else None,
                "parent_plan_score": parent_plan_score,
                "target_progress": _target_progress(target_start, game, explored, achievements_before),
            })
            if traj_rows is not None:
                record_end = record or game_record(game, stations=stations, record_stations=cfg.record_stations, depth=depth,
                                                   first_turn=first_turn, deaths=deaths, death_inventory=cfg.death_inventory)
                info["trajectory"] = {**traj_start, "turn_log": turn_log_text(traj_rows), "record_end": record_end}
                if rules_done is not None:
                    info["trajectory"]["rules_fired"] = rulebook.fired_text(rules_done["occasions"], {r["id"]: r for r in rules_start})
                if cfg.trajectory_condition > 0:
                    info["trajectory"]["condition"] = condition_of(game.snapshot(), len(deaths) + ended_dead)
                if cfg.trajectory_light and traj_light:
                    info["trajectory"]["light"] = {
                        "lit": sum(traj_light) / len(traj_light), "dark_half": sum(x < 0.5 for x in traj_light) / len(traj_light),
                        "torches": traj_torches, "new_cells": int(explored.sum()) - traj_cells, "replies": len(traj_light)}
                if cfg.trajectory_depth or self.board_writes_on():
                    info["trajectory"]["depth_end"] = (f"{world.depth_status(game, explored)}; deepest floor reached this segment: "
                                                       f"F{max_floor}; new cells seen this segment: {int(explored.sum()) - traj_cells}")
                if cfg.trajectory_full:
                    info["trajectory"]["around_end"] = world.surroundings(game, explored)
                    info["trajectory"]["way_down"] = world.way_down(game, explored, *traj_way)
                if guide_track is not None:
                    info["trajectory"]["guide_check"] = guide_check.check_text(
                        game, guide_track["floor"], guide_track["start"], guide_check.state(game), guide_track["descents"],
                        guide_track["sleeps"], len(deaths) + ended_dead)
                if cfg.trajectory_notes_grade:
                    cap, warn = notes_crisis_cap(
                        notes, sections["PLAN"], game.snapshot()["vitals"], glyph.achievement_names(),
                        achievements=set(achievements), cap_vital_topping=cfg.trajectory_bird,
                    )
                    info["trajectory"]["notes_end"] = (notes or "").strip()[:900]
                    if cap is not None:
                        info["trajectory"]["notes_cap"] = cap
                    if warn:
                        info["trajectory"]["notes_warn"] = warn
                if cfg.trajectory_bird and bird_facts is not None:
                    info["trajectory"]["bird_mode"] = True
                    info["trajectory"]["bird_facts"] = bird_facts
                    info["trajectory"]["bird_mask_leave"] = cfg.trajectory_bird_mask_leave
                    info["trajectory"]["bird_caps"] = cfg.trajectory_bird_caps
                    if cfg.trajectory_bird_mem_use and bird_mem_facts is not None and bird_mem_facts.get("has_content"):
                        info["trajectory"]["bird_mem_use"] = True
                        info["trajectory"]["bird_mem_facts"] = bird_mem_facts
        trace.info["craftax"] = info
        if cfg.episode_log:
            line = {
                "start": started,
                "end": time.time(),
                "return": total,
                "achievement_score": game.achievement_score,
                "reward": reward,
                "deaths": deaths,
                "achievements": achievements,
                "unlocked_at": unlocked_at,
                "turns": turns,  # model replies
                "game_steps": game.turn,  # actions played + forfeited turns; unlocked_at and deaths count these
                "actions_played": sum(actions.values()),
                "actions_per_turn": {str(k): v for k, v in sorted(per_turn.items())},
                "forfeits": dict(forfeits),
                "first_try_forfeits": dict(first_try), "action_retries": retries, "action_retry_rescued": retry_saved,
                "actions_from_reasoning": from_reasoning,
                **tracker.log(),
                "actions": dict(actions),
                "ended_by": end,
                "survived": game.health > 0,
                "max_floor": max_floor,
                "seed": seed,
                "trace_tokens": trace.num_total_tokens,
                "prompt_tokens": prompt_tokens,  # segment_tokens_play: the first prompt, outside the play budget (else 0)
                **({"memory": {"tokens": {k: memory_tokens(v) for k, v in memory.entries.items()}, "ops": dict(memory.stats),
                               "entries": dict(memory.entries), "check": memory_checked.log()}} if memory is not None else {}),
                **({"rules": rules.lines()} if rules is not None else {}),
                **({"rule_book": rules_done} if rules_done is not None else {}),  # tally, occasions (shown / done), score
                **({"write": write_info} if write_info is not None else {}),
                **({"trajectory": info["trajectory"]} if cfg.trajectory_keep and info.get("trajectory") else {}),
                "task": "craftax",
            }
            if segmented:
                line.update({k: info[k] for k in (
                    "node_id", "parent", "depth", "branch", "continues", "final_goal_reached", "state_path", "first_turn",
                    "achievements_before", "achievement_reward_delta", "events", "stations", "floor", "position",
                    "notes", "record", "notes_retry_reason", "record_before", "map_ascii", "nearest", "next_step",
                    "map_claims", "map_check", "map_claim_counts", "actions_hist", "forfeit_kinds", "adherence_digest",
                    "parent_plan_score", "code_facts", "facts", "plan_feasible", "plan_on_path", "plan_on_track",
                    "plan_on_goal", "plan_goal", "plan_vital_first", "plan_next", "plan_next_kind", "plan_next_why",
                    "plan_target", "critical_path", "plan_check", "findings_count", "turns_lost", "turns_lost_total",
                    "turns_lost_of", "achievement_score_before", "state_value", "state_parts", "depth_points", "depth_parts", "target_progress", "attempt", "start_floor",
                    "search_value_code", "notes_written", "plan_places_fixed",
                    "tries_shown", "lesson_before") if k in info}
                    | {"state_bytes": state_bytes, "explored_cells": int(explored.sum()),
                                  "lit_new_below": int(explored[1:].sum()) - lit_below_start, "dark_uncovered": dark_uncovered})
            with open(cfg.episode_log, "a") as f:
                f.write(json.dumps(line) + "\n")
            if logging_turns:
                payload = {
                    "node_id": trace_id if segmented else None, "parent": node.get("id") if segmented else None,
                    "depth": depth, "seed": seed, "max_turns": max_turns, "first_turn": first_turn,
                    "start_state_sha256": node.get("state_sha256"), "start_hash": start_hash,
                    "on_death": cfg.on_death, "death_inventory": cfg.death_inventory,
                    "respawn_safe_radius": cfg.respawn_safe_radius if cfg.respawn_safe else None,
                    "forfeit_mode": cfg.forfeit_mode, "ended_by": end, "end_turn": game.turn,
                    "end_pos": turn_log.where(game), "end_hash": turn_log.state_hash(game),
                    "turns": turn_rows, "notes": notes_rows,
                }
                path = os.path.join(turn_log.directory(cfg.episode_log), f"{trace_id}.json.gz")
                try:
                    await asyncio.to_thread(turn_log.write, path, payload)
                except OSError as exc:  # a full disk must not kill the rollout
                    logger.warning("turn log %s: %s", path, exc)
        out = {**info, "trace": trace, "reward": float(getattr(trace, "reward", reward))}
        if segmented:
            out["beam_score"] = self._beam_score(out)
        return out


class CraftaxTaskset(vf.Taskset[CraftaxTask, CraftaxConfig]):
    def load(self) -> Iterator[CraftaxTask]:
        cfg = self.config
        base = cfg.seed + (1_000_000 if cfg.split == "eval" else 0)
        system = glyph.system_prompt(cfg.enable_reasoning, cfg.max_output_tokens, cfg.forfeit_mode, cfg.respawn, cfg.max_actions_per_turn,
                                     action_example=cfg.action_example, visible_list=cfg.visible_list, recipes=cfg.recipes,
                                     vitals_rule=cfg.vitals_rule, guide=cfg.guide)
        for i in range(cfg.num_examples):
            # Prompt-less: the env opens the episode with the first observation of the
            # world it builds, so loading stays instant.
            yield CraftaxTask(
                CraftaxData(
                    name=f"craftax#{cfg.split}{i}",
                    prompt=None,
                    system_prompt=system,
                    info={
                        "seed": base + i, "episode_idx": i, "split": cfg.split, "reasoning": cfg.enable_reasoning,
                        "max_actions": cfg.max_actions_per_turn,
                        "action_example": cfg.action_example,
                        "visible_list": cfg.visible_list,
                        "recipes": cfg.recipes,
                        # what the tree sampler reads (samplers/tree.py): where the segment's info is and
                        # how a child's prompt introduces the summary, so it matches continuation_prompt
                        "segments": {"info_key": "craftax", "continuation_header": CONTINUATION_HEADER,
                                     "empty_summary": "(no record or notes were written)"},
                    },
                ),
                cfg.task,
            )
