"""Segments for craftax-env: the game record, the notes turn and the continuation prompt.

docs/craftax-segments-judge.md is the design. A segment is one episode: it restores the
game a previous segment saved, plays until the cut, asks the policy for notes in the same
session, and saves the game. The next segment's protected first message is the system
prompt, a header, then the `summary`: the game's own record of the state at the cut plus
the policy's notes. The tree sampler (prime_rl ... samplers/tree.py) builds that prompt
itself from ``trace.info["craftax"]["summary"]``, with ``CONTINUATION_HEADER`` as its
``summary_header``; the in-env beam builds it with ``continuation_prompt``.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from craftax_env.glyph import FLOOR_NAMES, FURNACE_BLOCK, TABLE_BLOCK, place

NOTES_PROTOCOL = """\
SEGMENTS
This game is played in segments of about 100 turns. On every normal turn, reply with one \
action as described above. When a message starts with "END OF SEGMENT", the game is paused \
and no action will be played: reply only with your notes for the next segment, inside \
<notes>...</notes>, and no <action> tag. The next segment starts from the same world with a \
fresh context that holds only this system prompt, the game's record of your state and those \
notes."""

CONTINUATION_HEADER = (
    "You are continuing a game already in progress. Below is the game's own record of your state, "
    "then the notes you wrote at the end of the previous segment of this same game; the world is "
    "exactly as you left it."
)

NOTES_OPENER = ("END OF SEGMENT. The game is paused: below is the last observation, then what to write. "
                "This reply is your notes, not a game turn.")

SUMMARY_PROMPT = """\
Your notes for the next segment. This reply is not a game turn: no action will be played, \
and the observation above is shown only so you can write your notes. The game continues from \
exactly this state in a fresh context, which will show the game's own record of your state \
(floor, position, vitals, inventory, equipment, XP, spells, achievements, deaths, the stations \
you placed), so do not copy it. Write what the record cannot hold, inside <notes>...</notes>, \
under these four headers:

MAP: one line per place that matters (water, trees, stone, coal, iron, diamond, sapphire, ruby, \
ladders, chests, fountains, enchantment tables, lava, where enemies gather). For a place in the \
[Grid] above, write its (row,col) in that grid: row 0 is the grid's top line, col 0 its first \
character, and you are the arrow at (4,5). For a place you saw earlier but cannot see now, write \
its direction and rough distance from you instead, e.g. "about 10 tiles west". Only places you \
actually saw.

FINDINGS: up to 5 facts you learned in this segment that the rules do not state, each tied to \
something that happened: what a failed craft or placement needed, what hurt or killed you and \
where, which actions did nothing. No general advice.

PLAN: 2 to 4 numbered subgoals in order, one per line: \
`N. <achievement or item count> at <place, or a direction to search> - done when <what the HUD will show>`. \
Plan only achievements that are not in [Achievements already unlocked] above, or item counts you \
do not hold yet.

SURVIVAL: one or two rules, each `if <vital or condition> then <what to do, where>`.

An example from a different game (its places and facts are not yours, do not copy them):
<notes>
MAP:
- table (5,3)
- stone (2,7) and (3,8)
- water (8,1)
- coal (0,9), behind the stone
- trees: a forest about 12 tiles east
FINDINGS:
1. make stone pickaxe failed at turn 41: it needs 1 wood and 1 stone, and I had no wood.
2. A zombie hit me twice at night on the open grass east of the table (HP 9 to 5).
PLAN:
1. 2 wood at the forest about 12 tiles east - done when Wood:2
2. make_stone_pickaxe at the table (5,3) - done when the HUD shows a stone pickaxe
3. collect_coal at (0,9) - done when Coal:1
SURVIVAL:
if drink < 4 then drink at the water (8,1)
if it is night then wall in with stone next to the table and sleep
</notes>

Be factual and specific. Reply with <notes>...</notes> only, no <action> tag."""

PLAN_SECTIONS = ("FINDINGS", "PLAN", "SURVIVAL")
"""The notes' sections under `code_facts`: the game writes the places and the event log itself."""

PLAN_PROMPT = """\
Your notes for the next segment. This reply is not a game turn: no action will be played. \
The game continues from exactly this state in a fresh context, which will show the game's own \
record of your state, the KNOWN PLACES, TURNS LOST and EVENT LOG above, so do not copy any of \
them. Write only what the game cannot: what you will do and why, inside <notes>...</notes>, under \
these three headers:

FINDINGS: at most 2 lessons, one line each, and only for something that really cost you this \
segment: `N. <what went wrong, with its turn or place> because <the cause> -> <the fix> (in PLAN k or SURVIVAL k)`. \
If TURNS LOST counts 10 or more lost turns, finding 1 explains its first (largest) line. The cause \
must be what really happened in this game (the event log and the game's messages show it), not a \
guess about the rules. Carry each fix out in the plan: in how a subgoal is done (the way you go, \
what you face first) or as a SURVIVAL rule, and name where at the end. Do not add a subgoal just \
for a fix. No general advice, and no finding for its own sake: "none" is a normal answer when \
nothing worth a lesson happened.

PLAN: 2 to 4 numbered subgoals in order, one per line: \
`N. <achievement or item count> at <place> - done when <what the HUD will show>`. \
Take every place from KNOWN PLACES as written there, F<floor> (row,col); for something never \
seen, give a direction to search. Subgoal 1 is the step that is marked "needed next" unless a \
vital or a danger comes first, and then say so; your fixes change how you do the subgoals, not \
which comes first. Plan only achievements that are not in \
[Achievements already unlocked], or item counts you do not hold yet, and make sure each subgoal \
has its tools and station from the inventory or an earlier subgoal.

SURVIVAL: one or two rules, each `if <vital or condition> then <what to do, where>`, with places \
from KNOWN PLACES.

An example from a different game (its places and facts are not yours, do not copy them):
<notes>
FINDINGS:
1. Turns 30-52: 14 moves blocked by water near F0 (18,30) because I kept walking west into the lake -> walk around it by the south shore (in PLAN 1)
2. Turns 60-75: zombies hit me on open grass at night far from the table -> be at the table by dusk (in SURVIVAL 2)
PLAN:
1. 2 wood from the trees near F0 (22,31), going by the south shore of the lake - done when Wood:2
2. make_stone_pickaxe at the table F0 (25,30) - done when the HUD shows a stone pickaxe
3. collect_iron at F0 (14,36) - done when Iron:1
SURVIVAL:
if drink < 4 then drink at the water F0 (27,26)
if it is night then wall in with stone next to the table F0 (25,30) and sleep
</notes>

Be specific. Reply with <notes>...</notes> only, no <action> tag."""

PLAN_PROMPT_NO_FINDINGS = 'Your notes for the next segment. This reply is not a game turn: no action will be played. The game continues from exactly this state in a fresh context, which will show the game\'s own record of your state, the KNOWN PLACES, TURNS LOST and EVENT LOG above, so do not copy any of them. Write only what the game cannot: what you will do and why, inside <notes>...</notes>, under these two headers:\n\nPLAN: 2 to 4 numbered subgoals in order, one per line: `N. <achievement or item count> at <place> - done when <what the HUD will show>`. Take every place from KNOWN PLACES as written there, F<floor> (row,col); for something never seen, give a direction to search. Subgoal 1 is the step that is marked "needed next" unless a vital or a danger comes first, and then say so. Plan only achievements that are not in [Achievements already unlocked], or item counts you do not hold yet, and make sure each subgoal has its tools and station from the inventory or an earlier subgoal.\n\nSURVIVAL: one or two rules, each `if <vital or condition> then <what to do, where>`, with places from KNOWN PLACES.\n\nAn example from a different game (its places and facts are not yours, do not copy them):\n<notes>\nPLAN:\n1. 2 wood from the trees near F0 (22,31), going around the lake by its south shore - done when Wood:2\n2. make_stone_pickaxe at the table F0 (25,30) - done when the HUD shows a stone pickaxe\n3. collect_iron at F0 (14,36) - done when Iron:1\nSURVIVAL:\nif drink < 4 then drink at the water F0 (27,26)\nif it is night then wall in with stone next to the table F0 (25,30) and sleep\n</notes>\n\nBe specific. Reply with <notes>...</notes> only, no <action> tag.'
"""PLAN_PROMPT without the FINDINGS section (`notes_findings = False`, 2026-11-09): the game already writes
the event log and the turns lost, and the model's causes were mostly invented mechanics."""


_NO_DIRECTION = (
    ("because I kept walking west into the lake -> walk around it by the south shore (in PLAN 1)",
     "because I kept walking into the lake -> walk around it along the shore (in PLAN 1)"),
    ("going by the south shore of the lake - done when Wood:2", "going around the lake along its shore - done when Wood:2"),
    ("going around the lake by its south shore - done when Wood:2", "going around the lake along its shore - done when Wood:2"),
    ("for something never seen, give a direction to search.",
     "for something never seen, give the direction to search: toward ground you have not seen yet, and a different "
     "one when your last search that way found nothing."),
)


def plan_prompt_no_direction(prompt: str) -> str:
    """The notes request without a compass direction in its example, and with the search direction tied to what
    was not seen yet (`plan_no_default_direction`). The example said "south" twice and "west" once and nothing
    else; 92% of the direction words in 3,840 plans were "south" (10,651 of 11,638; Mila chain-vittorch,
    2026-12-10), toward the unseen ladder as often as away from it."""
    n = 0
    for old, new in _NO_DIRECTION:
        n += prompt.count(old)
        prompt = prompt.replace(old, new)
    if n < 2 or re.search(r"\b(?:north|south|east|west)\b", prompt, re.IGNORECASE):
        raise ValueError("plan_prompt_no_direction: the notes request changed, update _NO_DIRECTION")
    return prompt


PLAN_RETRY = """\
END OF SEGMENT, still: the game is paused and no action will be played now. Write the notes \
for the next segment inside <notes>...</notes>, under the headers FINDINGS, PLAN and SURVIVAL as \
asked above, with places as KNOWN PLACES writes them. Do not output an <action> tag."""

PLAN_RETRY_NO_FINDINGS = PLAN_RETRY.replace("the headers FINDINGS, PLAN and SURVIVAL", "the headers PLAN and SURVIVAL")

STATE_SECTIONS = ("FINDINGS", "PLAN", "STATE")
STATE_SECTIONS_NO_FINDINGS = ("PLAN", "STATE")
"""The notes' sections under `notes_state`."""
_STATE_DESC_RULEBOOK = (
    "STATE: one or two lines of what only this branch knows and the game's record will not show: work left half "
    "done and where, what you tried here that did not work, why you left the plan. Places from KNOWN PLACES. No "
    "general rules (`if ... then ...`): the game shows the rules that apply as [Rule ...] lines when their "
    'situation comes up. "none" is a normal answer.'
)
_STATE_DESC_PLAIN = (
    "STATE: one or two short lines of what only this branch knows right now and the game's record will not show: "
    "work left half done and where, what you just tried here that failed, or why you detoured from your plan. "
    'Places from KNOWN PLACES. Do not repeat world-wide lessons or landmarks here. "none" is a normal answer.'
)
_STATE = (
    ("(in PLAN k or SURVIVAL k)", "(in PLAN k)"),
    (" or as a SURVIVAL rule, and name where at the end.", ", and name where at the end."),
    ("SURVIVAL: one or two rules, each `if <vital or condition> then <what to do, where>`, with places from KNOWN PLACES.",
     _STATE_DESC_RULEBOOK),
    ("-> be at the table by dusk (in SURVIVAL 2)", "-> be at the table by dusk (in PLAN 2)"),
    ("SURVIVAL:\nif drink < 4 then drink at the water F0 (27,26)\n"
     "if it is night then wall in with stone next to the table F0 (25,30) and sleep",
     "STATE:\nthe wall west of the table F0 (25,30) is half built: 3 more stone close it\n"
     "the iron at F0 (14,36) is behind water: I tried the west side only"),
    ("the headers FINDINGS, PLAN and SURVIVAL", "the headers FINDINGS, PLAN and STATE"),
    ("the headers PLAN and SURVIVAL", "the headers PLAN and STATE"),
)

_PLAN_NEXT_RULE = (
    " Subgoal 1 must be ONE single concrete step you can take RIGHT NOW (never combine two targets or actions in "
    "subgoal 1). If food, drink, or energy is 2 or less, subgoal 1 MUST restore the lowest urgent vital first. "
    "Only make subgoal 1 a craft/placement if its materials and stations are already in hand; otherwise make "
    "subgoal 1 gathering one missing material or searching one unexplored direction (e.g. north/south/east/west) "
    "for it. Use subgoals 2-3 for the steps that follow."
)


def plan_prompt_next(prompt: str) -> str:
    """Align the notes request's PLAN instructions with `plan_check.next_step` (`env.plan_next`)."""
    anchor = "and make sure each subgoal has its tools and station from the inventory or an earlier subgoal."
    if anchor not in prompt:
        return prompt
    return prompt.replace(anchor, anchor + _PLAN_NEXT_RULE, 1)


# --- the policy writes the rule book and the world brief (`memory_writer = "policy"`, 2026-12-15) ---------
# One more reply after the notes: the notes keep what this branch needs next, this reply is what outlives it.
# It is paid on its own (the ``write`` term, not compared within the sibling group): +1 for a rule or brief the
# game's checks and the reviewer accept, which then enters; 0 for "none", "keep" and anything refused; -1 for a
# line the game cannot read or that the game contradicts.
WRITE_EXAMPLE_RULE = "when energy<=2 and no near enemy and near table | do SLEEP beside the table | done energy up 2 | within 12"
"""The request's example: a rule written as it is, in any wording of its numbers, earns nothing."""
WRITE_RULE = """\
RULE: ONE rule of this game, true in EVERY world (so it names no place), or "none". One line, and only the \
first RULE line is read:
`when <situation> | do <what to do, naming the game's ACTION> | done <what the game will show> | within <turns>`
- <situation> and <what the game will show> are conditions the game can check, in the language below, their parts \
joined by " and " (no "or"). The result is written as a change: `pickaxe up 1`, `drink up 1`, `kills up 1`. The \
situation is the moment the behaviour is needed: narrow, true a few times in a segment at most.
- A material is mined only with its pickaxe, so the situation says it is held (`near stone and pickaxe>=1`, \
`near iron and pickaxe>=2`).
- Write a rule only if this segment showed it: you were in that situation and doing it brought the result, or you \
did not do it and the event log shows what that cost. A rule that only sounds right earns nothing.
- The result must be something the game needs: a deeper floor, a kill, a tool or weapon, a low vital restored, a \
material you had none of, new ground seen or lit in the dark.
- Not a rule the RULE BOOK below already has in other words or with other numbers: that earns nothing.

{language}

RULE BOOK now (live and retired rules across all floors — do not repeat any of these):
{rules}
"""
WRITE_BRIEF = """\
BRIEF: this world's brief, read by every later segment on THIS map, or "keep". {ask} Three lines, at most {words} words:
MILESTONE: begins with the game's name of the next floor this world has NOT reached{next}{tools}, then what it takes \
and where, if you know.
BLOCKERS: what stopped or killed you on the way to it in this segment, as facts of what happened. No number of turns \
or moves that you cannot read in the event log; a guess written as a fact counts against you.
BRING: what to hold or restore before going for it (tools, torches, vitals).
Places only as KNOWN PLACES writes them, F<floor> (row,col): a place you have not seen has no place to give. A \
ladder's place only if you saw that ladder (a ladder UP is not the way down).

WORLD BRIEF now:
{brief}
"""
WRITE_PROMPT = """\
MEMORY. One more reply before the next segment, and again not a game turn: no action will be played. Your notes \
serve your own next segment; what you write here is kept for other games. A reviewer who sees the whole map checks \
it against what happened in this segment. Only a line that is new, true of this segment and useful is kept; "none" \
and "keep" are normal answers and cost nothing, a line the game cannot read or that is false counts against you.

{parts}
An example from a different game (its rule and places are not yours, do not copy them):
<memory>
{example}
</memory>

Reply with <memory>...</memory> only, no <action> tag."""
WRITE_EXAMPLE_BRIEF = ("BRIEF:\nMILESTONE: enter_gnomish_mines: 8 kills on F1 open its ladder; it is at F1 (30,12).\n"
                        "BLOCKERS: I went down with drink 2 and no sword, and two zombies near F1 (27,15) killed me at 5 of 8 kills.\n"
                        "BRING: a stone sword, drink and food above 6, 2 torches.")
WRITE_EXAMPLE_BRIEF_F0 = ("BRIEF:\nMILESTONE: enter_dungeon: the open ladder down is at F0 (30,12).\n"
                           "BLOCKERS: I walked to it with no pickaxe and no sword, and a zombie near F0 (27,15) killed me on the way.\n"
                           "BRING: a stone pickaxe, a stone sword, food and drink above 6.")
"""The example for a world still on the surface: with the F1 example the base model wrote `enter_dungeon: 8 kills on F1
open its ladder; it is at F1 (29,27)` on F0 (live smoke 2026-12-15). Same two places as the other example."""
BRIEF_ASK_FIRST = "There is no brief yet: write the first one."
BRIEF_ASK_NEXT = ("Rewrite it only when its milestone has been reached, or when this segment saw a ladder down "
                  "whose place it lacks or has wrong; otherwise answer keep. Your brief replaces it whole: keep "
                  "every place and blocker of it that still holds, and add yours.")
WRITE_RETRY = """\
MEMORY, still: the game could not read your {part}: {why}. Write the memory reply again inside <memory>...</memory>, in \
the form asked above ("none" and "keep" are allowed). No <action> tag."""
_MEMORY = re.compile(r"<memory>(.*?)(?:</memory>|\Z)", re.DOTALL | re.IGNORECASE)
_NONE = re.compile(r"^\W*(?:none|no rule|keep|n/?a|nothing)\W*$", re.IGNORECASE)


def write_request(rules: str | None, brief: dict[str, Any] | None, language: str, words: int = 120,
                  next_floor: str | None = None, open_tools: list[str] | tuple[str, ...] | None = None) -> str:
    """The memory request. `rules`: the book's rows (live and retired across all floors; None: no rule is asked);
    `brief`: the world's brief as the segment read it, {"text": ...} (None: no brief is asked this time);
    `next_floor`: the floor entry this lineage has not reached (the base model copied the example's
    `enter_gnomish_mines` on F0 in a third of its first briefs, 2026-12-15); `open_tools`: main tools this lineage
    has not unlocked yet (None keeps the legacy example list; empty omits tool milestones)."""
    parts, example = [], []
    if rules is not None:
        parts.append(WRITE_RULE.format(language=language, rules=rules or "(none yet)"))
        example.append(f"RULE: {WRITE_EXAMPLE_RULE}")
    if brief is not None:
        if open_tools is None:
            tools = ", or of a tool it must make before going there (make_stone_pickaxe, make_stone_sword)"
        elif open_tools:
            tools = f", or of a main tool it has NOT unlocked yet ({', '.join(open_tools[:4])})"
        else:
            tools = ""
        parts.append(WRITE_BRIEF.format(ask=BRIEF_ASK_NEXT if brief["text"] else BRIEF_ASK_FIRST, words=words,
                                        brief=brief["text"] or "(none yet)", next=f" (here: {next_floor})" if next_floor else "",
                                        tools=tools))
        example.append(WRITE_EXAMPLE_BRIEF_F0 if next_floor == "enter_dungeon" else WRITE_EXAMPLE_BRIEF)
    return WRITE_PROMPT.format(parts="\n".join(parts), example="\n".join(example))


def read_write(content: str | None, reasoning: str | None = None) -> dict[str, str | None]:
    """The memory reply -> {"rule": its RULE line, "brief": its BRIEF lines}; "" for "none" / "keep", None for a
    part the reply does not hold. Read inside <memory> when the tag is there, else from the whole reply (and from
    the reasoning when the content is empty: the thinking sometimes holds the answer)."""
    text = content or ""
    if not text.strip() and reasoning:
        text = reasoning
    found = _MEMORY.findall(text)
    body = found[-1] if found else text
    out: dict[str, str | None] = {"rule": None, "brief": None}
    current = None
    for raw in body.splitlines():
        line = raw.strip().strip("`").strip()
        m = re.match(r"^(?:[-*#\s]*)(RULE|BRIEF)\s*:?\s*(.*)$", line, re.IGNORECASE)
        if m and (m.group(1).isupper() or line.lower().startswith(("rule:", "brief:"))):
            current = m.group(1).lower()
            out[current] = m.group(2).strip()
        elif current == "brief" and line:
            out["brief"] = f"{out['brief']}\n{line}".strip()
        elif current == "rule" and line and not out["rule"]:
            out["rule"] = line
    for k, v in out.items():
        if v is not None and (not v.strip() or _NONE.match(v.strip())):
            out[k] = ""
    return out


# --- additive single-world collaborative board (`world_brief_mode = "board"`) -----------------
BOARD_EXAMPLE_F0 = (
    "MILESTONE: enter_dungeon: down-ladder at F0 (30,12); craft stone pickaxe and sword first.\n"
    "LANDMARK: F0 (30,12): down-ladder to F1 (open)\n"
    "LESSON: zombies near F0 (27,15) killed me at night when unarmed; craft a sword before fighting."
)
BOARD_EXAMPLE_BELOW = (
    "MILESTONE: keep\n"
    "LANDMARK: F1 (29,18): fountain for drinking\n"
    "LESSON: orcs on F1 hit hard; engage only with a stone sword and HP>=6, and drink first."
)
BOARD_MILESTONE_FIRST = "There is no milestone yet: write the first one."
BOARD_MILESTONE_NEXT = ('Rewrite ONLY if the current milestone was reached or this segment saw the deepest floor\'s '
                        'down-ladder that MILESTONE lacks or has wrong; otherwise answer "keep".')
BOARD_SHAPLEY_NOTE = (
    " Other branches on this map are writing updates at the same time: prefer specific, durable insights "
    "from your own path (negative-space pruning, route workarounds, deep-floor tactics, world mechanics) over "
    "obvious basics that other branches will also report — never report transient mob sightings or single-try state."
)
BOARD_WRITE_PROMPT = """\
MEMORY. One more reply before the next segment, and again not a game turn: no action will be played. Your notes \
serve only your own next segment; what you write here updates this world's SHARED WORLD MEMORY, which every later \
try on THIS map reads at its start. A reviewer who sees the whole map scores each item you propose (0-3) and only \
grounded, new, useful items enter the shared memory. Answering "keep" or "none" is normal and costs nothing; \
invented places, false claims, or unreadable formatting count against you.{shapley_note}

Update any of these three slots with what THIS segment newly discovered (at most ONE line per slot; do NOT repeat \
anything already in WORLD MEMORY below):
MILESTONE: {milestone_ask} Begins with the game's name of the next floor this world has NOT reached{next}{tools}, \
then what it takes and where (if known), or "keep".
LANDMARK: at most ONE newly discovered PERMANENT map feature from this segment — `F<floor> (row,col): <what it is>` \
(e.g. down-ladder, chest, fountain, enchantment table, coal/iron/diamond/sapphire/ruby vein, water/lava barrier; \
NOT crafting tables or furnaces you placed) — or "none". Only places you actually saw (from KNOWN PLACES or your view).
LESSON: at most ONE concise world/floor lesson learned from what actually happened in this segment (a hazard, \
combat/survival lesson, blocked route, or what worked here), or "none". Do NOT repeat basic game rules already in \
CONFIRMED RULES, general filler, or invented turn counts.

WORLD MEMORY now:
{board}

An example from a different game (do not copy its places or facts):
<memory>
{example}
</memory>

Reply with <memory>...</memory> only, no <action> tag."""

BOARD_WRITE_RETRY = """\
MEMORY, still: the game could not read your memory reply ({why}). Write your reply inside <memory>...</memory> \
using the headers MILESTONE:, LANDMARK:, and LESSON: ("keep" and "none" are allowed). No <action> tag."""

BOARD_EXAMPLE_LESSON_F0 = (
    "LESSON: F0 water barrier along row 28 blocks south travel from (27,20); cross east past col 32 to reach unexplored ground."
)
BOARD_EXAMPLE_LESSON_BELOW = (
    "LESSON: F1 row-40 corridor west of (40,35) is a dead end with no ladder; explore north and light dark rooms with torches."
)
BOARD_WRITE_PROMPT_LESSONS_ONLY = """\
MEMORY. One more reply before the next segment, and again not a game turn: no action will be played. Your notes \
serve only your own next segment; what you write here updates this world's SHARED WORLD MEMORY, which every later \
try on THIS map reads at its start. MILESTONE and LANDMARKS are maintained automatically by the game — do NOT write \
them here. A reviewer who sees the whole map scores your LESSON (0-3) and only grounded, new, useful lessons enter \
the shared memory. Answering "none" is normal and costs nothing; invented places, false claims, or repeating existing \
lessons count against you.{shapley_note}

Write at most ONE line for LESSON with what THIS segment newly learned (do NOT repeat anything already in WORLD MEMORY below):
LESSON: at most ONE concise, durable world/floor lesson learned from what actually happened in this segment — prefer \
progression blockers, blocked-route workarounds, negative-space search pruning (areas confirmed to have no ladder), \
deep-floor/torch tactics, or world-specific mechanics (e.g. potion effects), or "none". Do NOT write transient mob \
sightings (e.g. "skeleton at (r,c)"), single-try inventory/position state ("I am stuck", "Wood:1"), basic crafting \
rules already in CONFIRMED RULES, general filler, or invented turn counts.

WORLD MEMORY now:
{board}

An example from a different game (do not copy its places or facts):
<memory>
{example}
</memory>

Reply with <memory>...</memory> only, no <action> tag."""

BOARD_WRITE_RETRY_LESSONS_ONLY = """\
MEMORY, still: the game could not read your memory reply ({why}). Write your reply inside <memory>...</memory> \
using the header LESSON: ("none" is allowed). No <action> tag."""


def board_write_request(
    board_text: str,
    *,
    has_milestone: bool,
    next_floor: str | None = None,
    open_tools: list[str] | tuple[str, ...] | None = None,
    code_ml: bool = False,
    shapley_prompt: bool = False,
) -> str:
    """The per-segment single-world memory update request (`world_brief_mode = "board"`)."""
    sn = BOARD_SHAPLEY_NOTE if shapley_prompt else ""
    if code_ml:
        return BOARD_WRITE_PROMPT_LESSONS_ONLY.format(
            board=board_text.strip() if board_text and board_text.strip() else "(none yet)",
            example=BOARD_EXAMPLE_LESSON_F0 if next_floor == "enter_dungeon" else BOARD_EXAMPLE_LESSON_BELOW,
            shapley_note=sn,
        )
    if open_tools is None:
        tools = ", or of a main tool not unlocked yet"
    elif open_tools:
        tools = f", or of a main tool it has NOT unlocked yet ({', '.join(open_tools[:4])})"
    else:
        tools = ""
    return BOARD_WRITE_PROMPT.format(
        milestone_ask=BOARD_MILESTONE_NEXT if has_milestone else BOARD_MILESTONE_FIRST,
        next=f" (here: {next_floor})" if next_floor else "",
        tools=tools,
        board=board_text.strip() if board_text and board_text.strip() else "(none yet)",
        example=BOARD_EXAMPLE_F0 if next_floor == "enter_dungeon" else BOARD_EXAMPLE_BELOW,
        shapley_note=sn,
    )


def read_board_write(
    content: str | None,
    reasoning: str | None = None,
    *,
    lessons_only: bool = False,
) -> dict[str, str | None] | None:
    """Parse `<memory>` delta reply -> {"milestone": str, "landmark": str, "lesson": str} ("" for keep/none),
    or None if no recognized slot header appeared at all (unreadable). With `lessons_only=True`, only LESSON is
    required (MILESTONE/LANDMARK lines, if still emitted by a resumed checkpoint, are ignored)."""
    text = content or ""
    if not text.strip() and reasoning:
        text = reasoning
    found = _MEMORY.findall(text)
    body = found[-1] if found else text
    out: dict[str, str | None] = {"milestone": None, "landmark": None, "lesson": None}
    current: str | None = None
    for raw in body.splitlines():
        line = raw.strip().strip("`").strip()
        if not line:
            continue
        m = re.match(r"^(?:[-*#\s]*)(?:\*\*)?(MILESTONE|LANDMARKS?|LESSONS?)(?:\*\*)?\s*:?\s*(?:\*\*)?\s*(.*)$",
                     line, re.IGNORECASE)
        if m:
            tag = m.group(1).lower()
            key = "milestone" if tag.startswith("milestone") else "landmark" if tag.startswith("landmark") else "lesson"
            current = key
            val = m.group(2).strip().lstrip("-* ").strip()
            if out[key] is None:
                out[key] = val
            elif val and not out[key]:
                out[key] = val
        elif current is not None and not out[current]:
            out[current] = line.lstrip("-* ").strip()
    if lessons_only:
        if out["lesson"] is None:
            return None
        v = out["lesson"].strip()
        return {"milestone": "", "landmark": "", "lesson": "" if (not v or _NONE.match(v)) else v}
    if all(v is None for v in out.values()):
        return None
    cleaned: dict[str, str | None] = {}
    for k, v in out.items():
        if v is None or not v.strip() or _NONE.match(v.strip()):
            cleaned[k] = ""
        else:
            cleaned[k] = v.strip()
    return cleaned


def notes_request_state(prompt: str, has_rule_book: bool = True) -> str:
    """A notes request (or its retry) with STATE in SURVIVAL's place (`notes_state`): the notes keep what only
    this branch knows (work left half done, what failed here, why it left the plan)."""
    for old, new in _STATE:
        prompt = prompt.replace(old, _STATE_DESC_PLAIN if (not has_rule_book and new == _STATE_DESC_RULEBOOK) else new)
    if "SURVIVAL" in prompt or "STATE" not in prompt:
        raise ValueError("notes_request_state: the notes request changed, update _STATE")
    return prompt


# --- the player's memory in the tree (player.memory, 2026-11-12) ------------------------
# The split: memory holds what only the model can write and what should outlive one segment
# (RULES, LESSONS); the notes hold the next segment's PLAN and SURVIVAL; the game writes places
# and state. The tag syntax lines are verifiers' MemoryConfig.prompt, unchanged.

MEMORY_PROMPT = """\
MEMORY
You have a memory that is kept for the whole game, across context resets: named entries (keys) of text. Edit it with tags in your reply, after your reasoning and before your action tags (tags inside your reasoning are ignored):
  <write key="NAME">text</write> adds text to the end of an entry (creates it if new)
  <rewrite key="NAME">text</rewrite> replaces the whole entry
  <replace key="NAME"><old>exact text</old><new>new text</new></replace> replaces every occurrence of the exact text
  <delete key="NAME">exact text</delete> removes that text; <delete key="NAME"/> removes the entry
  <read key="NAME"/> shows the entry's full text at the top of your next observation
Memory tags do not use up a turn. Every observation starts with a [Memory] line listing your keys and their sizes, then the results of your last edits. An entry holds at most {max_key_tokens} tokens: once it is full, an edit that makes it longer is not saved; free space with rewrite or delete.
Memory is optional: most turns need no edit.
WHY YOUR MEMORY MATTERS
The game is played in segments, and at the end of each one your whole context is reset. After a reset you keep three things: the game's own record (your state, the KNOWN PLACES, the last segment's event log), the short notes you write at the end of the segment (a plan for the next segment only), and your memory. Your memory is the only thing you write that lasts longer than one segment.
WHAT GOES IN YOUR MEMORY: two entries, one short line per fact.
  RULES: mechanics and recipes you confirmed by doing them in this game (what an action needs, what it gives).
  LESSONS: what failed and why, what hurt or killed you and where, mistakes you should not repeat.
NOT in your memory: places and positions (the game writes KNOWN PLACES for you), your plan (it goes in the notes), your vitals or inventory (the HUD shows them), step-by-step logs of your moves.
Write only what you saw happen in this game (the action feedback and the event log tell you), never a guess. Fix a wrong or outdated line with <replace> or <rewrite> instead of adding a new one.
After a context reset, read RULES and LESSONS before you act if they are not already shown."""
"""player.memory.prompt in the tree (replaces verifiers' default when the config leaves it unset)."""

MEMORY_TURN_NOTE = "You may also edit your memory in this reply if you learned a rule or a lesson worth keeping."

MEMORY_NOTES_REQUEST = """\
Before the notes, update your memory: what you learned in this segment and did not save is lost after this reply, and memory tags here cost no turn. Use the EVENT LOG and TURNS LOST above: add mechanics and recipes you confirmed to RULES, add what failed, hurt or killed you (and why) to LESSONS, and fix or delete lines that turned out wrong. A lasting danger goes to LESSONS; SURVIVAL in the notes is for the situation right now. Then add <read key="NAME"/> for each entry the next segment should start with.

Your reply has two parts, and it is not finished until the second one is written. No <action> tag.
<rewrite key="RULES">...</rewrite> (or write, replace, delete; then the same for LESSONS)
<read key="RULES"/>
<read key="LESSONS"/>
<notes>
PLAN:
...
SURVIVAL:
...
</notes>"""
"""The notes request's last paragraph under player.memory (it replaces the "Reply with <notes>... only" line)."""

_NOTES_ONLY = "Be specific. Reply with <notes>...</notes> only, no <action> tag."

# env.code_rules: the game writes CONFIRMED RULES, so the memory holds LESSONS only.
MEMORY_PROMPT_LESSONS = MEMORY_PROMPT.replace(
    "(your state, the KNOWN PLACES, the last segment's event log)",
    "(your state, the KNOWN PLACES, the CONFIRMED RULES, the last segment's event log)",
).replace(
    """WHAT GOES IN YOUR MEMORY: two entries, one short line per fact.
  RULES: mechanics and recipes you confirmed by doing them in this game (what an action needs, what it gives).
  LESSONS: what failed and why, what hurt or killed you and where, mistakes you should not repeat.
NOT in your memory: places and positions (the game writes KNOWN PLACES for you),""",
    """WHAT GOES IN YOUR MEMORY: one entry, one short line per lesson.
  LESSONS: what failed and why, what hurt or killed you and where, mistakes you should not repeat, what worked better.
NOT in your memory: recipes and what an action needs or gives (the game writes CONFIRMED RULES for you from what you did), places and positions (the game writes KNOWN PLACES for you),""",
).replace("read RULES and LESSONS before you act if they are not already shown", "read LESSONS before you act if it is not already shown")
assert "RULES:" not in MEMORY_PROMPT_LESSONS and "one entry" in MEMORY_PROMPT_LESSONS and "read LESSONS before" in MEMORY_PROMPT_LESSONS
"""player.memory.prompt under env.code_rules."""

MEMORY_TURN_NOTE_LESSONS = "You may also edit your memory in this reply if you learned a lesson worth keeping."

MEMORY_NOTES_REQUEST_LESSONS = """\
Before the notes, update your memory: what you learned in this segment and did not save is lost after this reply, and memory tags here cost no turn. Use the EVENT LOG and TURNS LOST above: add what failed, hurt or killed you (and why) to LESSONS, and fix or delete lines that turned out wrong. Do not write recipes or what an action needs: the game keeps those in CONFIRMED RULES. A lasting danger goes to LESSONS; SURVIVAL in the notes is for the situation right now. Then add <read key="LESSONS"/> so the next segment starts with it.

Your reply has two parts, and it is not finished until the second one is written. No <action> tag.
<rewrite key="LESSONS">...</rewrite> (or write, replace, delete)
<read key="LESSONS"/>
<notes>
PLAN:
...
SURVIVAL:
...
</notes>"""
"""MEMORY_NOTES_REQUEST under env.code_rules."""


def with_memory_request(prompt: str, lessons_only: bool = False) -> str:
    """The notes request with the memory update asked first (player.memory); `lessons_only`:
    the game writes the rules (env.code_rules)."""
    head = prompt.removesuffix(_NOTES_ONLY).rstrip()
    return f"{head}\n\nBe specific.\n\n{MEMORY_NOTES_REQUEST_LESSONS if lessons_only else MEMORY_NOTES_REQUEST}"

EVENT_LOG_LINES = 15
EVENT_LOG_HEADER = "EVENT LOG of the previous segment (written by the game{tail})"


def event_log(events: list[str], n: int = EVENT_LOG_LINES) -> str:
    """The game's own log of the segment for the next one: unlocks, failed crafts and why, stations
    placed or destroyed, floors, sleeps, deaths (the timeline's lines, the last `n`)."""
    tail = events[-n:]
    more = f"; the last {len(tail)} of {len(events)} notable events" if len(events) > len(tail) else ""
    return "\n".join([EVENT_LOG_HEADER.format(tail=more), *(tail or ["(nothing notable happened)"])])


LOST_MIN = 10
"""Fewer lost turns than this: no finding has to explain them (and the judge gives no `waste` score)."""

LOST_KINDS = {
    "forfeit": "forfeited turns (no action played)",
    "bump": "moves into a blocked cell that did not even turn you",
    "turn": "turns in place that the next action did not use",
    "revisit": "moves back to a cell already visited since your last useful action (back and forth)",
    "do": "DO with no effect",
    "build": "failed crafts and placements",
    "idle": "NOOP or no visible effect",
}


class TurnsLost:
    """Turns that changed nothing, counted from the game's own feedback, by kind and detail. A blocked
    move that turns the player is a turn in place: lost unless the next action uses it (a DO, a craft,
    a placement that does something); a move on, or another turn, means it was not. A move back to a
    cell already visited since the last useful action is lost too (pacing back and forth); a useful
    action, a floor change or a respawn starts the count of visited cells again. Eating, drinking and
    sleeping (food, drink or energy up) are useful.

    `observe(..., owner=)` names the reply an action came from: `lost_by[owner]` counts that reply's
    actions that did nothing (bump, unused turn, do, build, idle; a revisit is a real move and is not
    counted), for ``env.valid_action_bonus_effective``."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], int] = {}
        self.lost_by: dict[Any, int] = {}  # owner (a reply) -> its actions that did nothing
        self._turned_owner: Any = None
        self._turned: str | None = None  # the pending turn in place
        self._visited: set | None = None  # cells walked through since the last useful action

    def add(self, kind: str, detail: str, n: int = 1, owner: Any = None) -> None:
        self.counts[(kind, detail)] = self.counts.get((kind, detail), 0) + n
        if owner is not None:
            self.lost_by[owner] = self.lost_by.get(owner, 0) + n

    def forfeit(self, why: str) -> None:
        self._flush()
        self.add("forfeit", why)

    def _flush(self) -> None:
        if self._turned is not None:
            self.add("turn", self._turned, owner=self._turned_owner)
            self._turned = None

    def observe(self, name: str, text: str, before: dict, after: dict, owner: Any = None) -> None:
        """One played action; `text` is `CraftaxGame.feedback`'s sentence for it."""
        what = text.split(": ", 1)[1] if ": " in text else text
        what = what.rstrip(".").split("; ")[0]  # drop the vitals' changes
        if after["floor"] != before["floor"]:
            self._turned = self._visited = None
            return
        if name.startswith("MOVE_"):
            self._flush()  # moving on (or turning again) did not use the last turn
            pos, start = tuple(after["pos"]), tuple(before["pos"])
            if pos == start:
                if after["facing"] == before["facing"]:
                    self.add("bump", what, owner=owner)
                else:
                    self._turned, self._turned_owner = what, owner
                return
            if self._visited is None or (abs(pos[0] - start[0]) + abs(pos[1] - start[1]) > 1):  # a respawn jump
                self._visited = {start}
            if pos in self._visited:
                self.add("revisit", f"F{after['floor']} ({pos[0]},{pos[1]})")
            self._visited.add(pos)
            return
        vb, va = before.get("vitals") or {}, after.get("vitals") or {}
        refreshed = any(va.get(k, 0) > vb.get(k, 0) for k in ("food", "drink", "energy"))
        lost = None
        if refreshed:
            pass
        elif name == "DO" and what.startswith(("no effect", "nothing collected")):
            lost = ("do", what)
        elif what.startswith(("nothing made", "nothing placed")):
            lost = ("build", f"{name}: {what}")
        elif name == "NOOP" or what.startswith(("no visible effect", "no effect")):
            lost = ("idle", name)
        if lost is None:
            self._turned = self._visited = None  # this action used the turn, and the walk to it
        else:
            self._flush()
            self.add(*lost, owner=owner)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def by_kind(self) -> list[tuple[str, int, list[tuple[str, int]]]]:
        """[(kind, turns, [(detail, turns) largest first])], largest kind first."""
        kinds: dict[str, list[tuple[str, int]]] = {}
        for (kind, detail), n in self.counts.items():
            kinds.setdefault(kind, []).append((detail, n))
        out = [(k, sum(n for _, n in ds), sorted(ds, key=lambda d: -d[1])) for k, ds in kinds.items()]
        return sorted(out, key=lambda k: -k[1])

    def steps(self, actions: int) -> int:
        """What `total` is a share of: the actions played plus the replies that played none (forfeits)."""
        return int(actions) + sum(n for (kind, _), n in self.counts.items() if kind == "forfeit")

    def text(self, actions: int) -> str:
        """`actions`: the actions played in the segment (a reply plays up to max_actions of them)."""
        head = (f"TURNS LOST in the previous segment (counted by the game): {self.total} of {self.steps(actions)} "
                f"actions changed nothing")
        rows = [f"- {n} {LOST_KINDS[k]}: " + ", ".join(f"{d} x{c}" for d, c in ds[:3]) + (", ..." if len(ds) > 3 else "")
                for k, n, ds in self.by_kind()]
        return "\n".join([head, *rows]) if rows else head

    def as_dict(self) -> dict[str, dict[str, int]]:
        return {k: dict(ds) for k, _, ds in self.by_kind()}


def count_findings(lines: list[str]) -> int:
    """Numbered lines of a FINDINGS section ("none" or unnumbered prose: 0)."""
    return sum(1 for line in lines if re.match(r"\s*\d+\s*[.)]", line))


SUMMARY_RETRY = """\
END OF SEGMENT, still: the game is paused and no action will be played now. Write the notes \
for the next segment inside <notes>...</notes>, under the headers MAP, FINDINGS, PLAN and \
SURVIVAL as asked above, with places as (row,col) in the last [Grid] (you at (4,5)) or as a \
direction and distance from you. Do not output an <action> tag."""

NOTES_MIN_CHARS = 80
NOTES_RETRY_REASONS = ("action", "no_notes_tag", "short")
SECTIONS = ("MAP", "FINDINGS", "PLAN", "SURVIVAL")
ALL_SECTIONS = (*SECTIONS, "STATE")
"""Every header the notes parser knows: STATE takes SURVIVAL's place under `notes_state`."""

_NOTES = re.compile(r"<notes>\s*(.*?)\s*(?:</notes>|$)", re.DOTALL | re.IGNORECASE)
_ACTION = re.compile(r"<\s*action\s*>.*?<\s*/\s*action\s*>", re.DOTALL | re.IGNORECASE)
_HEADER = re.compile(r"^\s*(?:#+\s*|\*\*)?(MAP|FINDINGS|PLAN|SURVIVAL|STATE)\s*(?:\*\*)?\s*:?\s*(?:\*\*)?\s*(.*)$", re.IGNORECASE)


# --- the system prompt -----------------------------------------------------------------


def with_notes_protocol(system_prompt: str | None) -> str:
    """The system prompt with NOTES_PROTOCOL after the game rules, before the record and
    notes of a previous segment (if any)."""
    sp = system_prompt or ""
    if NOTES_PROTOCOL in sp:
        return sp
    head, sep, tail = sp.partition(CONTINUATION_HEADER)
    if sep:
        return f"{head.rstrip()}\n\n---\n{NOTES_PROTOCOL}\n\n{CONTINUATION_HEADER}{tail}"
    return f"{sp}\n\n---\n{NOTES_PROTOCOL}"


def continuation_prompt(base: str, summary: str | None) -> str:
    """The protected first message of a continuing segment, as the tree sampler builds it
    (base, the header, the summary)."""
    body = summary.strip() if summary and summary.strip() else "(no record or notes were written)"
    return f"{base}\n\n{CONTINUATION_HEADER}\n\n{body}"


# --- the game record -------------------------------------------------------------------


STATION_BLOCKS = {"table": TABLE_BLOCK, "furnace": FURNACE_BLOCK}


def standing_stations(game: Any, stations: list[dict[str, Any]], floor: int | None = None) -> list[dict[str, Any]]:
    """The placed stations whose block still stands (on `floor` only, when given). Craftax
    turns a table or furnace into path when the player DOes facing it or an arrow hits it."""
    if not stations:
        return []
    keep = [s for s in stations if floor is None or s["floor"] == floor]
    if not keep:
        return []
    blocks = np.asarray(game.state.map if floor is None else game.state.map[floor])
    at = (lambda s: blocks[s["floor"], s["pos"][0], s["pos"][1]]) if floor is None else (lambda s: blocks[s["pos"][0], s["pos"][1]])
    return [s for s in keep if int(at(s)) == STATION_BLOCKS[s["kind"]]]


def game_record(
    game: Any,
    *,
    stations: list[dict[str, Any]],
    record_stations: bool,
    depth: int,
    first_turn: int,
    deaths: list[dict[str, Any]],
    death_inventory: str,
    previous: bool = True,
) -> str:
    """The env-written block at the top of the next segment: the HUD as the game prints it
    (without its turn counter), the achievements by name, the stations the agent placed
    that still stand, and what the segment just played did to the player (deaths, respawns)."""
    hud = [line for line in game.hud().splitlines() if not line.startswith("Step:")]
    achievements = sorted(game.achievements)
    total = len(game._rt["achievements"])
    lines = ["GAME RECORD (written by the game at the start of this segment, not by you)",
             f"You are at {place(game.floor, game.position)} ({floor_name(game.floor)}). "
             "Places are written F<floor> (row,col): the HUD's Floor and Pos.",
             f"Game step: {game.timestep}  (model turns so far: {game.turn})", *hud,
             f"Achievements ({len(achievements)}/{total}): {', '.join(achievements) or 'none'}"]
    if record_stations:
        shown = [f"{s['kind']} {place(s['floor'], s['pos'])}" for s in standing_stations(game, stations)[-8:]]
        lines.append(f"Stations you placed: {', '.join(shown) if shown else 'none'}")
    if not previous:  # the record at a segment's start (the judge's "before")
        return "\n".join(lines)
    lost = {"drop_all": "inventory lost", "drop_materials": "materials lost, tools and armour kept", "keep": "inventory kept"}
    died = "; ".join(
        f"turn {d['turn']} at {place(d['floor'], d['pos'])}, respawned at {place(0, d['respawn'])}"
        for d in deaths[-5:]
    )
    lines.append(
        f"Previous segment: segment {depth}, turns {first_turn + 1}-{game.turn}, "
        + (f"{len(deaths)} death{'s' if len(deaths) != 1 else ''} ({died}; {lost.get(death_inventory, death_inventory)})" if deaths else "no deaths")
    )
    return "\n".join(lines)


class Timeline:
    """The segment's events for the judge, one line each; a run of identical events (the
    same failed craft five times) becomes one line with its turn span and count."""

    def __init__(self, limit: int = 80) -> None:
        self.items: list[list[Any]] = []  # [first turn, last turn, text, count]
        self.limit = limit

    def add(self, turn: int, text: str) -> None:
        if self.items and self.items[-1][2] == text:
            self.items[-1][1], self.items[-1][3] = turn, self.items[-1][3] + 1
        elif len(self.items) < self.limit:
            self.items.append([turn, turn, text, 1])

    def lines(self) -> list[str]:
        return [f"turn {a}: {t}" if n == 1 else f"turns {a}-{b}: {t} (x{n})" for a, b, t, n in self.items]


def attempt_record(*, floor_start: int, floor_end: int, turns: int, death: dict | None, deaths: int,
                   events: list[list], unlocked: list[str]) -> dict[str, str]:
    """How one segment went, for the tries that start from the same saved game later (`attempt_record`):
    ``outcome`` is what they are counted by, ``line`` what one of them reads. `death` is the first death
    (``turn``, ``turns_in``, ``place``, ``floor``, the vitals and the hostiles near it), `events` the
    timeline's items."""
    if death:
        outcome = f"died on floor {death['floor']}"
        line = (f"Died on floor {death['floor']} at {death['place']}, {death['turns_in']} turns in (food {death['food']}, "
                f"drink {death['drink']}, energy {death['energy']}; {death['hostiles']} hostile within 3 tiles)")
        before = [f"turn {last}: {text}" for _, last, text, _ in events if last <= death["turn"] and not text.startswith("died at")][-3:]
        line += f". Just before: {'; '.join(before)}" if before else ""
        line += f". {deaths} deaths in the segment" if deaths > 1 else ""
    else:
        outcome = (f"went down to floor {floor_end}" if floor_end > floor_start else
                   f"came back up to floor {floor_end}" if floor_end < floor_start else f"stayed alive on floor {floor_end}")
        line = f"{outcome[0].upper()}{outcome[1:]}, {turns} turns played"
    line += f". New: {', '.join(unlocked[:6])}" if unlocked else ". Nothing new unlocked"
    return {"outcome": outcome, "line": line[:500] + "."}


NOTES_HEADER = "YOUR NOTES FROM THE PREVIOUS SEGMENT:"
NOTES_FRAME = ("(Places written (row,col) in these notes are cells of the [Grid] of your first observation "
               "in this segment, where you are the arrow at (4,5); they shift as soon as you move.)")
FACTS_NOTES_FRAME = ("(Places in these notes are F<floor> (row,col) as KNOWN PLACES writes them: the HUD's Floor "
                     "and Pos, fixed on the map. Your [Grid] and HUD are always the truth; these notes and places "
                     "may be stale (a station can be destroyed, creatures move). If your recent moves keep "
                     "returning to the same cells, stop and try another way.)")


def summary_text(record: str, notes: str | None, facts: str | None = None) -> str:
    """What the next segment starts from: the record, the game-written facts (`code_facts`: the
    known places and the event log), then the notes. Its first observation is the view the notes
    were written in, so their view-frame places read off it; under `code_facts` the notes take their
    places from KNOWN PLACES, map places that do not shift."""
    notes = (notes or "").strip()
    head = f"{record}\n\n{facts.strip()}" if facts else record
    if not notes:
        return f"{head}\n\n{NOTES_HEADER}\n(you wrote no notes)"
    return f"{head}\n\n{NOTES_HEADER}\n{FACTS_NOTES_FRAME if facts else NOTES_FRAME}\n{notes}"


def notes_of_summary(summary: str | None) -> str:
    """The parent's notes inside a summary (what `summary_text` wrote), else ""."""
    _, sep, notes = (summary or "").partition(NOTES_HEADER)
    notes = notes.strip().removeprefix(NOTES_FRAME).removeprefix(FACTS_NOTES_FRAME).strip()
    return "" if not sep or notes == "(you wrote no notes)" else notes


# --- the notes -------------------------------------------------------------------------


def extract_notes(content: str | None, reasoning: str | None = None) -> str:
    """The notes of a notes-turn reply: inside <notes> in the content, else inside <notes>
    in the reasoning (the model sometimes ends its turn inside its thinking), else the
    content minus any action tags."""
    for text in (content, reasoning):
        m = _NOTES.search(text or "")
        if m and m.group(1).strip():
            return m.group(1).strip()
    return _ACTION.sub("", content or "").strip()


def notes_problem(content: str | None, reasoning: str | None, notes: str) -> str | None:
    """Why a notes-turn reply gets the retry, else None: "action" (an action instead of
    notes), "no_notes_tag" (text without a <notes> tag) or "short" (under 80 characters).
    Notes of 80+ characters inside a <notes> tag (in the content or the reasoning) pass, and
    an action after them is ignored."""
    tagged = any(_NOTES.search(t or "") for t in (content, reasoning))
    if tagged and len(notes) >= NOTES_MIN_CHARS:
        return None
    if not tagged and _ACTION.search(content or ""):
        return "action"
    if not tagged:
        return "no_notes_tag"
    return "short"


def parse_notes(notes: str) -> dict[str, list[str]]:
    """The four sections of the notes, line by line (headers case-insensitive, markdown
    decoration tolerated; text before the first header goes under ""; a missing section is
    an empty list)."""
    out: dict[str, list[str]] = {"": [], **{s: [] for s in ALL_SECTIONS}}
    current = ""
    for raw in (notes or "").splitlines():
        m = _HEADER.match(raw)
        if m:
            current = m.group(1).upper()
            rest = m.group(2).strip()
            if rest:
                out[current].append(rest)
            continue
        line = raw.strip()
        if line:
            out[current].append(line)
    return out


def notes_format(sections: dict[str, list[str]], expected: tuple[str, ...] = SECTIONS) -> float:
    """The fraction of the expected sections (the four, or PLAN_SECTIONS) that hold at least one line."""
    return sum(bool(sections.get(s)) for s in expected) / len(expected)


def floor_name(floor: int) -> str:
    return FLOOR_NAMES[floor] if 0 <= floor < len(FLOOR_NAMES) else f"Floor {floor}"
