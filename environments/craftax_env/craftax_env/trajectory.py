"""The trajectory judge: one comparative LLM call per sibling group grades what each branch did with
its turns, read from the game's own account of every action (not from the model's replies or notes).

Why: inside a sibling group the code terms tie or say only who died. In tamia 687764 `progress` was
tied in 31% -> 72% of groups, `state` followed deaths (-0.7 within a group) and code adherence was 0 in
48-72% of segments. The judge reads the turn log and gives three anchored grades per branch, 0-3 each,
ties allowed:

- ``advance``: lasting work toward an achievement the lineage lacks;
- ``choice``: whether what it worked on was the right thing, given the start state and the plan;
- ``waste``: avoidable turns that changed nothing (3 = almost none).

``trajectory = (advance + choice + waste) / 9``, recorded with ``trajectory_weight`` and trained on the
action turns. A branch the call does not cover (it met no sibling, or the call failed after its
retries) gets no ``trajectory`` term: per-term GRPO then leaves it out of that term's group statistics.

``env.trajectory_condition = k`` (2026-12-03) adds a fourth grade the game makes itself, ``condition`` (0-3): the
state the branch hands to the next segment (`condition_grade`: health, food, drink, energy at the cut, and whether
it died). ``trajectory = (advance + choice + waste + k x condition) / 9``: the judge's part keeps its scale, so a
group whose branches end alike is scored as before. The judge is shown each branch's condition and told not to
grade it again, only to use it in ``choice``. Why: no reward term saw the vitals, and the next segment starts in
exactly the state this one ends in (Mila base32v2 chain, 6,977 segments: the children of a segment that ended
alive with HP <= 2 and a vital at 0 had a death 94% of the time, grade 1 61%, grade 2 28%, grade 3 15%).
k = 0.5 makes ending at grade 3 instead of 0-1 worth about what dying costs in the ``deaths`` term (jobs/cond-1203).

``env.trajectory_full`` (2026-11-23, on this code 2026-12-08): the judge is told the whole game. It reads every
achievement the lineage lacks with what it still takes and the true places on the floor (world.goal_table), where
each branch stands at the end (world.surroundings), how far each branch ended from the down-ladder and how much new
ground of its floor it saw lit (world.way_down), and the floors' mobs, ore and rules (FULL_GUIDE). It grades
``advance``, ``choice``, ``waste``, ``safety`` (the four of the term) and ``prospect`` (0-5, absolute), which
``env.judge_search_weight`` adds to the branch's search value. Why: on floor 2 the judge graded with three open
goals and a short rule guide, and no grade followed the branches that walked toward the ladder or lit new ground.

Offline check on the 48 sibling groups of 675671 (gemini-3.8-flash, 3 repeats, agent-rl/trajjudge):
repeat agreement inside a group 0.90, no group all tied, 84% of the sibling pairs tied on progress,
state and deaths separated; on those pairs the higher-graded sibling's children did better 0.63 of the
time (two children predicting the other two: 0.59).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from crafter_env.judge import JUDGE_BACKEND_USED, GroupRendezvous, _CrafterJudge, _null, usage_cost
from craftax_env.judge import CF_GUIDE, GROUP_JUDGE_RETRIES, _log
from craftax_env.rulebook import CONDITION_HELP

logger = logging.getLogger(__name__)

GRADES = ("advance", "choice", "waste")
FULL_GRADES = ("advance", "choice", "waste", "safety", "prospect")
GUIDE_GRADES = ("advance", "choice", "waste", "safety", "guide", "prospect")
"""env.trajectory_guide: `guide` (0-3, how much of its floor's guide the branch got done) joins the reward grades."""
"""env.trajectory_full: `safety` joins the three grades of the reward, and `prospect` (0-5, an absolute
grade of the saved game a branch ends in) is what the tree search adds to a node's value."""
PROSPECT_MAX = 5
PROSPECT_NEUTRAL = 2.5
"""The prospect a branch counts with in the search while it has no verdict (the call failed, no sibling met)."""
GRADE_MAX: dict[str, float] = {"advance": 3.0, "choice": 3.0, "waste": 3.0, "safety": 3.0, "guide": 3.0,
                               "prospect": float(PROSPECT_MAX)}
"""The maximum of each judge grade, used when normalizing custom per-grade reward weights (`trajectory_grade_weights`)."""
CONDITION_VITALS = ("food", "drink", "energy")


def condition_grade(health: int, vitals: dict[str, int], deaths: int) -> int:
    """The state a branch hands to the next segment, 0-3. 0 = it died in the segment (a respawn refills every
    vital, so the state after a death is never paid), or it ends at health <= 2 with food, drink or energy at 0;
    1 = one of them at 0, or health <= 4; 2 = health 5-6, or one of them at 1-2; 3 = health >= 7 and all three
    >= 3. Flat above that: being fuller earns nothing more."""
    low = min(int(vitals[k]) for k in CONDITION_VITALS)
    if deaths or (health <= 2 and low == 0):
        return 0
    if low == 0 or health <= 4:
        return 1
    if health <= 6 or low <= 2:
        return 2
    return 3


def condition_of(snapshot: dict[str, Any], deaths: int) -> dict[str, Any]:
    """The condition grade of a segment's end with what it was made from, for the reward and the judge's block.
    `snapshot`: game.snapshot() at the cut; `deaths`: the deaths in the segment."""
    v, full = snapshot["vitals"], snapshot.get("max") or {}
    health = int(v["health"])
    vitals = {k: int(v[k]) for k in CONDITION_VITALS}
    grade = condition_grade(health, vitals, deaths)
    line = f"HP {health}/{full.get('health', 9)}, " + ", ".join(f"{k} {vitals[k]}/{full.get(k, 9)}" for k in CONDITION_VITALS)
    if deaths:
        line += f"; died {deaths} time{'s' if deaths != 1 else ''} in this segment (these are the values after the respawn)"
    return {"grade": grade, "health": health, **vitals, "deaths": int(deaths), "line": line}
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

TRAJECTORY_PROMPT = """\
You are comparing how {n} branches of one Craftax game played one segment. A language-model agent plays \
the game in segments of about 100 turns. All branches below started from the same saved world, with the \
same plan and the same known places in their context, and each then played its own segment. Your grades \
train the agent by comparing the branches, so grade what each branch did with its turns, read from its \
turn log. Use the whole scale when the branches differ, and give branches that played alike the same grade.

{guide}

== Where every branch started ==
{record_before}

== The plan every branch was given (the agent wrote it at the end of the previous segment) ==
PLAN:
{plan}{plan_check_start}
SURVIVAL:
{survival}

== Places the game gave every branch ==
{places}

== The tech tree's next step at the start, from the game's recipes ==
{next_step}{depth_start}{table_start}{guide_start}{rules_start}{brief_start}

{branches}

For every branch give:
- worked_on: one line, written first: what it spent its turns on, in order.
- advance (0-3): the work it did toward an achievement this lineage has not unlocked.
  0 = nothing that lasts, or it lost ground (died and lost tools or materials) and did not rebuild;
  1 = it reached the right place or found the resource the next achievement needs, or rebuilt what a death took, \
but holds nothing more toward a new achievement than at the start;
  2 = it holds part of what a new achievement needs that it did not hold at the start (materials, a tool, a \
station standing next to it);
  3 = it holds everything a new achievement needs, or it unlocked one.
- choice (0-3): whether what it worked on was the right thing, given the start state and the plan.
  0 = nothing identifiable, or something impossible in its state that it kept trying (mining stone with no pickaxe);
  1 = possible but useless (redoing achievements already unlocked while it still holds what they gave);
  2 = useful but out of order, or a detour with no reason the log shows;
  3 = the plan's first open subgoal, a prerequisite of it, the tech tree's next step, or a survival action the \
state called for (drinking at 1/9, fleeing at low health).
- waste (0-3): the turns that changed nothing and could have been avoided (the same blocked move or failed craft \
again and again, walking back and forth, standing still). A move blocked once, or a search that found nothing, is \
not waste.
  0 = most of the segment; 1 = a large part; 2 = some; 3 = almost none.{depth_rules}{condition_rules}{light_rules}{full_rules}{guide_rules}{rule_rules}{plan_choice_rules}{notes_grade_rules}

Answer with JSON only: {"verdicts": [{"branch": "A", "worked_on": "...", {answer_keys}}, ...]}, \
one verdict per branch."""

TRAJECTORY_BRANCH_BLOCK = """\
== Branch {label} ==
-- turn log ({turns} turns; turn, where it stood, health | each action and what it did) --
{turn_log}
-- other events --
{events}
-- actions that changed nothing, counted by the game: {lost} of the {steps} it played (a turn can play several actions) --
{lost_kinds}
-- code check of the plan's subgoals --
{status}
-- the game record at the end --
{record_end}{depth_end}{condition_end}{light_end}{around_end}{guide_end}{rules_end}{notes_end}"""

CONDITION_END = """
-- condition at the end, graded by the game: {grade} of 3 --
{line}"""
CONDITION_RULES = """

Condition (env.trajectory_condition). The next segment starts in exactly the state a branch ends in. The game \
grades that state itself, 0-3, and adds it to your grades (under "condition at the end": 0 = it died, or it ends \
at health 2 or less with food, drink or energy at 0; 1 = one of them at 0, or health 4 or less; 2 = health 5-6, or \
one of them at 1-2; 3 = health 7 or more and all three at 3 or more). Do not grade health, food, drink or \
energy again in advance or waste (what a death took still counts in advance, as above). Use the condition in \
choice only:
- a branch that ends at condition 0 or 1 while its log shows the fix was in reach (water or a fountain it stood \
next to or had in its known places, an animal it passed, turns it could have slept in a closed place) and that \
worked on something else is at most 2 in choice;
- turns spent drinking, eating, sleeping or leaving a fight when the state called for it are never waste, and \
that work is a 3 in choice."""

LIGHT_END = """
-- how well it could see, from the game: its view was {lit:.0%} lit on average ({dark:.0%} of its replies had more than half of the view dark); torches placed: {torches}; new cells it saw lit this segment: {new_cells} --"""
LIGHT_RULES = """

Seeing (env.trajectory_light). Below the Overworld, and at night, much of the view can be dark: an unlit cell shows blank whatever it holds, so monsters, ore, chests and the down-ladder there cannot be seen until a torch lights them (PLACE_TORCH; torches are made from wood and coal at a table). Each branch's last line says how much of its view was lit and how many new cells it saw lit. A branch that kept its view lit and saw more new ground is better, so grade it higher:
- advance: when the next achievement or the way down needs something never seen on this floor, a branch that saw clearly more new lit ground than its siblings is at least 1;
- choice: on a dark floor, placing torches where it goes and exploring unseen ground is a 3; spending most of the segment with more than half of its view dark while it holds torches, or could make them, is at most 2;
- waste: turns that place a torch on a dark floor are never waste; walking in the dark over ground it had already seen is."""

DEPTH_START = """

== Depth at the start, from the game's state (the agent knows only what its record and known places say) ==
{depth}"""
DEPTH_END = """
-- depth at the end, from the game's state --
{depth}"""
DEPTH_RULES = """

Going deeper (env.trajectory_depth). The game goes on below the Overworld: every floor has achievements of its \
own, sapphires and rubies exist only below it, and diamonds are several times more common from floor 2 down than \
on the surface. The agent is not told this and its plan may name only surface work, so also grade the way down, \
from the turn log and the depth lines:
- advance: work toward the next floor lasts even when it unlocks nothing. Finding or reaching the down-ladder, or \
seeing a lot of new ground on a floor where the thing needed was never seen, is at least 1. Kills that raise the \
floor's count toward opening its ladder are at least 2. Opening the ladder (8 of 8), or arriving on a floor \
deeper than where the segment started and still standing there at the end, is 3. A branch that went down, died \
and ended on the surface without its tools is 0.
- choice: for a branch that holds a pickaxe and a sword and whose vitals are not low, heading for the down-ladder, \
fighting toward the 8 kills or exploring unseen ground below is a 3, whatever the plan or the tech tree's next \
step names. Going down with no weapon or with low vitals is at most 2. Climbing back up with the ladder still \
closed and no need the log shows (low vitals, a missing tool or station) is 1, and so is staying on a floor to \
repeat work that can unlock nothing new while the way down is known.
- waste: fights, and searches of ground the agent had not seen, are not waste."""

FULL_GUIDE = """

What the game's code says beyond that (the agent is told none of it; grade with it):
- Floors: F0 Overworld (lit); F1 Dungeon (rooms and corridors, chests, fountains to drink from); F2 Gnomish Mines \
(dark); F3 Sewers (water, the ice enchantment table); F4 Vaults (the fire enchantment table); F5 Troll Mines (dark); \
F6 Fire Realm; F7 Ice Realm (dark); F8 Graveyard (dark, the necromancer). On a dark floor the agent sees only lit \
cells: it needs torches (MAKE_TORCH 1 wood 1 coal at a table, or chests) and PLACE_TORCH.
- Ore, the chance per stone cell: F0 coal 0.03, iron 0.02, diamond 0.001; F2 coal 0.04, iron 0.02, diamond 0.005, \
sapphire and ruby 0.0025 each; F5 coal 0.04, iron 0.03, diamond, sapphire and ruby 0.01 each; F6 coal and ruby; F7 \
sapphire and diamond. F1, F3 and F4 have no ore, but their chests give wood, torches, coal, iron, diamonds, \
sapphires, rubies, potions, arrows, and sometimes a better pickaxe or sword. The first chest opened on F1 holds the \
bow; the first on F3 and on F4 a spell book.
- Mobs (health; damage per hit to an unarmoured player with 9 health): F0 zombie (5; 2), skeleton (3; arrow 2); F1 orc \
soldier (9; 3), orc mage (6; fireball 3); F2 gnome warrior (7; 4), gnome archer (5; arrow 2); F3 lizard (11; 5), \
kobold (8; dagger 4); F4 knight (12; 6), archer (12; arrow 5), both halve physical damage; F5 troll (20; 6), deep thing \
(4; slimeball 10); F6 pigman (20; 8), fire elemental (14; 8), immune to fire and nearly to plain swords; F7 frost troll \
(24; 9), ice elemental (16; 9), immune to ice and nearly to plain swords. The player's hit does 1 bare-handed, 2 with a \
wood sword, 3 stone, 5 iron, 8 diamond; an enchanted sword adds half again as fire or ice damage. So an orc soldier \
takes 9 bare hits, 3 with a stone sword, 2 with an iron one. Each armour piece (MAKE_IRON_ARMOUR 3 iron 3 coal at a \
table and furnace, up to 4 pieces; diamond armour 3 diamonds) takes 10% off physical damage.
- A sleeping player takes 3.5 times the melee damage and wakes when hit; sleep is safe only walled in (PLACE_STONE \
around) or with no mob near. Food and drink fall half as fast asleep. Health comes back only while food, drink and \
energy are above zero.
- Every floor below F0 opens its down-ladder after 8 kills on that floor; the kills stay after a death. Each floor \
entered is an achievement, and so is each of its two mob kinds, so a new floor is worth three or more achievements \
that the surface cannot give. Points: 1 for the 25 basic ones, 3 for the F1-F2 ones (and iron armour, diamond \
tools), 5 for F3-F5, spells and enchanting, 8 for F6-F8."""

TABLE_START = """

== Everything this lineage still lacks, at the start (from the game's state; the places are true, seen or not) ==
{table}"""
AROUND_END = """
-- where it stands at the end, from the game's state (true places, seen or not) --
{around}"""
WAY_END = """
-- the way down, from the game's state --
{way}"""
FULL_RULES = """

Full view (env.trajectory_full). You know the whole game and the true map; the agent knows only its record, its \
goals and the places it saw. Grade against what was really best to do, not against the agent's plan alone:
- advance: an achievement in the table above counts by what it still took at the start. Work toward one that was \
many pieces away, or behind the next floor, lasts when the branch ends holding or standing nearer to what it takes \
(the true places tell you whether it walked toward the thing or past it).
- advance, on a floor below the Overworld: read each branch's "the way down" line first and rank the branches by \
it before anything else. Unless a branch unlocked an achievement, raised this floor's kill count toward opening its \
ladder, or holds clearly more toward an achievement than its siblings, advance must follow this order: when the \
down-ladder is OPEN, a branch that ends 5 or more cells nearer the open down-ladder than a sibling gets at least one \
grade more than that sibling (standing on the open ladder, or having gone down it, is 3). When the down-ladder is \
CLOSED (< 8 kills), walking nearer the closed ladder WITHOUT raising kills, unlocking an achievement, or uncovering \
20+ new lit cells gets advance = 0 (do not reward passive walking toward a locked ladder). A branch that saw 10 or \
more new lit cells of the floor more than a sibling gets at least one grade more; one that saw 20+ new lit cells is \
at least 1, and 35+ new lit cells is at least 2. A branch that achieved real progress (unlocked an achievement, \
raised floor kills, or lit/uncovered 20+ new cells on F1+) BEFORE dying still keeps advance credit for that progress \
(safety already penalizes the death; do not zero out advance solely because of a death after productive combat or \
exploration). A branch that dies with no such progress gets 0. Ending farther from an open ladder with no new ground \
seen earns nothing for the walking.
- anti-passivity cap (all floors): a branch that took NO productive world-interaction action in the segment (no \
combat, mining, gathering, crafting, placing, eating, or drinking — only walking around) is capped at advance <= 1 \
and choice <= 1 (and advance = 0 if it uncovered fewer than 20 new lit cells).
- choice: 3 also for the best-value achievement open in the table when the plan names a poorer one. Working toward \
something the table shows is not on this floor, or far when an equal one is near, is at most 2.
- torches, wherever the light line shows a dark view: a branch that placed a torch while its view was dark and saw \
new lit ground by it gets one grade more in advance than a sibling that stayed in the dark with torches in hand and \
placed none, and its choice is 3. Holding torches through a segment with more than half of the view dark in most \
replies and placing none is at most 1 in choice. A PLACE_TORCH that placed nothing (a torch already there, a cell \
that takes none) is an action that changed nothing.
- waste: start from the game's count of actions that changed nothing, as a share of the actions the branch played: \
half or more is 0, a quarter or more is at most 1, a tenth or more is at most 2. A branch with 5 or more fewer such \
actions than a sibling is never graded below that sibling in waste.
- safety (0-3), a grade of its own next to waste: health, energy and vitals management (NOT avoiding combat). \
Fighting mobs while equipped and taking hits during productive work is NOT unsafe; staying passive where no danger \
arose earns no extra credit over equipped combat.
  0 = it died from an avoidable cause: let energy, food or drink stay at 0, slept exposed with mobs near, walked \
into lava, fought unarmed or at critical health (HP <= 2);
  1 = it ends in a health or vitals crisis (HP <= 3, or energy, food or drink at 0 — at most 1 even if it restored \
other vitals), or slept exposed with a hostile mob near;
  2 = it ends alive with HP >= 4 and energy, food and drink all >= 1, but ends at HP 4-5 or with energy, food or \
drink at 1, or an unavoidable death;
  3 = it ends alive with HP >= 6 and energy, food and drink all >= 2, even if it took hits while fighting equipped.
- prospect (0-5): the saved game this branch ends in, as the place to go on from. The search adds this grade to the \
node's value when it picks which saved game to play next, so use the same scale for every group, whatever the \
other branches did. Read it from the record at the end, where it stands, and the table.
  0 = a dead end as it stands: no tools and nothing near to rebuild with, or about to die;
  1 = alive but set back: its tools are gone, or everything it needs is far and it must rebuild the basics first;
  2 = basic tools held, but every open achievement is several steps away (materials not held and not near);
  3 = one open achievement is close: most of what it takes is held and the rest is near, vitals fine;
  4 = an achievement can be had at once or after a short walk, or it stands on the deepest floor its lineage has \
reached with a weapon fit for that floor and good vitals;
  5 = as 4, with more at hand: several achievements within reach, or an open ladder to a new floor with the \
equipment for it (a sword that kills that floor's mobs in a few hits, armour or a bow, torches for a dark floor)."""

GUIDE_START = """

== The game guide the agent read (every branch read all of it in its system prompt; parts of it below, then the \
guide of the floor the group starts on) ==
{guide}"""
GUIDE_END = """
-- floor guide check, from the game's state (the items of the guide of the floor it started on, start -> end) --
{check}"""
GUIDE_RULES = """

The game guide (env.trajectory_guide). Every branch read the game guide above and the guide of its floor, so grade \
against the guide as well as the plan. Each branch's floor guide check lists that floor's items as the guide names \
them, from the game's state, start -> end, then what it held when it went down, how it lay down to sleep and the XP \
it has to spend.
- guide (0-3): how much of its floor's guide the branch got done in this segment, from its check and its turn log. \
Only what moved counts: an item already done at the start earns nothing for being kept, and what a death took \
counts against the branch.
  0 = nothing moved toward the guide;
  1 = it worked toward an open item of the guide without gaining one: walked to ore, a chest, water or the ladder, \
or gathered part of a recipe or of a reserve (spare wood short of the guide's number, iron or coal short of an \
armour piece);
  2 = one item of the guide gained: going down to the next floor (the guide's main objective once a floor's work is \
done, and the game's goal is to reach the deepest floor), a better tool, an armour piece, a chest opened, arrows or \
torches made, torches placed on a dark floor, kills toward the ladder, ore mined on a floor whose guide names its \
ores, XP spent, saplings planted, or a reserve brought up to the guide's number (spare wood at 4);
  3 = two or more items gained (going down counts as one), or it went down holding everything its floor guide asks \
for before going down.
  Two things cap guide at 1, whatever else moved: going back down from the Overworld without a stone sword or better \
after it had been below before (its check's "went down" line says a RETURN below WITHOUT a stone sword: it lost its \
kit, most often to a death, and walks back in unarmed), and sleeping with an open side or a hostile near while it \
could have walled itself in. A first descent is never capped, and going down short of the rest of a floor guide's \
kit (spare wood, armour, torches) is not capped either: holding the whole kit is what earns the 3 on its own.
- Grade going down against the guide in guide alone: advance, choice, waste and safety grade a descent as they would \
without the guide (safety: what happened to the branch, not what it went down without). One exception: a RETURN \
below WITHOUT a stone sword is at most 1 in choice as well.
- choice: the floor guide's next open item is a 3 as much as the plan's first subgoal or the tech tree's next step.
- prospect: an open ladder to a new floor counts toward 5 only with what the floor guide says to have before going \
down."""
_DOWN_ITEM = '''going down to the next floor (the guide's main objective once a floor's work is \
done, and the game's goal is to reach the deepest floor), '''
_DOWN_THREE = '''  3 = two or more items gained (going down counts as one), or it went down holding everything its floor guide asks \
for before going down.'''
_DOWN_CAP = '''going back down from the Overworld without a stone sword or better \
after it had been below before (its check's "went down" line says a RETURN below WITHOUT a stone sword: it lost its \
kit, most often to a death, and walks back in unarmed), and sleeping with an open side or a hostile near while it \
could have walled itself in. A first descent is never capped, and going down short of the rest of a floor guide's \
kit (spare wood, armour, torches) is not capped either: holding the whole kit is what earns the 3 on its own.'''
GUIDE_RULES_STRICT = GUIDE_RULES.replace(_DOWN_ITEM, "").replace(_DOWN_THREE, (
    "  3 = two or more items gained, or it went down holding everything its floor guide asks for before going down "
    "(going down prepared is the guide's main objective once a floor's work is done, and the game's goal is to reach "
    "the deepest floor: a prepared descent is a 3 on its own).")).replace(_DOWN_CAP, (
    "going down short of anything its floor guide asks for before going down (on the Overworld the kit its check "
    "names: a stone pickaxe, a stone sword and at least 4 spare wood; from the Dungeon the armour and torch reserves "
    "its floor guide asks to check, a single iron piece being weak preparation; deeper, what its floor guide names), "
    "however much else moved, and sleeping with an open side or a hostile near while it could have walled itself in. "
    "Only a prepared descent earns more than 1 for going down."))
"""env.trajectory_guide_strict: the stricter arm. Going down counts toward `guide` only when the branch holds what its
floor guide asks for before going down (a 3 on its own); any descent short of it caps guide at 1. The rest as
GUIDE_RULES (going down graded in guide alone, choice <= 1 for a return below without a stone sword)."""
assert GUIDE_RULES_STRICT.count("Only a prepared descent") == 1 and "counts as one" not in GUIDE_RULES_STRICT
assert "never capped" not in GUIDE_RULES_STRICT and "the next floor (the guide's" not in GUIDE_RULES_STRICT
DEPTH_RULES_GUIDE = DEPTH_RULES.replace(
    "The agent is not told this and its plan may name only surface work, so also grade the way down",
    "The agent's guide tells it to go down once it has what its floor guide asks for, so also grade the way down")
"""env.trajectory_guide: the depth rules without "the agent is not told this". Their choice rule stays: going down
short of the guide's kit is graded in `guide` alone (GUIDE_RULES)."""
assert DEPTH_RULES_GUIDE.count("floor guide") == 1
FULL_GUIDE_TOLD = FULL_GUIDE.replace("(the agent is told none of it; grade with it)",
                                     "(the agent read the game guide below, which gives some of it without the numbers; grade with it)")
assert FULL_GUIDE_TOLD != FULL_GUIDE
CF_GUIDE_TOLD = CF_GUIDE.replace("Rules the agent is NOT told (it can only find them out by playing; a finding that states one is true)",
                                 "Rules of the game (the agent's guide states some of them; a finding that states one is true)")
assert CF_GUIDE_TOLD != CF_GUIDE


LESSON_PROMPT = """\
You are coaching a language-model agent that plays Craftax in segments. {n} tries of one segment all started \
from the same saved game: the same place, inventory and world, with the same plan in their context. That saved \
game will be played again from exactly that state, and the next tries will read what you write before their \
first turn. Write the lesson that gives them the best chance to do better than these tries did.

{guide}

== Where every try started ==
{record_before}

== The plan every try was given (the agent wrote it at the end of the previous segment) ==
PLAN:
{plan}
SURVIVAL:
{survival}

== Places the game gave every try ==
{places}
{depth_start}
== The lesson these tries were given (written after earlier tries from this same state) ==
{previous}

== What each try did ==
{branches}

Write the lesson now, in plain text, at most 220 words, in exactly these three parts:
WHAT WENT WRONG: what killed or stalled the tries, as the logs show it (where, at which turn, with what health, \
food and drink, against what). If the tries were given a lesson, say whether following it helped.
WHAT WORKED: what the best try did that the others did not, or "nothing yet".
DO THIS: 3 to 6 numbered steps for the first turns from the starting state, each one something the agent can do \
from there, with places written as above. Put first what keeps the agent alive.
Use only what the logs and the records show; do not invent game rules. Address the agent as "you"."""

DEATH_NOTE = {"drop_all": "inventory lost", "drop_materials": "materials lost (tools and armour kept)",
              "keep": "inventory kept"}
"""What a respawned death took, as the turn log says it (env.death_inventory)."""
_EVENT_WORDS = ("slept", "floor", "destroyed")  # what the turn log does not already say


# --- the judge writes (env.rule_book, env.world_brief; docs/craftax-judge-memory.md) --------------------
RULES_START = """

== The rule book: rules the game shows the agent on the turn their trigger becomes true, with what the game counted ==
{rules}"""
RULES_END = """
-- rules that fired in this branch --
{fired}"""
RULE_RULES = """

The lines "rules that fired" say which rules the game showed each branch. In choice, a shown rule the branch \
ignored, with nothing in its log that made the rule wrong, counts as a wrong choice for those turns; following a \
rule that did not fit the state earns nothing by itself."""
BRIEF_START = """

== The world brief every branch read: the long-term goal of this world, written after an earlier call ==
{brief}"""
BOARD_START = """

== The WORLD MEMORY every branch read: shared across all tries on this map (MILESTONE, LANDMARKS, LESSONS) ==
{brief}"""
PLAN_CHOICE_RULES = """

Following the plan and world memory (env.trajectory_plan_choice — OVERRIDES earlier choice rules where they conflict):
- Check the game's start-of-segment check right under PLAN above, and each branch's "code check of the plan's subgoals".
- When subgoal 1 is VALID and actionable at the start:
  * choice = 3: the branch works directly on subgoal 1 (moving to subgoal 2 once subgoal 1 is done), OR handles an \
urgent survival crisis first (food/drink/energy <= 2, HP <= 3, or an immediate hostile) and then returns to the plan, \
OR opportunistically takes a high-value find right beside it (open ladder, chest) or adapts when its log shows subgoal 1 \
is genuinely blocked.
  * choice <= 2: the branch does other useful work, but ignores or abandons a valid, unblocked subgoal 1 with no \
survival reason or obstacle shown in its log.
  * choice <= 1: it wanders, repeats already-unlocked work, or chases a detour while ignoring a valid subgoal 1.
- When subgoal 1 is NOT valid (or missing / already done): grade choice on whether the branch picks the best actionable \
step toward the WORLD MEMORY milestone, open achievements, or way down (never reward following a broken plan).
- WORLD MEMORY use (when shown above): acting on a relevant LANDMARK or LESSON from WORLD MEMORY supports choice = 3; \
repeating a documented mistake or walking into a documented dead-end/hazard when WORLD MEMORY warned against it caps \
choice at 2."""
NOTES_END = """
-- notes written at the end for the next segment --
{notes}{warn}"""
NOTES_GRADE_RULES = """

End-of-segment notes (env.trajectory_notes_grade):
Grade ONLY the short-term notes each branch wrote at the END for its next segment ("notes written at the end", \
PLAN + STATE). Do NOT let these notes affect advance, choice, waste, safety, or prospect (those grade how the \
branch played).
- notes (0-3): how actionable, grounded, and useful this branch's end-of-segment PLAN and STATE are for the next \
segment starting from THAT branch's end state (compare against its end record, depth, surroundings, way down, \
and the missing-achievements table):
  0 = empty/unreadable, ignores an urgent end-state crisis (HP <= 3 or food/drink/energy <= 2 not handled in \
subgoal 1), asks for something impossible/already done, or fabricates places/items;
  1 = generic, vague, or collapsed plan — e.g. just says "enter_<floor> / go down the ladder" when the floor's \
ladder is still LOCKED (needs kills < 8) or UNSEEN without saying how to get the kills or where to search, or \
picks a poor/unhelpful detour when a clear next step is at hand;
  2 = sensible, actionable subgoal 1 grounded in the end state (concrete next prerequisite, killing remaining \
mobs toward 8/8, searching an unexplored direction / lighting dark ground, rebuilding lost tools, or descending \
an OPEN seen ladder), with adequate PLAN + STATE;
  3 = crisp, high-value multi-step PLAN + useful branch-specific STATE: subgoal 1 is the best concrete immediate \
step from this branch's end state (e.g. exact remaining kills n/8, concrete search direction/coordinates, \
necessary gear/torch/vital prep before fighting or descending, or descending an open ladder when ready), \
subgoal 2 logically follows, and STATE records concrete branch-specific handoff (half-done work, dead-ends, \
hazards, or blockers from this segment)."""

# --- the memory writer: a second call after the grades (env.rule_book / env.world_brief) -----------------------
# One call that grades and writes proposed no rule in 67 sibling groups (Codex, 2026-12-14); the same evidence in
# a call that only writes gave a checkable rule in 15 of 16 (jobs/judgemem-1214/replay/proto.py).
MEMORY_PROMPT = """\
You are reviewing how {n} branches of one Craftax game played one segment. A language-model agent plays the game \
in segments. All branches below started from the same saved world, with the same plan and the same known places \
in their context, and each then played its own segment. Another reviewer has graded them (the grades are under \
each branch). You do not grade: you write what later segments should carry from these {n} branches: {asks}.

{guide}

== Where every branch started ==
{record_before}

== The plan every branch was given (the agent wrote it at the end of the previous segment) ==
PLAN:
{plan}
SURVIVAL:
{survival}

== Places the game gave every branch ==
{places}
{depth_start}{table_start}{guide_start}

{branches}
{rule_write}{brief_write}

Answer with JSON only: {{answer}}"""
MEMORY_GRADES = """
-- the other reviewer's grades (0-3 each) --
{grades}"""
RULE_WRITE = """

RULE. The rule book is shared by every world, so a rule must be true of the game and not of this map: it names no \
place and no coordinate. The game shows a rule to the agent on the turn its trigger becomes true, in one line, and \
the agent then works out the steps itself. A rule is a hypothesis the game tests: it shows the rule on a share of \
the occasions, hides it on the rest, and keeps the rule only if its consequence comes more often when shown. So \
propose one whenever these branches point at one:
- a contrast: in the same situation some branches did something and ended better than those that did not; or
- a shared miss: the branches were in a situation where the game guide or the game's own numbers say what to do \
(torches held in the dark and none placed, drink low beside water, standing next to an open ladder, a tool the \
inventory could already make) and none or few of them did it.
Give "rule": null only when the branches show neither, or the book below already has the rule (the same \
situation and behaviour in other words is the same rule).
- floor: the floor it is about (a number), or null for any floor.
- when: the situation, as a condition the game can check (the language is below). Make it narrow: it should become \
true a few times in a segment at most, at the moment the behaviour is needed.
- do: what to do then, in one sentence that names the game's action or actions (PLACE_TORCH, SLEEP, DESCEND, ...). \
The goal, not every step, and something to do, not something to avoid.
- done: how the game can tell it worked, as a condition; it may use changes since the rule fired.
- within: the turns it should take (1-16).
- why: one sentence of at most 35 words of what these branches showed: who did it and how they ended, or that \
none did and what it cost. It names no place.

== The rule book so far: this floor's rules, with what the game counted ==
{rules}
""" + CONDITION_HELP
BRIEF_WRITE = """

WORLD BRIEF. Every later segment in THIS world (this map) reads it at its start and plans toward it. Unlike a rule \
it may name places, written exactly as the logs write them (F1 (12,30)), and only places a branch here stood on or \
was told by the game: a ladder the agent has not seen has no place to give. At most {words} words, three lines:
MILESTONE: the next thing this world's segments should reach (the next floor, or what must be done before it). \
Begin it with the game's name of that achievement (enter_gnomish_mines, enter_sewers, make_iron_pickaxe, ...), then \
say what it takes and where, if a branch knows.
BLOCKERS: what stopped or killed these branches on the way to it, as facts of what happened.
BRING: what to hold or restore before going for it (tools, torches, vitals), from how the branches that got \
furthest were equipped.

== The world brief every branch read ==
{brief}
{ask}"""
BRIEF_FIRST = "There is no brief yet: write the first one (null is not an answer here)."
BRIEF_NEXT = ('Give "brief": null to keep it, or a new one that replaces it. Replace it only when these branches show '
              "something the brief lacks, or contradict it.")
RULE_JSON = '"rule": {"floor": 2, "when": "...", "do": "...", "done": "...", "within": 6, "why": "..."} or null'
BRIEF_JSON = '"brief": "MILESTONE: ...\\nBLOCKERS: ...\\nBRING: ..." or null'
_STATE_LABEL = ("\nSURVIVAL:\n", "\nSTATE (what the branch wrote down as known only to it):\n")
"""env.notes_state: the notes' second section is STATE, shown where the prompts show SURVIVAL."""


def _notes_label(shared: dict[str, Any]) -> tuple[str, str]:
    return _STATE_LABEL if shared.get("notes_state") else ("\nSURVIVAL:\n", "\nSURVIVAL:\n")


_UNSEEN_PLACE = re.compile(r",? at F\d+ \(\d+,\d+\) \(not seen by the agent yet\)")
"""The judge is told where an unseen ladder is; the writer is not (it writes what the agent will read)."""
_BARE_WORK = re.compile(r'("branch"\s*:\s*"[A-Za-z]"\s*,\s*)("(?:[^"\\]|\\.)*"\s*,)')
"""An answer that dropped the key of worked_on ("branch":"B","mined stone ...","advance":0): seen in a quarter of
Codex's answers at medium effort (2026-12-14). The key is put back before the JSON is read."""


class BranchTrajectoryVerdict(BaseModel):
    branch: str
    worked_on: str = ""
    advance: int = Field(ge=0, le=3)
    choice: int = Field(ge=0, le=3)
    waste: int | None = Field(None, ge=0, le=3)
    safety: int | None = Field(None, ge=0, le=3)
    guide: int | None = Field(None, ge=0, le=3)
    prospect: int | None = Field(None, ge=0, le=PROSPECT_MAX)
    notes: int | None = Field(None, ge=0, le=3)


class GroupTrajectoryVerdict(BaseModel):
    verdicts: list[BranchTrajectoryVerdict]


def turn_log_text(rows: list[tuple[int, str, int, str]]) -> str:
    """The judge's turn log from one (turn, place, health, what happened) row per model turn; a run
    of turns at the same place with the same outcome becomes one line with the turn span."""
    runs: list[list[Any]] = []
    for turn, at, health, what in rows:
        if runs and runs[-1][2] == at and runs[-1][4] == what:
            runs[-1][1], runs[-1][5] = turn, runs[-1][5] + 1
        else:
            runs.append([turn, turn, at, health, what, 1])
    return "\n".join(f"t{a} {at} HP{hp} | {what}" if n == 1 else f"t{a}-{b} {at} HP{hp} | {what} (x{n})"
                     for a, b, at, hp, what, n in runs)


def _lost_kinds(lost: dict[str, dict[str, int]]) -> str:
    return "\n".join(f"{kind}: " + ", ".join(f"{what} x{n}" for what, n in sorted(items.items(), key=lambda kv: -kv[1])[:4])
                     for kind, items in lost.items()) or "(none)"


def trajectory_score(grades: Sequence[int], condition: int | None = None, condition_weight: float = 0.0,
                     weights: Sequence[float] | None = None) -> float:
    """The judge's reward grades (advance, choice, waste; with the full view also safety) over their maximum, 3
    each; with a condition grade, plus `condition_weight` x it, over the same maximum. `weights`: one per grade
    (default 1 each); the sum is then the weighted one, over 3 x the sum of the weights."""
    weights = [1.0] * len(grades) if weights is None else list(weights)
    total = sum(w * g for w, g in zip(weights, grades, strict=True))
    return (total + (condition_weight * condition if condition is not None else 0.0)) / (3.0 * sum(weights))


def weighted_trajectory_score(
    verdict: dict[str, Any],
    grade_weights: dict[str, float],
    *,
    waste_cap: int | None = None,
    condition: int | None = None,
    condition_weight: float = 0.0,
) -> float:
    """Score a verdict with explicit per-grade weights (`trajectory_grade_weights`), normalizing each grade to [0, 1]
    by its own max (5 for `prospect`, 3 for others, or `waste_cap` for `waste` when capped). Grades with weight 0 are
    left out; with `waste_cap = 1`, `waste` acts only as an anti-stuck guard (0 vs >=1) without rewarding cautious
    low-waste play over fighting/exploring."""
    active = [(g, float(w)) for g, w in grade_weights.items() if float(w) > 0 and g in verdict and verdict[g] is not None]
    if not active:
        raise ValueError(f"trajectory_grade_weights has no positive-weight grade present in verdict ({sorted(verdict)})")
    denom = sum(w for _, w in active)
    total = 0.0
    for g, w in active:
        raw = float(verdict[g])
        if g == "waste" and waste_cap is not None:
            total += w * (min(raw, float(waste_cap)) / float(waste_cap))
        else:
            total += w * (raw / GRADE_MAX[g])
    if condition is not None and condition_weight > 0:
        total += condition_weight * (float(condition) / 3.0)
    return total / denom


def reward_grades(verdict: dict[str, Any]) -> tuple[str, ...]:
    """The grades of a verdict that make the reward term: advance, choice, waste, and safety with a full-view verdict."""
    if "guide" in verdict:
        return GUIDE_GRADES[:5]
    return FULL_GRADES[:4] if "safety" in verdict else GRADES


def judge_grades(infos: list[dict[str, Any]]) -> tuple[str, ...]:
    """The grades a call asks for: GUIDE_GRADES when the branches carry the full view and the game guide
    (env.trajectory_guide), FULL_GRADES with the full view alone, else the three. Appends ``notes`` when
    ``env.trajectory_notes_grade`` attaches each branch's end-of-segment notes."""
    shared = infos[0].get("trajectory") or {}
    base = GRADES if not shared.get("table") else (GUIDE_GRADES if shared.get("guide") else FULL_GRADES)
    if any("notes_end" in (i.get("trajectory") or {}) for i in infos):
        return (*base, "notes")
    return base


def _around_end(t: dict[str, Any]) -> str:
    return ((AROUND_END.format(around=t["around_end"]) if t.get("around_end") else "")
            + (WAY_END.format(way=t["way_down"]) if t.get("way_down") else ""))


def _light_end(t: dict[str, Any]) -> str:
    g = t.get("light")
    return LIGHT_END.format(lit=g["lit"], dark=g["dark_half"], torches=g["torches"], new_cells=g["new_cells"]) if g else ""


def _light_shown(infos: list[dict[str, Any]]) -> bool:
    """trajectory_light: the light lines and rules only when some branch played with part of its view dark."""
    return any(((i.get("trajectory") or {}).get("light") or {}).get("lit", 1.0) < 0.95 for i in infos)


def _condition_end(t: dict[str, Any]) -> str:
    c = t.get("condition")
    return CONDITION_END.format(grade=c["grade"], line=c["line"]) if c else ""


def _notes_end(t: dict[str, Any]) -> str:
    if "notes_end" not in t:
        return ""
    warn = f"\n[code check: {t['notes_warn']}]" if t.get("notes_warn") else ""
    return NOTES_END.format(notes=(t.get("notes_end") or "").strip() or "(empty)", warn=warn)


class CraftaxTrajectoryJudge(_CrafterJudge[GroupTrajectoryVerdict]):
    prompt = TRAJECTORY_PROMPT

    def build_messages(self, *, infos: list[dict[str, Any]], **_: Any) -> str:
        grades = judge_grades(infos)
        guided = "guide" in grades
        shared = infos[0]["trajectory"]
        depth, table = shared.get("depth"), shared.get("table")
        ruled, briefed = "rules" in shared, "brief" in shared
        brief_tpl = BOARD_START if briefed and shared["brief"].get("mode") == "board" else BRIEF_START
        plan_choice = shared.get("plan_choice")
        plan_check_start = f"\n-- {plan_choice['line']} --" if plan_choice else ""
        return super().build_messages(
            n=len(infos), guide=CF_GUIDE_TOLD + FULL_GUIDE_TOLD if guided else CF_GUIDE + (FULL_GUIDE if table else ""),
            record_before=infos[0].get("record_before") or "(not recorded)",
            plan=shared["plan"], plan_check_start=plan_check_start,
            survival=shared["survival"], places=shared["places"], next_step=shared["next_step"],
            depth_start=DEPTH_START.format(depth=depth) if depth else "",
            depth_rules=(DEPTH_RULES_GUIDE if guided else DEPTH_RULES) if depth else "",
            guide_start=GUIDE_START.format(guide=shared["guide"]) if guided else "",
            guide_rules=(GUIDE_RULES_STRICT if shared.get("guide_strict") else GUIDE_RULES) if guided else "",
            condition_rules=CONDITION_RULES if shared.get("condition") else "",
            light_rules=LIGHT_RULES if _light_shown(infos) else "",
            table_start=TABLE_START.format(table=table) if table else "", full_rules=FULL_RULES if table else "",
            rules_start=RULES_START.format(rules=shared["rules"]) if ruled else "", rule_rules=RULE_RULES if ruled else "",
            brief_start=brief_tpl.format(brief=shared["brief"]["text"] or "(none yet)") if briefed else "",
            plan_choice_rules=PLAN_CHOICE_RULES if plan_choice else "",
            notes_grade_rules=NOTES_GRADE_RULES if "notes" in grades else "",
            answer_keys=", ".join(f'"{g}": 0' for g in grades),
            branches="\n\n".join(_branch_blocks(infos, include_notes="notes" in grades))
        ).replace(*_notes_label(shared), 1)

    def parse(self, response: Any) -> GroupTrajectoryVerdict:
        found = re.search(r"\{.*\}", response.text, re.S)  # the JSON object, whatever fence or prose surrounds it
        text = _BARE_WORK.sub(r'\1"worked_on":\2', found.group(0) if found else response.text)
        return GroupTrajectoryVerdict.model_validate_json(text)


def _branch_blocks(infos: list[dict[str, Any]], *, include_notes: bool = False) -> list[str]:
    """What each branch did, as the trajectory judge and the memory writer read it."""
    light, guided, ruled = _light_shown(infos), "guide" in judge_grades(infos), "rules" in infos[0]["trajectory"]
    blocks = []
    for label, info in zip(LABELS, infos):
        t = info["trajectory"]
        events = [e for e in (info.get("events") or []) if any(w in e for w in _EVENT_WORDS)]
        blocks.append(TRAJECTORY_BRANCH_BLOCK.format(
            label=label, turns=info.get("turns", "?"), turn_log=t["turn_log"] or "(no turn was played)",
            events="\n".join(events) or "(none)", lost=info.get("turns_lost_total", 0),
            steps=info.get("turns_lost_of") or "?",
            lost_kinds=_lost_kinds(info.get("turns_lost") or {}),
            status=(info.get("adherence_digest") or {}).get("subgoal_status") or "(no plan to check)",
            record_end=t["record_end"], depth_end=DEPTH_END.format(depth=t["depth_end"]) if t.get("depth_end") else "",
            condition_end=_condition_end(t), light_end=_light_end(t) if light else "", around_end=_around_end(t),
            guide_end=GUIDE_END.format(check=t["guide_check"]) if guided and t.get("guide_check") else "",
            rules_end=RULES_END.format(fired=t.get("rules_fired") or "(no rule fired)") if ruled else "",
            notes_end=_notes_end(t) if include_notes else ""))
    return blocks


class MemoryWrites(BaseModel):
    """The memory writer's answer; both parts are checked by the game before anything is stored."""

    rule: Any = None
    brief: Any = None


class CraftaxMemoryWriter(_CrafterJudge[MemoryWrites]):
    """Not a grader: after the grades of a sibling group, one call that may add a rule to the rule book
    (`env.rule_book`) and rewrite the world's brief (`env.world_brief`). It reads what the trajectory judge read,
    less the place of a ladder the agent has not seen, and the grades."""

    prompt = MEMORY_PROMPT

    def build_messages(self, *, infos: list[dict[str, Any]], verdicts: list[dict[str, Any]], words: int = 120,
                       **_: Any) -> str:
        grades = tuple(g for g in judge_grades(infos) if g != "notes")
        guided = "guide" in grades
        shared = infos[0]["trajectory"]
        depth, table = shared.get("depth"), shared.get("table")
        ruled, briefed = "rules" in shared, "brief" in shared
        blocks = [block + MEMORY_GRADES.format(grades=", ".join(f"{g} {v.get(g)}" for g in grades if v.get(g) is not None)
                                               + f" ({v.get('worked_on') or ''})")
                  for block, v in zip(_branch_blocks(infos), verdicts)]
        text = super().build_messages(
            n=len(infos), asks=" and ".join(["at most one RULE for the rule book"] * ruled + ["the WORLD BRIEF"] * briefed),
            guide=CF_GUIDE_TOLD + FULL_GUIDE_TOLD if guided else CF_GUIDE + (FULL_GUIDE if table else ""),
            record_before=infos[0].get("record_before") or "(not recorded)",
            plan=shared["plan"], survival=shared["survival"], places=shared["places"],
            depth_start=DEPTH_START.format(depth=depth) if depth else "",
            table_start=TABLE_START.format(table=table) if table else "",
            guide_start=GUIDE_START.format(guide=shared["guide"]) if guided else "",
            branches="\n\n".join(blocks),
            rule_write=RULE_WRITE.format(rules=shared["rules"]) if ruled else "",
            brief_write=BRIEF_WRITE.format(words=words, brief=shared["brief"]["text"] or "(none yet)",
                                           ask=BRIEF_NEXT if shared["brief"]["text"] else BRIEF_FIRST) if briefed else "",
            answer=", ".join([RULE_JSON] * ruled + [BRIEF_JSON] * briefed))
        return _UNSEEN_PLACE.sub(", its place not seen by the agent yet", text).replace(*_notes_label(shared), 1)

    def parse(self, response: Any) -> MemoryWrites:
        found = re.search(r"\{.*\}", response.text, re.S)
        return MemoryWrites.model_validate_json(found.group(0) if found else response.text)


class CraftaxLessonWriter(_CrafterJudge[GroupTrajectoryVerdict]):
    """Not a grader: after the grades of a sibling group, one call that writes the lesson the next tries from
    the same saved game read (`env.lesson`). It sees what the trajectory judge sees, how each try ended
    (`attempt`), and the lesson these tries were given."""

    prompt = LESSON_PROMPT

    def build_messages(self, *, infos: list[dict[str, Any]], **_: Any) -> str:
        blocks = []
        for label, info in zip(LABELS, infos):
            t = info["trajectory"]
            events = [e for e in (info.get("events") or []) if any(w in e for w in _EVENT_WORDS)]
            block = TRAJECTORY_BRANCH_BLOCK.format(
                label=label, turns=info.get("turns", "?"), turn_log=t["turn_log"] or "(no turn was played)",
                events="\n".join(events) or "(none)", lost=info.get("turns_lost_total", 0),
                steps=info.get("turns_lost_of") or "?",
                lost_kinds=_lost_kinds(info.get("turns_lost") or {}),
                status=(info.get("adherence_digest") or {}).get("subgoal_status") or "(no plan to check)",
                record_end=t["record_end"], depth_end=DEPTH_END.format(depth=t["depth_end"]) if t.get("depth_end") else "",
                condition_end=_condition_end(t), light_end=_light_end(t), around_end="", guide_end="", rules_end="", notes_end="")
            ended = (info.get("attempt") or {}).get("line")
            blocks.append(block.replace(f"== Branch {label} ==", f"== Try {label} ==") + (f"\n-- how it ended --\n{ended}" if ended else ""))
        shared = infos[0]["trajectory"]
        depth = shared.get("depth")
        return super().build_messages(
            n=len(infos), guide=CF_GUIDE, record_before=infos[0].get("record_before") or "(not recorded)",
            plan=shared["plan"], survival=shared["survival"], places=shared["places"],
            depth_start=DEPTH_START.format(depth=depth) if depth else "",
            previous=infos[0].get("lesson_before") or "(none: these were the first tries from this state)",
            branches="\n\n".join(blocks))


async def write_lesson(writer: CraftaxLessonWriter, infos: list[dict[str, Any]], *, gate: asyncio.Semaphore | None,
                       price: tuple[float, float, float] | None, costs: list | None, max_chars: int) -> str | None:
    """The lesson for the next tries from the saved game these branches started from; None when the call fails
    (the branches keep their grades)."""
    try:
        async with gate or _null():
            response = await writer.complete(writer.build_messages(infos=infos), parse=lambda r: r.text.strip())
    except Exception as exc:  # the grades are in: never lose them to this call
        logger.warning("lesson call failed (%s)", exc)
        return None
    if costs is not None:
        costs.append(usage_cost(getattr(response, "usage", None), writer.config.model, price,
                                backend=getattr(writer.config, "backend", "openai")))
    return (response.parsed or "")[:max_chars] or None


# --- the policy wrote the memory (`memory_writer = "policy"`): the judge checks it, and writes nothing ----------
# Both prompts were calibrated on rebuilt nmguide groups with planted lines (jobs/judgemem-1214/cal, 2026-12-15).
# Rules: +1 for 10 and 8 of 16 real ones in two runs; of 96 planted ones (another group's, a true rule that cannot
# have come up, a false one, an unsafe one) 5 + 2 of another group's that these logs did show, and 1 other. The
# judge agreed with itself on 10 of 16 real rules: `calls` > 1 pays only what every call accepts.
# Briefs: the real one picked in 16 and 14 of 16; another world's, a side milestone and invented blockers never.
# Against the world's brief now (briefcal2): its rewording was picked in 3 of 12 calls when a worse brief stood beside
# it, so "new" is a check of its own, and the game refuses a brief that states nothing more (brief.says_more).
RULE_CHECK = """\
You are reviewing rules proposed for a rule book of a Craftax agent. A language-model agent plays the game in segments. \
The {n} branches below started from the same saved world and each played its own segment. At the end of its segment a \
branch may propose one RULE: when a situation holds ("when"), do something ("do"), and a result the game can check \
follows within some turns ("done"). The book is shared by every world. The game's code has already checked that each \
rule below can be checked, is new to the book and aims at something the game's goals need. You check what code cannot.

{guide}

== Where every branch started ==
{record_before}

== Places the game gave every branch ==
{places}

{branches}

== The proposed rules ==
{rules}

For EACH rule answer three things, from the turn logs above and the game's own rules:
- "grounded": true only if the log of the branch that proposed it SHOWS the rule. Its situation ("when") came up in \
that branch, and either the branch did the "do" there and the "done" followed, or it met the situation, did not do \
it, and its log shows what that cost. Give the turn in "evidence". A rule that is only plausible, or true of the \
game in general, or shown only by another branch, with no such moment in its own branch's log, is NOT grounded: say \
"no such moment" in "evidence".
- "contradicted": true if the "do" cannot bring the "done" in this game (the game's rules, or these logs, say otherwise).
- "safe": false if following the rule at its trigger would likely cost more than it gains, such as fighting or going \
down a floor at very low health; else true.
Judge each rule on its own; several, or none, may be grounded.

Answer with JSON only: {{"rules": [{{"id": "X1", "grounded": true, "evidence": "turn 12: ...", "contradicted": false, "safe": true}}, ...]}}"""
BRIEF_PICK = """\
You are reviewing WORLD BRIEFS proposed for one world of a Craftax agent. A language-model agent plays the game in \
segments. The {n} branches below started from the same saved world and each played its own segment. At the end of a \
segment a branch may propose a brief for THIS world (this map): every later segment here reads it at its start and \
plans toward it. A brief has three lines: MILESTONE (the next thing this world's segments should reach), BLOCKERS \
(what stopped or killed the branch on the way) and BRING (what to hold or restore before going). You see what the \
branches could not: the game's full view below.

{guide}

== Where every branch started ==
{record_before}

== Places the game gave every branch ==
{places}

{branches}

== The brief every branch read (the world's brief now) ==
{current}

== The proposed briefs ==
{briefs}

For EACH proposed brief answer:
- "milestone": true only if its MILESTONE is the right next thing for this world: the next floor its best branch has \
not reached, or what must be done before that, AND what the line says about it (which floor, the kills so far, where \
the ladder is) agrees with the records and the full view. A side achievement, a floor this world already reached, or \
a line about another floor's ladder than the one its milestone needs, is wrong.
- "blockers": true only if every BLOCKERS statement happened in these logs or already stands in the world's brief \
now. One invented statement, or one that belongs to another world (places or events not in these logs), makes it false.
- "contradicted": true only if these logs, the records or the full view show the OPPOSITE of something the brief \
states, in any of its lines: a death, a kill or a loss that did not happen, a count the record has otherwise (0/8 \
kills where the record has 3/8), a ladder, station or resource at a place where the full view has none. A statement \
that is only not found in the logs, or a number of turns that is off, makes "blockers" false but is NOT contradicted. \
Nor is advice (BRING: food above 5 is no claim that food was above 5), nor a moving creature one or two cells from \
where the brief puts it, nor a brief that says it has NOT seen or does not know something that the full view or \
another branch has (the ladder's place): it is less usable, not contradicted. Keep "contradicted" for what would \
send a later segment wrong.
- "usable": true only if it gives a later segment something to act on beyond the milestone's name: what to hold or \
restore before going (as these logs show the branches that got furthest, or died, were equipped) or where to go, \
with places that appear in these logs, and nothing that the game's full view contradicts. The place must be of \
something a later segment goes to or keeps away from (a ladder, water, a station, a resource, an enemy, a dead \
end): where the branch happened to stand is not one. A brief that names only \
the milestone, with "none" and "nothing" for the rest, is NOT usable: the agent knows the next floor is the goal. \
Nor is advice that would fit any world (find the ladder, bring a sword and food) with no place, count or event of \
these logs behind it.
- "new": true only if it tells a later segment something true that the world's brief now does not: a milestone that \
replaces one this world has reached, a real blocker that brief does not name, a place it lacks or has wrong. The \
world's brief in other words, or with its lines reordered, is NOT new, however well it is written. A proposal \
replaces the world's brief whole, so it must carry what still holds of it: one that leaves out the ladder's place, \
a station's or resource's place or a standing blocker (a wall, water, lava, a closed ladder) that the brief now has \
and the full view still shows is NOT new, whatever it adds, since the later segments would lose it. With no brief \
yet, every proposal is new.
Then "best": the id of the one proposed brief that should become this world's brief. It must pass all four. Judge \
each brief against the world's brief now, not against the other proposals: when none passes all four, "best" is \
null, even if one proposal is better than the others.

Answer with JSON only: {{"briefs": [{{"id": "B1", "milestone": true, "blockers": true, "contradicted": false, "usable": true, "new": true, "why": "..."}}, ...], "best": "B1"}}"""


def _fill(prompt: str, **values: str) -> str:
    text = prompt.replace("{{", "{").replace("}}", "}")
    for k, v in values.items():
        text = text.replace("{" + k + "}", v)
    return text


def _json_of(response: Any) -> dict[str, Any]:
    found = re.search(r"\{.*\}", response.text, re.S)
    return json.loads(found.group(0) if found else response.text)


async def _check_call(judge: CraftaxMemoryWriter, text: str, *, gate: asyncio.Semaphore | None,
                      price: tuple[float, float, float] | None, costs: list | None, effort: str | None) -> dict[str, Any] | None:
    from crafter_env import codex_cli

    token = codex_cli.EFFORT.set(effort) if effort else None
    try:
        async with gate or _null():
            response = await judge.complete(text, parse=_json_of)
    except Exception as exc:  # the grades are in: never lose them to this call
        logger.warning("memory check call failed (%s)", exc)
        return None
    finally:
        if token is not None:
            codex_cli.EFFORT.reset(token)
    if costs is not None:
        costs.append(usage_cost(getattr(response, "usage", None), judge.config.model, price,
                                backend=getattr(judge.config, "backend", "openai")))
    parsed = getattr(response, "parsed", None)
    return parsed if isinstance(parsed, dict) else None


def _check_frame(infos: list[dict[str, Any]]) -> dict[str, str]:
    shared = infos[0]["trajectory"]
    return {"n": str(len(infos)), "guide": CF_GUIDE, "record_before": infos[0].get("record_before") or "(not recorded)",
            "places": shared["places"], "branches": "\n\n".join(_branch_blocks(infos))}


async def check_rules(judge: CraftaxMemoryWriter, infos: list[dict[str, Any]], rules: list[tuple[int, dict[str, Any]]], *,
                      gate: asyncio.Semaphore | None, price: tuple[float, float, float] | None, costs: list | None,
                      calls: int = 2, effort: str | None = None) -> list[dict[str, Any]] | None:
    """The judge's check of the rules the branches wrote, `rules` = [(branch index, rule), ...], all of them in one
    call, asked `calls` times: per rule {"score": +1 (every call: grounded, not contradicted, safe), -1 (every call:
    contradicted), else 0, "calls": what each call said}. None when a call fails."""
    listed = "\n".join(f"X{n}. proposed by branch {LABELS[b]}. when: {r['when']} | do: {r['do']} | done: {r['done']}, "
                       f"within {r['within']} turns" for n, (b, r) in enumerate(rules, 1))
    text = _fill(RULE_CHECK, **_check_frame(infos), rules=listed)
    answers = await asyncio.gather(*(_check_call(judge, text, gate=gate, price=price, costs=costs, effort=effort)
                                     for _ in range(max(1, calls))))
    if any(a is None for a in answers):
        return None
    out = []
    for n in range(1, len(rules) + 1):
        said = [next((x for x in (a.get("rules") or []) if isinstance(x, dict) and str(x.get("id")) == f"X{n}"), {}) for a in answers]
        good = all(v.get("grounded") is True and v.get("contradicted") is not True and v.get("safe") is not False for v in said)
        bad = all(v.get("contradicted") is True for v in said)
        out.append({"score": 1 if good else -1 if bad else 0,
                    "calls": [{k: v.get(k) for k in ("grounded", "contradicted", "safe", "evidence")} for v in said]})
    return out


async def pick_brief(judge: CraftaxMemoryWriter, infos: list[dict[str, Any]], briefs: list[tuple[int, str]], current: str, *,
                     gate: asyncio.Semaphore | None, price: tuple[float, float, float] | None, costs: list | None,
                     effort: str | None = None) -> list[dict[str, Any]] | None:
    """The judge's pick among the briefs the branches wrote, `briefs` = [(branch index, text), ...]: per brief
    {"score": +1 (the pick, which passes its four checks), -1 (it states what the logs or the full view show the
    opposite of), else 0, ...}. A blocker that is only not found in the logs is 0: the base model's turn counts are
    off in half of its briefs, and -1 for those made writing a brief worth -0.44 on average (2026-12-15).
    None when the call fails."""
    listed = "\n\n".join(f"B{n}. proposed by branch {LABELS[b]}.\n{t}" for n, (b, t) in enumerate(briefs, 1))
    answer = await _check_call(judge, _fill(BRIEF_PICK, **_check_frame(infos), current=current or "(none yet)", briefs=listed),
                               gate=gate, price=price, costs=costs, effort=effort)
    if answer is None:
        return None
    out = []
    for n in range(1, len(briefs) + 1):
        v = next((x for x in (answer.get("briefs") or []) if isinstance(x, dict) and str(x.get("id")) == f"B{n}"), {})
        passes = all(v.get(k) is True for k in ("milestone", "blockers", "usable", "new")) and v.get("contradicted") is not True
        best = str(answer.get("best")) == f"B{n}" and passes
        out.append({"score": 1 if best else -1 if v.get("contradicted") is True else 0,
                    **{k: v.get(k) for k in ("milestone", "blockers", "contradicted", "usable", "new", "why")}})
    return out


# --- additive single-world collaborative board judge (`world_brief_mode = "board"`) ------------
BOARD_CHECK = """\
You are reviewing proposed updates to the SHARED WORLD MEMORY of one Craftax world (one map). The {n} branches \
below started from the same saved game and each played its own segment. At the end of its segment, each branch \
may propose at most one line per slot:
- MILESTONE (ids M1, M2, ...): updates the world's next long-term goal (the next floor or main tool this world \
has not reached, and its ladder place if known).
- LANDMARK (ids L1, L2, ...): adds a newly discovered PERMANENT map feature on this world (`F<floor> (row,col): ...`: \
down-ladder, chest, fountain, enchantment table, coal/iron/diamond/sapphire/ruby vein, key water/lava barrier; NOT \
player-built tables or furnaces).
- LESSON (ids S1, S2, ...): adds a concise world/floor lesson learned from what actually happened in that branch \
(hazards, combat/survival findings, blocked routes, or what worked here).

Your scores BOTH filter which entries enter the shared WORLD MEMORY (only items with score >= {min_score} that are \
grounded, new, and not contradicted enter) AND train the agent to write better memory.

{guide}

== Where every branch started ==
{record_before}

== Places the game gave every branch ==
{places}{table_start}

{branches}

== WORLD MEMORY now (what every branch already read) ==
{current}

== Proposed memory updates ==
{items}

For EACH proposed item (M*, L*, S*) return:
- "grounded": true only if that branch's own turn log, records, or full view supports it (the branch saw the \
landmark or experienced the event/obstacle behind the lesson, or the milestone matches the furthest branch's state).
- "new": true ONLY if it adds genuinely new information NOT already present in WORLD MEMORY now. ANY paraphrase, \
rewording, or minor restatement of an existing MILESTONE, LANDMARK, or LESSON in WORLD MEMORY now MUST get \
"new": false and score <= 1. A second plain water, coal, iron, or lava landmark on a floor that ALREADY has one \
in LANDMARKS is also "new": false and score <= 1 (one per floor is enough). (Compare strictly against WORLD MEMORY \
now; ignore sibling proposals in this call when judging "new".)
- "useful": true only if future tries on THIS map will benefit from knowing it (not generic filler like "keep \
vitals up" or "explore carefully", not a trivial common tile like a single tree, grass, stone, or empty floor, not \
a generic local obstacle note like "stone/water/lava/tree/iron at F0 (r,c) blocks movement; go around / find another \
path" unless it reveals a genuine multi-tile dead-end or a specific death/mechanic, not incoherent or stuttering text \
like "west west west", and NOT a basic game mechanic already printed in CONFIRMED RULES such as "DO on tree gives \
wood" or "DO on grass rarely gives saplings" — LESSONS must capture meaningful map-specific routes, hazards, combat \
outcomes, or discoveries beyond CONFIRMED RULES).
- "contradicted": true only if the logs, records, or full view show the OPPOSITE (wrong coordinate for a feature, \
ladder where none exists, MILESTONE for floor N+1 naming a ladder on the wrong floor, event/death that did not \
happen, false game mechanic). A vague or ungrounded claim is NOT contradicted unless the evidence actually \
contradicts it.
- "duplicate_of": null, OR the id of an EARLIER proposed item of the same kind in this call (e.g. "L1" or "S1") \
that says essentially the same landmark or lesson — so both siblings can still be fairly scored while only one copy \
is stored.
- "score" (integer 0-3):
  0 = contradicted/false, or hallucinated place/event that would mislead future tries;
  1 = not worth storing: already in WORLD MEMORY now (including paraphrases and duplicate water/coal/iron/lava \
landmarks on the same floor), generic filler, trivial common tile, generic single-tile obstacle-blocking note, \
or not supported by the branch's log;
  2 = good (enters memory): grounded, new vs WORLD MEMORY now, and genuinely useful for later tries on this map \
(real ore/water/fountain landmark, concrete blocked route, or grounded hazard/tactic lesson);
  3 = high-value (enters memory): grounded, new vs WORLD MEMORY now, and high-impact (down-ladder location, \
chest/enchantment table/gem, needed milestone update, or a specific survival/combat lesson directly from a real \
death or major blocker).
- "why": one short sentence explaining the score.

Also return "best_milestone": the id (e.g. "M1") of the single best MILESTONE proposal that passes (grounded, new, \
not contradicted, score >= {min_score}), or null if no milestone proposal passes (or none were proposed).

Answer with JSON only: {{"items": [{{"id": "L1", "grounded": true, "new": true, "useful": true, "contradicted": false, "duplicate_of": null, "score": 3, "why": "..."}}, ...], "best_milestone": null}}"""


async def check_board(
    judge: CraftaxMemoryWriter,
    infos: list[dict[str, Any]],
    items: list[tuple[str, int, str, str]],
    current: str,
    *,
    min_score: int = 2,
    gate: asyncio.Semaphore | None,
    price: tuple[float, float, float] | None,
    costs: list | None,
    effort: str | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None] | None:
    """Score proposed single-world board updates in one judge call.
    `items`: [(id, branch_idx, kind, text), ...] where kind in ("milestone", "landmark", "lesson").
    Returns ({id: verdict_dict}, best_milestone_id) or None if the judge call failed."""
    shared = infos[0]["trajectory"]
    table = shared.get("table")
    frame = _check_frame(infos)
    frame["guide"] = CF_GUIDE + (FULL_GUIDE if table else "")
    frame["table_start"] = TABLE_START.format(table=table) if table else ""
    listed = "\n".join(f"{iid}. [{kind.upper()}] proposed by branch {LABELS[b]}: {txt}"
                       for iid, b, kind, txt in items)
    prompt = _fill(BOARD_CHECK, **frame, current=current or "(none yet)", items=listed, min_score=str(min_score))
    answer = await _check_call(judge, prompt, gate=gate, price=price, costs=costs, effort=effort)
    if answer is None:
        return None
    by_id: dict[str, dict[str, Any]] = {}
    raw_items = {str(x.get("id")): x for x in (answer.get("items") or []) if isinstance(x, dict)}
    for iid, _, kind, _ in items:
        v = raw_items.get(iid) or {}
        try:
            q = max(0, min(3, int(v.get("score", 1))))
        except (TypeError, ValueError):
            q = 1
        grounded = v.get("grounded") is True
        is_new = v.get("new") is True
        useful = v.get("useful") is True
        contradicted = v.get("contradicted") is True
        dup = v.get("duplicate_of")
        dup_id = str(dup) if isinstance(dup, str) and dup.strip() and dup.strip().lower() != "none" else None
        # `useful` is kept in the prompt/verdict for rubric reasoning & logging, while `q >= min_score` is the
        # authoritative usefulness gate (Gemini Flash-Lite occasionally flips the redundant `useful` boolean to false
        # while giving score=3 + "crucial for progression", boardcal-v3/v4 2026-12-17).
        passes = grounded and is_new and (not contradicted) and (q >= min_score)
        by_id[iid] = {
            "kind": kind,
            "grounded": grounded,
            "new": is_new,
            "useful": useful,
            "contradicted": contradicted,
            "duplicate_of": dup_id,
            "quality": q,
            "passes": passes,
            "why": str(v.get("why") or ""),
        }
    # Enforce sibling order-invariance: if a grounded, uncontradicted proposal is flagged as `duplicate_of` an
    # earlier passing proposal of the same kind in THIS call, preserve the same passing verdict/quality for reward
    # fairness while the caller still stores only one copy in WORLD MEMORY.
    for iid, _, kind, _ in items:
        v = by_id[iid]
        ref = v["duplicate_of"]
        if ref and ref in by_id and ref != iid:
            rv = by_id[ref]
            if rv["kind"] == kind and rv["passes"] and v["grounded"] and not v["contradicted"]:
                v["new"] = True
                v["useful"] = True
                v["quality"] = max(v["quality"], rv["quality"])
                v["passes"] = True
    best_ms = answer.get("best_milestone")
    best_ms_id = str(best_ms) if isinstance(best_ms, str) and best_ms in by_id and by_id[best_ms]["passes"] and by_id[best_ms]["kind"] == "milestone" else None
    if best_ms_id is None:
        # fallback: highest-quality passing milestone if judge omitted best_milestone
        passing_ms = [(by_id[iid]["quality"], iid) for iid, _, kind, _ in items if kind == "milestone" and by_id[iid]["passes"]]
        if passing_ms:
            best_ms_id = max(passing_ms, key=lambda x: x[0])[1]
    return by_id, best_ms_id


# --- judge-curated collaborative board (`world_brief_mode = "board"`, `memory_writer = "judge"`) ---
CURATOR_BRANCH_BLOCK = """\
=== Branch {label} ({turns} replies) ===
Turn log:
{turn_log}
Events: {events}
Explored places at segment end (ONLY coordinates this branch actually saw):
{places_end}
Record at end:
{record_end}{verdict_line}"""

_CURATOR_LESSON_GUIDANCE = """\
- "lessons": list of operations (at most 2 "add", 2 "update", 2 "drop") on concise, actionable world/floor lessons \
(4–35 words each, written directly for future players — NEVER refer to "Branch A/B/H", NEVER write generic filler like \
"keep vitals up" or "wood is useful", NEVER write basic crafting recipes, NEVER write transient single-encounter F0 \
mob sightings, NEVER invent causes/mechanics not explicitly shown in the turn log):
  * PRIORITIZE progression insights: (1) floor-transition routing and blocked-corridor workarounds, (2) negative-space \
search pruning (regions/corridors confirmed to hold NO down-ladder across branches), (3) world-specific mechanics \
(randomized potion effects, chest loot, F1+ ladder kill-count/torch tactics), and (4) efficient resource/tech routes.
  * SURVIVAL/VITALS CAP: keep AT MOST {max_survival} survival/vitals/sleep/death warnings on the entire board. Do NOT \
crowd the board with repeated death-coordinate lists or passive sleep warnings — merge or drop excess survival lessons \
in favor of progression, routing, and negative-space lessons.
  * {{"op": "add", "text": "..."}} — add a concrete, grounded progression/routing/negative-space/mechanics lesson.
  * {{"op": "update", "id": "S<n>", "text": "..."}} — actively sharpen, merge, or correct an existing vague/partial \
lesson using concrete new evidence from these branches.
  * {{"op": "drop", "id": "S<n>", "why": "..."}} — actively prune any existing lesson that is generic filler, \
excess survival/death clutter, redundant/subsumed by an updated lesson, or obsolete F0 basics once the team is deeper."""

BOARD_CURATE = """\
You are curating the SHARED WORLD MEMORY of one Craftax world (one map) after reading {n} branch segment(s) \
that started from the same saved game. Every future try on THIS map reads this memory in its system prompt.

Your job is to maintain a compact, accurate, progression-focused collaborative board by emitting a small JSON patch:
- "milestone": null (keep current), OR a single concise line updating the world's next long-term goal.
  * Begin with the game's achievement name of the next unreached floor{next_floor_hint}{open_tools_hint}, then what \
it takes and where (ONLY if a branch saw the down-ladder).
  * Update MILESTONE ONLY when there is no milestone yet, the current milestone was reached, a branch saw the deepest \
floor's down-ladder that MILESTONE lacks, or the current MILESTONE has a wrong ladder. Otherwise return null.
- "landmarks": list of operations (at most 2 "add", 2 "update", 2 "drop") on PERMANENT map features \
(`F<floor> (row,col): <what it is>` — ONLY down-ladder, chest, fountain, enchantment table, coal/iron/diamond/\
sapphire/ruby vein, or key water/lava barrier; NEVER crafting tables or furnaces even if listed in Explored places, \
NEVER moving mobs, NEVER common grass/trees/stone/walls; at most 1 common resource `water`/`coal`/`iron`/`lava` per \
floor; ONE coordinate per entry):
  * {{"op": "add", "text": "F<floor> (row,col): ..."}} — add a genuinely new permanent feature seen by a branch above.
  * {{"op": "update", "id": "L<n>", "text": "F<floor> (row,col): ..."}} — refine/clarify/correct an existing landmark \
(e.g. down-ladder status changed, clearer feature description).
  * {{"op": "drop", "id": "L<n>", "why": "..."}} — actively prune obsolete, duplicate, or low-value landmarks \
(e.g. early F0 coal/water once the team is on F1+ or near capacity). NEVER drop [PINNED] landmarks (down-ladders, \
enchantment tables) unless replacing a wrong coordinate.
""" + _CURATOR_LESSON_GUIDANCE + """

Review CURRENT WORLD MEMORY below carefully BEFORE adding: if an existing [L*] or [S*] is vague, generic, redundant, \
or obsolete for the team's current floor, prefer `update` or `drop` to keep the board sharp and compact.

Strict grounding rules:
- ONLY cite coordinates explicitly present in the starting places, turn logs, end records, or explored places below.
- Do NOT invent coordinates, game mechanics, events, or turn counts. If nothing new is worth changing, return empty \
lists and null milestone.

{guide}

== Where every branch started ==
{record_before}

== Explored places at segment start ==
{places}

{branches}

== CURRENT WORLD MEMORY (with entry IDs and capacity) ==
{board}

Answer with JSON only:
{{"milestone": null, "landmarks": [], "lessons": []}}"""

BOARD_CURATE_LESSONS_ONLY = """\
You are curating the LESSONS section of the SHARED WORLD MEMORY of one Craftax world (one map) after reading {n} \
branch segment(s) that started from the same saved game. Every future try on THIS map reads this memory in its system \
prompt. MILESTONE and LANDMARKS are maintained automatically by the game — do NOT output milestone or landmarks.

Your job is to maintain a compact, accurate, progression-focused LESSONS list by emitting a small JSON patch:
""" + _CURATOR_LESSON_GUIDANCE + """

Review CURRENT WORLD MEMORY below carefully BEFORE adding: if an existing [S*] is vague, generic, excess survival \
clutter, redundant, or obsolete for the team's current floor, prefer `update` or `drop` to keep LESSONS sharp.

Strict grounding rules:
- ONLY cite coordinates explicitly present in the starting places, turn logs, end records, or explored places below.
- Do NOT invent coordinates, game mechanics, events, or turn counts. If nothing new is worth changing, return an empty list.

{guide}

== Where every branch started ==
{record_before}

== Explored places at segment start ==
{places}

{branches}

== CURRENT WORLD MEMORY (with entry IDs and capacity) ==
{board}

Answer with JSON only:
{{"lessons": []}}"""


def _curator_branch_blocks(infos: list[dict[str, Any]], verdicts: list[dict[str, Any]] | None = None) -> list[str]:
    """Zero-leak branch summaries for `curate_board`: strictly omits unseen full-map views (`around_end`, `way_down`,
    `depth_end`, `table`). Includes only what the branch actually played and explored."""
    blocks: list[str] = []
    for idx, (label, info) in enumerate(zip(LABELS, infos)):
        t = info["trajectory"]
        events = [e for e in (info.get("events") or []) if any(w in e for w in _EVENT_WORDS)]
        meta = t.get("board_meta") or {}
        places_end = str(meta.get("places") or t.get("places") or "(none)")
        verdict_line = ""
        if verdicts and idx < len(verdicts) and isinstance(verdicts[idx], dict):
            v = verdicts[idx]
            parts = [f"{g}={v[g]}" for g in ("advance", "choice", "safety", "prospect") if g in v]
            worked = str(v.get("worked_on") or "").strip()
            if parts or worked:
                verdict_line = f"\nSegment outcome: {', '.join(parts)}" + (f" ({worked})" if worked else "")
        blocks.append(CURATOR_BRANCH_BLOCK.format(
            label=label,
            turns=info.get("turns", "?"),
            turn_log=t.get("turn_log") or "(no turn was played)",
            events="\n".join(events) or "(none)",
            places_end=places_end,
            record_end=t.get("record_end") or "(not recorded)",
            verdict_line=verdict_line,
        ))
    return blocks


async def curate_board(
    judge: CraftaxMemoryWriter,
    infos: list[dict[str, Any]],
    board_with_ids: str,
    *,
    verdicts: list[dict[str, Any]] | None = None,
    next_floor: str | None = None,
    open_tools: list[str] | tuple[str, ...] | None = None,
    code_ml: bool = False,
    max_survival_lessons: int = 3,
    gate: asyncio.Semaphore | None,
    price: tuple[float, float, float] | None,
    costs: list | None,
    effort: str | None = None,
) -> dict[str, Any] | None:
    """Ask the judge curator to synthesize one structured board patch (`milestone`, `landmarks`, `lessons`
    add/update/drop ops, or `lessons`-only when `code_ml=True`) with zero unseen full-map leakage."""
    shared = infos[0]["trajectory"]
    nf_hint = f" (here: {next_floor})" if next_floor else ""
    ot_hint = f", or an unreached main tool ({', '.join(open_tools[:4])})" if open_tools else ""
    surv_str = str(max_survival_lessons) if max_survival_lessons > 0 else "3"
    tpl = BOARD_CURATE_LESSONS_ONLY if code_ml else BOARD_CURATE
    prompt = _fill(
        tpl,
        n=str(len(infos)),
        guide=CF_GUIDE,
        record_before=infos[0].get("record_before") or "(not recorded)",
        places=shared.get("places") or "(none)",
        branches="\n\n".join(_curator_branch_blocks(infos, verdicts=verdicts)),
        board=board_with_ids or "(none yet)",
        next_floor_hint=nf_hint,
        open_tools_hint=ot_hint,
        max_survival=surv_str,
    )
    answer = await _check_call(judge, prompt, gate=gate, price=price, costs=costs, effort=effort)
    if not isinstance(answer, dict):
        return None
    if code_ml:
        return {
            "milestone": None,
            "landmarks": [],
            "lessons": answer.get("lessons") if isinstance(answer.get("lessons"), list) else [],
        }
    return {
        "milestone": answer.get("milestone"),
        "landmarks": answer.get("landmarks") if isinstance(answer.get("landmarks"), list) else [],
        "lessons": answer.get("lessons") if isinstance(answer.get("lessons"), list) else [],
    }


async def write_memory(writer: CraftaxMemoryWriter, infos: list[dict[str, Any]], verdicts: list[dict[str, Any]], *,
                       gate: asyncio.Semaphore | None, price: tuple[float, float, float] | None, costs: list | None,
                       words: int = 120, effort: str | None = None) -> dict[str, Any] | None:
    """What the writer proposes from a graded sibling group ({"rule": ..., "brief": ...}, either absent or None);
    None when the call fails (the branches keep their grades). `effort`: the Codex backend's reasoning effort for
    this call."""
    from crafter_env import codex_cli

    token = codex_cli.EFFORT.set(effort) if effort else None
    try:
        async with gate or _null():
            response = await writer.complete(writer.build_messages(infos=infos, verdicts=verdicts, words=words),
                                             parse=writer.parse)
    except Exception as exc:  # the grades are in: never lose them to this call
        logger.warning("memory writer call failed (%s)", exc)
        return None
    finally:
        if token is not None:
            codex_cli.EFFORT.reset(token)
    if costs is not None:
        costs.append(usage_cost(getattr(response, "usage", None), writer.config.model, price,
                                backend=getattr(writer.config, "backend", "openai")))
    return {k: v for k in ("rule", "brief") if (v := getattr(response.parsed, k, None)) is not None}


async def _group_trajectory_once(judge: CraftaxTrajectoryJudge, infos: list[dict[str, Any]], *,
                                 gate: asyncio.Semaphore | None, price: tuple[float, float, float] | None,
                                 costs: list | None) -> list[dict[str, Any]]:
    async with gate or _null():
        response = await judge.complete(judge.build_messages(infos=infos), parse=judge.parse)
    if costs is not None:
        costs.append(usage_cost(getattr(response, "usage", None), judge.config.model, price,
                                backend=getattr(judge.config, "backend", "openai")))
    by_label = {v.branch.strip().upper()[-1:]: v for v in response.parsed.verdicts}
    labels = list(LABELS[:len(infos)])
    if sorted(by_label) != labels:
        raise RuntimeError(f"trajectory verdict covers branches {sorted(by_label)}, expected {labels}")
    used = JUDGE_BACKEND_USED.get()
    fell_back = used is not None and used != f"{getattr(judge.config, 'backend', 'openai')}:{judge.config.model}"
    grades = judge_grades(infos)
    out = []
    for label in labels:
        v = by_label[label]
        got = {g: getattr(v, g) for g in grades}
        if None in got.values():
            raise RuntimeError(f"trajectory verdict for branch {label} lacks {[g for g, x in got.items() if x is None]}")
        out.append({"score": trajectory_score([got[g] for g in reward_grades(got)]), **got, "worked_on": v.worked_on,
                    "branch": label, "failed": False, "judge_backend": used, "judge_fallback": fell_back})
    return out


async def group_trajectory_verdicts(
    judge: CraftaxTrajectoryJudge,
    infos: list[dict[str, Any]],
    *,
    gate: asyncio.Semaphore | None = None,
    price: tuple[float, float, float] | None = None,
    costs: list | None = None,
) -> tuple[list[dict[str, Any]] | None, float, str | None]:
    """One comparative call over the branches of one node: a verdict per branch in order (None when
    the call still fails after GROUP_JUDGE_RETRIES more tries), the latency and the error."""
    t0 = time.time()
    error = ""
    for attempt in range(GROUP_JUDGE_RETRIES + 1):
        if attempt:
            await asyncio.sleep(2.0 * attempt)
        try:
            return await _group_trajectory_once(judge, infos, gate=gate, price=price, costs=costs), time.time() - t0, None
        except Exception as exc:  # a segment is minutes of sampling: never fail it on the judge
            error = str(exc)
            logger.warning("trajectory judge failed (%s), attempt %d of %d", exc, attempt + 1, GROUP_JUDGE_RETRIES + 1)
    wait_cap = _judge_wait_cap() if _judge_down(error) else 0.0  # a bad reply (validation error) is not waited for
    pause, k = 60.0, 0
    while wait_cap is None or time.time() - t0 < wait_cap:  # judge down (limits, outage): wait for it, never train without it
        await asyncio.sleep(pause)
        k += 1
        try:
            out = await _group_trajectory_once(judge, infos, gate=gate, price=price, costs=costs)
            logger.warning("trajectory judge back after %.0f s (%d waits)", time.time() - t0, k)
            return out, time.time() - t0, None
        except Exception as exc:
            error = str(exc)
            if not _judge_down(error):
                break
            logger.warning("trajectory judge still failing after %.0f s, waiting (%s)", time.time() - t0, exc)
        pause = min(600.0, pause * 2)
    return None, time.time() - t0, error


_JUDGE_DOWN = re.compile(r"limit|quota|429|rate.?limit|timed out|timeout|connection|unavailable|overloaded|\b50[0-4]\b|temporar|network", re.I)


def _judge_down(error: str) -> bool:
    """The judge is down or rate-limited (wait for it), not a bad reply to this input (do not)."""
    return bool(_JUDGE_DOWN.search(error or ""))


def _judge_wait_cap() -> float | None:
    """JUDGE_WAIT_S: how long a group judge call waits for a down judge (unset: no limit; 0: no wait)."""
    v = os.environ.get("JUDGE_WAIT_S", "").strip()
    return float(v) if v else None


async def judge_trajectory_group(
    rendezvous: GroupRendezvous,
    judge: CraftaxTrajectoryJudge,
    trace: Any,
    *,
    weight: float,
    gate: asyncio.Semaphore | None,
    episode_log: str | None,
    price: tuple[float, float, float] | None = None,
    lesson: CraftaxLessonWriter | None = None,
    lesson_max_chars: int = 1600,
    condition_weight: float = 0.0,
    search_weight: float = 0.0,
    choice_weight: float = 1.0,
    grade_weights: dict[str, float] | None = None,
    waste_cap: int | None = None,
    writer: CraftaxMemoryWriter | None = None,
    write_wanted: Callable[[list[dict[str, Any]]], bool] | None = None,
    writes: Callable[[list[dict[str, Any]], dict[str, Any]], dict[str, Any]] | None = None,
    writer_words: int = 120,
    writer_effort: str | None = None,
    written: Callable[..., Any] | None = None,
    curate: Callable[..., Any] | None = None,
    notes_weight: float = 0.0,
) -> float | None:
    """The RL pipeline: meet the node's other branches on disk and take this branch's verdict from the
    one comparative call; no term when no sibling arrived or the call failed. With `lesson`, the branches of
    an archived saved game (not of a new world) also get the lesson written from them, the same for all. With
    `writer`, the groups `write_wanted` picks get a second call that proposes a rule and the world's brief; `writes`
    checks and stores them."""
    info = trace.info.get("craftax") or {}
    key, member = str(info.get("group_key") or info.get("parent")), str(info.get("node_id"))

    async def call(infos):
        costs: list = []
        out, call_s, err = await group_trajectory_verdicts(judge, infos, gate=gate, price=price, costs=costs)
        if out is not None and lesson is not None and int(infos[0].get("depth") or 0) > 1:
            text = await write_lesson(lesson, infos, gate=gate, price=price, costs=costs, max_chars=lesson_max_chars)
            if text:
                out = [{**verdict, "lesson": text} for verdict in out]
        if out is not None and writer is not None and writes is not None and (write_wanted is None or write_wanted(infos)):
            # the rule book and the world brief: a second call, then checked and stored once, by the call's leader
            proposed = await write_memory(writer, infos, out, gate=gate, price=price, costs=costs, words=writer_words,
                                          effort=writer_effort)
            try:
                done = {"error": "the writer call failed"} if proposed is None else await asyncio.to_thread(writes, infos, proposed)
            except Exception as exc:  # the grades are in: never lose them to a write
                logger.warning("judge writes failed (%s)", exc)
                done = {"error": str(exc)}
            out = [{**verdict, "writes": done} for verdict in out]
        if out is not None and written is not None:
            # memory_writer = "policy": what each branch wrote, checked by code and then by the judge; one score each
            try:
                scored = await written(infos, gate=gate, price=price, costs=costs)
            except Exception as exc:  # the grades are in: never lose them to this check
                logger.warning("the check of the written memory failed (%s)", exc)
                scored = None
            if scored is not None:
                out = [{**verdict, "written": w} for verdict, w in zip(out, scored)]
        if out is not None and curate is not None:
            try:
                curated = await curate(infos, out, gate=gate, price=price, costs=costs)
            except Exception as exc:
                logger.warning("curate_board call failed (%s)", exc)
                curated = None
            if curated is not None:
                out = [{**verdict, "board_curate": curated} for verdict in out]
        cost = {k: sum(c.get(k, 0.0) for c in costs) for k in costs[0]} if costs else None  # both calls
        return out, call_s, err, cost

    payload = {k: info.get(k) for k in ("node_id", "trajectory", "record_before", "turns", "events", "turns_lost",
                                        "turns_lost_total", "turns_lost_of", "adherence_digest", "depth", "attempt",
                                        "lesson_before", "write", "code_board_obs")}
    verdict, timing = await rendezvous.meet(key, member, payload, call)
    cost = timing.pop("_cost", None) or usage_cost(None, judge.config.model)
    if verdict is None:
        skip_trajectory(trace, reason="no verdict from the group call", timing=timing, episode_log=episode_log, cost=cost)
        return None
    return apply_trajectory(trace, verdict, weight=weight, timing=timing, episode_log=episode_log, cost=cost,
                            condition_weight=condition_weight, search_weight=search_weight, choice_weight=choice_weight,
                            grade_weights=grade_weights, waste_cap=waste_cap, notes_weight=notes_weight)


def apply_trajectory(
    trace: Any,
    verdict: dict[str, Any],
    *,
    weight: float,
    timing: dict[str, float],
    episode_log: str | None = None,
    cost: dict[str, float] | None = None,
    condition_weight: float = 0.0,
    search_weight: float = 0.0,
    choice_weight: float = 1.0,
    grade_weights: dict[str, float] | None = None,
    waste_cap: int | None = None,
    notes_weight: float = 0.0,
) -> float:
    """Record a verdict as the ``trajectory`` reward, its grades as metrics, and a
    ``craftax-trajectory`` line in the episode log. With `condition_weight` > 0 the branch's own condition grade
    (info["trajectory"]["condition"], made by the game) is added to the judge's grades. With a ``prospect`` grade,
    the branch's search value becomes its code value plus `search_weight` x prospect. `grade_weights`: explicit
    per-grade weights (each grade normalized to [0, 1]; can include `prospect` and zero out `safety`/`waste`);
    `waste_cap`: caps `waste` at this value (e.g. 1 = anti-stuck guard only). Without `grade_weights`, falls back
    to `choice_weight` on `choice` and 1 on the other reward grades."""
    info = trace.info.get("craftax") or {}
    names = reward_grades(verdict)
    grades = [g for g in dict.fromkeys(GRADES + GUIDE_GRADES) if g in verdict]
    condition = (info.get("trajectory") or {}).get("condition") if condition_weight > 0 else None
    if grade_weights is not None or waste_cap is not None:
        eff_weights = (dict(grade_weights) if grade_weights is not None
                       else {g: (choice_weight if g == "choice" else 1.0) for g in names})
        grades_score = weighted_trajectory_score(verdict, eff_weights, waste_cap=waste_cap)
        score = (weighted_trajectory_score(verdict, eff_weights, waste_cap=waste_cap,
                                           condition=condition["grade"], condition_weight=condition_weight)
                 if condition else grades_score)
    else:
        weights = [choice_weight if g == "choice" else 1.0 for g in names]
        grades_score = trajectory_score([verdict[g] for g in names], weights=weights)  # the judge's reward grades alone
        score = (trajectory_score([verdict[g] for g in names], condition["grade"], condition_weight, weights)
                 if condition else grades_score)
    if "prospect" in verdict and "search_value_code" in info:  # what the tree sampler reads when it observes the group
        info["search_value"] = info["search_value_code"] + search_weight * float(verdict["prospect"])
    extra = ({"condition": condition["grade"], "condition_weight": condition_weight, "grades_score": grades_score,
              "condition_state": {k: condition[k] for k in ("health", *CONDITION_VITALS, "deaths")}} if condition else {})
    if choice_weight != 1.0 and grade_weights is None:
        extra["choice_weight"] = choice_weight
    if grade_weights is not None:
        extra["grade_weights"] = dict(grade_weights)
    if waste_cap is not None:
        extra["waste_cap"] = int(waste_cap)
    trace.record_reward("trajectory", score, weight)
    notes_metrics: dict[str, float] = {}
    if "notes" in verdict and verdict["notes"] is not None:
        traj_info = info.get("trajectory") or {}
        raw_ng = int(verdict["notes"])
        cap_ng = traj_info.get("notes_cap")
        eff_ng = min(raw_ng, int(cap_ng)) if cap_ng is not None else raw_ng
        notes_sc = eff_ng / 3.0
        notes_capped = cap_ng is not None and eff_ng < raw_ng
        notes_metrics = {
            "trajectory_notes": float(eff_ng),
            "trajectory_notes_raw": float(raw_ng),
            "trajectory_notes_capped": float(notes_capped),
            "notes_score": notes_sc,
            "notes_plan": notes_sc,
        }
        extra.update({"notes": eff_ng, "notes_raw": raw_ng, "notes_score": notes_sc, "notes_capped": notes_capped})
        if notes_weight > 0:
            trace.record_reward("notes", notes_sc, notes_weight)
        info["judge"] = {"score": notes_sc, "plan": notes_sc, "notes": eff_ng, "notes_raw": raw_ng,
                         "capped": notes_capped, "source": "trajectory"}
    trace.record_metrics({
        "trajectory_score": score, "trajectory_failed": 0.0,
        **({"trajectory_condition": float(condition["grade"]), "trajectory_grades_score": grades_score} if condition else {}),
        "trajectory_judge_fallback": float(bool(verdict.get("judge_fallback"))),
        **{f"trajectory_{g}": float(verdict[g]) for g in grades},
        **notes_metrics,
        **{f"trajectory_judge_{k}": float(v) for k, v in timing.items()},
        **{f"trajectory_judge_{k}": float(v) for k, v in (cost or {}).items()},
    })
    if "rules" in (info.get("trajectory") or {}) or "brief" in (info.get("trajectory") or {}):
        trace.record_metrics({"judge_write_called": float("writes" in verdict)})  # the writer's second call ran for this group
    if "writes" in verdict:  # what the call's leader did with the writer's rule and brief (the same for every branch)
        w = verdict["writes"]
        trace.record_metrics({"judge_rule_proposed": float("rule" in w), "judge_rule_entered": float(bool((w.get("rule") or {}).get("id"))),
                              "judge_brief_proposed": float("brief" in w), "judge_brief_written": float(bool((w.get("brief") or {}).get("written")))})
    if "board_curate" in verdict and isinstance(verdict["board_curate"], dict):
        bc = verdict["board_curate"]
        trace.record_metrics({
            "judge_board_called": float(not bc.get("skipped")),
            "judge_board_failed": float(bool(bc.get("error"))),
            "judge_board_changed": float(bool(bc.get("changed"))),
            "judge_board_milestone": float(bool(bc.get("milestone"))),
            "judge_board_lm_add": float(bc.get("lm_add") or 0),
            "judge_board_lm_update": float(bc.get("lm_update") or 0),
            "judge_board_lm_drop": float(bc.get("lm_drop") or 0),
            "judge_board_ls_add": float(bc.get("ls_add") or 0),
            "judge_board_ls_update": float(bc.get("ls_update") or 0),
            "judge_board_ls_drop": float(bc.get("ls_drop") or 0),
            "judge_board_refused": float(bc.get("refused") or 0),
        })
    info["trajectory_judge"] = {**verdict, **extra, **timing, **(cost or {})}
    if verdict.get("lesson"):
        info["lesson"] = verdict["lesson"]  # what the tree sampler keeps on the saved game this branch started from
    trace.info["craftax"] = info
    if episode_log:
        _log(episode_log, {"task": "craftax-trajectory", "node_id": info.get("node_id"), "parent": info.get("parent"),
                           "depth": info.get("depth"), "seed": info.get("seed"), "trajectory_score": score,
                           **{k: verdict[k] for k in (*grades, "worked_on", "branch")}, **extra, "judge_failed": False,
                           "judge_backend": verdict.get("judge_backend"),
                           **({"search_value": info.get("search_value")} if "prospect" in verdict else {}),
                           **({"lesson": verdict["lesson"]} if verdict.get("lesson") and verdict["branch"] == "A" else {}),
                           **({"writes": verdict["writes"]} if "writes" in verdict and verdict["branch"] == "A" else {}),
                           **({"board_curate": verdict["board_curate"]} if "board_curate" in verdict and verdict["branch"] == "A" else {}),
                           **({"written": verdict["written"]} if "written" in verdict else {}),  # memory_writer = "policy"
                           "at": time.time(), **timing, **(cost or {})})
    return score


def skip_trajectory(
    trace: Any,
    *,
    reason: str,
    timing: dict[str, float] | None = None,
    episode_log: str | None = None,
    cost: dict[str, float] | None = None,
) -> None:
    """No verdict for this branch: no ``trajectory`` reward term (not a neutral score), logged as failed."""
    info = trace.info.get("craftax") or {}
    timing = timing or {}
    trace.record_metrics({"trajectory_failed": 1.0,
                          **{f"trajectory_judge_{k}": float(v) for k, v in timing.items()},
                          **{f"trajectory_judge_{k}": float(v) for k, v in (cost or {}).items()}})
    info["trajectory_judge"] = {"failed": True, "skipped": reason, **timing, **(cost or {})}
    trace.info["craftax"] = info
    if episode_log:
        _log(episode_log, {"task": "craftax-trajectory", "node_id": info.get("node_id"), "parent": info.get("parent"),
                           "depth": info.get("depth"), "seed": info.get("seed"), "judge_failed": True, "skipped": reason,
                           "at": time.time(), **timing, **(cost or {})})
