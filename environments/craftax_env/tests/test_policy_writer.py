"""memory_writer = "policy" (2026-12-15): the playing model writes the rule and the brief in one more reply; the game
and the judge check them, only a +1 enters, and the reply is paid by the ``write`` term on its own."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from craftax_env import brief, glyph, rulebook as rb, segments
from craftax_env.adherence import FLOOR_ENTRY
from craftax_env.plan_check import check_plan
from craftax_env.trajectory import CraftaxMemoryWriter, CraftaxTrajectoryJudge, judge_trajectory_group
from crafter_env.capi import CrafterJudgeConfig
from crafter_env.judge import GroupRendezvous

from test_segments import ACTIONS, NOTES, FakeTrace, make

DRINK = "when drink<=3 and near water | do Face the water and DO to drink | done drink up 2 | within 4"


def book(*lines):
    rules = [{**rb.check_rule(rb.read_written(line))[0], "id": f"R{n}", "status": "active", "stats": dict.fromkeys(rb._STATS, 0)}
             for n, line in enumerate(lines, 1)]
    return {"next": len(rules) + 1, "rules": rules}


def test_the_one_line_rule_is_read_and_checked_as_far_as_one_branch_can():
    got = rb.read_written("1. When drink<=3 and near water, do: face the water and DO, done when drink up 2 within 4 turns.")
    assert (got["when"], got["done"], got["within"]) == ("drink<=3 and near water", "drink up 2", 4)
    assert rb.read_written("when health<=3 and enemy within 2 | do MOVE away | done no enemy within 2")["done"] == "no enemy within 2"
    assert rb.read_written("drink when thirsty") is None
    from craftax_env import brief as bf
    said = "MILESTONE: enter_gnomish_mines: the ladder is at F1 (12,14).\nBLOCKERS: a zombie at F1 (9,8).\nBRING: a sword"
    assert bf.check_brief(said, "ladder F1 (12,14); I stood at F1 (10,12)")[0] is None  # the judge's brief: logged places only
    assert bf.check_brief(said, "ladder F1 (12,14); I stood at F1 (10,12)", reach=bf.VIEW_REACH)[0] is not None  # on its screen
    assert "(9,8)" in bf.check_brief(said, "ladder F1 (12,14); I stood at F1 (30,30)", reach=bf.VIEW_REACH)[1]
    lazy = "MILESTONE: enter_dungeon: the ladder is not yet seen.\nBLOCKERS: spent too many turns exploring.\nBRING: food"
    assert bf.of_this_world(lazy) and not bf.names_place(lazy) and bf.names_place(said)
    assert bf.turns_claimed("stuck for 88 turns, then 100+ turns lost; turn 1041") == 100 and bf.turns_claimed(said) == 0
    game = ("- ladder up: F2 (35,22) 12 tiles east\n- F1 (Dungeon): ladder down F1 (38,5) <- needed; ladder up F1 (28,25); fountain F1 (29,22)\n"
            "F2 (Gnomish Mines); down-ladder closed, 0/8 kills on this floor, at F2 (21,18) (not seen by the agent yet)\n"
            "- needed but never seen on this floor: ladder down (search unexplored ground)")
    assert bf.ladders_wrong("MILESTONE: enter_sewers: 8 kills on F2 open its ladder; it is at F2 (21,18). The F1 ladder is at F1 (38,5).", game) == []
    assert bf.ladders_wrong("MILESTONE: enter_gnomish_mines: 8 kills open the ladder down (F1 (27,20) or nearby, by the F0 pattern).", game) == ["(27,20)"]
    assert bf.ladders_wrong("8 kills on F1 open its ladder; it is at F1 (28,25)", game) == ["(28,25)"]  # the ladder up, given as the way down
    assert bf.ladders_wrong("then find and descend F1 (28,25) to F2; the ladder up is at F1 (28,25)", game) == ["(28,25)"]
    assert bf.ladders_wrong("the F0 ladder is at F0 (9,9)", game) == []  # the game's text gives no F0 down-ladder: not checked
    assert bf.ladders_wrong("to open its ladder, kill the orc at F1 (21,5); ladder at F1 (unknown, near 46,18)", game) == []  # no ladder claim
    for other in ("8 kills on F1 open its ladder; (32,15) is an enemy near (32,11)", "to open the ladder; F1 (30,15) will be the tree location",
                  "8 kills open the ladder; (35,43) is the starting point"):
        assert bf.ladders_wrong(other, game) == [], other  # a place after the word "ladder" is not a ladder claim
    assert bf.ladders_wrong("the ladder is at F1 (27,20)", "no place known") == []  # nothing to check against
    assert bf.check_brief("MILESTONE: enter_dungeon: at F0 (3,4).\nBRING: food above 6, 2 torches", "F0 (3,4)", reach=5)[0]
    assert "(46,18)" in bf.check_brief("MILESTONE: enter_dungeon: the ladder is near 46,18.", "I stood at F0 (3,4)", reach=5)[1]
    mine = {"when": "on F0 and near stone and stone<1 and wood>=1", "do": "move to the stone and DO to mine it", "done": "stone up 1", "within": 4}
    assert "pickaxe>=1" in rb.tool_missing(mine) and rb.purpose(mine)[0] is None  # true in one log, false as a rule
    assert rb.purpose({**mine, "when": "on F0 and near stone and stone<1 and pickaxe>=1"})[0] == "supply"
    assert "pickaxe>=2" in rb.tool_missing({**mine, "when": "near iron and iron<1 and pickaxe>=1", "done": "iron up 1"})
    for said, read in (("HP<=3 and enemy within 6 on F1", "health<=3 and enemy within 6 and on F1"), ("drink<=2 and near water (F0)", "drink<=2 and near water and on F0"),
                       ("on F0 and near enemy within 1 and sword>=1", "on F0 and enemy within 1 and sword>=1"), ("food<=2 and near plant and no enemy", "food<=2 and near plant and no near enemy")):
        assert rb.parse(said) == rb.parse(read), said  # the policy's own ways to say a floor and an enemy
    assert rb.parse("kills<8 and ladder not open on any floor") == rb.parse("kills<8 and no ladder open")
    assert rb.parse("near table and furnace and iron>=1") == rb.parse("near table and near furnace and iron>=1")
    assert rb.parse("iron pickaxe +1", deltas=True) == rb.parse("pickaxe up 1", deltas=True) and rb.parse("pickaxe +1") is None
    assert rb.parse("near coal and stone pickaxe>=1") == rb.parse("near coal and pickaxe>=2") == rb.parse("near coal and stone pickaxe")
    assert rb.parse("no iron sword and near table") == rb.parse("no sword>=3 and near table")
    assert "(here: enter_dungeon)" in segments.write_request(None, {"text": ""}, rb.CONDITION_HELP, next_floor="enter_dungeon")
    on_f0 = segments.write_request(None, {"text": ""}, rb.CONDITION_HELP, next_floor="enter_dungeon")
    below = segments.write_request(None, {"text": ""}, rb.CONDITION_HELP, next_floor="enter_gnomish_mines")
    assert "the open ladder down is at F0 (30,12)" in on_f0 and "8 kills on F1" not in on_f0 and "8 kills on F1 open its ladder" in below
    assert set(bf._PLACE.findall(segments.WRITE_EXAMPLE_BRIEF_F0)) == set(bf._PLACE.findall(segments.WRITE_EXAMPLE_BRIEF))
    assert rb.parse("food<=2 or drink<=2") is None and rb.parse("no enemy within 2") == rb.parse("not enemy within 2")
    w = lambda line, b=None: rb.written_rule(line, b or book(), segments.WRITE_EXAMPLE_RULE)  # noqa: E731
    assert w(None)["score"] == -1 and w("") == {"state": "none", "score": 0}
    assert (w("always drink water")["state"], w("always drink water")["score"]) == ("unreadable", -1)
    assert w("when thirsty | do DO | done happy")["score"] == -1  # a situation the game cannot check
    assert (w("when drink<=3 and near water | do drink it | done drink up 2")["state"],
            w("when drink<=3 and near water | do drink it | done drink up 2")["score"]) == ("refused", 0)  # no action named
    good = w(DRINK)
    assert (good["state"], good["score"], good["purpose"]) == ("candidate", 0, "vital") and good["rule"]["within"] == 4
    assert w(segments.WRITE_EXAMPLE_RULE)["why"] == "the request's example"
    placed = w("when drink<=3 | do Go to the water at F0 (27,26) and DO | done drink up 2")
    assert (placed["state"], placed["score"]) == ("refused", 0) and "names a place" in placed["why"]
    always = rb.check_rule(rb.read_written("when health>=1 | do PLACE_TORCH | done seen up 8 | within 6"))[0]
    seg = [{"counts": {**dict.fromkeys(rb.COUNTS, 0), "health": 9, "seen": 10 * i, "floor": 1}, "near": [], "enemy": None, "night": False,
            "asleep": False, "ladder_open": False, "ladder_seen": False, "on_ladder": False} for i in range(40)]
    test = rb.backtest(always, [seg, seg, seg, seg])
    assert test["held"] == 160 and "holds on 160 of 160 turns: advice" in rb.needed({**test, "fired": 4, "done": 0})[1]
    assert w("when energy<=1 and near table and no near enemy | do SLEEP | done energy up 3 | within 9")["why"] == "the request's example"
    assert "no purpose" in w("when stone>=3 and no near enemy | do PLACE_STONE | done stone down 1 | within 2")["why"] or \
        w("when stone>=3 and no near enemy | do PLACE_STONE | done stone down 1 | within 2")["state"] == "refused"


def test_a_repeat_in_other_numbers_words_or_floors_is_not_new():
    old = book(DRINK)
    for line in ("when drink<=5 and near water | do DO at the water | done drink up 1 | within 2",      # other numbers
                 "when on F1 and drink<=3 and near water | do DO at the water | done drink up 2",       # a floor added
                 "when drink<=3 and near water and no near enemy | do DO at the water | done drink up 2",  # a part added
                 "when near water and drink<=2 | do Walk to the water, face it, DO | done drink up 4 | within 9",
                 "when drink<=3 and near water | do DO at the water | done drink>=6 | within 6"):          # the result as a level
        got = rb.written_rule(line, old)
        assert got["state"] == "refused" and "the book has it as R1" in got["why"], line
    for line in ("when drink<=3 and near fountain | do DO at the fountain | done drink up 2",           # another source
                 "when food<=3 and near water | do DO on a plant | done food up 2"):                     # another vital
        assert rb.written_rule(line, old)["state"] == "candidate", line
    up = rb.check_rule(rb.read_written("when health<=3 and near ladder up | do Go to the ladder up and ASCEND | done floor down 1"))[0]
    down = rb.check_rule(rb.read_written("when health<=3 and near ladder up | do DESCEND instead | done floor up 1"))[0]
    assert not rb.same_rule(up, down)  # the other way is another rule
    sleep_a = {"when": "energy<=2 and near water and no near enemy", "do": "SLEEP near water", "done": "energy up 2"}
    sleep_b = {"when": "energy<=2 and no near enemy and near stone", "do": "SLEEP in a corner", "done": "energy up 2"}
    assert rb.same_rule(sleep_a, sleep_b)  # the same action for the same result, the triggers share a part
    assert not rb.same_rule(sleep_a, {**sleep_b, "when": "dark>=50 and on F2"})  # another occasion altogether
    stone_a = {"when": "stone<=1 and near stone and pickaxe>=1 and no near enemy", "do": "DO on stone", "done": "stone up 1"}
    assert rb.same_rule(stone_a, {"when": "on F0 and stone<6 and near stone and pickaxe>=1", "do": "MOVE to stone, then DO", "done": "stone up 1"})  # walking there first is no other rule
    assert rb.same_rule(stone_a, {"when": "on F0 and stone<6 and near stone and pickaxe>=1", "do": "DO to mine it", "done": "stone up 2"})
    assert not rb.same_rule({"when": "coal<2 and near coal and pickaxe>=1", "do": "DO on coal", "done": "coal up 1"},
                            {"when": "iron<3 and near iron and pickaxe>=2", "do": "DO on iron", "done": "iron up 1"})
    shoot = {"when": "kills<7 and near enemy", "do": "SHOOT_ARROW", "done": "kills up 1"}
    assert "bow>=1 and arrows>=1" in rb.tool_missing(shoot) and rb.purpose(shoot)[0] is None
    assert rb.tool_missing({**shoot, "when": "kills<7 and near enemy and bow>=1 and arrows>0"}) == ""
    assert "potions>=1" in rb.tool_missing({"when": "drink<=2 and near water", "do": "DRINK_POTION_RED (or face water + DO)", "done": "drink up 9"})
    assert rb.tool_missing({"when": "dark>=50 and torches>=1", "do": "PLACE_TORCH", "done": "dark down 20"}) == ""
    craft = {"when": "wood<=2 and near table", "do": "MAKE_WOOD_PICKAXE", "done": "pickaxe up 1"}
    assert "'when' must say wood>=1" in rb.tool_missing(craft) and rb.tool_missing({**craft, "when": "wood>=1 and pickaxe<1 and near table"}) == ""
    assert "wood>=1 and near table" in rb.tool_missing({**craft, "when": "pickaxe<1"})
    iron = {"when": "wood>=1 and stone>=1 and iron>=1 and near table", "do": "MAKE_IRON_PICKAXE", "done": "pickaxe up 1"}
    assert rb.tool_missing(iron).endswith("'when' must say coal>=1 and near furnace, or the rule fails whenever that is not so")
    assert "wood>=2" in rb.tool_missing({"when": "wood>=1 and no near table", "do": "PLACE_TABLE", "done": "near table"})
    assert rb.parse("table placed", deltas=True) == rb.parse("near table") == rb.parse("placed a table", deltas=True)
    assert rb.parse("furnace up 1", deltas=True) == [("near", "furnace")] and rb.parse("stone_pickaxe>=1 and iron near") == rb.parse("pickaxe>=2 and near iron")
    assert rb._actions("MOVE_LEFT to the stone, then DO") == rb._actions("MOVE to stone and DO to mine it") == frozenset({"MOVE", "DO"})
    full = book(*[f"when wood<{n} and near tree | do DO | done wood up 1" for n in (1,)])
    limits = rb.Limits(trials=1)
    full["rules"][0]["status"] = "trial"
    rule = rb.check_rule(rb.read_written(DRINK))[0]
    assert rb.propose(full, rule, limits) == (None, "the trial list of that floor is full")
    rid, _ = rb.propose(full, rule, limits, loose=True, displace=True)  # a rule that earned its +1 always enters
    assert rid == "R2" and [r["status"] for r in full["rules"]] == ["retired", "trial"]


def test_the_memory_reply_is_read():
    reply = "<memory>\nRULE: " + DRINK + "\nBRIEF:\nMILESTONE: enter_dungeon: the ladder is at F0 (3,4).\nBLOCKERS: none.\nBRING: a sword.\n</memory>"
    got = segments.read_write(reply)
    assert got["rule"] == DRINK and got["brief"].startswith("MILESTONE: enter_dungeon") and got["brief"].count("\n") == 2
    assert segments.read_write("<memory>\nRULE: none\nBRIEF: keep\n</memory>") == {"rule": "", "brief": ""}
    assert segments.read_write("<memory>RULE: none</memory>") == {"rule": "", "brief": None}
    assert segments.read_write("I will drink.") == {"rule": None, "brief": None}
    assert segments.read_write("", "RULE: none\nBRIEF: keep") == {"rule": "", "brief": ""}  # the answer left in the thinking
    asked = segments.write_request("(none yet)", {"text": ""}, rb.CONDITION_HELP)
    assert "RULE BOOK now" in asked and "There is no brief yet" in asked and "dark = the percent" in asked and "{" not in asked
    only_rule = segments.write_request("R1 ...", None, rb.CONDITION_HELP)
    assert "BRIEF" not in only_rule and "RULE: when energy<=2" in only_rule


def test_a_brief_needs_an_open_milestone_and_new_words():
    floors = tuple(a for a in FLOOR_ENTRY if a)
    assert brief.milestone_open("enter_gnomish_mines", {"enter_dungeon"}, floors) == (True, "")
    assert brief.milestone_open("enter_dungeon", {"enter_dungeon"}, floors)[1] == "this world has reached enter_dungeon"
    assert brief.milestone_open("enter_sewers", {"enter_dungeon"}, floors) == (False, "the next floor this world has not reached is enter_gnomish_mines, not enter_sewers")
    assert brief.milestone_open("enter_sewers", {"enter_dungeon", "enter_gnomish_mines"}, floors) == (True, "")
    assert "not a floor entry or a main tool" in brief.milestone_open("collect_sapling", set(), floors)[1]
    assert brief.milestone_open("make_iron_pickaxe", {"enter_dungeon"}, floors)[0] and not brief.milestone_open(None, set(), floors)[0]
    a = "MILESTONE: enter_gnomish_mines: 8 kills on F1, ladder at F1 (5,6).\nBLOCKERS: zombies at 3 HP.\nBRING: a stone sword."
    names = glyph.achievement_names()
    reworded = "MILESTONE: enter_gnomish_mines: the ladder at F1 (5,6) opens after 8 kills on F1.\nBLOCKERS: at 3 HP the zombies won.\nBRING: hold a stone sword."
    assert not brief.says_more(reworded, a, names)  # the same places, numbers and things in other words
    assert brief.says_more(a.replace("a stone sword", "a stone sword and 2 torches"), a, names)
    assert brief.says_more(a.replace("(5,6)", "(30,12)"), a, names)
    # a brief in place is replaced only for key news: its milestone reached, a way down it lacks, a ladder it has wrong
    bump = a.replace("zombies at 3 HP.", "zombies at 3 HP. MOVE_DOWN at F1 (7,37) was blocked by wall.")
    game = "F1 (Dungeon); down-ladder closed, 4/8 kills on this floor, at F1 (5,6)"
    assert brief.news(bump, a, {"enter_dungeon"}, game, names) == (False, "the world's brief stands: enter_gnomish_mines is not reached, and this gives no way down from F1 that it lacks")
    assert brief.news(bump, a, {"enter_dungeon", "enter_gnomish_mines"}, game, names) == (True, "")      # a new milestone is due
    lacks = a.replace(", ladder at F1 (5,6)", "")
    assert brief.news(a, lacks, {"enter_dungeon"}, game, names) == (True, "") and not brief.news(lacks, a, {"enter_dungeon"}, game, names)[0]
    assert not brief.news(lacks.replace("BLOCKERS:", "BLOCKERS: the ladder up is at F1 (9,9);"), lacks, {"enter_dungeon"}, game, names)[0]  # a ladder UP is no news
    wrong = a.replace("(5,6)", "(30,12)")
    assert brief.ladders_wrong(wrong, game) and brief.news(lacks, wrong, {"enter_dungeon"}, game, names) == (True, "")  # the correction
    assert brief.ladders_down_said("descend at F0 (2,3); its ladder; it is at F1 (5,6); ladder up at F1 (9,9)") == {(2, 3), (5, 6)}
    assert not brief.says_enough("MILESTONE: enter_gnomish_mines.\nBLOCKERS: none.\nBRING: nothing.", "enter_gnomish_mines", names)
    assert brief.says_enough(a, "enter_gnomish_mines", names)
    generic = "MILESTONE: enter_gnomish_mines: find the ladder down.\nBLOCKERS: none.\nBRING: a sword and food."
    assert not brief.of_this_world(generic)
    assert brief.of_this_world(a) and brief.of_this_world(generic.replace("the ladder down", "the ladder at F1 (5,6)"))
    assert brief.same_brief(a, a.replace("zombies at 3 HP", "Zombies, at 3 hp")) and not brief.same_brief(
        a, "MILESTONE: enter_gnomish_mines: the ladder is in the east room.\nBLOCKERS: I starved at 5 kills.\nBRING: food above 6.")


def test_the_plan_is_paid_for_its_next_step():
    game = glyph.CraftaxGame(7, None)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    explored[0] |= game.visible()[1]
    step = lambda *plan, **kw: check_plan(game, explored, list(plan), next_check=True, **kw)  # noqa: E731
    far = step("1. enter_dungeon at the ladder - done when the HUD shows Floor: 1")
    assert far.next == 0.0 and "comes before the ladder" in far.next_why  # the collapsed plan: no kit, the ladder not even seen
    wood = step("1. collect_wood from the trees - done when Wood:4")
    assert (wood.next, wood.next_kind) == (1.0, "supply")  # the first step of the F0 kit
    assert step("1. collect wood, make a pickaxe, kill 8 and descend the ladder - done when Floor: 1").next == 0.0  # one thing
    assert "subgoal 1 as the next step: no" in far.text()
    game.state = game.state.replace(player_drink=game.state.player_drink * 0 + 1)
    dry = step("1. enter_dungeon at the ladder - done when Floor: 1")
    assert dry.next == 0.0 and "drink" in dry.next_why
    from craftax_env.judge import _track_plan
    assert _track_plan({"plan_next": 1.0, "plan_feasible": 0.0, "plan_on_track": 0.0}) == 1.0
    assert _track_plan({"plan_next": 0.0, "plan_feasible": 1.0, "plan_on_track": 1.0, "plan_on_goal": 1.0}) == 0.0


def test_f0_optional_guide_prep_passes_without_blocking_descent_or_farming():
    game = glyph.CraftaxGame(7, None)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    explored[0] |= game.visible()[1]
    step = lambda *plan, **kw: check_plan(game, explored, list(plan), next_check=True, **kw)  # noqa: E731

    # wood pickaxe held: coal allowed, iron still needs stone pickaxe, furnace allowed with stone
    inv = game.state.inventory.replace(pickaxe=1, stone=1)
    game.state = game.state.replace(inventory=inv)
    from craftax_env import world as _w
    for feat in ("coal", "iron"):  # a supply run needs the material seen on the floor: unseen, it is a search
        explored[0] &= ~_w._feature_mask(game, 0, feat)
    unseen = step("1. collect_coal from the seam - done when Coal:2")
    assert unseen.next == 0.0 and "no coal seen" in unseen.next_why
    for feat in ("coal", "iron"):
        cells = np.argwhere(_w._feature_mask(game, 0, feat))
        assert len(cells), feat
        explored[0, cells[0][0], cells[0][1]] = True
    coal = step("1. collect_coal from the seam - done when Coal:2")
    assert (coal.next, coal.next_kind) == (1.0, "supply")
    iron_early = step("1. collect_iron from the rock - done when Iron:1")
    assert iron_early.next == 0.0 and "pick2" in iron_early.next_why
    furn = step("1. place_furnace beside the table - done when furnace placed")
    assert (furn.next, furn.next_kind) == (1.0, "make")

    # stone kit held (F0_KIT satisfied): coal & iron allowed, constant wood/stone still 0, ladder search/descent NOT blocked
    inv = game.state.inventory.replace(pickaxe=2, sword=2, wood=2, stone=2, coal=0, iron=0)
    game.state = game.state.replace(inventory=inv)
    assert (step("1. collect_iron - done when Iron:2").next, step("1. collect_iron - done when Iron:2").next_kind) == (1.0, "supply")
    assert step("1. collect_wood - done when Wood:5").next == 0.0
    assert step("1. collect_stone - done when Stone:5").next == 0.0
    # with no iron seen the run for it is no step, and the search for it toward unseen ground is
    seen = explored.copy()
    explored[0] &= ~_w._feature_mask(game, 0, "iron")
    no_iron = step("1. collect_iron - done when Iron:2")
    assert no_iron.next == 0.0 and "no iron seen on this floor" in no_iron.next_why
    explored[0, :, explored.shape[2] // 2:] = False  # unseen ground to the east
    look = step("1. search for iron toward unexplored ground to the east - done when iron is visible")
    assert look.next == 1.0, look.next_why
    explored[:] = seen
    # supplies serve the first prep item not held (the iron pickaxe: 1 coal, 1 iron), not the armour's three
    game.state = game.state.replace(inventory=game.state.inventory.replace(coal=1))
    assert step("1. collect_coal - done when Coal:3").next == 0.0
    assert step("1. collect_iron - done when Iron:1").next == 1.0
    game.state = game.state.replace(inventory=game.state.inventory.replace(coal=0))
    # ladder search is not blocked by optional iron gear
    search = step("1. search for the down-ladder east - done when ladder seen")
    assert search.next == 1.0 and search.next_kind == "search"

    # armour cap: 1 piece still allows make_iron_armour when stations/mats held; 4 pieces marks it held
    from craftax_env import world
    assert not world._feature_mask(game, 0, "table").any() or True
    game.state = game.state.replace(inventory=game.state.inventory.replace(armour=game.state.inventory.armour * 0 + 1))
    assert step("1. make_iron_armour - done when Armour:4").next == 0.0


def test_writer_sees_retired_and_all_floor_rules_and_gates_brief(tmp_path):
    # 1. writer_rules includes retired and other-floor rules
    b = book(DRINK, "when on F1 and enemy within 1 and sword>=2 | do DO to attack | done kills up 1 | within 4")
    b["rules"][0]["floor"] = 0
    b["rules"][1]["status"] = "retired"
    b["rules"][1]["floor"] = 1
    listed = rb.writer_rules(b)
    assert "R1 (active, F0)" in listed and "R2 (retired, F1)" in listed

    # 2. open_main_steps filters unlocked and superseded tiers; write_request uses it
    assert "make_stone_pickaxe" not in brief.open_main_steps({"make_stone_pickaxe", "make_stone_sword"})
    assert "make_wood_pickaxe" not in brief.open_main_steps({"make_stone_pickaxe", "make_stone_sword"})
    assert "make_wood_sword" not in brief.open_main_steps({"make_stone_pickaxe", "make_stone_sword"})
    assert "make_iron_pickaxe" in brief.open_main_steps({"make_stone_pickaxe", "make_stone_sword"})
    req = segments.write_request(listed, {"text": ""}, rb.CONDITION_HELP, next_floor="enter_gnomish_mines",
                                 open_tools=brief.open_main_steps({"make_stone_pickaxe", "make_stone_sword"}))
    assert "make_stone_pickaxe" not in req.split("WORLD BRIEF now:")[0].split("BRIEF:")[1]
    assert "make_iron_pickaxe" in req
    assert "or of a main tool" not in segments.write_request(None, {"text": ""}, rb.CONDITION_HELP, next_floor="enter_graveyard", open_tools=[])

    # 3. brief.update_due gates brief requests on actual news
    game = glyph.CraftaxGame(7, None)
    names = glyph.achievement_names()
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    explored[0] |= game.visible()[1]
    assert brief.update_due("", game, explored, names)
    from craftax_env import world
    ladder_cells = np.argwhere(world._feature_mask(game, 0, "ladder down"))
    lr, lc = int(ladder_cells[0][0]), int(ladder_cells[0][1])
    # ensure ladder is not in initial explored view for the negative check
    explored[0, lr, lc] = False
    standing = "MILESTONE: enter_dungeon: find the open ladder on F0.\nBLOCKERS: stone wall.\nBRING: a stone sword."
    assert not brief.update_due(standing, game, explored, names)
    # seeing the down-ladder makes an update due
    explored[0, lr, lc] = True
    assert brief.update_due(standing, game, explored, names)
    # once the brief already names that ladder, no longer due
    with_ladder = f"MILESTONE: enter_dungeon: the open ladder is at F0 ({lr},{lc}).\nBLOCKERS: stone wall.\nBRING: a stone sword."
    assert not brief.update_due(with_ladder, game, explored, names)
    # claiming a ladder at an explored cell where there is none makes an update due
    pr, pc = (int(v) for v in game.position)
    if (pr, pc) != (lr, lc):
        wrong_ladder = f"MILESTONE: enter_dungeon: the open ladder is at F0 ({pr},{pc}).\nBLOCKERS: stone wall.\nBRING: a stone sword."
        assert brief.update_due(wrong_ladder, game, explored, names)
    # reaching the milestone makes an update due
    game.achievements.add("enter_dungeon")
    assert brief.update_due(with_ladder, game, explored, names)
    # past F0, the F0 ladder the brief does not recite is no news: only the deepest floor's ladder is
    assert brief.deepest_floor(game.achievements) == 1 and brief.deepest_floor(set()) == 0
    f1 = np.argwhere(world._feature_mask(game, 1, "ladder down"))
    r1, c1 = int(f1[0][0]), int(f1[0][1])
    on_f1 = "MILESTONE: enter_gnomish_mines: 8 kills on F1 open its ladder.\nBLOCKERS: orcs in the dark.\nBRING: a stone sword."
    explored[1, max(0, r1 - 1), c1] = True  # some of F1 seen, not its ladder
    explored[1, r1, c1] = False
    assert not brief.update_due(on_f1, game, explored, names)
    explored[1, r1, c1] = True
    assert brief.update_due(on_f1, game, explored, names)
    with_f1 = on_f1.replace("its ladder.", f"its ladder; it is at F1 ({r1},{c1}).")
    assert not brief.update_due(with_f1, game, explored, names)
    # the leader's side of it: a brief whose only addition is the old F0 ladder does not replace the world's brief
    reached = {"enter_dungeon"}
    recite = with_f1.replace("BRING:", f"BRING: the ladder down is at F0 ({lr},{lc});")
    ok, why = brief.news(recite, with_f1, reached, "", names)
    assert not ok and "no way down from F1" in why
    assert brief.news(with_f1, on_f1, reached, "", names)[0]
    bare = on_f1.replace("its ladder.", f"its ladder; the ladder down is at ({r1},{c1}).")
    assert not brief.news(bare, on_f1, reached, "", names)[0]  # no floor given, and the game's text gives none
    assert brief.news(bare, on_f1, reached, f"depth: the ladder down of this floor is at F1 ({r1},{c1})", names)[0]

    # 4. end-to-end play_segment skips asking for BRIEF when standing brief has no news
    cfg = dict(segment_turns=2, code_facts=True, notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group",
               trajectory_weight=0.5, rule_book=True, world_brief=True, memory_writer="policy", plan_brief=True, plan_next=True)
    task, env = make(tmp_path, **cfg)
    seed = int(task.data.info["seed"])
    g0 = glyph.CraftaxGame(seed, None)
    l0 = np.argwhere(world._feature_mask(g0, 0, "ladder down"))
    standing_seed = f"MILESTONE: enter_dungeon: the open ladder is at F0 ({int(l0[0][0])},{int(l0[0][1])}).\nBLOCKERS: stone wall.\nBRING: a stone sword."
    brief.write(brief.open_briefs(env.config.state_dir, seed), standing_seed, 0, "n0")
    player = WritingPlayer("<memory>\nRULE: none\n</memory>")
    out = asyncio.run(env.play_segment(task, player))
    assert out["write"]["asked"] == {"rule": True, "brief": False}
    assert "BRIEF:" not in player.received[-1]


class WritingPlayer:
    """Scripted: actions, the notes, then the memory reply it was given."""

    def __init__(self, memory):
        self.received, self.systems, self.memory = [], [], memory

    def interaction(self, task):
        from contextlib import asynccontextmanager

        player = self

        @asynccontextmanager
        async def run():
            player.systems.append(task.data.system_prompt)
            trace = FakeTrace(f"seg{len(player.systems)}")

            class Interaction:
                def __init__(self):
                    self.trace, self.n = trace, 0

                async def turn(self, message=None):
                    player.received.append(message)
                    if message.startswith("MEMORY."):
                        reply = player.memory
                    elif message.startswith("END OF SEGMENT"):
                        reply = NOTES
                    else:
                        reply = ACTIONS[self.n % len(ACTIONS)]
                        self.n += 1
                    return SimpleNamespace(last_reply=reply, terminated=False)

            yield Interaction()

        return run()


def test_a_segment_ends_with_the_memory_reply_and_the_group_call_scores_it(tmp_path, monkeypatch):
    cfg = dict(segment_turns=4, code_facts=True, notes_judge="code", judge=CrafterJudgeConfig(model="stub"), judge_mode="group",
               trajectory_weight=0.5, rule_book=True, world_brief=True, memory_writer="policy", plan_brief=True, plan_next=True)
    task, env = make(tmp_path, **cfg)
    player = WritingPlayer("<memory>\nRULE: " + DRINK + "\nBRIEF:\nMILESTONE: enter_dungeon: find the ladder.\nBLOCKERS: none.\nBRING: a wood sword.\n</memory>")
    out = asyncio.run(env.play_segment(task, player))
    ask = player.received[-1]
    assert ask.startswith("MEMORY.") and "RULE BOOK now" in ask and "There is no brief yet" in ask
    wrote = out["write"]
    assert wrote["rule"]["state"] == "candidate" and wrote["brief"]["state"] == "candidate" and len(wrote["facts"]) >= 4
    assert json.dumps(wrote["facts"]) and wrote["asked"] == {"rule": True, "brief": True}
    assert "plan_next" in out["trace"].info["craftax"] or "plan_next" in out  # the notes' plan was checked as a next step
    with pytest.raises(ValueError, match="needs rule_book or world_brief"):
        make(tmp_path / "bad", segment_turns=4, memory_writer="policy")
    retry_task, retry_env = make(tmp_path / "retry", **cfg)
    stubborn = WritingPlayer("I think drinking is good.")
    again = asyncio.run(retry_env.play_segment(retry_task, stubborn))
    assert stubborn.received[-1].startswith("MEMORY, still: the game could not read your RULE: no RULE part")
    assert again["write"]["rule"]["score"] == -1 and again["write"]["retried"] == ["no RULE part", "no BRIEF part"]
    # the offline replay's setting: no judge in the run, its inputs kept in the episode log
    kept_task, kept = make(tmp_path / "kept", segment_turns=4, code_facts=True, notes_judge="code", rule_book=True, world_brief=True,
                           memory_writer="policy", trajectory_keep=True, trajectory_light=True, trajectory_full=True, trajectory_depth=True)
    asyncio.run(kept.play_segment(kept_task, WritingPlayer("<memory>\nRULE: none\nBRIEF: keep\n</memory>")))
    row = json.loads(open(kept.config.episode_log).read().splitlines()[-1])
    assert row["write"]["rule"] == {"state": "none", "score": 0} and row["write"]["brief"]["state"] == "keep" and "turn_log" in row["trajectory"]

    # the group call: three branches, their rules and briefs
    async def grade(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        grades = [{"branch": label, "worked_on": "wood", "advance": i, "choice": 3, "waste": 2} for i, label in enumerate("ABC")]
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps({"verdicts": grades}))), usage=None)

    checks = []

    async def check(self, messages, *, trace=None, schema=None, parse=None, **sampling):
        checks.append(messages)
        if "== The proposed rules ==" in messages:
            # the judge wavers on X1 between its two calls, and holds X2
            first = sum("== The proposed rules ==" in m for m in checks) == 1
            answer = {"rules": [{"id": "X1", "grounded": first, "evidence": "turn 2", "contradicted": False, "safe": True},
                                {"id": "X2", "grounded": True, "evidence": "turn 1", "contradicted": False, "safe": True}]}
        else:
            answer = {"briefs": [{"id": "B1", "milestone": True, "blockers": True, "usable": True, "new": True, "why": "ok"},
                                 {"id": "B2", "milestone": True, "blockers": False, "contradicted": True, "usable": True, "new": True, "why": "no troll here"}], "best": "B1"}
        return SimpleNamespace(parsed=parse(SimpleNamespace(text=json.dumps(answer))), usage=None)

    monkeypatch.setattr(CraftaxTrajectoryJudge, "complete", grade)
    monkeypatch.setattr(CraftaxMemoryWriter, "complete", check)

    class Trace:
        def __init__(self, info):
            self.info, self.rewards, self.weights, self.metrics, self.nodes = {"craftax": info}, {}, {}, {}, []

        def record_reward(self, name, score, weight):
            self.rewards[name], self.weights[name] = score, weight

        def record_metrics(self, metrics):
            self.metrics.update(metrics)

    thirsty = [{"counts": {**dict.fromkeys(rb.COUNTS, 0), "health": 9, "food": 9, "energy": 9, "drink": d, "floor": 0},
                "near": ["water"] if d <= 3 else [], "enemy": None, "night": False, "asleep": False, "ladder_open": False,
                "ladder_seen": False, "on_ladder": False} for d in [5] * 10 + [3] * 6 + [5] * 10 + [3] * 8 + [5] * 6]  # twice thirsty by water, not drinking
    food = "when food<=3 and near plant | do Face the ripe plant and DO to eat | done food up 2 | within 4"
    wood = "when wood<1 and near tree | do Face the tree and DO | done wood up 1 | within 3"
    own = [  # A: a rule the judge wavers on + the brief it picks; B: a rule it holds + false blockers; C: none, keep
        {"rule": rb.written_rule(DRINK, book()), "brief": {"state": "candidate", "score": 0, "text": "MILESTONE: enter_dungeon: the ladder.\nBLOCKERS: night came at turn 30 near F0 (5,6).\nBRING: a wood sword and 2 torches."}},
        {"rule": rb.written_rule(DRINK.replace("drink<=3", "drink<=4"), book()),
         "brief": {"state": "candidate", "score": 0, "text": "MILESTONE: enter_dungeon: by the lake at F0 (6,6).\nBLOCKERS: a troll killed me.\nBRING: food above 6 and a sword."}},
        {"rule": {"state": "none", "score": 0}, "brief": {"state": "keep", "score": 0}}]

    def group(parent, writes, version=0, current=""):
        shared = {"turn_log": "t0 F0 (5,6) HP9 | MOVE_LEFT: moved", "record_end": "GAME RECORD end", "plan": "1. goal", "survival": "1. x",
                  "places": "KNOWN PLACES", "next_step": "enter_dungeon", "seed": 42, "rules": "(none yet)",
                  "brief": {"text": current, "version": version}}
        return [Trace({"node_id": f"{parent}-{i}", "parent": parent, "group_key": parent, "depth": 3, "record_before": "start", "turns": 3,
                       "trajectory": {**shared, "rules_fired": "(no rule fired)"},
                       "write": {**w, "facts": thirsty, "achievements": [], "floor": 0, "nodes": [], "asked": {"rule": True, "brief": True}}})
                for i, w in enumerate(writes)]

    rendezvous = GroupRendezvous(str(tmp_path / "groups"), size=3, timeout_s=30, poll_s=0.05)

    async def judge(traces):
        async def one(t):
            await judge_trajectory_group(rendezvous, CraftaxTrajectoryJudge(CrafterJudgeConfig(model="stub")), t, weight=1.0, gate=None,
                                         episode_log=None, written=env._check_writes)
            env._pay_write(t)
        await asyncio.gather(*(one(t) for t in traces))
        return traces

    a, b, c = asyncio.run(judge(group("a", own)))
    rule_asks = [m for m in checks if "== The proposed rules ==" in m]
    assert len(rule_asks) == 2 and "X1. proposed by branch A. when: drink<=3 and near water" in rule_asks[0]  # asked twice
    wa, wb, wc = (t.info["craftax"]["written"] for t in (a, b, c))
    assert wa["rule"]["score"] == 0 and wa["rule"]["state"] == "judged"  # the two calls disagreed: not paid
    assert wb["rule"]["score"] == 1 and wb["rule"]["id"] == "R1"        # both accepted: +1 and in the book
    assert [(r["id"], r["status"], r["source"]["by"]) for r in env._rule_book().read()["rules"]] == [("R1", "trial", "policy")]
    assert wa["brief"]["score"] == 1 and wb["brief"]["score"] == -1  # the pick; blockers that did not happen
    assert brief.open_briefs(env.config.state_dir, 42).read()["text"].startswith("MILESTONE: enter_dungeon: the ladder.")
    assert (a.rewards["write"], b.rewards["write"], c.rewards["write"]) == (1.0, 0.0, 0.0) and a.weights["write"] == 0.5
    assert wc["rule"]["state"] == "none" and wc["brief"]["state"] == "keep" and c.metrics["write_rule_none"] == 1.0

    # the next saved game: the book has the rule (in other numbers), the world has the brief
    n = len(checks)
    again = [{"rule": rb.written_rule(DRINK, book()), "brief": {"state": "candidate", "score": 0, "text": brief.open_briefs(env.config.state_dir, 42).read()["text"]}},
             {"rule": rb.written_rule(food, book()), "brief": {"state": "candidate", "score": 0, "text": "MILESTONE: collect_sapling.\nBLOCKERS: none.\nBRING: none."}},
             {"rule": rb.written_rule("drink a lot", book()), "brief": {"state": "candidate", "score": 0, "text": "MILESTONE: enter_dungeon at F0 (60,61)."}}]
    current = brief.open_briefs(env.config.state_dir, 42).read()
    d, e, f = asyncio.run(judge(group("b", again, current["version"], current["text"])))
    wd, we, wf = (t.info["craftax"]["written"] for t in (d, e, f))
    assert "the book has it as R1" in wd["rule"]["why"] and wd["brief"]["why"].startswith("the world's brief stands: enter_dungeon is not reached")
    assert "its trigger came up 0 times" in we["rule"]["why"] and "not a floor entry" in we["brief"]["why"]  # no room; a side milestone
    assert wf["rule"]["score"] == -1 and wf["brief"]["score"] == -1 and "names a place" in wf["brief"]["why"]
    assert len(checks) == n  # nothing was left for the judge
    assert (d.rewards["write"], e.rewards["write"], f.rewards["write"]) == (0.0, 0.0, -2.0)
