"""plan_check.fix_plan_places (`plan_places`): the game corrects a made-up place in the PLAN before the notes are handed on."""
import numpy as np

from craftax_env import glyph, world
from craftax_env.plan_check import fix_plan_places


def _ladder(game, floor=0):
    return tuple(int(v) for v in np.argwhere(world._feature_mask(game, floor, "ladder down"))[0])


def _notes(plan):
    return "FINDINGS:\nnone, but I circled the ladder at F0 (1,1)\nPLAN:\n" + plan + "\nSURVIVAL:\nif drink < 4 then drink at F0 (2,2)"


def test_an_unseen_ladder_place_is_replaced_and_nothing_unseen_is_told():
    game = glyph.CraftaxGame(seed=3)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    r, c = _ladder(game)
    notes = _notes("1. enter_dungeon at F0 (47,17) south of current location, then east to F0 (47,20) - done when Ladder: 8/8 at F0 (47,17)")
    fixed, fixes = fix_plan_places(game, explored, notes)
    assert len(fixes) == 1 and fixes[0]["was"] == "F0 (47,17)" and fixes[0]["feature"] == "ladder down"
    line = fixed.splitlines()[3]
    # nothing of the made-up place is kept: not its coordinates, not the direction or route after it, and the "done when" is the game's
    assert line == "1. enter_dungeon at [the game: no down-ladder seen on F0 yet; search unexplored ground] - done when the HUD shows Floor: 1"
    assert f"({r},{c})" not in fixed  # the real ladder was never seen: its place is not written
    assert fixed.splitlines()[1] == notes.splitlines()[1] and fixed.splitlines()[-1] == notes.splitlines()[-1]  # other sections as written
    # a real ladder place the agent never saw is also not a known place
    assert len(fix_plan_places(game, explored, _notes(f"1. enter_dungeon at F0 ({r},{c}) - done when Floor: 1"))[1]) == 1


def test_a_seen_ladder_gives_its_place_and_a_right_place_stands():
    game = glyph.CraftaxGame(seed=3)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    r, c = _ladder(game)
    explored[0, r, c] = True
    far = (r + 9) % 48
    fixed, fixes = fix_plan_places(game, explored, _notes(f"1. descend the ladder at F0 ({far},{c}) - done when Floor: 1"))
    assert len(fixes) == 1 and f"1. descend the ladder at F0 ({r},{c}) [the game: the down-ladder you saw] - done when the HUD shows Floor: 1" in fixed
    assert f"({far},{c})" not in fixed
    ok = _notes(f"1. enter_dungeon at F0 ({r},{c}) - done when Floor: 1")
    assert fix_plan_places(game, explored, ok) == (ok, [])
    assert fix_plan_places(game, explored, _notes(f"1. enter_dungeon at F0 ({r + 1},{c}) - done when Floor: 1"))[1] == []  # one tile off


def test_what_code_cannot_check_is_left_as_written():
    game = glyph.CraftaxGame(seed=3)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    for plan in ("1. enter_dungeon by searching north from F0 (23,27) toward F0 (22,27) - done when Floor: 1",  # where a search starts
                 "1. make_wood_pickaxe at F0 (25,30) - done when the HUD shows a wood pickaxe",  # a craft: no feature to check
                 "1. enter_dungeon, searching south - done when Floor: 1",  # no place
                 "1. enter_dungeon at (3,4) - done when Floor: 1"):  # no floor tag: a view cell or a map place, not read here
        notes = _notes(plan)
        assert fix_plan_places(game, explored, notes) == (notes, []), plan


def test_a_resource_place_passes_near_a_seen_cell_of_it():
    game = glyph.CraftaxGame(seed=3)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    trees = np.argwhere(world._feature_mask(game, 0, "tree"))
    r, c = (int(v) for v in trees[0])
    assert len(fix_plan_places(game, explored, _notes(f"1. collect_wood at F0 ({r},{c}) - done when Wood:1"))[1]) == 1  # never seen
    explored[0, r, c] = True
    assert fix_plan_places(game, explored, _notes(f"1. collect_wood at F0 ({r},{min(47, c + 3)}) - done when Wood:1"))[1] == []
    lone = np.zeros_like(explored); lone[0, r, c] = True
    far = (r + 20) % 48
    fixed, fixes = fix_plan_places(game, lone, _notes(f"1. collect_wood at F0 ({far},{c}) - done when Wood:1"))
    assert len(fixes) == 1 and f"1. collect_wood at F0 ({r},{c}) [the game: the tree you saw] - done when Wood:1" in fixed
    gone = fix_plan_places(game, lone, _notes(f"1. collect_wood at F0 ({far},{c}) going west - done when Wood:1 at F0 ({far},{c})"))[0]
    assert f"1. collect_wood at F0 ({r},{c}) [the game: the tree you saw]\n" in gone  # a "done when" with a place is dropped


def test_a_note_of_the_first_version_is_rewritten():
    game = glyph.CraftaxGame(seed=3)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    old = "1. enter_dungeon at [the game: no down-ladder seen on F0 yet, F0 (47,17) is not one; search unexplored ground] south of current location - done when Ladder: 8/8"
    fixed, fixes = fix_plan_places(game, explored, _notes(old))
    assert len(fixes) == 1
    assert fixed.splitlines()[3] == "1. enter_dungeon at [the game: no down-ladder seen on F0 yet; search unexplored ground] - done when the HUD shows Floor: 1"
    assert fix_plan_places(game, explored, fixed) == (fixed, [])  # the new note is left alone


def test_the_child_reads_the_corrected_plan(tmp_path, monkeypatch):
    import asyncio
    import json

    import pytest
    import test_code_rules
    from craftax_env.taskset import child_task
    from test_agent_memory import node_of
    from test_segments import make

    bad = "1. enter_dungeon at F0 (47,17) south - done when the HUD shows Floor: 1"
    monkeypatch.setattr(test_code_rules, "NOTES", f"<notes>\nFINDINGS:\nnone\nPLAN:\n{bad}\nSURVIVAL:\nif drink < 4 then drink\n</notes>")
    task, env = make(tmp_path, segment_turns=3, code_facts=True, plan_places=True)
    first = asyncio.run(env.play_segment(task, test_code_rules.Player(["NOOP"])))
    game_note = "1. enter_dungeon at [the game: no down-ladder seen on F0 yet; search unexplored ground] - done when the HUD shows Floor: 1\n"
    assert game_note in first["summary"] and "(47,17)" not in first["summary"]
    assert first["trace"].metrics["plan_places_fixed"] == 1.0
    row = json.loads(open(tmp_path / "episodes.jsonl").readline())
    assert bad in row["notes_written"] and game_note in row["notes"] and row["plan_places_fixed"][0]["was"] == "F0 (47,17)"
    node = node_of(first, 0)
    assert game_note in node["summary"] and "(47,17)" not in node["summary"]  # what the child's system prompt carries
    asyncio.run(env.play_segment(child_task(task, node), test_code_rules.Player(["NOOP"])))  # and the child plays from it

    off_task, off = make(tmp_path / "off", segment_turns=3, code_facts=True)
    plain = asyncio.run(off.play_segment(off_task, test_code_rules.Player(["NOOP"])))
    assert "enter_dungeon at F0 (47,17) south" in plain["summary"] and plain["trace"].metrics["plan_places_fixed"] == 0.0
    assert "notes_written" not in json.loads(open(tmp_path / "off" / "episodes.jsonl").readline())
    with pytest.raises(ValueError, match="plan_places needs code_facts"):
        make(tmp_path / "x", segment_turns=3, plan_places=True)


def test_the_notes_request_without_a_default_direction(tmp_path):
    import asyncio
    import re

    import pytest
    import test_code_rules
    from craftax_env.segments import PLAN_PROMPT, PLAN_PROMPT_NO_FINDINGS, plan_prompt_no_direction
    from test_segments import make

    compass = re.compile(r"\b(north|south|east|west)\b", re.IGNORECASE)
    assert len(compass.findall(PLAN_PROMPT)) == 3 and len(compass.findall(PLAN_PROMPT_NO_FINDINGS)) == 1
    for prompt in (PLAN_PROMPT, PLAN_PROMPT_NO_FINDINGS):
        new = plan_prompt_no_direction(prompt)
        assert not compass.search(new) and "toward ground you have not seen yet, and a different one when your last search" in new
        assert new.count("F0 (") == prompt.count("F0 (") and "along its shore - done when Wood:2" in new
    with pytest.raises(ValueError, match="the notes request changed"):
        plan_prompt_no_direction("some other request")

    task, env = make(tmp_path, segment_turns=3, code_facts=True, plan_no_default_direction=True)
    player = test_code_rules.Player(["NOOP"])
    asyncio.run(env.play_segment(task, player))
    request = player.received[-1]
    assert "END OF SEGMENT" in request and "a different one when your last search that way found nothing" in request
    assert "south shore" not in request
    off_task, off = make(tmp_path / "off", segment_turns=3, code_facts=True)
    plain = test_code_rules.Player(["NOOP"])
    asyncio.run(off.play_segment(off_task, plain))
    assert "south shore" in plain.received[-1]
    with pytest.raises(ValueError, match="plan_no_default_direction needs code_facts"):
        make(tmp_path / "x", segment_turns=3, plan_no_default_direction=True)
