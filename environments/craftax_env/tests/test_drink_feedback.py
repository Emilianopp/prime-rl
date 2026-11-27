"""DO that drinks or eats says so: the vital goes up, no item changes (was "no effect on water; drink 4→5")."""
from craftax_env import glyph

DO = glyph.ACTION_NAMES.index("DO")


def _snap(ahead, mob=False, food=5, drink=5):
    return {"items": {"wood": 0}, "vitals": {"health": 9, "food": food, "drink": drink, "energy": 9, "mana": 9},
            "facing": 3, "floor": 0, "pos": (5, 5), "ahead": ahead, "mob_ahead": mob}


def test_drinking_and_eating_feedback():
    game = glyph.CraftaxGame(seed=3)
    fb = lambda b, a: game.feedback(DO, b, a)
    assert fb(_snap("water", drink=4), _snap("water", drink=5)) == "DO: drank from water; drink 4→5."
    assert fb(_snap("fountain", drink=0), _snap("fountain", drink=1)) == "DO: drank from fountain; drink 0→1."
    assert fb(_snap("grass", mob=True, food=3), _snap("grass", mob=True, food=9)) == "DO: ate the creature in front of you; food 3→9."
    # a full drink bar: nothing changes, still "no effect"
    assert fb(_snap("water", drink=9), _snap("water", drink=9)) == "DO: no effect on water."
    # hitting a creature without eating it stays as it was
    assert fb(_snap("grass", mob=True), _snap("grass", mob=True)) == "DO: hit the creature in front of you."
