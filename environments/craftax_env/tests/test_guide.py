"""env.guide / env.floor_guide: GlyphBench Pro's game guide and floor guides (guide.py)."""
import asyncio
import re

from craftax_env import glyph, guide
from craftax_env.taskset import CraftaxConfig, CraftaxTaskset

from test_segments import SegmentPlayer, make


def _prompt(**kw):
    return glyph.system_prompt(True, 1024, "freeze", True, 1, action_example=True, **kw)


def test_off_keeps_the_prompt():
    assert _prompt() == _prompt(guide=False) and "GAME GUIDE" not in _prompt()
    assert _prompt(recipes=True) == _prompt(recipes=True, guide=False)


def test_guide_replaces_the_recipes_block():
    text = _prompt(guide=True, recipes=True, vitals_rule=True)
    assert guide.GUIDE_PROMPT in text and glyph.RECIPES_PROMPT not in text and glyph.VITALS_PROMPT in text
    assert text.index(guide.GUIDE_PROMPT) < text.index(glyph.OBSERVATION_CONVENTIONS)


def test_every_action_named_exists():
    texts = [guide.GUIDE_PROMPT, *guide.FLOOR_GUIDES.values()]
    named = {m for t in texts for m in re.findall(r"\b(?:MAKE|PLACE|ENCHANT|LEVEL_UP|CAST|DRINK_POTION)_[A-Z_]+|"
                                                   r"\b(?:READ_BOOK|SHOOT_ARROW|DESCEND|ASCEND|SLEEP|REST|NOOP)\b", t)}
    named.discard("LEVEL_UP_")
    assert named and named <= set(glyph.ACTION_NAMES), named - set(glyph.ACTION_NAMES)


def test_recipe_costs_match_the_game():
    costs = dict(re.findall(r"(MAKE_[A-Z_]+) \(([^)]*)\)", guide.GUIDE_PROMPT))
    assert len(costs) >= 12
    for name, text in costs.items():
        stated = {item.rstrip("s"): int(n) for n, item in re.findall(r"(\d+) (wood|stone|iron|coal|diamonds?)", text)}
        stated = {("diamond" if k.startswith("diamond") else k): v for k, v in stated.items()}
        assert stated == glyph.RECIPES[name][0], (name, stated, glyph.RECIPES[name][0])
    assert "MAKE_IRON_ARMOR (3 iron + 3 coal per piece)" in guide.GUIDE_PROMPT
    assert "3.5x melee damage" in guide.GUIDE_PROMPT and "2.5" not in guide.GUIDE_PROMPT + "".join(guide.FLOOR_GUIDES.values())
    assert "facing an enchantment table" in guide.GUIDE_PROMPT


def test_floor_section_holds_only_the_start_floor():
    for floor in range(9):
        section = guide.floor_guide_section(floor)
        body = guide.FLOOR_GUIDES[floor].split("\n", 1)[1]  # Pro's text; the heading drops "(Current Floor)"
        assert body in section and "(Current Floor)" not in section
        assert all(guide.FLOOR_GUIDES[f].split("\n", 1)[1] not in section for f in range(9) if f != floor)
        assert "(Current Floor)" in guide.floor_note(floor)  # the turn note is Pro's text as it is


def _task(**kw):
    return next(iter(CraftaxTaskset(CraftaxConfig(num_examples=1, max_output_tokens=2048, respawn=True, **kw)).load()))


def test_taskset_puts_the_guide_in_the_system_prompt():
    task = _task(guide=True)
    assert guide.GUIDE_PROMPT in task.data.system_prompt and task.data.info.get("recipes") is not None


def test_start_floor_guide_in_system_prompt_no_turn_notes(tmp_path):
    _, env = make(tmp_path, segment_turns=5, floor_guide=True)
    player = SegmentPlayer()
    result = asyncio.run(env.play_segment(_task(guide=True), player))
    system = player.systems[0]
    assert guide.GUIDE_PROMPT in system and guide.floor_guide_section(0) in system
    assert guide.FLOOR_GUIDES[1] not in system  # never the next floor's
    assert not any("[Floor guide]" in m for m in player.received)
    assert result.get("floor_guide_notes", 0.0) == 0.0 or result.get("metrics", {}).get("floor_guide_notes") == 0.0


def test_other_floor_guide_after_change_and_repeated(tmp_path, monkeypatch):
    """The scripted agent 'reaches' Floor 1 after its 2nd reply: the next message carries Floor 1's guide, and it
    comes again every floor_guide_every turns while the agent stays there."""
    reached = {"floor1": False}
    real = glyph.CraftaxGame.floor
    monkeypatch.setattr(glyph.CraftaxGame, "floor", property(lambda self: 1 if reached["floor1"] else real.fget(self)))

    class Player(SegmentPlayer):
        @property
        def replies(self):
            return sum(1 for m in self.received if not m.startswith("END OF SEGMENT"))

    player = Player()
    original = Player.interaction

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def interaction(self, task):
        async with original(self, task) as inner:
            turn = inner.turn

            async def counted(message=None):
                reply = await turn(message)
                if self.replies >= 2:
                    reached["floor1"] = True
                return reply
            inner.turn = counted
            yield inner
    monkeypatch.setattr(Player, "interaction", interaction)

    _, env = make(tmp_path, segment_turns=12, floor_guide=True, floor_guide_every=4)
    asyncio.run(env.play_segment(_task(guide=True), player))
    plays = [m for m in player.received if not m.startswith("END OF SEGMENT")]
    noted = [i for i, m in enumerate(plays) if guide.floor_note(1) in m]
    assert noted and noted[0] == 2, noted  # the message right after the change
    assert all(b - a == 4 for a, b in zip(noted, noted[1:])) and len(noted) >= 2, noted
    assert guide.FLOOR_GUIDES[1] not in player.systems[0]
