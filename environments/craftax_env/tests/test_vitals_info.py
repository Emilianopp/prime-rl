"""env.vitals_info (2026-12-02): a health loss caused by an empty vital says so, and a turn's message names the
low vitals, how each is raised and what one at 0 costs. Off by default: the messages as before."""

import jax.numpy as jnp

from craftax_env import glyph

NOOP = glyph.ACTION_NAMES.index("NOOP")


def _snap(health=9, food=5, drink=5, energy=5, recover=0.0, asleep=False):
    return {"items": {"wood": 0}, "vitals": {"health": health, "food": food, "drink": drink, "energy": energy, "mana": 9},
            "facing": 3, "floor": 0, "pos": (5, 5), "ahead": "grass", "mob_ahead": False, "recover": recover, "asleep": asleep}


def test_note_names_low_vitals_and_how_to_raise_them():
    full = {"food": 9, "drink": 9, "energy": 9}
    assert glyph.vitals_note({"food": 3, "drink": 3, "energy": 9}, full) is None
    assert glyph.vitals_note({"food": 9, "drink": 2, "energy": 9}, full) == "Low: drink 2/9. Drink: DO facing water or a fountain."
    assert glyph.vitals_note({"food": 1, "drink": 0, "energy": 0}, full) == (
        "Low: food 1/9, drink 0/9, energy 0/9. Food: DO facing a cow, bat, snail or ripe plant. "
        "Drink: DO facing water or a fountain. Energy: SLEEP (monsters can still hit you while you sleep).")


def test_the_rule_is_said_once_in_the_system_prompt():
    plain = glyph.system_prompt(True, 2048, "freeze", respawn=True, max_actions=4)
    ruled = glyph.system_prompt(True, 2048, "freeze", respawn=True, max_actions=4, vitals_rule=True)
    assert "VITALS (the game's exact rules)" not in plain
    assert ruled.count("While food, drink or energy is at 0 you lose 1 health about every 16 steps") == 1
    assert ruled.replace("\n\n---\n" + glyph.VITALS_PROMPT, "") == plain


def test_tick_is_read_from_the_games_counter():
    tick = glyph.starved_tick
    assert tick(_snap(4, drink=0, recover=-15.0), _snap(3, drink=0, recover=0.0)) == "drink is"
    assert tick(_snap(4, food=0, drink=0, recover=-15.0), _snap(3, food=0, drink=0, recover=0.0)) == "food and drink are"
    # a hit while thirsty, before the counter runs out: not the vital's doing
    assert tick(_snap(4, drink=0, recover=-7.0), _snap(2, drink=0, recover=-8.0)) is None
    # no empty vital, health unchanged, or snapshots without the counter
    assert tick(_snap(4, recover=-15.0), _snap(3, recover=0.0)) is None
    assert tick(_snap(4, drink=0, recover=-15.0), _snap(4, drink=0, recover=0.0)) is None
    old = {k: v for k, v in _snap(4, drink=0).items() if k not in ("recover", "asleep")}
    assert tick(old, {**old, "vitals": {**old["vitals"], "health": 3}}) is None
    # asleep, energy at 0 does not count and the counter moves by half steps
    assert tick(_snap(4, energy=0, recover=-15.0, asleep=True), _snap(3, energy=0, recover=0.0, asleep=True)) is None
    assert tick(_snap(4, drink=0, recover=-15.0, asleep=True), _snap(3, drink=0, recover=0.0, asleep=True)) == "drink is"


def test_feedback_says_the_cause_only_when_switched_on():
    game = glyph.CraftaxGame(3, None)
    before, after = _snap(4, drink=0, recover=-15.0), _snap(3, drink=0, recover=0.0)
    assert game.feedback(NOOP, before, after) == "NOOP: no visible effect; health 4→3."
    game.vitals_info = True
    assert game.feedback(NOOP, before, after) == "NOOP: no visible effect; health 4→3 (1 lost because drink is at 0)."
    assert game.feedback(NOOP, _snap(4, drink=0, recover=-7.0), _snap(3, drink=0, recover=-8.0)) == "NOOP: no visible effect; health 4→3."


def test_in_the_real_game_thirst_costs_health_every_16_steps():
    game = glyph.CraftaxGame(3, None)
    game.vitals_info = True
    st = game.state
    game.state = st.replace(player_drink=jnp.asarray(0, dtype=st.player_drink.dtype),
                            player_thirst=jnp.asarray(0.0, dtype=st.player_thirst.dtype),
                            player_recover=jnp.asarray(0.0, dtype=st.player_recover.dtype))
    said = []
    for step in range(1, 34):
        before = game.snapshot()
        game.step(NOOP)
        after = game.snapshot()
        text = game.feedback(NOOP, before, after)
        if after["vitals"]["health"] < before["vitals"]["health"] and not game.hostiles(game.floor):
            assert "(1 lost because drink is at 0)" in text, text
            said.append(step)
    assert said[:2] == [16, 32], said
    assert glyph.vitals_note(game.snapshot()["vitals"], game.snapshot()["max"]).startswith("Low: drink 0/9.")


def _play(tmp_path, monkeypatch, **env_config):
    """Two NOOP turns of CraftaxEnv.run from a world that starts at drink 0, one step before thirst costs health."""
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from craftax_env import taskset
    from craftax_env.taskset import CraftaxConfig, CraftaxEnv, CraftaxEnvConfig, CraftaxTaskset

    new_game = taskset._new_game

    def thirsty(seed, max_turns):
        game = new_game(seed, max_turns)
        st = game.state
        game.state = st.replace(player_drink=jnp.asarray(0, dtype=st.player_drink.dtype),
                                player_recover=jnp.asarray(-15.0, dtype=st.player_recover.dtype))
        return game

    monkeypatch.setattr(taskset, "_new_game", thirsty)
    received = []
    trace = SimpleNamespace(rewards={}, metrics={}, info={}, num_total_tokens=0,
                            record_reward=lambda *a: None, record_metrics=lambda m: None)

    class Interaction:
        def __init__(self):
            self.trace = trace

        async def turn(self, message=None):
            received.append(message)
            return SimpleNamespace(last_reply="<action>NOOP</action>", terminated=len(received) > 2)

    @asynccontextmanager
    async def open_interaction(_task):
        yield Interaction()

    env = SimpleNamespace(config=CraftaxEnvConfig(episode_log=str(tmp_path / "episodes.jsonl"), max_episode_steps=0,
                                                  action_feedback=True, **env_config))
    for name, member in vars(CraftaxEnv).items():
        if callable(member) and not name.startswith("__"):
            setattr(env, name, member.__get__(env))
    task = next(iter(CraftaxTaskset(CraftaxConfig(num_examples=1)).load()))
    asyncio.run(CraftaxEnv.run(env, task, SimpleNamespace(player=SimpleNamespace(interaction=open_interaction))))
    return [str(m) for m in received]


def test_the_turn_message_carries_the_cause_and_the_low_line(tmp_path, monkeypatch):
    on = _play(tmp_path, monkeypatch, vitals_info=True)[1]
    assert "(1 lost because drink is at 0)" in on
    assert "Low: drink 0/9. Drink: DO facing water or a fountain." in on
    assert "you lose 1 health about every" not in on  # the rule is the system prompt's, not the turn's


def test_off_by_default_the_message_is_unchanged(tmp_path, monkeypatch):
    off = _play(tmp_path, monkeypatch)[1]
    assert "Low:" not in off and "lost because" not in off and "health 9→8" in off
