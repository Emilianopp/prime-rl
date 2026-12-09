"""world.search_value: what selection = "puct" ranks saved games by."""
import jax.numpy as jnp
import numpy as np

from craftax_env import glyph, world


def _with(game, **items):
    inv = game.state.inventory
    game.state = game.state.replace(inventory=inv.replace(**{k: getattr(inv, k) * 0 + v for k, v in items.items()}))


def test_search_value_orders_states():
    game = glyph.CraftaxGame(seed=3)
    explored = np.zeros(np.asarray(game.state.map).shape, dtype=bool)
    fresh = world.search_value(game, explored, game.achievement_score)
    assert 0 < fresh < 1.0  # no achievements, no tools: only the nearness and health terms
    game.achievements = {"collect_wood"}  # next ladder step: place_table (2 wood)
    no_wood = world.search_value(game, explored, 1.0)
    _with(game, wood=2)
    with_wood = world.search_value(game, explored, 1.0)
    assert 1.0 < no_wood < with_wood < 2.0  # materials toward the next step break ties, under one point
    _with(game, pickaxe=2)
    with_pickaxe = world.search_value(game, explored, 1.0)
    assert with_pickaxe > with_wood + 1.5  # a stone pickaxe held is worth two points: a death that drops it shows
    assert world.search_value(game, explored, 5.0) == with_pickaxe + 4.0


def test_search_vitals_weight_takes_points_off_a_drained_game():
    game = glyph.CraftaxGame(7, None)
    explored = np.zeros((9, 48, 48), bool)
    st = game.state
    base = world.search_value(game, explored, 10.0, depth_weight=2.0)
    assert world.vitals_deficit(game) == 0.0  # a new game is full
    assert world.search_value(game, explored, 10.0, depth_weight=2.0, vitals_weight=3.0) == base  # a healthy game loses nothing
    game.state = st.replace(player_drink=jnp.asarray(0, st.player_drink.dtype))  # one vital at 0: grade 1
    assert world.vitals_deficit(game) == 2 / 3
    assert world.search_value(game, explored, 10.0, depth_weight=2.0, vitals_weight=3.0) == base - 2.0
    assert world.search_value(game, explored, 10.0, depth_weight=2.0) == base  # off by default
    game.state = st.replace(player_drink=jnp.asarray(0, st.player_drink.dtype), player_health=jnp.asarray(2, st.player_health.dtype))
    drained = world.search_value(game, explored, 10.0, depth_weight=2.0, vitals_weight=3.0)  # grade 0: the whole weight
    assert abs(drained - (base - 3.0 - 0.01 * (int(st.player_health) - 2))) < 1e-6
