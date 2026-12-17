"""The tree sampler: nodes out, branches in, a beam per root and depth, states deleted."""

import os
import uuid

import pytest
import verifiers.v1 as vf
from pydantic import ValidationError

from prime_rl.configs.orchestrator import CurriculumConfig, TreeSamplerConfig
from prime_rl.orchestrator.curriculum import Curriculum
from prime_rl.orchestrator.curriculum.samplers import TreeSampler


class Data(vf.TaskData):
    info: dict


def make_root(i: int) -> vf.Task:
    return vf.Task(Data(idx=i, name=f"crafter#train{i}", system_prompt="You are playing Crafter.", info={"seed": 42 + i}))


def branch(task: vf.Task, tmp_path, *, score: float, continues: bool = True, final: bool = False, ok: bool = True) -> vf.Episode:
    tid = uuid.uuid4().hex
    path = None
    if continues or final:
        path = str(tmp_path / f"{tid}.pkl")
        with open(path, "wb") as f:
            f.write(b"world")
    trace = vf.Trace(
        task=vf.TraceTask(type=type(task).__name__, data=task.data, key=task.key, hash=task.hash),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=[vf.MessageNode(message=vf.AssistantMessage(content="answer"), sampled=True)],
        rewards={"judge": vf.Reward(score=score)},
        ok=ok,
    )
    trace.info["crafter"] = {
        "node_id": tid, "continues": continues and not final, "final_goal_reached": final, "state_path": path,
        "state_sha256": "x", "summary": f"notes {score}", "achievements": ["collect_wood"] + (["collect_diamond"] if final else []),
        "game_step": 100,
    }
    return vf.Episode(env=vf.EnvInfo(id="crafter", name="crafter"), task=trace.task, traces=[trace], ok=ok)


def test_beam_keep_one_expands_the_best_branch_and_deletes_the_rest(tmp_path):
    sampler = TreeSampler(TreeSamplerConfig(keep=1, max_depth=3, state_dir=str(tmp_path)), [make_root(0), make_root(1)])
    root = next(sampler)
    node = root.data.info["node"]
    assert node["depth"] == 0 and root.data.system_prompt == "You are playing Crafter." and sampler.roots_started == 1
    group = [branch(root, tmp_path, score=s) for s in (0.1, 0.7, 0.3, 0.7)]
    sampler.observe(group)
    assert len(sampler.frontier) == 1 and sampler.frontier[0]["score"] == 0.7
    kept = sampler.frontier[0]["state_path"]
    assert os.path.exists(kept) and sum(os.path.exists(e.traces[0].info["crafter"]["state_path"]) for e in group) == 1
    child = next(sampler)
    assert child.data.info["node"]["depth"] == 1 and child.data.info["node"]["state_path"] == kept
    assert child.data.system_prompt.startswith("You are playing Crafter.\n\n") and child.data.system_prompt.endswith("notes 0.7")
    assert child.data.name == "crafter#train0/d1/" + child.data.info["node"]["id"] and child.key != root.key
    assert sampler.metrics()["frontier"] == 0 and sampler.metrics()["deepest_depth"] == 1
    # Nothing ready while the child is in flight: the next task is a new root.
    other = next(sampler)
    assert other.data.info["node"]["depth"] == 0 and other.data.info["seed"] == 43 and sampler.roots_started == 2
    # The child's parent state is deleted once its group reports.
    sampler.observe([branch(child, tmp_path, score=0.5)])
    assert not os.path.exists(kept) and sampler.frontier[0]["depth"] == 2


def test_beam_keep_two_waits_for_the_depth_then_releases_greedily(tmp_path):
    sampler = TreeSampler(TreeSamplerConfig(keep=2, max_depth=5), [make_root(0)])
    root = next(sampler)
    sampler.observe([branch(root, tmp_path, score=s) for s in (0.2, 0.9, 0.4, 0.6)])
    a, b = next(sampler), next(sampler)  # the depth's two best, ranked
    assert [a.data.info["node"]["score"], b.data.info["node"]["score"]] == [0.9, 0.6]
    assert a.data.info["node"]["lineage"] == [root.data.info["node"]["id"], a.data.info["node"]["id"]]
    # Depth 2 expects two groups. The first arrives; nothing is closed yet, so a request is served greedily.
    sampler.observe([branch(a, tmp_path, score=s) for s in (0.3, 0.8, 0.1, 0.5)])
    assert sampler.frontier == [] and sampler.levels[(a.data.info["node"]["root"], 2)]["observed"] == 1
    greedy = next(sampler)
    assert greedy.data.info["node"]["depth"] == 2 and greedy.data.info["node"]["score"] == 0.8
    # The second group arrives with a better branch: the remaining beam slot goes to it.
    sampler.observe([branch(b, tmp_path, score=s) for s in (0.95, 0.2, 0.2, 0.2)])
    assert [n["score"] for n in sampler.frontier] == [0.95] and (b.data.info["node"]["root"], 2) not in sampler.levels


def test_final_goal_stops_the_lineage_and_is_recorded(tmp_path):
    sampler = TreeSampler(TreeSamplerConfig(keep=1, max_depth=10, state_dir=str(tmp_path)), [make_root(0), make_root(1)])
    root = next(sampler)
    sampler.observe([branch(root, tmp_path, score=0.5), branch(root, tmp_path, score=1.0, final=True)])
    assert sampler.frontier == [] and len(sampler.found) == 1 and sampler.found[0]["depth"] == 1
    assert sampler.metrics()["deepest_tier"] == 9.0 and not list(tmp_path.glob("*.pkl"))
    assert next(sampler).data.info["seed"] == 43  # the next root


def test_final_goal_at_depth_three_records_the_full_lineage(tmp_path):
    sampler = TreeSampler(TreeSamplerConfig(keep=1, max_depth=10, state_dir=str(tmp_path)), [make_root(0)])
    task = next(sampler)
    path = [task.data.info["node"]["id"]]
    for _ in range(2):
        sampler.observe([branch(task, tmp_path, score=0.2), branch(task, tmp_path, score=0.8)])
        task = next(sampler)
        path.append(task.data.info["node"]["id"])
        assert task.data.info["node"]["lineage"] == path
    final = branch(task, tmp_path, score=1.0, final=True)
    sampler.observe([branch(task, tmp_path, score=0.3), final])
    assert len(sampler.found) == 1 and sampler.found[0]["depth"] == 3
    assert sampler.found[0]["lineage"] == [*path, final.traces[0].info["crafter"]["node_id"]]


def test_max_depth_leaves_and_errored_branches(tmp_path):
    sampler = TreeSampler(TreeSamplerConfig(keep=1, max_depth=1, state_dir=str(tmp_path)), [make_root(0)])
    root = next(sampler)
    sampler.observe([branch(root, tmp_path, score=0.9), branch(root, tmp_path, score=0.1, ok=False)])
    assert sampler.frontier == [] and not list(tmp_path.glob("*.pkl"))  # depth 1 is a leaf: nothing to expand


def test_checkpoint_resume_continues_the_frontier(tmp_path):
    config = CurriculumConfig(sampler=TreeSamplerConfig(keep=1, max_depth=4))
    roots = [make_root(i) for i in range(3)]
    curriculum = Curriculum(config, roots)
    root = next(curriculum.sampler)
    curriculum.on_result([branch(root, tmp_path, score=0.4), branch(root, tmp_path, score=0.6)])
    state = curriculum.state_dict()
    resumed = Curriculum(config, roots)
    resumed.load_state_dict(state)
    child = next(resumed.sampler)
    assert child.data.info["node"]["depth"] == 1 and child.data.info["node"]["score"] == 0.6
    assert child.data.info["seed"] == 42 and next(resumed.sampler).data.info["seed"] == 43


def test_max_roots_waits_for_an_open_world_instead_of_starting_one(tmp_path):
    sampler = TreeSampler(TreeSamplerConfig(keep=1, max_depth=100, max_roots=2), [make_root(i) for i in range(4)])
    a, b = next(sampler), next(sampler)
    assert sampler.roots_started == 2 and sampler.metrics()["open_roots"] == 2
    assert next(sampler) is None  # both worlds in flight, the cap is reached
    sampler.observe([branch(a, tmp_path, score=s) for s in (0.2, 0.6)])
    child = next(sampler)  # the open world goes deeper; no third root
    assert child.data.info["node"]["depth"] == 1 and child.data.info["node"]["root"] == a.data.info["node"]["root"]
    assert next(sampler) is None and sampler.roots_started == 2
    # A world that ends (no branch continues) frees its slot for a new root.
    sampler.observe([branch(b, tmp_path, score=0.1, continues=False)])
    fresh = next(sampler)
    assert fresh.data.info["node"]["depth"] == 0 and sampler.roots_started == 3


def test_checkpoint_while_a_node_is_in_flight_replays_it_on_resume(tmp_path):
    # With max_roots and keep=1 every open world is usually in flight when a checkpoint is taken: the
    # frontier is empty and the next depth has no candidates yet. A resume must play those nodes again.
    config = CurriculumConfig(sampler=TreeSamplerConfig(keep=1, max_depth=100, max_roots=2, state_dir=str(tmp_path)))
    roots = [make_root(i) for i in range(4)]
    curriculum = Curriculum(config, roots)
    a, b = next(curriculum.sampler), next(curriculum.sampler)
    curriculum.on_result([branch(a, tmp_path, score=s) for s in (0.3, 0.8)])
    child = next(curriculum.sampler)  # world a at depth 1, in flight
    sent = child.data.info["node"]
    assert curriculum.sampler.frontier == [] and os.path.exists(sent["state_path"])
    curriculum.sampler._sweep()  # an in-flight node's saved game is referenced: the sweep keeps it
    assert os.path.exists(sent["state_path"])
    state = curriculum.state_dict()
    resumed = Curriculum(config, roots)
    resumed.load_state_dict(state)
    assert resumed.sampler.metrics()["replayed_on_resume"] == 2 and resumed.sampler.metrics()["open_roots"] == 2
    again = [next(resumed.sampler), next(resumed.sampler)]
    nodes = sorted((t.data.info["node"] for t in again), key=lambda n: n["depth"])
    # world b's root and world a's depth-1 node are played again; no new world starts
    assert [n["depth"] for n in nodes] == [0, 1] and nodes[1]["state_path"] == sent["state_path"] and nodes[1]["score"] == 0.8
    assert next(resumed.sampler) is None and resumed.sampler.roots_started == 2
    # the replayed node reports and its world goes deeper as before
    replay = next(t for t in again if t.data.info["node"]["depth"] == 1)
    resumed.on_result([branch(replay, tmp_path, score=0.5)])
    assert next(resumed.sampler).data.info["node"]["depth"] == 2


def test_checkpoint_without_inflight_field_still_loads(tmp_path):
    config = CurriculumConfig(sampler=TreeSamplerConfig(keep=1, max_depth=10))
    roots = [make_root(i) for i in range(2)]
    curriculum = Curriculum(config, roots)
    next(curriculum.sampler)
    state = curriculum.state_dict()
    for level in state["sampler"]["levels"]:
        level.pop("inflight", None)  # an older checkpoint
    resumed = Curriculum(config, roots)
    resumed.load_state_dict(state)
    assert resumed.sampler.frontier == [] and next(resumed.sampler).data.info["seed"] == 43


def test_depth_schedule_gives_each_world_the_cap_of_the_step_it_started(tmp_path):
    config = TreeSamplerConfig(keep=1, max_depth=1, max_depth_schedule=[(2, 3)], state_dir=str(tmp_path))
    sampler = TreeSampler(config, [make_root(i) for i in range(3)])
    old = next(sampler)  # step 0, before the first entry: max_depth
    assert old.data.info["node"]["max_depth"] == 1 and sampler.metrics()["max_depth_now"] == 1
    sampler.set_step(2)
    assert sampler.metrics()["max_depth_now"] == 3
    # The world started at step 0 keeps its cap of 1: its depth-1 branches are leaves.
    sampler.observe([branch(old, tmp_path, score=s) for s in (0.2, 0.6)])
    assert sampler.frontier == []
    new = next(sampler)  # its slot starts a new world, on the new cap
    assert new.data.info["node"]["depth"] == 0 and new.data.info["node"]["max_depth"] == 3
    task = new
    for depth in (1, 2):
        sampler.observe([branch(task, tmp_path, score=0.5)])
        task = next(sampler)
        assert task.data.info["node"]["depth"] == depth and task.data.info["node"]["max_depth"] == 3
    sampler.observe([branch(task, tmp_path, score=0.5)])  # depth 3, its cap: a leaf
    assert sampler.frontier == [] and not list(tmp_path.glob("*.pkl"))
    assert next(sampler).data.info["node"]["depth"] == 0 and sampler.roots_started == 3


def test_depth_schedule_cap_survives_a_checkpoint(tmp_path):
    config = CurriculumConfig(sampler=TreeSamplerConfig(keep=1, max_depth=1, max_depth_schedule=[(0, 3)]))
    roots = [make_root(i) for i in range(2)]
    curriculum = Curriculum(config, roots)
    root = next(curriculum.sampler)
    curriculum.on_result([branch(root, tmp_path, score=0.5)])
    # Resumed without the schedule: the open world still plays to the cap it started with.
    resumed = Curriculum(CurriculumConfig(sampler=TreeSamplerConfig(keep=1, max_depth=1)), roots)
    resumed.load_state_dict(curriculum.state_dict())
    child = next(resumed.sampler)
    assert child.data.info["node"]["depth"] == 1 and child.data.info["node"]["max_depth"] == 3
    resumed.on_result([branch(child, tmp_path, score=0.5)])
    assert next(resumed.sampler).data.info["node"]["depth"] == 2


def test_depth_schedule_must_increase():
    with pytest.raises(ValidationError):
        TreeSamplerConfig(max_depth_schedule=[(50, 25), (10, 50)])
    with pytest.raises(ValidationError):
        TreeSamplerConfig(max_depth_schedule=[(0, 0)])
    assert TreeSamplerConfig(max_depth_schedule=[[0, 10], [50, 25]]).max_depth_schedule == [(0, 10), (50, 25)]


def test_train_source_passes_the_step_to_the_depth_schedule():
    from types import SimpleNamespace

    from prime_rl.orchestrator.train_source import TrainSource

    roots = [make_root(i) for i in range(3)]
    sampler_config = TreeSamplerConfig(keep=1, max_depth=10, max_depth_schedule=[(0, 10), (50, 25), (100, 50)])
    config = SimpleNamespace(ratio=1.0, curriculum=CurriculumConfig(sampler=sampler_config))
    source = TrainSource([SimpleNamespace(name="craftax", tasks=roots, num_tasks=len(roots), config=config)])
    caps = [source.next_task(step=step).task.data.info["node"]["max_depth"] for step in (3, 60, 120)]
    assert caps == [10, 25, 50]


# --- selection = "puct" (TTT-Discover's reuse rule) ---------------------------------------------


def valued(task: vf.Task, tmp_path, *, value: float, reward: float = 0.0) -> vf.Episode:
    episode = branch(task, tmp_path, score=reward)
    episode.traces[0].info["crafter"]["search_value"] = value
    return episode


def puct_sampler(tmp_path, **kw) -> TreeSampler:
    config = TreeSamplerConfig(selection="puct", state_dir=str(tmp_path), value_key="search_value",
                               **{"fresh_root_share": 0.0, "max_depth": 5, "puct_scope": "archive", **kw})
    return TreeSampler(config, [make_root(i) for i in range(4)])


def state_of(episode: vf.Episode) -> str:
    return episode.traces[0].info["crafter"]["state_path"]


def test_puct_archives_the_best_branches_by_state_value_and_keeps_the_parent(tmp_path):
    sampler = puct_sampler(tmp_path)
    root = next(sampler)  # an empty archive starts a world
    assert root.data.info["node"]["depth"] == 0 and sampler.fresh_issued == 1
    group = [valued(root, tmp_path, value=v, reward=r) for v, r in ((1.0, 0.9), (5.0, 0.1), (3.0, 0.5), (2.0, 0.7))]
    sampler.observe(group)
    assert sorted(n["score"] for n in sampler.archive.values()) == [3.0, 5.0]  # the value, not the reward
    assert [os.path.exists(state_of(e)) for e in group] == [False, True, True, False]
    assert sampler.puct_expansions == 0  # a fresh root is not an archive expansion
    first = next(sampler)
    node = first.data.info["node"]
    assert node["depth"] == 1 and node["state_path"] == state_of(group[1]) and first.data.system_prompt.endswith("notes 0.1")
    children = [valued(first, tmp_path, value=v) for v in (4.0, 6.0, 0.5)]
    sampler.observe(children)
    parent = sampler.archive[node["id"]]
    assert os.path.exists(parent["state_path"])  # the game before a death can be played again
    assert parent["n"] == 1 and parent["m"] == 6.0 and sampler.puct_expansions == 1
    assert len(sampler.archive) == 4 and not os.path.exists(state_of(children[2]))
    assert sampler.metrics()["archive"] == 4 and sampler.metrics()["archive_unvisited"] == 3


def test_puct_comes_back_to_the_parent_when_its_branches_lost_everything(tmp_path):
    sampler = puct_sampler(tmp_path, puct_c=0.0)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    best = next(sampler)
    assert best.data.info["node"]["score"] == 5.0
    sampler.observe([valued(best, tmp_path, value=v) for v in (1.0, 0.5)])  # both branches died: tools gone
    # Q(best) is now its best branch (1.0): the untouched 3.0 node is next, and the dead branches are last.
    picks = []
    for _ in range(2):
        task = next(sampler)
        picks.append(task.data.info["node"]["score"])
        sampler.observe([valued(task, tmp_path, value=task.data.info["node"]["score"] - 0.1)])
    assert picks[0] == 3.0 and 0.5 not in picks
    # every expansion carries its own number, so a node picked again is a new group for the env
    assert [t.data.info["node"]["expansion"] for t in (root, best, task)] == [1, 2, 4]


def test_puct_exploration_bonus_spreads_the_picks(tmp_path):
    def picks(c: float) -> set[float]:
        sampler = puct_sampler(tmp_path, puct_c=c, puct_keep_children=4, max_depth=2)
        root = next(sampler)
        sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 4.9, 4.8, 4.7)])
        seen = set()
        for _ in range(12):
            task = next(sampler)
            seen.add(task.data.info["node"]["score"])
            sampler.observe([valued(task, tmp_path, value=6.0)])  # leaves at the cap: every node's Q becomes 6
        return seen

    assert picks(0.0) == {5.0}  # greedy: the first node to show a 6 is expanded for ever
    # The bonus is in units of the archive's value range (0.3 here, the leaves' 6 is outside it), so it takes a
    # large c to beat a gap of 1.1; it shrinks with a node's visits, so the under-visited nodes get their turn.
    assert len(picks(20.0)) >= 3


def test_puct_blocks_the_lineage_in_flight_and_starts_a_world_when_nothing_is_free(tmp_path):
    sampler = puct_sampler(tmp_path)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    a, b = next(sampler), next(sampler)
    assert {a.data.info["node"]["score"], b.data.info["node"]["score"]} == {5.0, 3.0}  # the same node is not sent twice
    assert next(sampler).data.info["node"]["depth"] == 0  # both in flight: a new world
    sampler.observe([valued(a, tmp_path, value=7.0)])
    child = next(sampler)  # a's branch is free; a itself is free again too
    assert child.data.info["node"]["parent"] == a.data.info["node"]["id"]
    assert next(sampler).data.info["node"]["depth"] == 0  # a is an ancestor of the node in flight, b is in flight


def test_puct_fresh_root_share(tmp_path):
    sampler = puct_sampler(tmp_path, fresh_root_share=0.5, puct_keep_children=4)
    depths = []
    for _ in range(40):
        task = next(sampler)
        depths.append(task.data.info["node"]["depth"])
        sampler.observe([valued(task, tmp_path, value=float(len(depths)))])
    assert 18 <= sum(d == 0 for d in depths) <= 22 and sampler.metrics()["fresh_root_share"] == pytest.approx(0.5, abs=0.05)


def test_puct_archive_size_evicts_the_lowest_values_and_their_states(tmp_path):
    sampler = puct_sampler(tmp_path, archive_size=3, puct_keep_children=4)
    root = next(sampler)
    group = [valued(root, tmp_path, value=v) for v in (1.0, 2.0, 3.0, 4.0)]
    sampler.observe(group)
    assert sorted(n["score"] for n in sampler.archive.values()) == [2.0, 3.0, 4.0]
    assert not os.path.exists(state_of(group[0])) and sampler.archive_evicted == 1
    assert len(os.listdir(tmp_path)) == 3


def test_puct_depth_cap_and_checkpoint(tmp_path):
    sampler = puct_sampler(tmp_path, max_depth=2)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=1.0)])
    first = next(sampler)
    sampler.observe([valued(first, tmp_path, value=2.0)])  # depth 2 = the cap: a leaf, not archived
    assert len(sampler.archive) == 1
    pending = next(sampler)  # in flight at the checkpoint
    assert pending.data.info["node"]["depth"] == 1
    state = sampler.state_dict()
    resumed = puct_sampler(tmp_path, max_depth=2)
    resumed.load_state_dict(state)
    assert set(resumed.archive) == set(sampler.archive) and resumed.puct_expansions == 1 and not resumed.puct_inflight
    assert next(resumed).data.info["node"]["id"] == pending.data.info["node"]["id"]  # free again after a resume


def test_beam_is_unchanged_by_the_value_key(tmp_path):
    sampler = TreeSampler(TreeSamplerConfig(keep=1, max_depth=3, state_dir=str(tmp_path), value_key="search_value"), [make_root(0)])
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=9.0, reward=0.1), valued(root, tmp_path, value=1.0, reward=0.8)])
    assert sampler.frontier[0]["score"] == 0.8 and not sampler.archive


def world_sampler(tmp_path, **kw) -> TreeSampler:
    config = TreeSamplerConfig(selection="puct", state_dir=str(tmp_path), value_key="search_value",
                               **{"fresh_root_share": 0.5, "max_depth": 50, "max_roots": 3, **kw})
    return TreeSampler(config, [make_root(i) for i in range(200)])


def run_worlds(sampler: TreeSampler, tmp_path, steps: int, value) -> list[vf.Task]:
    """One expansion at a time; `value(task)` gives the two branch values."""
    issued = []
    for _ in range(steps):
        task = next(sampler)
        issued.append(task)
        sampler.observe([valued(task, tmp_path, value=v) for v in value(task)])
    return issued


def test_puct_world_scope_spreads_expansions_over_worlds_whatever_their_value(tmp_path):
    sampler = world_sampler(tmp_path, world_patience=1000)
    # world 0 is worth 100x the others and every step adds value: the archive-wide rule would only pick it
    def value(task):
        node = task.data.info["node"]
        gain = 100.0 if node["root"].startswith("0-") or node["root"] == sampler_first[0] else 1.0
        return (gain * (node["depth"] + 1), gain * (node["depth"] + 1) - 0.5)
    sampler_first = [None]
    first = next(sampler)
    sampler_first[0] = first.data.info["node"]["root"]
    sampler.observe([valued(first, tmp_path, value=v) for v in (100.0, 99.5)])
    issued = run_worlds(sampler, tmp_path, 60, value)
    assert len(sampler.worlds) == 3
    counts = [w["n"] for w in sampler.worlds.values()]
    assert max(counts) - min(counts) <= 1  # level, not by value
    picked = [t.data.info["node"]["root"] for t in issued if t.data.info["node"]["depth"] > 0]
    assert len(set(picked)) == 3


def test_puct_world_scope_one_expansion_in_flight_per_world(tmp_path):
    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=2)
    roots = [next(sampler), next(sampler)]  # an empty archive starts worlds
    for task in roots:
        sampler.observe([valued(task, tmp_path, value=v) for v in (2.0, 1.0)])
    a, b = next(sampler), next(sampler)
    assert a.data.info["node"]["depth"] == 1 and b.data.info["node"]["depth"] == 1
    assert a.data.info["node"]["root"] != b.data.info["node"]["root"]
    assert next(sampler).data.info["node"]["depth"] == 0  # both worlds busy: a new world is played instead


def test_puct_world_scope_retires_a_stalled_world_and_admits_a_new_one(tmp_path):
    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=3)
    root = next(sampler)
    first = root.data.info["node"]["root"]
    group = [valued(root, tmp_path, value=v) for v in (5.0, 4.0)]
    sampler.observe(group)
    kept = [state_of(e) for e in group]
    for _ in range(3):  # no expansion beats 5.0
        task = next(sampler)
        assert task.data.info["node"]["root"] == first
        sampler.observe([valued(task, tmp_path, value=v) for v in (1.0, 0.5)])
    assert first not in sampler.worlds and sampler.worlds_retired == 1 and not sampler.archive
    assert not any(os.path.exists(path) for path in kept)
    task = next(sampler)
    assert task.data.info["node"]["depth"] == 0
    sampler.observe([valued(task, tmp_path, value=v) for v in (2.0, 1.0)])
    assert list(sampler.worlds) == [task.data.info["node"]["root"]]
    # depth_key: an expansion that gets further down than its world has is progress, whatever its value
    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=3, depth_key="depth_progress")
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=5.0)])
    for depth in (1.0, 1.25, 1.5, 1.75):
        episode = valued(next(sampler), tmp_path, value=1.0)
        episode.traces[0].info["crafter"]["depth_progress"] = depth
        sampler.observe([episode])
    assert sampler.worlds_retired == 0 and len(sampler.worlds) == 1


def test_puct_world_scope_full_archive_plays_new_worlds_without_keeping_them(tmp_path):
    sampler = world_sampler(tmp_path, fresh_root_share=1.0, max_roots=1)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 4.0)])
    extra = next(sampler)
    group = [valued(extra, tmp_path, value=v) for v in (9.0, 8.0)]
    sampler.observe(group)
    assert len(sampler.worlds) == 1 and len(sampler.archive) == 2
    assert not any(os.path.exists(state_of(e)) for e in group)


def test_puct_world_scope_checkpoint_round_trip(tmp_path):
    sampler = world_sampler(tmp_path)
    run_worlds(sampler, tmp_path, 12, lambda task: (task.data.info["node"]["depth"] + 1.0, 0.5))
    restored = world_sampler(tmp_path)
    restored.load_state_dict(sampler.state_dict())
    assert restored.worlds == sampler.worlds and set(restored.archive) == set(sampler.archive)


def test_puct_counts_picks_that_go_back_above_the_deepest_node(tmp_path):
    sampler = puct_sampler(tmp_path, puct_c=0.0)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    best = next(sampler)  # depth 1, the deepest: not a step back
    assert (sampler.puct_picks, sampler.backtracks) == (1, 0)
    sampler.observe([valued(best, tmp_path, value=v) for v in (1.0, 0.5)])  # lost everything
    again = next(sampler)  # a depth-1 node although depth 2 exists
    assert again.data.info["node"]["depth"] == 1
    assert (sampler.puct_picks, sampler.backtracks, sampler.backtrack_layers) == (2, 1, 1)
    metrics = sampler.metrics()
    assert metrics["backtrack_share"] == 0.5 and metrics["backtrack_mean_layers"] == 1.0
    restored = puct_sampler(tmp_path, puct_c=0.0)
    restored.load_state_dict(sampler.state_dict())
    assert (restored.puct_picks, restored.backtracks, restored.backtrack_layers) == (2, 1, 1)


def test_fresh_root_share_changed_at_a_resume_applies_from_there(tmp_path):
    first = world_sampler(tmp_path, fresh_root_share=0.5, max_roots=4, world_patience=1000)
    run_worlds(first, tmp_path, 40, lambda task: (task.data.info["node"]["depth"] + 1.0, 0.5))
    assert 0.4 <= first.fresh_issued / first.expansions <= 0.6
    resumed = world_sampler(tmp_path, fresh_root_share=0.25, max_roots=4, world_patience=1000, world_inflight=2)
    resumed.load_state_dict(first.state_dict())
    fresh0, expansions0 = resumed.fresh_issued, resumed.expansions
    issued = run_worlds(resumed, tmp_path, 40, lambda task: (task.data.info["node"]["depth"] + 1.0, 0.5))
    fresh = sum(task.data.info["node"]["depth"] == 0 for task in issued)
    assert (resumed.fresh_issued - fresh0, resumed.expansions - expansions0) == (fresh, 40)
    assert 8 <= fresh <= 12  # a quarter of what follows the resume, not zero until the whole run averages a quarter


def test_puct_retries_come_back_to_the_node_whose_branches_all_ended_below_it(tmp_path):
    sampler = puct_sampler(tmp_path, puct_c=0.0, puct_retries=2)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    picks = []
    for _ in range(3):  # the first expansion and two retries: every branch dies each time
        task = next(sampler)
        picks.append(task.data.info["node"]["score"])
        sampler.observe([valued(task, tmp_path, value=v) for v in (1.0, 0.5)])
    assert picks == [5.0, 5.0, 5.0]
    best = next(n for n in sampler.archive.values() if n["score"] == 5.0)
    assert best["lost"] == 3 and best["n"] == 3 and best["m"] == 1.0
    # the third lost expansion is one too many: all three count, Q is the best branch and the 3.0 node is next
    assert next(sampler).data.info["node"]["score"] == 3.0
    metrics = sampler.metrics()
    assert metrics["lost_expansions"] == 3 and metrics["retry_picks"] == 2


def test_puct_retries_stop_at_the_first_branch_that_holds_the_value(tmp_path):
    sampler = puct_sampler(tmp_path, puct_c=0.0, puct_retries=3)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    first = next(sampler)
    sampler.observe([valued(first, tmp_path, value=v) for v in (1.0, 0.5)])  # lost
    again = next(sampler)
    assert again.data.info["node"]["id"] == first.data.info["node"]["id"]
    sampler.observe([valued(again, tmp_path, value=v) for v in (7.0, 0.5)])  # a branch got through
    node = sampler.archive[first.data.info["node"]["id"]]
    assert node["lost"] == 1 and node["m"] == 7.0
    assert next(sampler).data.info["node"]["score"] == 7.0  # the search goes on from the branch that lived
    # without the setting the node is not picked again after its first lost expansion
    sampler = puct_sampler(tmp_path, puct_c=0.0)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    task = next(sampler)
    sampler.observe([valued(task, tmp_path, value=v) for v in (1.0, 0.5)])
    assert next(sampler).data.info["node"]["score"] == 3.0 and sampler.metrics()["retry_picks"] == 0


def test_puct_retries_survive_a_checkpoint(tmp_path):
    sampler = puct_sampler(tmp_path, puct_c=0.0, puct_retries=2)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    task = next(sampler)
    sampler.observe([valued(task, tmp_path, value=v) for v in (1.0, 0.5)])
    resumed = puct_sampler(tmp_path, puct_c=0.0, puct_retries=2)
    resumed.load_state_dict(sampler.state_dict())
    assert resumed.lost_expansions == 1
    assert next(resumed).data.info["node"]["score"] == 5.0 and resumed.retry_picks == 1
    # a checkpoint written before the setting has no "lost" on its nodes and no counters: it loads as before
    state = sampler.state_dict()
    state["puct"].pop("retries")
    for node in state["puct"]["archive"]:
        node.pop("lost", None)
    old = puct_sampler(tmp_path, puct_c=0.0, puct_retries=2)
    old.load_state_dict(state)
    assert next(old).data.info["node"]["score"] == 3.0


def test_puct_keep_key_gives_one_place_to_the_branch_furthest_down(tmp_path):
    def floored(task, value, floor):
        episode = valued(task, tmp_path, value=value)
        episode.traces[0].info["crafter"]["floor"] = floor
        return episode

    sampler = puct_sampler(tmp_path, puct_keep_key="floor")
    root = next(sampler)
    # the two best by value came back up (or died and respawned); the 2.0 branch is still on floor 2
    group = [floored(root, v, f) for v, f in ((9.0, 0), (8.0, 0), (2.0, 2), (1.0, 2), (7.0, 1))]
    sampler.observe(group)
    assert sorted(n["score"] for n in sampler.archive.values()) == [2.0, 9.0]
    assert [os.path.exists(state_of(e)) for e in group] == [True, False, True, False, False]
    assert sampler.metrics()["kept_by_key"] == 1
    # a branch kept by value is already as far down as any: nothing changes
    task = next(sampler)
    group = [floored(task, v, f) for v, f in ((9.5, 2), (9.4, 0), (3.0, 2))]
    sampler.observe(group)
    assert [os.path.exists(state_of(e)) for e in group] == [True, True, False] and sampler.kept_by_key == 1
    # without the setting: by value only
    plain = puct_sampler(tmp_path)
    root = next(plain)
    plain.observe([floored(root, v, f) for v, f in ((9.0, 0), (8.0, 0), (2.0, 2))])
    assert sorted(n["score"] for n in plain.archive.values()) == [8.0, 9.0]


def test_puct_retries_in_a_world_with_the_exploration_bonus(tmp_path):
    def picks(retries: int) -> list[str]:
        sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=100, puct_retries=retries)
        root = next(sampler)
        sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 4.0)])
        out = []
        for _ in range(4):  # every expansion loses 3 points, as a death does
            task = next(sampler)
            node = task.data.info["node"]
            out.append(node["id"])
            sampler.observe([valued(task, tmp_path, value=node["score"] - 3.0 - i) for i in range(2)])
        return out

    with_retries, without = picks(2), picks(0)
    assert with_retries[0] == with_retries[1] == with_retries[2] != with_retries[3]  # the frontier node three times, then on
    assert without[0] != without[1]  # before: the search leaves the node after its first lost expansion


def test_puct_q_floor_keeps_a_node_at_its_own_value_and_still_counts_the_visit(tmp_path):
    sampler = puct_sampler(tmp_path, puct_c=0.0, puct_q_floor=True)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    first = next(sampler)
    sampler.observe([valued(first, tmp_path, value=v) for v in (1.0, 0.5)])  # every branch died
    node = sampler.archive[first.data.info["node"]["id"]]
    assert node["n"] == 1 and node["m"] == 1.0  # the visit counts (unlike puct_retries): only Q is held up
    scores = {n["score"]: s for s, n in sampler._puct_scores()}
    assert scores[5.0] == 5.0 and scores[3.0] == 3.0  # without the floor the 5.0 node would score 1.0
    assert next(sampler).data.info["node"]["id"] == node["id"]  # greedy (c = 0): the game before the deaths again
    # with a bonus the visit halves the node's bonus, so a near sibling gets its turn before the node is picked again
    sampler = puct_sampler(tmp_path, puct_c=5.0, puct_q_floor=True)
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 4.8)])
    first = next(sampler)
    sampler.observe([valued(first, tmp_path, value=v) for v in (1.0, 0.5)])
    assert next(sampler).data.info["node"]["score"] == 4.8


def floored(task: vf.Task, tmp_path, value: float, floor: int, attempt: dict | None = None) -> vf.Episode:
    episode = valued(task, tmp_path, value=value)
    episode.traces[0].info["crafter"]["floor"] = floor
    if attempt:
        episode.traces[0].info["crafter"]["attempt"] = attempt
    return episode


def test_frontier_share_picks_the_deepest_saved_game_until_its_cap(tmp_path):
    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=100, level_key="floor",
                            frontier_share=1.0, frontier_cap=2, frontier_width=1)
    root = next(sampler)
    sampler.observe([floored(root, tmp_path, 5.0, 0), floored(root, tmp_path, 3.0, 1)])
    picks = []
    for _ in range(3):  # every branch dies and is back on floor 0, worth less than the game it started from
        task = next(sampler)
        node = task.data.info["node"]
        picks.append((node["score"], node["level"]))
        sampler.observe([floored(task, tmp_path, node["score"] - 2.0 - i, 0) for i in range(2)])
    # the floor-1 game twice although the floor-0 game is worth more, then its cap gives way to the level above
    assert picks == [(3.0, 1.0), (3.0, 1.0), (5.0, 0.0)]
    metrics = sampler.metrics()
    assert metrics["frontier_picks"] == 3 and metrics["frontier_pick_share"] == 1.0
    assert (metrics["start_level0_segments"], metrics["start_level1_segments"]) == (4, 4)  # the root's two and the 5.0 game's two
    assert (metrics["start_level0_deeper"], metrics["start_level1_held"], metrics["start_level0_held"]) == (1, 0, 4)
    assert metrics["deep_start_share"] == 0.5 and metrics["archive_level1"] == 1
    # twice the patience per level: the floor-1 game gets 4 expansions
    doubled = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=100, level_key="floor",
                            frontier_share=1.0, frontier_cap=2, frontier_width=1, level_patience_factor=2.0)
    root = next(doubled)
    doubled.observe([floored(root, tmp_path, 5.0, 0), floored(root, tmp_path, 3.0, 1)])
    levels = []
    for _ in range(5):
        task = next(doubled)
        levels.append(task.data.info["node"]["level"])
        doubled.observe([floored(task, tmp_path, 0.5, 0)])
    assert levels == [1.0, 1.0, 1.0, 1.0, 0.0]


def test_frontier_picks_take_turns_over_the_worlds_and_share_the_picks_with_puct(tmp_path):
    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=2, world_patience=100, level_key="floor",
                            frontier_share=0.5, puct_c=0.0)
    roots = [next(sampler), next(sampler)]  # nothing to pick yet: two new worlds
    for root, floor in zip(roots, (2, 0)):
        sampler.observe([floored(root, tmp_path, 9.0, 0), floored(root, tmp_path, 1.0, floor)])
    worlds, frontier = [], []
    for _ in range(8):
        before = sampler.frontier_picks
        task = next(sampler)
        node = task.data.info["node"]
        if sampler.frontier_picks > before:
            worlds.append(node["root"])
            frontier.append(node["level"])
        sampler.observe([floored(task, tmp_path, 0.5, 0)])
    assert len(worlds) == 4 and worlds[0] != worlds[1] and worlds[:2] == worlds[2:]  # half the picks, a world at a time
    assert sorted(frontier[:2]) == [0.0, 2.0]  # each world's own deepest game, not the deepest game of all worlds
    # the state survives a checkpoint
    resumed = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=2, world_patience=100, level_key="floor", frontier_share=0.5)
    resumed.load_state_dict(sampler.state_dict())
    assert resumed.frontier_picks == 4 and resumed.by_level == sampler.by_level
    assert {w["f"] for w in resumed.worlds.values()} == {2}


def test_level_patience_factor_keeps_a_deep_world_longer(tmp_path):
    def stale_expansions_survived(factor: float) -> int:
        sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=2, level_key="floor",
                                level_patience_factor=factor)
        root = next(sampler)
        sampler.observe([floored(root, tmp_path, 5.0, 2), floored(root, tmp_path, 4.0, 0)])
        for done in range(1, 20):
            task = next(sampler)
            sampler.observe([floored(task, tmp_path, 0.5, 0)])
            if sampler.worlds_retired:
                return done
        return 20

    assert stale_expansions_survived(1.0) == 2
    assert stale_expansions_survived(2.0) == 8  # the world holds a game on level 2: 2 * 2 ** 2


def test_attempts_of_a_saved_game_are_shown_to_its_next_expansion(tmp_path):
    died = {"outcome": "died on floor 2", "line": "died on floor 2 after 12 turns at F2 (3,4)"}
    sampler = puct_sampler(tmp_path, puct_c=0.0, puct_q_floor=True, attempt_key="attempt")
    root = next(sampler)
    sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 3.0)])
    first = next(sampler)
    assert "EARLIER TRIES" not in first.data.system_prompt
    sampler.observe([floored(first, tmp_path, 1.0, 0, died), floored(first, tmp_path, 0.5, 0, {"outcome": "stayed on floor 2", "line": "alive after 80 turns"})])
    again = next(sampler)
    assert again.data.info["node"]["id"] == first.data.info["node"]["id"]
    prompt = again.data.system_prompt
    assert prompt.index("notes 0.0") < prompt.index("EARLIER TRIES")
    assert "2 tries so far: 1 died on floor 2; 1 stayed on floor 2." in prompt
    assert "- died on floor 2 after 12 turns at F2 (3,4)" in prompt and "- alive after 80 turns" in prompt
    assert sampler.metrics()["attempt_prompts"] == 1
    # the lines of the last three expansions stay, older ones are counts; a small budget shows counts only
    node = sampler.archive[first.data.info["node"]["id"]]
    for _ in range(4):
        sampler._keep_attempts(node["id"], [died] * 2)
    assert len(node["attempts"]) == 3 and node["attempt_tally"] == {"died on floor 2": 3, "stayed on floor 2": 1}
    text = sampler._attempts_text(node, "HEADER")
    assert "10 tries so far: 9 died on floor 2; 1 stayed on floor 2." in text and text.count("\n- ") == 6
    tight = puct_sampler(tmp_path, attempt_key="attempt", attempts_max_chars=200)
    assert tight._attempts_text(node, "HEADER").count("\n- ") < 6
    # a resumed run still has them
    resumed = puct_sampler(tmp_path, puct_c=0.0, puct_q_floor=True, attempt_key="attempt")
    resumed.load_state_dict(sampler.state_dict())
    assert "10 tries so far" in resumed._attempts_text(resumed.archive[node["id"]], "HEADER")


def test_frontier_share_needs_worlds_and_a_level_key():
    with pytest.raises(ValidationError):
        TreeSamplerConfig(selection="puct", frontier_share=0.5)
    with pytest.raises(ValidationError):
        TreeSamplerConfig(selection="puct", puct_scope="archive", level_key="floor", frontier_share=0.5)


def test_fill_worlds_starts_a_world_only_when_a_place_is_free(tmp_path):
    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=2, world_patience=2, fill_worlds=True)
    roots = [next(sampler), next(sampler)]
    assert next(sampler) is None  # both places have a world on its way: wait, do not start a third
    for root in roots:
        sampler.observe([valued(root, tmp_path, value=v) for v in (5.0, 4.0)])
    seen = []
    for _ in range(12):  # nothing improves: a world leaves after 2 expansions without a new best
        task = next(sampler)
        node = task.data.info["node"]
        seen.append(node["depth"])
        sampler.observe([valued(task, tmp_path, value=0.5 if node["depth"] else 5.0)])
    assert sampler.worlds_retired >= 2 and len(sampler.worlds) <= 2
    assert seen.count(0) == sampler.worlds_retired  # one new world per place that came free, none thrown away
    assert sampler.roots_started == 2 + sampler.worlds_retired
    with pytest.raises(ValidationError):
        TreeSamplerConfig(selection="puct", fill_worlds=True)  # needs max_roots


def test_death_key_keeps_the_game_before_a_death_and_tries_it_again(tmp_path):
    def played(task, value, floor, deaths):
        episode = floored(task, tmp_path, value, floor)
        episode.traces[0].info["crafter"]["deaths"] = [{"turn": 5}] * deaths
        return episode

    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=3, level_key="floor",
                            death_key="deaths", drop_died=True, frontier_share=1.0, fill_worlds=True)
    dead_root = next(sampler)
    sampler.observe([played(dead_root, 9.0, 0, 1), played(dead_root, 8.0, 0, 2)])
    assert not sampler.worlds and not sampler.archive  # every first branch died: the world is not kept, its place is free
    root = next(sampler)
    assert root.data.info["node"]["depth"] == 0
    sampler.observe([played(root, 5.0, 1, 0), played(root, 9.0, 0, 1)])  # the 9.0 branch unlocked more, then died
    assert [n["score"] for n in sampler.archive.values()] == [5.0] and sampler.worlds[root.data.info["node"]["root"]]["best"] == 5.0
    first = next(sampler)
    group = [played(first, 7.0, 0, 1), played(first, 6.5, 0, 1)]  # both died below: worth more on paper, not kept
    sampler.observe(group)
    assert len(sampler.archive) == 1 and not any(os.path.exists(state_of(e)) for e in group)
    assert sampler.worlds[first.data.info["node"]["root"]]["stale"] == 1  # a death is no progress
    assert next(sampler).data.info["node"]["id"] == first.data.info["node"]["id"]  # the game before the deaths again
    assert sampler.metrics()["died_branches"] == 5


def test_lesson_of_an_expansion_is_read_by_the_next_one_from_the_same_saved_game(tmp_path):
    def taught(task, value, lesson):
        episode = valued(task, tmp_path, value=value)
        if lesson:
            episode.traces[0].info["crafter"]["lesson"] = lesson
        return episode

    sampler = puct_sampler(tmp_path, puct_c=0.0, puct_q_floor=True, lesson_key="lesson")
    root = next(sampler)
    sampler.observe([taught(root, v, "a lesson about a new world") for v in (5.0, 3.0)])  # a root is no saved game: not kept
    first = next(sampler)
    assert "LESSON FROM THE EARLIER TRIES" not in first.data.system_prompt and sampler.lessons_kept == 0
    sampler.observe([taught(first, 1.0, "DO THIS: 1. drink first"), taught(first, 0.5, "DO THIS: 1. drink first")])
    again = next(sampler)
    assert again.data.info["node"]["id"] == first.data.info["node"]["id"]
    prompt = again.data.system_prompt
    assert prompt.index("notes 0.0") < prompt.index("LESSON FROM THE EARLIER TRIES") < prompt.index("DO THIS: 1. drink first")
    assert again.data.info["node"]["lesson"] == "DO THIS: 1. drink first"
    sampler.observe([taught(again, 0.8, "DO THIS: 1. drink, then fight"), taught(again, 0.2, None)])
    third = next(sampler)
    assert "drink, then fight" in third.data.system_prompt and "1. drink first" not in third.data.system_prompt
    metrics = sampler.metrics()
    assert (metrics["lessons_kept"], metrics["lesson_prompts"]) == (2, 2)
    resumed = puct_sampler(tmp_path, puct_c=0.0, puct_q_floor=True, lesson_key="lesson")
    resumed.load_state_dict(sampler.state_dict())
    assert resumed.archive[first.data.info["node"]["id"]]["lesson"] == "DO THIS: 1. drink, then fight" and resumed.lessons_kept == 2


def test_draw_level_factor_prefers_the_deepest_level_and_fades_with_tries(tmp_path):
    def played(task, value, floor, deaths=0):
        episode = floored(task, tmp_path, value, floor)
        episode.traces[0].info["crafter"]["deaths"] = [{"turn": 5}] * deaths
        return episode

    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=1000, level_key="floor", death_key="deaths",
                            draw_level_factor=10.0, puct_keep_children=4, fill_worlds=True)
    root = next(sampler)
    # two games on floor 2, one on floor 1, and one that died down there: back on floor 0 with the most points
    sampler.observe([played(root, 30.0, 2), played(root, 28.0, 2), played(root, 25.0, 1), played(root, 40.0, 0, deaths=1)])
    nodes = sorted(sampler.archive.values(), key=lambda n: -n["score"])
    dead, best, second, upper = nodes
    assert dead["died"] and [sampler._level(n) for n in (best, second, upper, dead)] == [2.0, 2.0, 1.0, 0.0]
    assert sampler._draw_weights([best, second, upper, dead]) == pytest.approx([1.0, 0.5, 0.1, 0.01])
    picks = [next(sampler).data.info["node"]["id"] for _ in range(1)]  # in flight: only one at a time in this world
    assert picks[0] in {n["id"] for n in nodes}
    # the picked game is busy, the draw goes on among the others; every expansion ends badly
    counts = {n["id"]: 0 for n in nodes}
    task = sampler._task_for(sampler.archive[picks[0]])
    for _ in range(300):
        counts[task.data.info["node"]["id"]] += 1
        sampler.observe([played(task, 1.0, 0, deaths=1)])
        for extra in [n for n in sampler.archive.values() if n["id"] not in counts]:
            del sampler.archive[extra["id"]]  # keep the four games of the example
        task = next(sampler)
    assert counts[best["id"]] > counts[second["id"]] > counts[upper["id"]] > counts[dead["id"]] > 0
    assert (counts[best["id"]] + counts[second["id"]]) / 300 > 0.7  # the deepest level keeps most of the picks ...
    assert sampler._draw_weights([best, second, upper, dead])[0] < 0.2  # ... while each of its games fades as it is tried
    # a dead game ranks after a living one of its level, whatever its points
    alive = {"id": "a", "score": 5.0, "level": 0.0}
    assert sampler._draw_weights([dead, alive]) == pytest.approx([0.5 / (1 + dead.get("x", 0)) ** 0.5, 1.0])
    with pytest.raises(ValidationError):
        TreeSamplerConfig(selection="puct", draw_level_factor=10.0)  # needs a level_key


def gained(task: vf.Task, tmp_path, value: float, *, floor: int = 0, depth: float | None = None,
           achievements: tuple[str, ...] = ("collect_wood",)) -> vf.Episode:
    episode = floored(task, tmp_path, value, floor)
    info = episode.traces[0].info["crafter"]
    info["achievements"] = list(achievements)
    if depth is not None:
        info["depth_progress"] = depth
    return episode


def test_world_hope_depth_ignores_value_gains_and_retires_the_world(tmp_path):
    def retired_after(hope: str) -> int:
        sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=3, level_key="floor",
                                depth_key="depth_progress", world_hope=hope)
        root = next(sampler)
        sampler.observe([gained(root, tmp_path, 1.0, depth=0.0)])
        for done in range(1, 20):
            task = next(sampler)  # every expansion raises the value, never the depth
            sampler.observe([gained(task, tmp_path, 1.0 + done, depth=0.0)])
            if sampler.worlds_retired:
                return done
        return 20

    assert retired_after("value") == 20
    assert retired_after("depth") == 3


def test_world_hope_depth_counts_floors_kills_and_tech_tiers(tmp_path):
    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=2, level_key="floor",
                            depth_key="depth_progress", world_hope="depth")
    root = next(sampler)
    sampler.observe([gained(root, tmp_path, 1.0, depth=0.0)])
    steps = [  # each is progress; two stale expansions in a row would retire the world
        dict(depth=0.0, achievements=("collect_wood", "place_table")),           # a new tech tier
        dict(depth=0.0, achievements=("collect_wood", "place_table")),           # stale 1
        dict(depth=1.0, floor=1, achievements=("collect_wood", "place_table")),  # a new floor
        dict(depth=1.0, floor=1, achievements=("collect_wood", "place_table")),  # stale 1
        dict(depth=1.0 + 1 / 9, floor=0, achievements=("collect_wood", "place_table")),  # a kill toward the ladder, after a death
        dict(depth=1.0 + 1 / 9, floor=0, achievements=("collect_wood", "place_table", "eat_cow")),  # a side achievement: stale 1
    ]
    for step in steps:
        task = next(sampler)
        sampler.observe([gained(task, tmp_path, 1.0, **step)])
    assert sampler.worlds_retired == 0
    task = next(sampler)
    sampler.observe([gained(task, tmp_path, 9.0, depth=1.0 + 1 / 9)])  # a higher value: still stale 2
    assert sampler.worlds_retired == 1
    assert sampler.metrics()["world_progress"] == 3


def test_world_patience_levels_set_the_patience_by_floor(tmp_path):
    def stale_expansions_survived(floor: int) -> int:
        sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=100, level_key="floor",
                                world_patience_levels=[2, 5], world_hope="depth")
        root = next(sampler)
        sampler.observe([floored(root, tmp_path, 5.0, floor)])
        for done in range(1, 20):
            task = next(sampler)
            sampler.observe([floored(task, tmp_path, 0.5, 0)])
            if sampler.worlds_retired:
                return done
        return 20

    assert stale_expansions_survived(0) == 2
    assert stale_expansions_survived(1) == 5
    assert stale_expansions_survived(3) == 5  # the last entry for every floor below


def test_world_hope_depth_survives_a_checkpoint(tmp_path):
    sampler = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=3, level_key="floor",
                            depth_key="depth_progress", world_hope="depth")
    root = next(sampler)
    sampler.observe([gained(root, tmp_path, 1.0, depth=0.0, achievements=("collect_wood", "place_table"))])
    task = next(sampler)
    sampler.observe([gained(task, tmp_path, 2.0, depth=0.0, achievements=("collect_wood", "place_table"))])
    state = sampler.state_dict()
    resumed = world_sampler(tmp_path, fresh_root_share=0.0, max_roots=1, world_patience=3, level_key="floor",
                            depth_key="depth_progress", world_hope="depth")
    resumed.load_state_dict(state)
    world = next(iter(resumed.worlds.values()))
    assert world["tier"] == 1 and world["stale"] == 1


def test_world_patience_levels_validation():
    with pytest.raises(ValidationError):
        TreeSamplerConfig(world_patience_levels=[])
    with pytest.raises(ValidationError):
        TreeSamplerConfig(world_patience_levels=[0])
    with pytest.raises(ValidationError):
        TreeSamplerConfig(world_patience_levels=[8, 16])  # no level_key


def cull_sampler(tmp_path, **kw) -> TreeSampler:
    return world_sampler(tmp_path, **{"fresh_root_share": 0.0, "max_roots": 3, "world_patience": 1000, "level_key": "floor",
                                      "fill_worlds": True, "world_cull_every": 5, "world_cull_min_expansions": 2, **kw})


def grow_worlds(sampler: TreeSampler, tmp_path, floors: dict[int, int], rounds: int) -> dict[str, int]:
    """Start the worlds, then give each `rounds` expansions; world i (by start order) stays on floors[i]."""
    order: dict[str, int] = {}
    for _ in range(3):
        task = next(sampler)
        root = task.data.info["node"]["root"]
        order[root] = len(order)
        sampler.observe([floored(task, tmp_path, 1.0, floors[order[root]])])
    for r in range(rounds * 3):
        task = next(sampler)
        root = task.data.info["node"]["root"]
        sampler.observe([floored(task, tmp_path, 2.0 + r, floors[order[root]])])
    return order


def test_world_cull_drops_the_shallowest_world_every_n_steps(tmp_path):
    sampler = cull_sampler(tmp_path)
    order = grow_worlds(sampler, tmp_path, {0: 1, 1: 0, 2: 2}, rounds=2)
    shallow = next(r for r, i in order.items() if i == 1)
    sampler.set_step(4)
    assert sampler.worlds_culled == 0  # not yet every 5 steps
    sampler.set_step(5)
    assert sampler.worlds_culled == 1 and shallow not in sampler.worlds and len(sampler.worlds) == 2
    assert not any(n["root"] == shallow for n in sampler.archive.values())
    assert next(sampler).data.info["node"]["depth"] == 0  # its place goes to a new world
    sampler.set_step(6)
    assert sampler.worlds_culled == 1  # the next cull is at step 10
    assert sampler.metrics()["worlds_culled"] == 1


def test_world_cull_waits_for_the_grace_period_and_skips_worlds_in_flight(tmp_path):
    sampler = cull_sampler(tmp_path, world_cull_min_expansions=3)
    grow_worlds(sampler, tmp_path, {0: 0, 1: 0, 2: 0}, rounds=2)
    sampler.set_step(5)
    assert sampler.worlds_culled == 0  # nobody has 3 expansions of its own yet: no cull, retried at the next step
    for _ in range(3):
        task = next(sampler)
        sampler.observe([floored(task, tmp_path, 50.0, 0)])
    busy = next(sampler)  # in flight: its world cannot be dropped
    sampler.set_step(6)
    assert sampler.worlds_culled == 1 and busy.data.info["node"]["root"] in sampler.worlds


def test_world_cull_survives_a_checkpoint(tmp_path):
    sampler = cull_sampler(tmp_path)
    grow_worlds(sampler, tmp_path, {0: 1, 1: 0, 2: 2}, rounds=2)
    sampler.set_step(5)
    state = sampler.state_dict()
    resumed = cull_sampler(tmp_path)
    resumed.load_state_dict(state)
    assert (resumed.worlds_culled, resumed.last_cull_step) == (1, 5)
    assert all("e" in w for w in resumed.worlds.values())
    resumed.set_step(7)
    assert resumed.worlds_culled == 1


def test_protect_deepest_worlds_exempts_top_k_from_patience_and_cull(tmp_path):
    sampler = world_sampler(
        tmp_path, fresh_root_share=0.0, max_roots=3, world_patience=2, level_key="floor",
        fill_worlds=True, protect_deepest_worlds=1, world_cull_every=5, world_cull_min_expansions=1,
    )
    order = grow_worlds(sampler, tmp_path, {0: 0, 1: 1, 2: 2}, rounds=1)
    f0 = next(r for r, i in order.items() if i == 0)
    f1 = next(r for r, i in order.items() if i == 1)
    f2 = next(r for r, i in order.items() if i == 2)
    # Stall all three worlds past patience=2 (with lower scores so no progress)
    for _ in range(9):
        task = next(sampler)
        r = task.data.info["node"]["root"]
        fl = 2 if r == f2 else 1 if r == f1 else 0
        sampler.observe([floored(task, tmp_path, 0.5, fl)])
    # Deepest world (f2) MUST survive even though its stale count exceeded patience, while f0 retired
    assert f2 in sampler.worlds and f0 not in sampler.worlds
    # Cull also skips f2 when it is protected
    sampler.set_step(5)
    assert f2 in sampler.worlds
