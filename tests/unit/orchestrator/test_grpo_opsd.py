"""Unit tests for node-scoped hybrid GRPO + OPSD on GRPOAlgorithm (`opsd_nodes_key`)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage, UserMessage

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.configs.trainer import IPOLossConfig
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.routing import stamp_loss_routing
from prime_rl.orchestrator.trajectories import trace_to_samples
from prime_rl.trainer.rl.loss import compute_loss, setup_rl_loss_fn


class _StubRenderer:
    def render_ids(self, messages, *, add_generation_prompt: bool = False) -> list[int]:
        # Fixed 3-token hint block for deterministic alignment checks
        return [901, 902, 903]


class _StubClients:
    model_name = "stub-4b"

    def __init__(self, *, fail: bool = False) -> None:
        self.scored_inputs: list[list[int]] = []
        self.start_lens: list[int | None] = []
        self.fail = fail

    async def score(self, token_ids: list[int], *, prompt_logprob_start: int | None = None) -> list[float]:
        self.scored_inputs.append(list(token_ids))
        self.start_lens.append(prompt_logprob_start)
        if self.fail:
            raise RuntimeError("transient prefill error")
        # Distinct deterministic logprobs per position so offset slicing is verified exactly
        return [-0.1 * (i + 1) for i in range(len(token_ids))]


def _make_mem_episode(
    trace_id: str,
    *,
    traj_score: float,
    notes_score: float,
    opsd_demo: str | None = "<memory>\nMILESTONE: keep\nLANDMARK: F0 (10,12): iron vein\nLESSON: none\n</memory>",
) -> vf.Episode:
    # Nodes: 0=user obs, 1=action reply, 2=notes prompt, 3=notes reply, 4=memory prompt, 5=memory reply
    nodes = [
        MessageNode(parent=None, message=UserMessage(content="obs"), sampled=False, token_ids=[1, 2], mask=[False, False]),
        MessageNode(parent=0, message=AssistantMessage(content="<action>DO</action>"), sampled=True, token_ids=[10, 11], mask=[True, True], logprobs=[-0.5, -0.5]),
        MessageNode(parent=1, message=UserMessage(content="END OF SEGMENT"), sampled=False, token_ids=[20], mask=[False]),
        MessageNode(parent=2, message=AssistantMessage(content="<notes>PLAN: 1. mine</notes>"), sampled=True, token_ids=[30, 31], mask=[True, True], logprobs=[-0.4, -0.4]),
        MessageNode(parent=3, message=UserMessage(content="MEMORY"), sampled=False, token_ids=[40], mask=[False]),
        MessageNode(parent=4, message=AssistantMessage(content="<memory>...</memory>"), sampled=True, token_ids=[50, 51, 52], mask=[True, True, True], logprobs=[-0.6, -0.6, -0.6]),
    ]
    info = {
        "term_routing": {"notes": [3]},
        "opsd_nodes": [5],
        **({"opsd_demo": opsd_demo} if opsd_demo is not None else {}),
    }
    trace = vf.Trace(
        id=trace_id,
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        rewards={
            "trajectory": vf.Reward(score=traj_score, weight=1.0),
            "notes": vf.Reward(score=notes_score, weight=0.5),
        },
        info=info,
        ok=True,
    )
    return vf.Episode(
        env=vf.EnvInfo(id="craftax-env", name="craftax-env"),
        task=trace.task,
        group=vf.GroupInfo(id="g0"),
        traces=[trace],
        ok=True,
    )


@pytest.mark.parametrize("loss_aggregation", ["token", "prompt"])
def test_grpo_node_scoped_opsd_routing_and_trainer_loss(loss_aggregation):
    cfg = GRPOAlgoConfig(
        advantage_mode="per_term",
        loss_aggregation=loss_aggregation,
        opsd_nodes_key="opsd_nodes",
        opsd_demo_key="opsd_demo",
        opsd_weight=0.25,
    )
    clients = _StubClients()
    algo = GRPOAlgorithm(cfg, clients)
    algo.opsd_renderer = _StubRenderer()

    ep_a = _make_mem_episode("t-a", traj_score=1.0, notes_score=1.0)
    ep_b = _make_mem_episode("t-b", traj_score=0.0, notes_score=0.0)
    asyncio.run(algo.score_group([ep_a, ep_b]))

    # Teacher prefill ran once per trace with 3-token hint_block prepended to the 11-token branch
    assert len(clients.scored_inputs) == 2
    assert clients.scored_inputs[0][:3] == [901, 902, 903]
    assert len(clients.scored_inputs[0]) == 3 + 11
    # Memory node starts at branch offset 8 -> full offset 11 -> prompt_logprob_start = 10
    assert clients.start_lens == [10, 10]

    samples = [trace_to_samples(ep.traces[0], env_name="craftax")[0] for ep in (ep_a, ep_b)]
    for s in samples:
        stamp_loss_routing(s, algo.action_loss_type)

    # Sequence layout (len 11): [0,1]=obs(F), [2,3]=action(T), [4]=notes_p(F), [5,6]=notes(T), [7]=mem_p(F), [8,9,10]=mem(T)
    sa = samples[0]
    assert sa.rl_weights is not None and sa.ref_kl_weights is not None and sa.ref_logprobs is not None
    # Action + notes get non-zero rl_weights and zero ref_kl_weights
    expected_rl_w = 1.0 if loss_aggregation == "token" else pytest.approx(1.0 / 8.0)  # 4 non-OPSD sampled tokens x 2 traces = 8
    assert sa.rl_weights[2:4] == [expected_rl_w, expected_rl_w]
    assert sa.rl_weights[5:7] == [expected_rl_w, expected_rl_w]
    assert sa.ref_kl_weights[2:4] == [0.0, 0.0]
    assert sa.ref_kl_weights[5:7] == [0.0, 0.0]
    # Memory node gets ZERO rl_weights and opsd_weight=0.25 ref_kl_weights
    assert sa.rl_weights[8:11] == [0.0, 0.0, 0.0]
    assert sa.ref_kl_weights[8:11] == [0.25, 0.25, 0.25]
    # Reference logprobs sliced past the 3-token hint_block: branch positions 8,9,10 -> full indices 11,12,13 -> -1.2, -1.3, -1.4
    assert sa.ref_logprobs[8:11] == pytest.approx([-1.2, -1.3, -1.4])
    # Action advantages strictly positive for ep_a vs negative for ep_b (original GRPO preserved!)
    assert sa.advantages[2] > 0 and samples[1].advantages[2] < 0

    # End-to-end trainer `compute_loss`: both RL and ref_kl components compute cleanly & backward works
    t_logp = [torch.tensor(s.logprobs, dtype=torch.float32, requires_grad=True) for s in samples]
    i_logp = [torch.tensor(s.logprobs, dtype=torch.float32) for s in samples]
    r_logp = [torch.tensor(s.ref_logprobs, dtype=torch.float32) for s in samples]
    advs = [torch.tensor(s.advantages, dtype=torch.float32) for s in samples]
    masks = [torch.tensor(s.mask, dtype=torch.bool) for s in samples]
    rl_ws = [torch.tensor(s.rl_weights, dtype=torch.float32) for s in samples]
    rk_ws = [torch.tensor(s.ref_kl_weights, dtype=torch.float32) for s in samples]

    loss_fn = setup_rl_loss_fn(IPOLossConfig())
    scaled, metrics = compute_loss(
        trainer_logprobs=t_logp,
        inference_logprobs=i_logp,
        ref_logprobs=r_logp,
        advantages=advs,
        loss_mask=masks,
        rl_weights=rl_ws,
        ce_weights=None,
        ref_kl_weights=rk_ws,
        rl_loss_fn=loss_fn,
        rl_scale=8.0,
        ce_scale=1.0,
        ref_kl_scale=6.0,
    )
    assert torch.isfinite(scaled)
    assert "ref_kl" in metrics
    scaled.backward()
    # Both action/notes tokens AND memory tokens receive finite non-zero gradients
    assert t_logp[0].grad[2:4].abs().sum() > 0
    assert t_logp[0].grad[5:7].abs().sum() > 0
    assert t_logp[0].grad[8:11].abs().sum() > 0


def test_grpo_opsd_skips_cleanly_on_missing_demo_or_overflow_or_prefill_error():
    # 1. Overflow guard: opsd_max_tokens too small -> OPSD skipped, memory rl_weights still zeroed
    cfg = GRPOAlgoConfig(advantage_mode="per_term", opsd_nodes_key="opsd_nodes", opsd_max_tokens=1024)
    clients = _StubClients()
    algo = GRPOAlgorithm(cfg, clients)
    algo.opsd_renderer = _StubRenderer()
    algo.opsd_max_tokens = 10  # smaller than 3 + 11
    ep_a = _make_mem_episode("t-a", traj_score=1.0, notes_score=1.0)
    ep_b = _make_mem_episode("t-b", traj_score=0.0, notes_score=0.0, opsd_demo=None)
    asyncio.run(algo.score_group([ep_a, ep_b]))
    assert clients.scored_inputs == []
    sa = trace_to_samples(ep_a.traces[0], env_name="craftax")[0]
    assert sa.rl_weights is not None and sa.rl_weights[8:11] == [0.0, 0.0, 0.0]
    assert sa.ref_kl_weights is None

    # 2. Prefill error: fails gracefully without dropping gameplay GRPO
    clients_err = _StubClients(fail=True)
    algo2 = GRPOAlgorithm(GRPOAlgoConfig(advantage_mode="per_term", opsd_nodes_key="opsd_nodes"), clients_err)
    algo2.opsd_renderer = _StubRenderer()
    ep_c = _make_mem_episode("t-c", traj_score=1.0, notes_score=1.0)
    ep_d = _make_mem_episode("t-d", traj_score=0.0, notes_score=0.0)
    asyncio.run(algo2.score_group([ep_c, ep_d]))
    sc = trace_to_samples(ep_c.traces[0], env_name="craftax")[0]
    assert sc.rl_weights is not None and sc.rl_weights[2:4] == [1.0, 1.0] and sc.rl_weights[8:11] == [0.0, 0.0, 0.0]
    assert sc.ref_kl_weights is None
