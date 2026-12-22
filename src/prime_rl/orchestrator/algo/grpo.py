from __future__ import annotations

import asyncio
import hashlib
from typing import TYPE_CHECKING

import verifiers.v1 as vf
from verifiers.v1.types import AssistantMessage

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import (
    apply_node_bonuses,
    apply_node_penalties,
    assign_advantages,
    assign_reference_logprobs,
    trainable_nodes,
)
from prime_rl.orchestrator.trajectories import iter_trainable_branches
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from renderers.base import Renderer

    from prime_rl.orchestrator.clients import InferenceClient


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss.

    When ``config.opsd_nodes_key`` is set, listed sampled nodes (e.g. Craftax
    ``<memory>`` turns) are routed to node-scoped On-Policy Self-Distillation
    (``ref_kl`` against the live policy conditioned on ``trace.info[opsd_demo_key]``)
    while all other turns remain pure GRPO ``rl``."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation
        self.advantage_mode = config.advantage_mode
        self.term_std_floor = dict(config.term_std_floor)
        self.default_term_std_floor = config.default_term_std_floor
        self.absolute_terms = set(config.absolute_terms)
        self.opsd_nodes_key = config.opsd_nodes_key
        self.opsd_mode = config.opsd_mode
        self.opsd_demo_key = config.opsd_demo_key
        self.opsd_failed_key = config.opsd_failed_key
        self.opsd_weight = float(config.opsd_weight)
        self.opsd_ce_weight = float(config.opsd_ce_weight)
        self.opsd_sft_prob_start = float(config.opsd_sft_prob_start)
        self.opsd_sft_prob_end = float(config.opsd_sft_prob_end)
        self.opsd_sft_anneal_groups = int(config.opsd_sft_anneal_groups)
        self.opsd_template = config.opsd_template
        self.opsd_renderer_config = config.opsd_renderer
        self.opsd_max_tokens = int(config.opsd_max_tokens)
        self.opsd_renderer: Renderer | None = None
        self._opsd_groups_scored = 0

    async def setup(self) -> None:
        if self.opsd_nodes_key is not None:
            from renderers.base import create_renderer, load_tokenizer

            self.opsd_renderer = create_renderer(load_tokenizer(self.clients.model_name), self.opsd_renderer_config)

    def _opsd_node_sets(self, traces: list[vf.Trace]) -> dict[int, set[int]]:
        if self.opsd_nodes_key is None:
            return {}
        out: dict[int, set[int]] = {}
        for trace in traces:
            raw = (trace.info or {}).get(self.opsd_nodes_key) if isinstance(trace.info, dict) else None
            if not raw:
                continue
            valid = {int(i) for i in raw if isinstance(i, int) and 0 <= int(i) < len(trace.nodes)}
            if valid:
                out[id(trace)] = valid
        return out

    def per_term_contributions(self, traces: list[vf.Trace]) -> list[dict[str, float]]:
        """``advantage_mode = "per_term"``: per trace, each reward term's w_t (r_t - mean) / max(std, floor_t); a
        term of ``absolute_terms`` gives w_t r_t."""
        contributions: list[dict[str, float]] = [{} for _ in traces]
        names = sorted({name for trace in traces for name, r in trace.rewards.items() if r is not None})
        for name in names:
            present = [(i, trace.rewards[name]) for i, trace in enumerate(traces) if trace.rewards.get(name) is not None]
            if name in self.absolute_terms:  # not compared within the group: w_t r_t
                for i, r in present:
                    contributions[i][name] = float(r.weight) * float(r.score)
                continue
            if len(present) < 2:
                continue
            scores = [float(r.score) for _, r in present]
            mean = sum(scores) / len(scores)
            std = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
            denom = max(std, self.term_std_floor.get(name, self.default_term_std_floor))
            for (i, r), s in zip(present, scores):
                contributions[i][name] = float(r.weight) * (s - mean) / denom
        return contributions

    def per_term_advantages(self, traces: list[vf.Trace]) -> list[float]:
        """The per-term advantages summed per trace (the scalar form, no routing)."""
        return [sum(c.values()) for c in self.per_term_contributions(traces)]

    @staticmethod
    def route_terms(trace: vf.Trace, contribution: dict[str, float]) -> float | list[float]:
        """An env's ``trace.info["term_routing"] = {term: [node index, ...]}`` sends that term's
        advantage to those sampled nodes only and every unrouted term's to the other sampled nodes
        (crafter_env.taskset.request_term_routing: the notes reward trains the notes turn, progress
        trains the action turns). Returns one value per sampled token in trainable-node order, or the
        plain sum when the trace routes nothing that applies."""
        routes = (trace.info or {}).get("term_routing") if isinstance(trace.info, dict) else None
        total = sum(contribution.values())
        if not isinstance(routes, dict) or not any(name in contribution for name in routes):
            return total
        node_index = {id(node): i for i, node in enumerate(trace.nodes)}
        routed = {name: set(idx) for name, idx in routes.items() if name in contribution}
        unrouted = sum(v for name, v in contribution.items() if name not in routed)
        values: list[float] = []
        for node in trainable_nodes(trace):
            i = node_index[id(node)]
            here = [contribution[name] for name, idx in routed.items() if i in idx]
            advantage = sum(here) if here else unrouted
            values.extend([advantage] * sum(node.mask))
        return values

    async def score_group(self, episodes: list[vf.Episode]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        opsd_sets = self._opsd_node_sets(traces)
        if self.advantage_mode == "per_term":
            for trace, contribution in zip(traces, self.per_term_contributions(traces), strict=True):
                assign_advantages(trace, self.route_terms(trace, contribution))
                apply_node_bonuses(trace)
                apply_node_penalties(trace)
            self._apply_loss_aggregation(traces, opsd_sets)
            if opsd_sets:
                await self._score_opsd_nodes(traces, opsd_sets)
            return
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        length_penalty = self.length_penalty
        if length_penalty is None:
            shaped_rewards = rewards
        else:
            output = torch.tensor([trace.num_output_tokens for trace in traces], dtype=rewards.dtype)
            total = torch.tensor([trace.num_total_tokens for trace in traces], dtype=rewards.dtype)
            turns = torch.tensor([trace.num_turns for trace in traces], dtype=rewards.dtype)
            input = total - output
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            penalty = rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty
        baseline = shaped_rewards.mean()
        if self.length_weighted_baseline:
            lengths = torch.tensor(
                [sum(sum(node.mask) for node in trainable_nodes(trace)) for trace in traces], dtype=rewards.dtype
            )
            baseline = (lengths * shaped_rewards).sum() / lengths.sum()
        advantages = shaped_rewards - baseline
        for trace, advantage in zip(traces, advantages.tolist(), strict=True):
            assign_advantages(trace, advantage)
            apply_node_bonuses(trace)
            apply_node_penalties(trace)
        self._apply_loss_aggregation(traces, opsd_sets)
        if opsd_sets:
            await self._score_opsd_nodes(traces, opsd_sets)

    def _apply_loss_aggregation(
        self, traces: list[vf.Trace], opsd_sets: dict[int, set[int]] | None = None
    ) -> None:
        opsd_sets = opsd_sets or {}
        if self.loss_aggregation == "prompt":
            rl_nodes: list[vf.MessageNode] = []
            opsd_nodes_all: list[vf.MessageNode] = []
            for trace in traces:
                opsd_set = opsd_sets.get(id(trace), set())
                node_idx = {id(n): i for i, n in enumerate(trace.nodes)}
                for node in trainable_nodes(trace):
                    if node_idx[id(node)] in opsd_set:
                        opsd_nodes_all.append(node)
                    else:
                        rl_nodes.append(node)
            total_rl = sum(sum(node.mask) for node in rl_nodes)
            if total_rl > 0:
                weight = 1.0 / total_rl
                for node in rl_nodes:
                    node.loss_weights = {**(node.loss_weights or {}), "rl": [weight if m else 0.0 for m in node.mask]}
            for node in opsd_nodes_all:
                node.loss_weights = {**(node.loss_weights or {}), "rl": [0.0] * len(node.token_ids)}
            return

        # loss_aggregation == "token": only stamp explicit rl weights on traces that have OPSD nodes,
        # keeping non-OPSD traces completely untouched (`rl_weights = None` fast path).
        for trace in traces:
            opsd_set = opsd_sets.get(id(trace))
            if not opsd_set:
                continue
            node_idx = {id(n): i for i, n in enumerate(trace.nodes)}
            for node in trainable_nodes(trace):
                if node_idx[id(node)] in opsd_set:
                    node.loss_weights = {**(node.loss_weights or {}), "rl": [0.0] * len(node.token_ids)}
                else:
                    node.loss_weights = {**(node.loss_weights or {}), "rl": [1.0 if m else 0.0 for m in node.mask]}

    def _current_sft_prob(self) -> float:
        if self.opsd_mode == "sft":
            return 1.0
        if self.opsd_mode == "opsd":
            return 0.0
        if self.opsd_sft_anneal_groups <= 0:
            return self.opsd_sft_prob_start
        frac = min(1.0, self._opsd_groups_scored / float(self.opsd_sft_anneal_groups))
        return self.opsd_sft_prob_start + frac * (self.opsd_sft_prob_end - self.opsd_sft_prob_start)

    def _route_trace_to_sft(self, trace: vf.Trace, sft_prob: float) -> bool:
        if self.opsd_mode == "sft":
            return True
        if self.opsd_mode == "opsd":
            return False
        info = trace.info if isinstance(trace.info, dict) else {}
        if bool(info.get(self.opsd_failed_key)):
            return True
        if sft_prob <= 0.0:
            return False
        if sft_prob >= 1.0:
            return True
        digest = hashlib.blake2b(f"{trace.id}:{self._opsd_groups_scored}".encode(), digest_size=8).digest()
        u = int.from_bytes(digest, "big") / float(1 << 64)
        return u < sft_prob

    def _tokenize_demo_completion(self, demo: str) -> list[int]:
        assert self.opsd_renderer is not None
        prefix = self.opsd_renderer.render_ids([{"role": "user", "content": "x"}], add_generation_prompt=True)
        full = self.opsd_renderer.render_ids(
            [{"role": "user", "content": "x"}, {"role": "assistant", "content": demo}],
            add_generation_prompt=False,
        )
        delta = list(full[len(prefix) :])
        eos_id = getattr(getattr(self.opsd_renderer, "tokenizer", None), "eos_token_id", None)
        if eos_id is not None and eos_id in delta:
            last_eos = len(delta) - 1 - delta[::-1].index(eos_id)
            delta = delta[: last_eos + 1]
        return delta

    def _apply_sft_swap(self, trace: vf.Trace, opsd_set: set[int], demo: str) -> bool:
        """Replace the leaf memory node's completion tokens in-place with tokenized `demo` and stamp
        masked NLL (`ce`) weights while preserving exact leading scaffold and KV-eviction offsets."""
        logger = get_logger()
        leaf_idx = max(opsd_set)
        if any(n.parent == leaf_idx for n in trace.nodes):
            logger.warning(f"Skipping SFT swap on trace {trace.id}: node {leaf_idx} is not a leaf")
            return False
        leaf = trace.nodes[leaf_idx]
        target_ids = self._tokenize_demo_completion(demo)
        if not target_ids:
            return False
        first_true = next((i for i, m in enumerate(leaf.mask) if m), len(leaf.token_ids))
        scaffold = list(leaf.token_ids[:first_true])
        new_token_ids = scaffold + target_ids
        # Verify sequence length stays within opsd_max_tokens along this leaf's path.
        path_len = 0
        cur: int | None = leaf.parent
        while cur is not None:
            path_len += len(trace.nodes[cur].token_ids)
            cur = trace.nodes[cur].parent
        if path_len + len(new_token_ids) > self.opsd_max_tokens:
            logger.warning(
                f"Skipping SFT swap on trace {trace.id}: swapped length "
                f"({path_len + len(new_token_ids)}) exceeds opsd_max_tokens={self.opsd_max_tokens}"
            )
            return False
        leaf.message = AssistantMessage(content=demo)
        leaf.token_ids = new_token_ids
        leaf.renderer_token_ids = None
        leaf.mask = [False] * len(scaffold) + [True] * len(target_ids)
        leaf.is_content = []
        leaf.logprobs = [0.0] * len(target_ids)
        leaf.advantages = [0.0] * len(target_ids)
        leaf.reference_logprobs = None
        leaf.sampling_mask = None
        leaf.routed_experts = None
        leaf.loss_weights = {
            **(leaf.loss_weights or {}),
            "rl": [0.0] * len(new_token_ids),
            "ce": [0.0] * len(scaffold) + [self.opsd_ce_weight] * len(target_ids),
        }
        for idx in opsd_set:
            if idx != leaf_idx:
                n = trace.nodes[idx]
                n.loss_weights = {**(n.loss_weights or {}), "rl": [0.0] * len(n.token_ids)}
        return True

    async def _score_opsd_nodes(self, traces: list[vf.Trace], opsd_sets: dict[int, set[int]]) -> None:
        """Route memory nodes in `opsd_sets` to online SFT (`ce`) and/or OPSD (`ref_kl`) per `opsd_mode`."""
        if self.opsd_renderer is None:
            raise RuntimeError("GRPOAlgorithm with opsd_nodes_key requires setup() before score_group()")
        logger = get_logger()
        sft_prob = self._current_sft_prob()
        self._opsd_groups_scored += 1
        jobs: list[tuple[vf.Trace, vf.Branch, set[int], list[int], int]] = []
        for trace in traces:
            opsd_set = opsd_sets.get(id(trace))
            if not opsd_set:
                continue
            demo = (trace.info or {}).get(self.opsd_demo_key) if isinstance(trace.info, dict) else None
            if not isinstance(demo, str) or not demo.strip():
                continue
            if self._route_trace_to_sft(trace, sft_prob):
                self._apply_sft_swap(trace, opsd_set, demo)
                continue
            hint = self.opsd_template.format(demonstration=demo)
            hint_block = self.opsd_renderer.render_ids(
                [{"role": "system", "content": hint}], add_generation_prompt=False
            )
            node_idx = {id(n): i for i, n in enumerate(trace.nodes)}
            for branch, _ in iter_trainable_branches(trace):
                opsd_start: int | None = None
                offset = 0
                for n in branch.nodes:
                    if opsd_start is None and node_idx.get(id(n)) in opsd_set and any(n.mask):
                        opsd_start = offset
                    offset += len(n.token_ids)
                if opsd_start is None:
                    continue
                if len(hint_block) + len(branch.token_ids) > self.opsd_max_tokens:
                    logger.warning(
                        f"Skipping OPSD on trace {trace.id}: hint+branch tokens "
                        f"({len(hint_block) + len(branch.token_ids)}) exceed opsd_max_tokens={self.opsd_max_tokens}"
                    )
                    continue
                # Logit at position i-1 predicts token i, so start one token before the first OPSD token.
                start_len = max(0, len(hint_block) + opsd_start - 1)
                jobs.append((trace, branch, opsd_set, hint_block, start_len))
        if not jobs:
            return

        async def _score_one(hint_block: list[int], token_ids: list[int], start_len: int) -> list[float] | None:
            try:
                return await self.clients.score(hint_block + token_ids, prompt_logprob_start=start_len)
            except Exception as exc:
                logger.warning(f"OPSD teacher prefill scoring failed ({exc}); skipping OPSD for this branch")
                return None

        results = await asyncio.gather(*(_score_one(hb, br.token_ids, sl) for _, br, _, hb, sl in jobs))
        for (trace, branch, opsd_set, hint_block, _), full_logprobs in zip(jobs, results, strict=True):
            if full_logprobs is None or len(full_logprobs) != len(hint_block) + len(branch.token_ids):
                continue
            assign_reference_logprobs(branch, full_logprobs[len(hint_block) :])
            node_idx = {id(n): i for i, n in enumerate(trace.nodes)}
            for node in branch.nodes:
                if node_idx.get(id(node)) in opsd_set and any(node.mask):
                    node.loss_weights = {
                        **(node.loss_weights or {}),
                        "rl": [0.0] * len(node.token_ids),
                        "ref_kl": [self.opsd_weight if m else 0.0 for m in node.mask],
                    }
