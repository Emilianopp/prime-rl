import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias, get_args

import verifiers.v1 as vf
from pydantic import AliasChoices, BaseModel, Field, SerializeAsAny, TypeAdapter, ValidationError, model_validator
from pydantic.fields import FieldInfo
from renderers import AutoRendererConfig, RendererConfig
from verifiers.v1.configs.agent import agent_config_fields

from prime_rl.configs.algorithm import (
    AlgoConfig,
    GRPOAlgoConfig,
)
from prime_rl.configs.monitors import TrainMonitorsConfig
from prime_rl.configs.shared import (
    BaseModelConfig,
    ControlConfig,
    EnvVars,
    FileSystemWeightBroadcastConfig,
    HeartbeatConfig,
    LogConfig,
    PolicyClientConfig,
    ResumeConfig,
    TransportConfig,
    WeightBroadcastConfig,
    ZMQTransportConfig,
)
from prime_rl.configs.trainer import TokenizerConfig
from prime_rl.utils.config import BaseConfig, default_output_dir


class ModelConfig(BaseModelConfig):
    client: PolicyClientConfig = Field(default_factory=PolicyClientConfig)
    """Client of the live deployment (``[orchestrator.model.client]``)."""


class TrainSamplingConfig(BaseConfig):
    temperature: float = Field(1.0, ge=0, le=2.0)
    """Sampling temperature."""

    top_p: float = Field(1.0, gt=0, le=1.0)
    """Nucleus (top-p) sampling for train rollouts. Values below 1.0 truncate the sampling
    distribution; the ``rl`` entrypoint auto-enables sampling replay so trainer and
    rollout distributions stay consistent — see docs/inference.md (Sampling Replay)."""

    top_k: int | None = Field(None, ge=1)
    """Top-k sampling for train rollouts. Truncation triggers sampling replay, and
    a default top-k is injected when only top-p truncates so sampling masks stay
    bounded — see docs/inference.md (Sampling Replay)."""

    max_completion_tokens: int | None = None
    """Maximum output tokens per turn. If None, generates until max context length or EOS."""

    # Strictly speaking, extra_body is not a sampling parameter, but it is the
    # easiest way to pass arbitrary extra parameters to the server via verifiers
    extra_body: dict[str, Any] = {}
    """Extra body forwarded with each request to the inference server."""

    def truncates_distribution(self) -> bool:
        return self.top_p < 1.0 or self.top_k is not None

    @model_validator(mode="after")
    def validate_no_extra_body_truncation(self):
        """Truncating values must come from the typed fields — the replay policy reads
        them. Disabled values pass so resolved configs (where ``resolve_env_config``
        stamped the ``top_k = -1`` / ``min_p = 0.0`` sentinels) re-validate cleanly."""
        smuggled = [
            key
            for key, truncates in (
                ("top_p", self.extra_body.get("top_p", 1.0) < 1.0),
                ("top_k", self.extra_body.get("top_k") not in (None, -1, 0)),
                ("min_p", self.extra_body.get("min_p", 0.0) > 0.0),
            )
            if truncates
        ]
        if smuggled:
            raise ValueError(
                f"extra_body carries truncating {smuggled}; set them as fields on the train "
                "sampling config instead (they drive sampling replay)."
            )
        return self


class EnvConfig(BaseConfig):
    """One environment a run pulls from: the verifiers blocks it composes (``env`` — what
    runs, ``serve`` — how it's hosted) plus this orchestrator's own per-env knobs."""

    env: SerializeAsAny[vf.EnvConfig] = vf.SingleAgentEnvConfig()
    """The verifiers environment — which env, its seed taskset, each agent, its knobs. Narrowed to the selected env's config class by the env id, else the taskset id."""

    serve: vf.ServeConfig = vf.ServeConfig()
    """How this source's env server is hosted. The sizing knobs are consumed by the launcher, which writes each source's env-server config; an unset ``address`` means the spawned server binds an OS-assigned port and publishes it for the orchestrator. Setting ``address`` marks the server externally managed: the launchers neither write its env-server TOML nor spawn a server for it, and the orchestrator connects to the given address — e.g. a k8s deployment running env servers in their own pods."""

    name: str | None = None
    """Display name for this environment in logs, metrics, and buffer keys. Defaults to the taskset id. Must be unique across all envs in the same group."""

    select: vf.SelectConfig = vf.SelectConfig()
    """Which of the taskset's tasks this source uses: ``include``/``exclude`` by ``idx``, ``ids``, ``keys`` or ``names``, then ``shuffle``, ``skip`` and ``limit``, applied in that order."""

    @model_validator(mode="before")
    @classmethod
    def _resolve_env(cls, data):
        """Narrow ``env`` to the selected env's config class."""
        return vf.resolve_env_field(data, vf.narrowed_env_annotation(cls))

    @property
    def env_id(self) -> str:
        return self.env.env_id or ""

    @property
    def resolved_name(self) -> str:
        return self.name or self.env_id

    @model_validator(mode="after")
    def validate_env(self):
        if not self.env_id:
            raise ValueError('no env configured — set env = { taskset = { id = "<id>" } }')
        if self.resolved_name == "agg":
            raise ValueError(
                'Environment name "agg" is reserved for cross-env metric aggregation. Use a different name or id.'
            )
        return self


def inherit_defaults(defaults: dict[str, Any], source: dict) -> dict:
    """Fill in one raw source with its group's ``defaults`` (field name to validated
    group value). A config block such as ``sampling`` is filled in key by key with
    ``vf.merge_defaults``; a plain value such as ``group_size`` is used only when the
    source leaves it unset. The source's own values always win, and a block that the
    source passes as an already-built config is kept as is."""
    merged = dict(source)
    for name, value in defaults.items():
        own = source.get(name)
        if isinstance(value, BaseModel):
            if own is None or isinstance(own, dict):
                merged[name] = vf.merge_defaults(value, own)
        elif name not in source:
            merged[name] = value
    return merged


def raw_field(data: dict, name: str, field: FieldInfo) -> tuple[bool, Any]:
    """Whether raw ``data`` sets field ``name``, under its name or an alias (``-r``
    arrives as ``r``), and the value it sets."""
    alias = field.validation_alias
    keys = [name, *(alias.choices if isinstance(alias, AliasChoices) else [alias] if alias else [])]
    for key in keys:
        if isinstance(key, str) and key in data:
            return True, data[key]
    return False, None


class StandardSamplerConfig(BaseConfig):
    type: Literal["standard"] = "standard"


class DifficultyPoolConfig(BaseConfig):
    threshold: float
    """Inclusive maximum reward assigned to this pool."""

    weight: float = Field(ge=0)
    """Relative per-task sampling weight."""


def default_difficulty_pools() -> dict[str, DifficultyPoolConfig]:
    return {
        "hard": DifficultyPoolConfig(threshold=0.25, weight=0.2),
        "normal": DifficultyPoolConfig(threshold=0.75, weight=1.0),
        "easy": DifficultyPoolConfig(threshold=1.0, weight=0.2),
    }


class DifficultyPoolSamplerConfig(BaseConfig):
    type: Literal["difficulty_pool"] = "difficulty_pool"

    pools: dict[str, DifficultyPoolConfig] = Field(default_factory=default_difficulty_pools)
    """Named pools ordered by their reward thresholds."""

    seed: int = 42

    @model_validator(mode="after")
    def validate_pools(self):
        if not self.pools:
            raise ValueError("DifficultyPoolSampler requires at least one pool")
        thresholds = [pool.threshold for pool in self.pools.values()]
        if len(set(thresholds)) != len(thresholds):
            raise ValueError("Difficulty pool thresholds must be unique")
        if not any(pool.weight > 0 for pool in self.pools.values()):
            raise ValueError("At least one difficulty pool must have a positive weight")
        return self


class TreeSamplerConfig(BaseConfig):
    """Tree search over a segment env (`prime_rl.orchestrator.curriculum.samplers.tree`):
    each task is a node (a seed, or a saved world plus the summary that ended the
    parent segment); its `group_size` episodes are the branches; per root and depth
    the `keep` best branches continue."""

    type: Literal["tree"] = "tree"

    keep: int = Field(1, ge=1)
    """Beam width per root and depth: how many of a depth's branches are expanded."""

    max_depth: int = Field(10, ge=1)
    """Segments per lineage; a branch at this depth is a leaf."""

    max_depth_schedule: list[tuple[int, int]] | None = None
    """A depth cap that grows with training: ``[[step, max_depth], ...]``, steps increasing. A world
    started at orchestrator step >= ``step`` (the last entry reached) plays up to that ``max_depth``
    and keeps that cap for its whole life: older worlds retire at the cap they started with and
    their slots start new worlds on the new cap. (Raising one global cap would stop new worlds until
    the oldest open world reached it.) Before the first entry: ``max_depth``. None: ``max_depth``
    for every world."""

    @model_validator(mode="after")
    def validate_max_depth_schedule(self):
        schedule = self.max_depth_schedule or []
        steps = [step for step, _ in schedule]
        if any(step < 0 for step in steps) or steps != sorted(set(steps)):
            raise ValueError("max_depth_schedule steps must be >= 0 and strictly increasing")
        if any(depth < 1 for _, depth in schedule):
            raise ValueError("max_depth_schedule depths must be >= 1")
        return self

    max_roots: int | None = Field(None, ge=1)
    """Worlds played at once. With this many roots open (a depth in flight or a node ready), a free
    slot waits for one of them instead of starting a new world, so the same worlds go deeper.
    None: start a new root whenever no node is ready."""

    selection: Literal["beam", "puct"] = "beam"
    """How the next node is picked. `beam`: per root and depth the `keep` best branches continue and a
    parent's saved game is deleted once its branches have reported. `puct`: every kept node stays in one
    archive over all worlds and the next node is the one with the highest
    ``Q + puct_c * (Rmax - Rmin) * P * sqrt(1 + T) / (1 + n)`` (TTT-Discover, appendix A.2): Q the best
    value among the node's branches (its own value before its first expansion), P a linear rank prior
    over the archive by value, n the expansions of the node or its descendants, T all archive
    expansions. A node whose ancestor or descendant is in flight is not picked. A lineage that lost
    its tools at a death is simply not picked again and the game before the death is. `keep` and
    `max_roots` are not used."""

    puct_scope: Literal["world", "archive"] = "world"
    """`puct`: where the rule is applied. `archive`: over all nodes of all worlds (the paper's rule; with a
    value that only adds up along a lineage it puts every pick into the deepest world). `world`: at most
    `max_roots` worlds are in the archive, the next expansion goes to the world with the fewest
    expansions so far (at most `world_inflight` at a time per world), and the PUCT score picks the node
    inside that world. A world leaves after `world_patience` expansions in a row without a new best
    value, which frees its place for a new world; while all places are taken, new worlds are still
    played (`fresh_root_share`) but not archived."""

    world_inflight: int = Field(1, ge=1)
    """`puct_scope = "world"`: expansions of one world in flight at a time."""

    world_patience: int = Field(8, ge=1)
    """`puct_scope = "world"`: a world is dropped after this many expansions in a row without raising its best value."""

    world_hope: Literal["value", "depth"] = "value"
    """`puct_scope = "world"`: what counts as progress for `world_patience`. `value`: any rise of the world's best
    value (or, with `depth_key`, a branch further down than the world has been). `depth`: only getting further
    down counts: a branch further down by `depth_key` (craftax: a deeper floor seen, or a kill toward that
    floor's ladder), on a deeper `level_key` than the world has stood on, or with a new tier of the tech tree
    (`TIERS`: wood, table, ... diamond). A higher value alone (a side achievement, tools rebuilt after a death,
    health) is not progress, so a world that only gathers points runs out of patience."""

    world_patience_levels: list[int] | None = None
    """`puct_scope = "world"`: the patience of a world by the level of the deepest saved game it holds
    (`level_key`): entry i for level i, the last entry for every level below. Replaces `world_patience` x
    `level_patience_factor` ** level when set (e.g. [48, 64]: 48 expansions on floor 0, 64 on floor 1 and below)."""

    world_cull_every: int | None = Field(None, ge=1)
    """`puct_scope = "world"`: every this many training steps the worst world is dropped, which frees its place
    for a new world (`fill_worlds`). Worst = lowest by (the deepest `level_key` level of a saved game it holds,
    its furthest tech tier, the furthest it got by `depth_key`, its best value), among the worlds with at least
    `world_cull_min_expansions` expansions of their own and none in flight. On top of `world_patience`."""

    world_cull_min_expansions: int = Field(24, ge=0)
    """`world_cull_every`: a world is not dropped before this many expansions of its own (the grace period)."""

    protect_deepest_worlds: int = Field(0, ge=0)
    """`puct_scope = "world"`: keep the top `k` deepest active worlds (among worlds with a saved game above level 0,
    ranked by deepest level then best value) exempt from `world_patience` retirement and `world_cull_every`."""

    puct_c: float = Field(1.0, ge=0)
    """The exploration coefficient of the `puct` rule."""

    fresh_root_share: float = Field(0.5, ge=0, le=1)
    """`puct`: the share of expansions that start a new world from reset (the policy must still play
    the early game); the rest are picked from the archive. A new world also starts whenever no
    archived node can be picked."""

    fill_worlds: bool = False
    """`puct_scope = "world"`: a new world starts exactly when one of the `max_roots` places is free (one fresh
    root per free place, counted while it is in flight), so every world that is started is kept, and
    `fresh_root_share` can be 0. While every place is taken and no archived node can be picked, the sampler
    waits for a group in flight instead of starting a world it would have to throw away. False: new worlds
    come by `fresh_root_share` and whenever nothing can be picked, kept or not."""

    puct_keep_children: int = Field(2, ge=1)
    """`puct`: how many of a node's branches (the best by value) enter the archive."""

    puct_retries: int = Field(0, ge=0)
    """`puct`: how many times the search comes back to a node after a lost expansion (every branch ended
    below the node's own value: they died and lost their tools). Its first `puct_retries` lost expansions
    are not held against the node: it keeps its own value as Q and they are not counted as visits, so it
    scores as before it was picked and is picked again. With one more lost expansion they all count and
    Q is the best branch, as without this setting. An expansion with a branch at or above the node's value
    is never a lost one. 0: the first lost expansion already counts (the rule before this setting)."""

    puct_q_floor: bool = False
    """`puct`: Q is the higher of the node's own value and its best branch. The node's saved game stays in the
    archive, so branches that all ended below it (they died) do not make it worth less; they count as a visit,
    which shrinks its exploration bonus as for any node. False: Q is the best branch once the node was expanded."""

    puct_keep_key: str | None = None
    """`puct`: an entry of the env's segment info (craftax-env: `floor`, the floor the branch ends on; a
    respawn is on floor 0). When no branch kept by value has it as high as the group's highest, the last
    kept place goes to the branch that does (the best by value among them). None: the best by value only."""

    level_key: str | None = None
    """`puct`: the entry of the env's segment info that says which level a branch's game stands on when the
    segment ends (craftax-env: `floor`; a respawn is on floor 0). The sampler counts, per level a segment
    starts on, how many segments were played and how many ended further down or held the level, and
    `frontier_share` and `level_patience_factor` rank saved games by it. None: every saved game is level 0."""

    death_key: str | None = None
    """`puct`: the entry of the env's segment info that lists or counts the deaths of the segment (craftax-env:
    `deaths`). A saved game whose segment had a death is marked: `draw_level_factor` ranks it below the others
    of its level, and `drop_died` does not keep it at all. None: deaths are not looked at."""

    drop_died: bool = False
    """`death_key`: a branch that died is not archived and is no progress for its world, whatever its value:
    the saved game it started from stays and is the one to try again. A new world whose first branches all
    died is not kept. False: a branch that died and respawned is a saved game like any other."""

    draw_level_factor: float = Field(0.0, ge=0)
    """`puct_scope = "world"`: when above 0, every archive pick is a weighted draw in place of the PUCT score
    (and of `frontier_share`). The worlds take turns as before; in the world, a saved game is drawn with weight
    ``factor ** -(levels above the world's deepest saved game) / (1 + rank on its level) / sqrt(1 + its own
    expansions)``. The rank is by value among the saved games of the same level, those whose segment had a death
    (`death_key`) after the others. A saved game only needs to be free itself. So the deepest level has priority
    (10: a level up is ten times less likely), a saved game fades as it is tried again, and a game that climbed
    back up or died can still be continued. Go-Explore's cell selection with a level preference."""

    draw_seed: int = 0
    """`draw_level_factor`: the seed of the draws (they restart from it at a resume)."""

    frontier_share: float = Field(0.0, ge=0, le=1)
    """`puct_scope = "world"`: the share of archive picks that go to a world's frontier instead of the PUCT
    score. The worlds take turns (the one with the fewest frontier picks first); in a world the frontier is
    its `frontier_width` best saved games on the deepest level it holds, and the one expanded least often is
    picked. A saved game leaves the frontier after `frontier_cap` expansions (times `level_patience_factor`
    per level), so a level nothing survives on gives way to the level above. A frontier pick only needs the
    saved game itself to be free: a relative in flight does not block it. 0: the PUCT score picks every node."""

    frontier_width: int = Field(4, ge=1)
    """`frontier_share`: saved games of a world's deepest level that share the frontier picks."""

    frontier_cap: int = Field(16, ge=1)
    """`frontier_share`: expansions of one level-0 saved game after which it is no frontier pick any more."""

    level_patience_factor: float = Field(1.0, ge=1)
    """How much more patience a level deserves than the one above it: `world_patience` is multiplied by this
    for every level of the deepest saved game the world holds, and `frontier_cap` for every level of the saved
    game (2: 16 expansions on level 0, 32 on level 1, 64 on level 2). 1: the same patience everywhere."""

    attempt_key: str | None = None
    """`puct`: the entry of the env's segment info in which the env says how a segment went, as
    ``{"outcome": <a few words to count by>, "line": <one line>}`` (craftax-env: `attempt`). The sampler keeps
    these on the saved game the segment started from, and a later expansion of that saved game reads them in
    its system prompt, after the notes: the latest expansions line by line, older ones as counts per outcome.
    None: an expansion starts from the notes alone, whatever happened to the ones before it."""

    lesson_key: str | None = None
    """`puct`: the entry of the env's segment info that holds a lesson written from the branches of one
    expansion for the next tries from the same saved game (craftax-env: `lesson`, one call of the judge model
    per sibling group). The sampler keeps the latest on that saved game and its next expansion reads it in the
    system prompt, after the notes. None: no lesson is kept or shown."""

    lesson_header: str = (
        "LESSON FROM THE EARLIER TRIES FROM THIS SAME POINT (written by a coach who watched them, not by you). "
        "This game has been continued from exactly this state before; nothing those tries did has happened in "
        "your game."
    )
    """Introduces the lesson. A root task's `info["segments"]["lesson_header"]` takes precedence."""

    attempts_max_chars: int = Field(4096, ge=200)
    """`attempt_key`: the size of that block of the system prompt (about 4 characters per token)."""

    attempts_header: str = (
        "EARLIER TRIES FROM THIS SAME POINT (written by the game, not by you). This game has been continued "
        "from exactly this state before; each line is one try and how it went. Nothing they did has happened "
        "in your game."
    )
    """Introduces that block. A root task's `info["segments"]["attempts_header"]` takes precedence."""

    @model_validator(mode="after")
    def validate_frontier(self):
        if self.frontier_share > 0 and (self.selection != "puct" or self.puct_scope != "world" or not self.level_key):
            raise ValueError('frontier_share needs selection = "puct", puct_scope = "world" and a level_key')
        if self.draw_level_factor > 0 and (self.selection != "puct" or self.puct_scope != "world" or not self.level_key):
            raise ValueError('draw_level_factor needs selection = "puct", puct_scope = "world" and a level_key')
        if self.drop_died and not self.death_key:
            raise ValueError("drop_died needs a death_key")
        if self.fill_worlds and (self.selection != "puct" or self.puct_scope != "world" or self.max_roots is None):
            raise ValueError('fill_worlds needs selection = "puct", puct_scope = "world" and max_roots')
        if self.level_patience_factor > 1 and not self.level_key:
            raise ValueError("level_patience_factor needs a level_key")
        if self.world_patience_levels is not None and (not self.world_patience_levels or min(self.world_patience_levels) < 1):
            raise ValueError("world_patience_levels needs at least one entry, each at least 1")
        if self.world_patience_levels and len(self.world_patience_levels) > 1 and not self.level_key:
            raise ValueError("world_patience_levels with more than one entry needs a level_key")
        return self

    archive_size: int = Field(256, ge=1)
    """`puct`: nodes kept, the best by value; the saved games of the others are deleted."""

    depth_key: str | None = None
    """`puct_scope = "world"`: the entry of the env's segment info that says how far down a branch's game is
    (craftax-env: `depth_progress`). An expansion with a branch further down than any branch of its world so far
    counts as progress for `world_patience`, like a new best value. None: only the value counts."""

    value_key: str | None = None
    """`puct`: the entry of the env's segment info (`trace.info[info_key]`) that values a node's state
    (craftax-env: `search_value`). None, or an episode without it: the branch's reward."""

    info_key: str = "crafter"
    """The `trace.info` entry the env fills with `continues`, `state_path`, `summary`, ...
    A root task's `info["segments"]["info_key"]` (craftax-env sets it) takes precedence."""

    state_dir: str | None = None
    """The env's state directory, for the sweep of files nothing references any more
    (stale-cancelled groups never report); unset: no sweep."""

    sweep_after_s: float = Field(7200.0, gt=0)

    summary_header: str = (
        "You are continuing a game already in progress. Below are the notes you wrote at the end "
        "of the previous segment of this same game; the world, your inventory and your achievements "
        "are exactly as you left them."
    )
    """Introduces the summary in a child's system prompt (the env's CONTINUATION_HEADER). A root
    task's `info["segments"]["continuation_header"]` (craftax-env sets it) takes precedence."""


TaskSamplerConfig: TypeAlias = Annotated[
    StandardSamplerConfig | DifficultyPoolSamplerConfig | TreeSamplerConfig,
    Field(discriminator="type"),
]


class AdvRangeGateConfig(BaseConfig):
    type: Literal["advantage_range"] = "advantage_range"

    reject_min: float = 0.0
    reject_max: float = 0.0

    @model_validator(mode="after")
    def validate_range(self):
        if self.reject_min > self.reject_max:
            raise ValueError("reject_min must be less than or equal to reject_max")
        return self


AdmissionGateConfig: TypeAlias = AdvRangeGateConfig


class CurriculumConfig(BaseConfig):
    sampler: TaskSamplerConfig = Field(default_factory=StandardSamplerConfig)
    """Task selection policy. The default cycles through the task iterator in source order."""

    gates: dict[str, AdmissionGateConfig] = Field(default_factory=dict)
    """Named admission policies. Every gate observes every finalized group,
    and a group trains only when every gate admits it."""


class TrainSourceConfig(EnvConfig):
    sampling: TrainSamplingConfig = TrainSamplingConfig()
    """Per-env sampling overrides. Unset fields inherit from the group-level train sampling config."""

    ratio: float = Field(1.0, gt=0)
    """Sampling weight for this environment in the buffer. Relative weights are normalized to probabilities across envs (e.g. [1, 1] and [0.5, 0.5] are equivalent). Defaults to 1, i.e. equal weight per env."""

    group_size: int = Field(1, ge=1)
    """Rollouts generated per example for GRPO group-relative advantages. Overrides the
    train group's ``group_size`` for this env, so envs can use different sizes."""

    algo: AlgoConfig = GRPOAlgoConfig()
    """Training algorithm for this env: sampling plus the per-token training signal
    (credit assignment and loss routing, fused — its ``type`` names the algorithm).
    Setting only some params keeps the group's algorithm; a different ``type`` is
    this env's own algorithm."""

    curriculum: CurriculumConfig | None = None
    """User-authored task sampler and admission gates. The default cycles
    through the taskset and admits every finalized group."""

    @model_validator(mode="after")
    def validate_policy_sampling(self):
        if self.algo.sampling.source != "policy":
            return self
        # The source owns the distribution replayed by the trainer; agents may
        # change generation limits and rendering without changing that distribution.
        agent_options = {"max_tokens", "reasoning_effort", "chat_template_kwargs"}
        supported = (
            agent_options
            | TrainSamplingConfig.model_fields.keys()
            | {"min_p", "logprobs", "return_token_ids", "cache_salt"}
        )
        sampling = vf.SamplingConfig(**self.sampling.model_dump(exclude_none=True))
        if unsupported := sampling.model_dump(exclude_none=True).keys() - supported:
            raise ValueError(
                f"Policy source '{self.resolved_name}' has unsupported sampling parameters: {sorted(unsupported)}"
            )
        for name, agent in agent_config_fields(self.env).items():
            if agent.sampling is None:
                continue
            if unsupported := agent.sampling.model_dump(exclude_unset=True).keys() - agent_options:
                raise ValueError(
                    f"Agent '{name}' in policy source '{self.resolved_name}' sets sampling {sorted(unsupported)}. "
                    "Set distribution parameters on the source's sampling config; agent sampling only supports "
                    f"{sorted(agent_options)}."
                )
        return self


class EvalSourceConfig(EnvConfig):
    sampling: vf.SamplingConfig = vf.SamplingConfig()
    """Per-env sampling overrides. Unset fields inherit from the group-level eval sampling config."""

    group_size: int = Field(1, ge=1)
    """Rollouts generated per example. Used for pass@k estimation (e.g. ``group_size=8`` enables pass@1 through pass@8)."""


class OnlineEvalSourceConfig(EvalSourceConfig):
    """An eval source of a training run: evaluated on a step interval."""

    interval: int = Field(100, ge=1)
    """Step interval at which to evaluate this env."""


class SourceGroupConfig(BaseConfig):
    """A list of sources plus defaults for them.

    Any field that both the group and its source type declare (``env``, ``sampling``,
    ``select``, ``group_size``, ...) is a default. Before validation, each source gets
    the group's value for every such field that the group sets:

    - a field the source sets itself keeps the source's value;
    - a nested block is filled in key by key (``vf.merge_defaults``);
    - a block with a different ``type``/``id`` (e.g. another ``algo``) is the source's
      alone.

    A field the group leaves unset is not passed on, so each group field must default
    to the same value as the source field it feeds."""

    env: vf.SharedEnvConfig = vf.SharedEnvConfig()
    """Env knobs that every source inherits: the fields every env and taskset has, such
    as ``retries`` and ``timeout``."""

    @model_validator(mode="before")
    @classmethod
    def inherit_group_defaults(cls, data: Any) -> Any:
        """Pass the group's set defaults down into each raw source."""
        if not isinstance(data, dict) or not isinstance(data.get("source"), list):
            return data
        (source_type,) = get_args(cls.model_fields["source"].annotation)
        defaults: dict[str, Any] = {}
        for name, field in cls.model_fields.items():
            if name == "source" or name not in source_type.model_fields:
                continue
            is_set, raw = raw_field(data, name, field)
            if not is_set:
                continue
            try:
                defaults[name] = TypeAdapter(field.rebuild_annotation()).validate_python(raw)
            except ValidationError:
                continue  # the group field reports its own errors once, not once per source
        data["source"] = [
            inherit_defaults(defaults, source) if isinstance(source, dict) else source for source in data["source"]
        ]
        return data


class TrainConfig(SourceGroupConfig):
    source: list[TrainSourceConfig] = Field(default_factory=list)
    """Training sources."""

    sampling: TrainSamplingConfig = TrainSamplingConfig()
    """Sampling that every training source inherits."""

    select: vf.SelectConfig = vf.SelectConfig()
    """Task selection that every training source inherits."""

    group_size: int = Field(1, ge=1)
    """Rollouts generated per example that every training source inherits unless it
    sets its own. ``batch_size`` must be divisible by every source's group size."""

    algo: AlgoConfig = GRPOAlgoConfig()
    """Training algorithm that every training source inherits. Defaults to ``grpo``."""

    @model_validator(mode="after")
    def validate_unique_env_names(self):
        env_names = [env.resolved_name for env in self.source]
        duplicates = [n for n in env_names if env_names.count(n) > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate training environment names: {set(duplicates)}. Each env must have a unique name."
            )
        return self


class EvalSourcesConfig(SourceGroupConfig):
    """Eval sources and the defaults they inherit."""

    source: list[EvalSourceConfig] = Field(default_factory=list)
    """Evaluation sources."""

    sampling: vf.SamplingConfig = Field(default_factory=vf.SamplingConfig)
    """Sampling that every eval source inherits; can differ from training sampling."""

    select: vf.SelectConfig = vf.SelectConfig()
    """Task selection that every eval source inherits, e.g. ``limit = 128`` to evaluate
    128 tasks of each taskset."""

    group_size: int = Field(1, ge=1)
    """Rollouts per example that every eval source inherits."""

    @model_validator(mode="after")
    def validate_non_empty_sources(self):
        if not self.source:
            raise ValueError(
                "At least one eval source is required. Add a source block "
                "(e.g. [[source]] or [[orchestrator.eval.source]]) or drop the eval block entirely to disable eval."
            )
        return self

    @model_validator(mode="after")
    def validate_unique_env_names(self):
        env_names = [source.resolved_name for source in self.source]
        duplicates = [n for n in env_names if env_names.count(n) > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate evaluation environment names: {set(duplicates)}. Each env must have a unique name."
            )
        return self


class ScheduledEvalConfig(EvalSourcesConfig):
    """Eval sources evaluated on a step interval next to training."""

    source: list[OnlineEvalSourceConfig] = Field(default_factory=list)
    """Evaluation sources, each with its own step interval."""

    interval: int = Field(100, ge=1)
    """Step interval that every eval source inherits."""

    skip_first_step: bool = False
    """If True, skip the startup eval that otherwise runs before any
    train rollouts."""

    retrigger_on_resume: bool = False
    """If True, re-trigger evals at the checkpoint step on resume (e.g. after a
    crash that left in-flight evals unfinished). By default, assumes a clean
    exit where all evals already completed."""

    @property
    def intervals(self) -> dict[str, int]:
        """Step interval per eval env, by resolved name."""
        return {source.resolved_name: source.interval for source in self.source}


class RLOnlineEvalConfig(ScheduledEvalConfig):
    """The ``[orchestrator.eval]`` block: online evals against the orchestrator's
    inference pool, on the policy the train rollouts see."""


class CheckpointConfig(BaseConfig):
    interval: int | None = Field(None, ge=1)
    """Step interval at which to save the orchestrator checkpoint."""


class ConcurrencyConfig(BaseConfig):
    """Adaptive in-flight concurrency control. The orchestrator sizes the
    in-flight episode cap from engine KV pressure; these fields only bound and
    seed it."""

    initial_inflight: int | None = Field(None, ge=1)
    """Optional initial in-flight episodes to start from. Set it when a good value is known to skip the initial ramp; otherwise auto-derive a pessimistic bound at runtime."""

    min_inflight: int = Field(1, ge=1)
    """Minimum number of in-flight episodes. Set ``min_inflight = max_inflight`` to recover fixed concurrency."""

    max_inflight: int | None = Field(1024, ge=1)
    """Maximum number of in-flight episodes. Set it to avoid runaway concurrency, especially to limit other external resources (e.g. sandboxes). None removes the ceiling."""

    @model_validator(mode="after")
    def validate_bounds(self):
        if self.max_inflight is not None:
            if self.initial_inflight is not None and self.initial_inflight > self.max_inflight:
                raise ValueError("concurrency.initial_inflight must not exceed concurrency.max_inflight")
            if self.min_inflight > self.max_inflight:
                raise ValueError("concurrency.min_inflight must not exceed concurrency.max_inflight")
        return self


# Top-k injected on truncated policy sampling that has none, and the hard upper
# bound for explicit top-k. vLLM's native sampling-mask capture requires a
# per-request top_k > 0 to bound mask sizes, and the trainer pads each micro
# batch's masks to the largest sampling mask, so the bound also caps trainer
# mask tensors. Large enough that a 0.95-0.99 nucleus rarely reaches it (the
# sampling policy is essentially unchanged).
TRAIN_TOP_K_BOUND = 512


class OrchestratorControlConfig(ControlConfig):
    port: int = Field(8041, ge=1, le=65535)
    """Port the control API listens on, next to the trainer's 8040 on a single node."""


class OrchestratorConfig(BaseConfig):
    model: ModelConfig = ModelConfig()
    """The model being trained: its model fields plus the client of the live
    vLLM deployment (``[orchestrator.model] name = ...`` with
    ``[orchestrator.model.client]``). Algorithm components reference it as
    ``"policy"``."""

    train: TrainConfig = TrainConfig()

    tokenizer: TokenizerConfig = TokenizerConfig()

    renderer: RendererConfig = AutoRendererConfig()
    """Typed renderer config (``renderers.RendererConfig`` discriminated union), required —
    training is renderer-only. Defaults to ``"auto"``, which resolves from
    ``tokenizer.name_or_path`` via ``MODEL_RENDERER_MAP``. RL/OPD roll out through the renderer
    client; SFT uses it to backfill tokens for its chat-completions teacher."""

    eval: RLOnlineEvalConfig | None = None
    """Evaluation configuration."""

    log: LogConfig = LogConfig()

    env_vars: EnvVars = {}
    """Extra environment variables for the orchestrator process(es). Merged on top of the launcher defaults."""

    monitors: TrainMonitorsConfig = TrainMonitorsConfig()
    """Metric monitors (``monitors.wandb``, ``monitors.file``, ``monitors.prime``)."""

    collect_inference_metrics: bool = True
    """Mirror inference-server metrics to W&B (requires wandb). The ``/metrics`` poll itself always runs — it feeds the concurrency controller."""

    inference_metrics_roles: list[Literal["prefill", "decode"]] | None = None
    """Role for each policy admin client when collecting P/D inference metrics."""

    ckpt: CheckpointConfig | None = None
    """Checkpoint configuration."""

    resume: ResumeConfig | None = None
    """Resume the orchestrator from a checkpoint. None starts from scratch; an empty block resumes from the latest checkpoint, ``resume.step`` from that step, ``resume.dir`` from an external checkpoint step directory. Without ``ckpt`` the run loads but saves no new checkpoints."""

    weight_broadcast: WeightBroadcastConfig = FileSystemWeightBroadcastConfig()
    """Transport used to receive updated weights from the trainer."""

    rollout_transport: TransportConfig = ZMQTransportConfig()
    """Transport used to ship rollouts from orchestrator to trainer."""

    output_dir: Path = Field(default_factory=default_output_dir)
    """Directory to write outputs to — checkpoints, weights, rollouts, and logs are written as subdirectories. Shared with the trainer; should be a persistent directory with enough disk space and unique per experiment running on a single node. Defaults to ``$PRL_OUTPUT_DIR`` if set, else ``outputs``."""

    dispatch_per_minute: int | None = Field(None, ge=1)
    """Rate limit on episode dispatch, shared by train and eval: at most this many episodes start per minute. Each episode counts once, so a group of ``group_size`` episodes counts ``group_size`` times. Recommended for sandbox-backed environments to pace provisioning during autoscaling. None disables it."""

    batch_size: int = Field(128, ge=1)
    """Samples to train on per step."""

    constant_trainer_batch_size: bool = True
    """Require each batch to reach its effective sample target."""

    concurrency: ConcurrencyConfig = ConcurrencyConfig()
    """Adaptive in-flight concurrency control (``[orchestrator.concurrency]``)."""

    seq_len: int = 2048
    """Training sequence length. Shorter samples are padded; longer samples are truncated."""

    num_train_workers: int = Field(1, ge=1)
    """Trainer data-parallel world size (trainer world size // cp). The orchestrator packs one micro-batch list per DP rank, so this must match the trainer topology. Auto-filled by the ``rl`` entrypoint; set explicitly for standalone orchestrator runs."""

    pad_to_multiple_of: int = Field(1, ge=1)
    """Pad each packed micro batch to a multiple of this value (the trainer's cp degree). Auto-filled by the ``rl`` entrypoint; set explicitly for standalone orchestrator runs with cp > 1."""

    max_steps: int | None = None
    """Maximum training steps. If None, runs indefinitely."""

    max_off_policy_steps: int = Field(8, ge=0)
    """Maximum staleness of a trained rollout: the version a batch trains on (v{step-1}) minus the oldest version that generated the rollout (a rollout can span several weight updates), queue time included. Episodes past the bound are dropped, in-flight and queued; a group shares one dispatch version, so its episodes age out together. Higher values yield better throughput at the cost of off-policy noise."""

    heartbeat: HeartbeatConfig | None = None
    """BetterStack heartbeat configuration for monitoring training progress."""

    control: OrchestratorControlConfig | None = None
    """Serve the orchestrator's control API (pause at a step the trainer accepted). If None, it
    takes no control requests."""

    @model_validator(mode="after")
    def auto_setup_tokenizer(self):
        if self.tokenizer.name is None:
            self.tokenizer.name = self.model.name
        if self.tokenizer.trust_remote_code is None:
            self.tokenizer.trust_remote_code = self.model.trust_remote_code
        return self

    @model_validator(mode="after")
    def auto_setup_prime_monitor_name(self):
        """Default ``monitors.prime.name`` to the W&B run name when monitoring
        is enabled and the user hasn't named the platform run explicitly."""
        if self.monitors.prime is None or self.monitors.prime.name is not None:
            return self
        if self.monitors.wandb is not None and self.monitors.wandb.name:
            self.monitors.prime.name = self.monitors.wandb.name
        return self

    @model_validator(mode="after")
    def validate_env_algorithms(self):
        """Let each algorithm reject environments it cannot score correctly."""
        for env_cfg in self.train.source:
            env_cfg.algo.validate_env(env_cfg.env)
        return self

    @model_validator(mode="after")
    def validate_loss_aggregation(self):
        """The trainer divides the rl loss by the batch's summed rl weights, so token-mean (weight
        1 per token) and prompt-mean (weight 1 per group) envs can't share a batch."""
        algos = [env.algo for env in self.train.source if env.algo.action_loss_type == "rl"]
        aggregations = {algo.loss_aggregation if isinstance(algo, GRPOAlgoConfig) else "token" for algo in algos}
        if len(aggregations) > 1:
            raise ValueError(
                "All train envs with an rl loss must use the same loss_aggregation: a prompt-mean group "
                "would weigh as much as a single token of a token-mean env."
            )
        return self

    @model_validator(mode="after")
    def setup_truncated_sampling(self):
        """Truncated policy sampling trains with sampling replay (rollout
        logprobs are renormalized — see docs/inference.md, Sampling Replay).
        Owned here: every truncating config gets a top-k bound (bounds the sampling
        masks); opd/opsd is rejected (full-vocab prefill refs would mix
        normalizations). Frozen-source envs sample externally and are exempt."""
        policy_samplings = [env.sampling for env in self.train.source if env.algo.sampling.source == "policy"] or (
            [self.train.sampling] if not self.train.source else []
        )
        truncating = [sampling for sampling in policy_samplings if sampling.truncates_distribution()]
        if not truncating:
            return self

        if any(sampling.temperature == 0 for sampling in truncating):
            raise ValueError(
                "Truncated train sampling (top_p/top_k) requires temperature > 0: greedy sampling has "
                "no truncated distribution to replay, and the inference server rejects such requests "
                "while sampling-mask capture is on."
            )

        oversized = [sampling.top_k for sampling in truncating if (sampling.top_k or 0) > TRAIN_TOP_K_BOUND]
        if oversized:
            raise ValueError(
                f"Truncated train sampling with top_k = {max(oversized)} exceeds the sampling-replay "
                f"bound ({TRAIN_TOP_K_BOUND}): the trainer pads each micro batch's masks to the largest "
                f"sampling mask, so unbounded masks blow up trainer memory. Use top_k <= {TRAIN_TOP_K_BOUND}."
            )

        unbounded = [sampling for sampling in truncating if sampling.top_k is None]
        if unbounded:
            warnings.warn(
                f"Truncated train sampling: defaulting top_k = {TRAIN_TOP_K_BOUND} so every sampling mask is "
                "bounded and sampling replay stays exact. Set top_k explicitly to override.",
                stacklevel=2,
            )
            for sampling in unbounded:
                sampling.top_k = TRAIN_TOP_K_BOUND

        algos = [env.algo for env in self.train.source] or [self.train.algo]
        if any(algo.type in ("opd", "opsd") for algo in algos):
            raise ValueError(
                "opd/opsd is not supported with truncated train sampling: reference logprobs are full-vocab "
                "prefill scores while trainer logprobs are renormalized over the sampling mask, biasing the "
                "ref_kl term. Remove the truncation (top_p/top_k) or the opd/opsd algo."
            )

        return self

    @property
    def any_policy_sourced(self) -> bool:
        """True when at least one train env samples rollouts from the live policy."""
        return any(env.algo.sampling.source == "policy" for env in self.train.source)

    @model_validator(mode="after")
    def validate_renderer_auto_resolves(self):
        """Reject the silent DefaultRenderer fallback at config time.

        When ``renderer.name='auto'`` and the model isn't in
        ``MODEL_RENDERER_MAP``, ``create_renderer`` would fall back to
        ``DefaultRenderer``. That fallback doesn't fix the
        position-dependent chat-template bug the renderer client exists
        to solve, and rejects envs that pass tools (the rollout dies
        with "RendererPool does not support tools") unless
        ``DefaultRendererConfig.tool_parser`` is configured. Surface at
        config time so ``--dry-run`` reports the error.
        """
        if self.renderer.name != "auto":
            return self
        from renderers.base import MODEL_RENDERER_MAP

        model_id = self.tokenizer.name or self.model.name
        if model_id in MODEL_RENDERER_MAP:
            return self
        raise ValueError(
            f"orchestrator.renderer.name='auto' but "
            f"{model_id!r} is not in renderers.base.MODEL_RENDERER_MAP, so it "
            f"would silently fall back to DefaultRenderer. Pick one: "
            f"(a) [orchestrator.renderer] name='default' — for fine-tunes / "
            f"vendored mirrors with custom chat templates (DefaultRenderer "
            f"calls apply_chat_template); set tool_parser=<name> if the env "
            f"uses tools. "
            f"(b) [orchestrator.renderer] name=<model-specific renderer> — "
            f"if {model_id!r} is template-identical to a mapped family "
            f"(and ideally also add it upstream to "
            f"renderers.base.MODEL_RENDERER_MAP)."
        )

    @model_validator(mode="after")
    def resolve_batching(self):
        group_sizes = [source.group_size for source in self.train.source] or [self.train.group_size]
        if any(self.batch_size % size for size in group_sizes):
            raise ValueError(
                f"Batch size {self.batch_size} must be divisible by every train source's group_size {sorted(set(group_sizes))}"
            )

        for field in ("max_inflight", "initial_inflight"):
            value = getattr(self.concurrency, field)
            if value is not None and value < max(group_sizes):
                raise ValueError(
                    f"concurrency.{field} must be at least the largest train group_size ({max(group_sizes)})"
                )

        return self

    @model_validator(mode="after")
    def resolve_env_config(self):
        """Set vLLM sampling defaults on each train env from top-level fields."""
        for env in self.train.source:
            # Policy-sourced rollouts hit our vLLM server; frozen-sourced
            # rollouts may hit external OAI endpoints that reject these knobs.
            if env.algo.sampling.source == "policy":
                env.sampling.extra_body.setdefault("top_k", -1)
                env.sampling.extra_body.setdefault("min_p", 0.0)
                env.sampling.extra_body.setdefault("return_token_ids", True)
        return self

    @model_validator(mode="after")
    def validate_policy_top_k_consistency(self):
        """Require one top-k capture mode across the live policy server."""
        policy_sources = [env for env in self.train.source if env.algo.sampling.source == "policy"]
        enabled = [env for env in policy_sources if env.sampling.top_k is not None]
        disabled = [env for env in policy_sources if env.sampling.top_k is None]
        if enabled and disabled:
            names = ", ".join(env.resolved_name for env in disabled)
            raise ValueError(
                "Live-policy train sources cannot mix top_k > 0 and top_k = -1 because "
                "sampling-mask capture is engine-wide. Set top_k > 0 for these sources: "
                f"{names}."
            )
        return self

    @property
    def env_sources(self) -> list[tuple[str, EnvConfig]]:
        """Every ``(split, source)`` this run pulls from, train first then eval — the
        order that fixes each source's deterministic env-server port."""
        sources: list[tuple[str, EnvConfig]] = [("train", source) for source in self.train.source]
        if self.eval is not None:
            sources += [("eval", source) for source in self.eval.source]
        return sources

    @property
    def env_addresses(self) -> dict[tuple[str, str], str | None]:
        """Where each source's env server lives, keyed by ``(split, resolved_name)``: the
        source's own ``serve.address`` when set (an externally managed server), else None —
        the launcher spawns the server, which binds an OS-assigned port and publishes it
        to the source's address file for the orchestrator to pick up."""
        return {(split, source.resolved_name): source.serve.address for split, source in self.env_sources}
