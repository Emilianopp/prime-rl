#!/bin/bash
#   2026-12-12 PAIR_SLOT / PAIR_GPUS / VENV_STAGED / NO_TRAINER (jobs/craftax.pair.<cluster>.sbatch: two no-trainer runs on one node)
#   2026-12-10 TORCH_RETRY=1  a failed PLACE_TORCH says why and to try another cell (env.torch_retry; code >= 230a5b769)
#   TORCH_FEEDBACK=1  the feedback of the action that takes a torch holder into the dark (view more than half unlit, or every
#                      cell of it unlit) names PLACE_TORCH and its rule, once per entry; nothing about unseen cells
#                      (env.torch_feedback, trunk 512e7cd38; needs FEEDBACK=1)
#   TRAJECTORY_CHOICE_WEIGHT=w  the judge's choice grade counts w times in the trajectory term, the other grades once
#                      (env.trajectory_choice_weight, trunk 9815bb1b5; 3 with the full view: choice is half of the term)
#   TRAJECTORY_FULL=1  the trajectory judge is told the whole game (goal table, true places, where each branch stands, the way-down line)
#                      and grades advance, choice, safety, prospect (env.trajectory_full, trunk 733b7c800); JUDGE_SEARCH_WEIGHT=w adds
#                      w x prospect to the search value (env.judge_search_weight)
#   2026-12-09 SEARCH_VITALS_WEIGHT=w  the search value loses w x how drained the saved game is (0 healthy .. 1 health <= 2 with a
#     vital at 0; env.search_vitals_weight): which saves the tree expands and keeps, not the reward
#   2026-12-10 PLAN_PLACES=1  the game corrects made-up places in the PLAN before the notes are handed on (env.plan_places)
#   2026-12-10 PLAN_NO_DEFAULT_DIRECTION=1  the notes request seeds no compass direction (env.plan_no_default_direction)
#SBATCH --job-name=wm-jboard
#SBATCH --time=2:59:00
#SBATCH --signal=B:USR1@600  # 10 min before the limit: stop rl, then the copy-back below still runs
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# craftax.eval.mila.sbatch (2026-12-13, user: "proper eval ... what the non-training job is doing, but with only one GPU"):
# fir's jobs/craftax.deepmem.alliance.sbatch (12-13) with Mila paths, the eval partition/GPU, and two knobs:
#   MODEL=<dir>      the policy: a model dir the inference server loads (jobs/eval-1213/export: a trainer checkpoint exported
#                    over the base snapshot); unset = the base Qwen3.5-4B. Passed as --model.name.
#   TRAIN_SEED=s     the worlds: seeds s, s+1, ... (env.taskset.seed; ported from the Mila copy). Eval uses held-out seeds.
# Run with NO_TRAINER=1 (code with PRL_NO_TRAINER: wt-roots-2741257f1 / 1563a6381). Launcher: jobs/eval-1213/submit.sh.
# 2026-12-09: keyed / world memory knobs, the world-memory copy on a resume and KEEP_JUDGE_GROUPS ported from rorqual's copy (port_wm.py): STATE_WARNING KEYED_RECORD KEYED_NOTES KEYED_MEMORY TRAJECTORY_ATTEMPTS WORLD_KEYS WORLD_MEMORY WORLD_LESSONS WORLD_PINS MEMORY_LINE_TOKENS WORLD_LESSON_GATE WORLD_VOTES WORLD_MAP MEMORY_AFTER_NOTES MEMORY_ON_DEATH MEMORY_ON_DEATH_DROPS DEATH_MEMORY_CREDIT
# Craftax RL (configs/craftax/rl.toml: Qwen3.5-4B on SGLang, 2 trainer + 2 inference
# GPUs, inline-chat harness, full Craftax with GlyphBench's glyph observations, reward =
# Craftax return / 226). The counterpart of crafter.sbatch, same run-dir handling.
# ARM: sglang | sessions | kve | kve-dense | kve-summary | vllm
#   sglang     = full context, the config as written (the control)
#   sessions   = one streaming session per trace, no eviction
#   kve        = configs/craftax/kve-qwen35.toml (sessions + eviction + hybrid-model flags)
#   kve-dense  = eviction at rollout, trainer ignores kv_death (negative control)
#   vllm       = --inference.backend vllm on the same config (untested)
#   kve-summary = configs/craftax/kve-summary.toml: segment tree RL (arm A0: progress only), r50-1
#                window, thinking off, ~64k-position segments (SEGMENT_TOKENS, default the config's
#                64000; SEGMENT_TURNS backstop 200), tree sampler (TREE_DEPTH 10, KEEP_BRANCHES 1),
#                per-term GRPO, notes turn masked (TRAIN_ON_NOTES=1: trained). Saved games under
#                $RUN/states. JUDGE_BACKEND=capi|openai adds the notes judge (arm A1; JUDGE_MODEL,
#                JUDGE_MODE single|group, NOTES_WEIGHT 0.5); ADHERENCE_WEIGHT=0.25 adds adherence (arm C).
#                CODE_FACTS=1 (the game writes the facts, FINDINGS_WEIGHT 0.3) and the 2026-11-04 reward
#                (docs/craftax-reward-v2.md; each knob written only when set): NOTES_JUDGE rank|verdict,
#                JUDGE_WEIGHT (0.5), FALSE_PENALTY (0.2), ADHERENCE_MODE code|judge, STATE_WEIGHT.
#                WIDTH=n: branches per node (group_size and env.judge_group_size; the config says 4).
#   sbatch craftax.sbatch ARM [STEPS] [BATCH] [INFLIGHT]
# Defaults are a small first run (2 steps x 64 episodes, 64 in flight). Env: EP_STEPS
# (model turns per episode, default 100, ~600 tokens a turn; ~30 for a smoke run), CTX
# (seq_len + max_model_len, default the config's 65536; the player's token ceiling
# follows at CTX - TURN_TOKENS - 512: SGLang refuses a turn whose context plus max_new_tokens passes
# max_model_len, fir job 1647634 lost 91 traces with TURN_TOKENS=2048 under the old CTX - 1536), MAX_TURNS/STRIDE (kve window), EXTRA_ARGS (more `rl` flags).
# Game settings, each off (the env's default) unless set, one per run:
#   CONTINUOUS=1   death respawns the player (no turn limit stated, reward = achievements / 226)
#   SAFE_RADIUS=n  with CONTINUOUS: respawn with no hostile within n tiles
#   DEATH_PENALTY=x  subtracted from the reward per death
#   FORFEIT_PENALTY=p  a reply with no valid action gets min(advantage, 0) - p on its tokens (needs code >= 4f4f691e0)
#   VALID_ACTION_BONUS=b  a game turn that played an action gets advantage + b on its tokens (needs code with env.valid_action_bonus)
#   VALID_ACTION_EFFECTIVE=1  pay that bonus only to replies with an action that did something (needs code with env.valid_action_bonus_effective)
#   VALID_ACTION_PER_ACTION=1  pay that bonus per action that did something: bonus * useful / MAX_ACTIONS (needs env.valid_action_bonus_per_action)
#   VALID_ACTION_USEFUL_SHARE=1  pay that bonus by the share of a reply's actions that did something: bonus * useful / played, the same maximum for 1 or 4 actions (needs env.valid_action_bonus_useful_share)
#   WORLD_CULL_EVERY=n WORLD_CULL_MIN=g  every n training steps drop the worst world (deepest floor held, tech tier,
#                   depth progress, best value) that has had g expansions of its own and none in flight (needs world_cull_every)
#   RULE_BOOK=1 (+ RULE_SHOW_SHARE, RULE_WEIGHT) / WORLD_BRIEF=1 (2026-12-14, branch craftax-judge-memory, docs/craftax-judge-memory.md): the judge-written rule book and world brief
#   MEMORY_WRITER=policy (2026-12-15, branch craftax-4b-memory): the playing model writes the rule and the brief in one more reply (+ WRITE_WEIGHT, WRITE_JUDGE_CALLS, WRITE_PENALTY = what a -1 costs, default 1; the write term is absolute: absolute_terms = ["write"]); PLAN_NEXT=1: the notes' plan is paid for its next step
#   JUDGE_WRITE_SHARE / JUDGE_WRITE_EFFORT (the memory writer's call), NOTES_STATE=1 (notes = PLAN + STATE), PLAN_BRIEF=1 (plan check against the brief); a resume copies states/rule_book and states/world_brief
#   JUDGE_FALLBACK_BACKEND=claude_cli|codex_cli|capi (+ JUDGE_FALLBACK_MODEL, JUDGE_FALLBACK_COOLDOWN s): the judge's fallback when a call fails
#   MISSING_NOTES_PENALTY=p  a notes reply the notes check refuses gets min(advantage, 0) - p (needs code with env.missing_notes_penalty)
#   STATE_SURFACE_ONLY=1  the tools-held `state` term only for segments that start on F0 (2026-12-23, needs code cdbd7dfed+)
#   DEPTH_WEIGHT=w  a code `depth` term: kills toward the ladder + DEPTH_DESCENT_POINTS (4) per floor ended deeper + DEPTH_REACH_POINTS (2) per floor reached and lost
#   DEATH_WEIGHT=w  a `deaths` reward term (minus the deaths in the segment) with weight w (needs code with env.death_weight)
#   NOTES_FINDINGS=0  notes ask for PLAN and SURVIVAL only, no FINDINGS (needs code >= bbdd5d1cf); ADHERENCE_MODE=target scores progress toward the parent plan target
#   ACTION_RETRY=n  re-ask up to n times (64-token cap) for the action tag before forfeiting a turn (needs code >= cbc3dc280)
#   SELECTION=puct  tree sampler picks the next node from one archive by the PUCT rule (needs code with sampler.selection);
#                   PUCT_C (1), FRESH_SHARE (0.5: share of expansions that start a new world), ARCHIVE_SIZE (256), PUCT_KEEP (2 branches kept per expansion)
#                   PUCT_WORLDS=<n> worlds in the archive (expansions are spread evenly over them), WORLD_PATIENCE (8: a world leaves after
#                   this many expansions without a new best value), PUCT_SCOPE=archive for one rule over all worlds
#   FEEDBACK=1     the [Message] block says what each action did
#   MAX_ACTIONS=n  actions the model may chain in one reply
#   VISIBLE_LIST=1  a [Visible] block after each [Grid]: on-screen things with F<floor> (row,col) (needs code with taskset.visible_list)
#   RECIPES=1      the crafting rules in the system prompt + the reason for a failed craft/placement (needs code >= 8b58f939d)
#   NO_THINKING=1  GlyphBench's action-only reply format (no reasoning text)
#   THINKING=1     native thinking on (enable_thinking = true; the config has it off), thoughts retained
#   MAX_ROOTS=<n>  tree sampler: play at most n worlds at once (a free slot waits for one of them), so they go deeper
#   DEPTH_SCHEDULE='[[0,10],[50,25],[100,50]]'  tree sampler: a depth cap that grows with training ([[step, cap], ...]);
#                  each world keeps the cap of the step it started at; TREE_DEPTH before the first entry
#   FORFEIT_MODE=noop  a reply without a valid action plays NOOP, so the world moves on (GlyphBench's Pro harness);
#                  default freeze: the turn counts and the world does not move (GlyphBench's Basic eval)
#   OUT_ROOT=<dir> run outputs under <dir>/craftax-<arm>/<jobid> instead of $SCRATCH/factory/runs
# Reward options (2026-11-07, need prime-rl >= the commit that adds them; off when unset):
#   ADHERENCE_GATED=1   code-mode adherence = parent plan score x adherence score
#   NOTES_ON_ACTIONS=0  with notes not trained, keep the notes term off the action tokens
# Checkpoint and resume (2026-11-07):
#   CKPT_DIR=<dir>   resumable checkpoints: the trainer (weights + optimizer) to <dir>/checkpoints/step_N every
#                    CKPT_EVERY (10) steps, the last 2 and every 50th kept; the orchestrator's half (progress + the
#                    tree sampler) and the saved games are synced to $OUT/run every 2 min. Written to $OUT/ckpt_dir.txt.
#                    A fresh run needs a new or empty CKPT_DIR (rl --clean deletes the whole dir on a fresh run).
#   RESUME_FROM=<a previous run's $OUT>  continue it: the newest step with both halves (RESUME_STEP picks one;
#                    RESUME_CKPT = its CKPT_DIR when it has no ckpt_dir.txt) is merged into one step dir, the saved
#                    games its tree points at are copied into this job's state dir (paths rewritten), and rl gets
#                    --resume.dir; a step with missing pieces falls back to the next older one. Use the same knobs as
#                    the run being continued and STEPS > the resume step (it is the absolute last step). CKPT_DIR defaults
#                    to the source's dir; there, steps newer than the resumed one are moved to <dir>/stale-<jobid>/.
#                    Assumes keep = 1 (KEEP_BRANCHES); RESUME_HELPER = the remap script if not $AGENT_RL/jobs/resume_remap.py.
#                    Needs prime-rl >= 9acadd809 (tree sampler replays in-flight nodes; older code ends those worlds).
#   TURN_TOKENS=n  max tokens per reply (sampling cap and the budget the system prompt states), default 1024
# Telemetry (jobs/telemetry.sh, into $OUT/telemetry; TELEMETRY=0: off): GPU every 10 s, per-process
# CPU and memory every 15 s; PROFILE_STEPS=N also captures N SGLang forward steps with the torch
# profiler once the decode batch is full (summary: jobs/bench/trace_stats.py).
# GPU_METRICS=1: Nsight Systems hardware counters (SMs active, warp occupancy) of all GPUs every 15 min
# (NSYS = the nsys binary; needs RmProfilingAdminOnly=0; summary: jobs/bench/gpu_metrics.py).
set -u
ARM=${1:-sglang} STEPS=${2:-2} BATCH=${3:-64} INFLIGHT=${4:-64}
MAX_TURNS=${MAX_TURNS:-} STRIDE=${STRIDE:-1} EP_STEPS=${EP_STEPS:-100} CTX=${CTX:-}
CONTINUOUS=${CONTINUOUS:-} SAFE_RADIUS=${SAFE_RADIUS:-} DEATH_PENALTY=${DEATH_PENALTY:-} FORFEIT_PENALTY=${FORFEIT_PENALTY:-} VALID_ACTION_BONUS=${VALID_ACTION_BONUS:-} MISSING_NOTES_PENALTY=${MISSING_NOTES_PENALTY:-} DEATH_WEIGHT=${DEATH_WEIGHT:-} ACTION_RETRY=${ACTION_RETRY:-} NOTES_FINDINGS=${NOTES_FINDINGS:-} FEEDBACK=${FEEDBACK:-} MAX_ACTIONS=${MAX_ACTIONS:-} VISIBLE_LIST=${VISIBLE_LIST:-} NO_THINKING=${NO_THINKING:-} THINKING=${THINKING:-} TURN_TOKENS=${TURN_TOKENS:-} RECIPES=${RECIPES:-}
TELEMETRY=${TELEMETRY:-1} PROFILE_STEPS=${PROFILE_STEPS:-}
CKPT_DIR=${CKPT_DIR:-} CKPT_EVERY=${CKPT_EVERY:-10} RESUME_FROM=${RESUME_FROM:-} RESUME_STEP=${RESUME_STEP:-} RESUME_CKPT=${RESUME_CKPT:-}
RESUME_HELPER=${RESUME_HELPER:-}  # default $AGENT_RL/jobs/resume_remap.py (set below); fir: /project copy while scratch is at its file quota
SELECTION=${SELECTION:-} PUCT_C=${PUCT_C:-} FRESH_SHARE=${FRESH_SHARE:-} ARCHIVE_SIZE=${ARCHIVE_SIZE:-} PUCT_KEEP=${PUCT_KEEP:-} PUCT_SCOPE=${PUCT_SCOPE:-} PUCT_WORLDS=${PUCT_WORLDS:-} WORLD_PATIENCE=${WORLD_PATIENCE:-}
WIDTH=${WIDTH:-} SEGMENT_TURNS=${SEGMENT_TURNS:-} SEGMENT_TOKENS=${SEGMENT_TOKENS:-} TREE_DEPTH=${TREE_DEPTH:-10} KEEP_BRANCHES=${KEEP_BRANCHES:-1} TRAIN_ON_NOTES=${TRAIN_ON_NOTES:-}
DEPTH_SCHEDULE=${DEPTH_SCHEDULE:-} FORFEIT_MODE=${FORFEIT_MODE:-}
case $FORFEIT_MODE in ""|freeze|noop) ;; *) echo "FORFEIT_MODE must be freeze or noop, got $FORFEIT_MODE"; exit 2 ;; esac
case $DEPTH_SCHEDULE in ""|\[*\]) ;; *) echo "DEPTH_SCHEDULE must look like [[0,10],[50,25]], got $DEPTH_SCHEDULE"; exit 2 ;; esac
JUDGE_BACKEND=${JUDGE_BACKEND:-} JUDGE_MODE=${JUDGE_MODE:-single} NOTES_WEIGHT=${NOTES_WEIGHT:-0.5} ADHERENCE_WEIGHT=${ADHERENCE_WEIGHT:-0}
JUDGE_MODEL=${JUDGE_MODEL:-$([ "$JUDGE_BACKEND" = openai ] && echo gemini-3.1-flash-lite || echo gpt-4.1)}
case "$JUDGE_BACKEND:${JUDGE_FALLBACK_BACKEND:-}:${JUDGE_FALLBACK2_BACKEND:-}" in *openai*) [ -z "${GEMINI_API_KEY:-}" ] && [ -r "$HOME/.gemini_key" ] && export GEMINI_API_KEY=$(cat "$HOME/.gemini_key") ;; esac
export SCRATCH=${SCRATCH:?set SCRATCH}
AGENT_RL=$SCRATCH/factory/agent-rl
REPO=${REPO:-$AGENT_RL/prime-rl}  # Mila: the venv of prime-rl/ (code from CODE_REPO)
source "$AGENT_RL/jobs/cluster_env.sh"  # CLUSTER, ONLINE, Alliance toolchain/offline fixes
OUT=${OUT_ROOT:-$SCRATCH/factory/runs}/craftax-$ARM/$SLURM_JOB_ID${PAIR_SLOT:+-$PAIR_SLOT}  # OUT_ROOT: e.g. /project/... when scratch is over quota
mkdir -p "$OUT"
# The run dir lives on node-local disk (scratch mkdir flake), copied back to $OUT/run (minus broadcasts) at exit.
RUN=$OUT/run EPLOG=$OUT/episodes.jsonl
if [ -n "${SLURM_TMPDIR:-}" ]; then RUN=$SLURM_TMPDIR/run${PAIR_SLOT:+-$PAIR_SLOT} EPLOG=$SLURM_TMPDIR${PAIR_SLOT:+/ep-$PAIR_SLOT}/episodes.jsonl; mkdir -p "$(dirname "$EPLOG")"; fi
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1 WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
[ -x "$SCRATCH/bin/uv" ] && export PATH=$SCRATCH/bin:$PATH  # nibi: home is full, a newer uv lives in project space
export HF_HOME=${HF_HOME:-$SCRATCH/cache/huggingface}
# Craftax runs on JAX, on CPU; a step is ~1.5 ms on one thread, and without this every env
# worker sizes XLA's CPU pool to the node.
export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1${XLA_FLAGS:+ $XLA_FLAGS}"

# --- node-local prime-rl venv (scratch cold imports flake), shebangs rewritten ---
VENV=$REPO/.venv
if [ -n "${SLURM_TMPDIR:-}" ]; then
  { [ -n "${VENV_STAGED:-}" ] || local_venv "$REPO/.venv" "$SLURM_TMPDIR/prime-venv"; } && VENV=$SLURM_TMPDIR/prime-venv  # tarball or rsync, timed
  grep -l "^#!$REPO/.venv/bin/python" "$VENV"/bin/* 2>/dev/null | xargs -r sed -i "1s#^\#!$REPO/.venv/bin/python#\#!$VENV/bin/python#"
fi
export UV_PROJECT_ENVIRONMENT=$VENV
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13 PATH=$VENV/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH
# craftax-env is an opt-in editable install (a `uv sync` drops it); importing the constants
# also builds Craftax's texture cache once, before the env workers race to read it (EOFError, job 11456228)
"$VENV/bin/python" -c "import craftax.craftax.constants, craftax_env" || { echo "craftax_env missing: uv pip install --python $REPO/.venv/bin/python -e $REPO/environments/craftax_env"; exit 3; }
if [ -n "${SLURM_TMPDIR:-}" ]; then
  export UV_CACHE_DIR=$SLURM_TMPDIR/uv-cache
  printf '%s\n' '# /// script' '# requires-python = ">=3.10"' '# dependencies = ["openai", "mcp==2.0.0", "httpx", "httpx2", "tenacity", "certifi"]' '# ///' > "$SLURM_TMPDIR/chat_prewarm.py"
  uv sync --script "$SLURM_TMPDIR/chat_prewarm.py" -q --no-config && echo "harness uv env prewarmed"
fi

# --- backend ---
case $ARM in
  vllm) BACKEND=(--inference.backend vllm) ;;
  sglang|sessions|kve|kve-dense|kve-summary)
    [ -n "${VENV_STAGED:-}" ] || local_venv "$AGENT_RL/sglang/.venv" "$SLURM_TMPDIR/sgl-venv" || exit 3
    SGL_PY=$SLURM_TMPDIR/sgl-venv/bin/python
    export PATH=$PATH:$SLURM_TMPDIR/sgl-venv/bin  # ninja for sglang/inductor JIT (not on Alliance hosts)
    export CUDA_HOME=$($SGL_PY -c "import site; print(site.getsitepackages()[0])")/nvidia/cu13
    BACKEND=(--inference.sglang.python "$SGL_PY")
    case $ARM in
      sessions) BACKEND+=(--inference.sglang.sessions true) ;;
      kve) CONFIG=configs/craftax/kve-qwen35.toml
           BACKEND+=(--inference.sglang.eviction.max-turns "${MAX_TURNS:-8}" --inference.sglang.eviction.stride "$STRIDE") ;;
      kve-summary) CONFIG=configs/craftax/kve-summary.toml
                   BACKEND+=(--inference.sglang.eviction.max-turns "${MAX_TURNS:-50}" --inference.sglang.eviction.stride "$STRIDE")
                   # MAMBA_SLOTS=n: DeltaNet state slots per engine (the config's 840 take 39 GB of an 80 GB
                   # GPU, the KV pool keeps 714k tokens); SGLang admits slots/3 running requests.
                   # (rewritten in the config below: an SGLang passthrough field has no CLI flag)
                   # offline cluster: tamia's squid proxy (JUDGE_PROXY) or an ssh SOCKS tunnel (JUDGE_TUNNEL, trillium)
                   if [ -n "$JUDGE_BACKEND" ] && [ "$ONLINE" = 0 ]; then
                     JUDGE_TUNNEL_LOG=$OUT/judge_tunnel.log judge_net || exit 4
                   fi ;;
      kve-dense) CONFIG=configs/craftax/kve-qwen35.toml
                 BACKEND+=(--inference.sglang.eviction.max-turns "${MAX_TURNS:-8}" --inference.sglang.eviction.stride "$STRIDE"
                           --trainer.model.debug.ignore-kv-death true) ;;
    esac
    ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac

# A 2-GPU allocation (e.g. main: --partition=main --gres=gpu:a100l:2 --mem=48G) runs 1 trainer +
# 1 inference GPU, optimizer states on the GPU: unsharded they are ~32 GB, too much host memory at 48G.
# With 2+ trainer GPUs (4-GPU allocation) the sharded optimizer states and the activations stay on the
# GPUs: fir job 1651533 vs 1649552 (4xH100, same shape) trained 9% faster (MFU 47 -> 52%) at a 53.5 GiB
# peak and cut pinned host memory from 77 GB to 1 GB. TRAINER_OFFLOAD=1 keeps the config's offloads;
# TRAINER_OFFLOAD=act keeps the optimizer on GPU but offloads activations (longer seq_len).
GPUS=${PAIR_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)} DEPLOY=()
[ "$GPUS" = 2 ] && DEPLOY=(--deployment.num-train-gpus 1 --deployment.num-infer-gpus 1 --trainer.model.offload none)
[ "$GPUS" -ge 4 ] && [ "${TRAINER_OFFLOAD:-0}" = 0 ] && DEPLOY=(--trainer.model.offload none --trainer.model.ac-offloading None)
[ "$GPUS" -ge 4 ] && [ "${TRAINER_OFFLOAD:-0}" = act ] && DEPLOY=(--trainer.model.offload none)
# INFER_GPUS=n (4+ GPUs): n inference engines and the rest for the trainer (config: 2 + 2). 1 engine holding all
# INFLIGHT sessions needs MAMBA_SLOTS >= 3 x INFLIGHT (idle sessions keep their slots).
[ "$GPUS" -ge 4 ] && [ -n "${INFER_GPUS:-}" ] && DEPLOY+=(--deployment.num-train-gpus $((GPUS - INFER_GPUS)) --deployment.num-infer-gpus $INFER_GPUS)
# NO_TRAINER=1 (no-training ablation, code with PRL_NO_TRAINER): no trainer process, every GPU of the job runs inference
[ -n "${NO_TRAINER:-}" ] && { DEPLOY=(--deployment.num-infer-gpus $GPUS); export PRL_NO_TRAINER=1; echo "NO_TRAINER=1: no trainer, inference on $GPUS GPU(s)"; }
# Trainer speed knobs (2026-11-26 sweep): AC_MODE=full|selective, AC_FREQ=n (checkpoint every n-th block), RESHARD=true|false
[ -n "${AC_MODE:-}" ] && DEPLOY+=(--trainer.model.ac.mode $AC_MODE)
[ -n "${AC_FREQ:-}" ] && DEPLOY+=(--trainer.model.ac.freq $AC_FREQ)
[ -n "${RESHARD:-}" ] && DEPLOY+=(--trainer.model.reshard-after-forward $RESHARD)

# torch.compile caches across jobs: the trainer's first step otherwise compiles cold, ~2 min, and on one
# GPU the cold compile left step 1 at 71.8 GiB instead of 66.4 and step 2 out of memory (bench 11468607:
# 2 of 2 cold runs OOM at the optimizer step, 4 of 4 warm ones fit at 78.2 GiB). The launcher pins
# TRITON_CACHE_DIR to /tmp/triton-$UID; inductor uses /tmp/torchinductor_$USER. One archive per GPU model.
COMPILE_CACHE=$SCRATCH/cache/compile/craftax-$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -c 'A-Za-z0-9\n' '_').tar
[ -f "$COMPILE_CACHE" ] && tar -C /tmp -xf "$COMPILE_CACHE" && echo "compile cache restored from $COMPILE_CACHE ($(du -sh "$COMPILE_CACHE" | cut -f1))"

# CODE_REPO=<a worktree of prime-rl-cx>: run that checkout's code (src, configs, environments, deps via
# its symlinks) with $REPO's venv, as craftax_eval.alliance.sbatch does.
CODE=${CODE_REPO:-$REPO}
if [ "$CODE" != "$REPO" ]; then
  echo "code from $CODE ($(git -C "$CODE" log --oneline -1); $(git -C "$CODE" status --short | grep -c '^ M') modified files), venv from $REPO"
  DEPS_DIR=$CODE/deps
  if [ ! -f "$DEPS_DIR/verifiers/verifiers/v1/memory.py" ]; then
    DEPS_DIR=""
    for _cand in "$AGENT_RL"/wt-perturn/deps "$AGENT_RL"/wt-roots-*/deps "$AGENT_RL"/prime-rl-cx/deps "$AGENT_RL"/prime-rl/deps; do
      if [ -f "$_cand/verifiers/verifiers/v1/memory.py" ]; then DEPS_DIR=$_cand; break; fi
    done
  fi
  if [ -n "$DEPS_DIR" ]; then
    export PYTHONPATH=$CODE/src:$CODE/packages/prime-rl-configs/src:$CODE/environments/craftax_env:$CODE/environments/crafter_env:$DEPS_DIR/verifiers:$DEPS_DIR/renderers${PYTHONPATH:+:$PYTHONPATH}
  else
    export PYTHONPATH=$CODE/src:$CODE/packages/prime-rl-configs/src:$CODE/environments/craftax_env:$CODE/environments/crafter_env${PYTHONPATH:+:$PYTHONPATH}
  fi
  "$VENV/bin/python" -c "import verifiers.v1.memory, craftax_env" || { echo "FATAL: craftax_env or verifiers.v1.memory failed to import under PYTHONPATH=$PYTHONPATH"; exit 3; }
fi
cd "$CODE"
CONFIG=${CONFIG:-configs/craftax/rl.toml}
# per-source env fields have no CLI path (source is a list): rewrite the config
L="s|^env.max_episode_steps = .*|"
TREE_SED=()  # kve-summary: the segment and tree knobs (the game has no clock: max_episode_steps stays 0)
if [ "$ARM" = kve-summary ]; then
  EP_SED="${L}&\nenv.episode_log = \"$EPLOG\"|"
  TREE_SED=(-e "s|^env.state_dir = .*|env.state_dir = \"$RUN/states\"|"
            -e "s|^curriculum.sampler.state_dir = .*|curriculum.sampler.state_dir = \"$RUN/states\"|"
            ${WORLD_PROGRESS:+-e "s|^curriculum.sampler.state_dir = .*|&\ncurriculum.sampler.world_progress = \"$WORLD_PROGRESS\"|"}
            -e "s|^curriculum.sampler.max_depth = .*|curriculum.sampler.max_depth = $TREE_DEPTH|"
            ${DEPTH_SCHEDULE:+-e "s|^curriculum.sampler.max_depth = .*|&\ncurriculum.sampler.max_depth_schedule = $DEPTH_SCHEDULE|"}
            -e "s|^curriculum.sampler.keep = .*|curriculum.sampler.keep = $KEEP_BRANCHES|"
            ${SELECTION:+-e "s|^curriculum.sampler.keep = .*|&\ncurriculum.sampler.selection = \"$SELECTION\"\ncurriculum.sampler.value_key = \"search_value\"${PUCT_C:+\ncurriculum.sampler.puct_c = $PUCT_C}${FRESH_SHARE:+\ncurriculum.sampler.fresh_root_share = $FRESH_SHARE}${ARCHIVE_SIZE:+\ncurriculum.sampler.archive_size = $ARCHIVE_SIZE}${PUCT_KEEP:+\ncurriculum.sampler.puct_keep_children = $PUCT_KEEP}${PUCT_SCOPE:+\ncurriculum.sampler.puct_scope = \"$PUCT_SCOPE\"}${PUCT_WORLDS:+\ncurriculum.sampler.max_roots = $PUCT_WORLDS}${WORLD_PATIENCE:+\ncurriculum.sampler.world_patience = $WORLD_PATIENCE}${WORLD_CULL_EVERY:+\ncurriculum.sampler.world_cull_every = $WORLD_CULL_EVERY}${WORLD_CULL_MIN:+\ncurriculum.sampler.world_cull_min_expansions = $WORLD_CULL_MIN}${PROTECT_DEEPEST_WORLDS:+\ncurriculum.sampler.protect_deepest_worlds = $PROTECT_DEEPEST_WORLDS}${WORLD_HOPE:+\ncurriculum.sampler.world_hope = \"$WORLD_HOPE\"}${WORLD_PATIENCE_LEVELS:+\ncurriculum.sampler.world_patience_levels = $WORLD_PATIENCE_LEVELS}${WORLD_INFLIGHT:+\ncurriculum.sampler.world_inflight = $WORLD_INFLIGHT}${DEPTH_PATIENCE:+\ncurriculum.sampler.depth_key = \"depth_progress\"}${PUCT_RETRIES:+\ncurriculum.sampler.puct_retries = $PUCT_RETRIES}${Q_FLOOR:+\ncurriculum.sampler.puct_q_floor = true}${KEEP_KEY:+\ncurriculum.sampler.puct_keep_key = \"$KEEP_KEY\"}${LEVEL_KEY:+\ncurriculum.sampler.level_key = \"$LEVEL_KEY\"}${FRONTIER_SHARE:+\ncurriculum.sampler.frontier_share = $FRONTIER_SHARE}${FRONTIER_CAP:+\ncurriculum.sampler.frontier_cap = $FRONTIER_CAP}${FRONTIER_WIDTH:+\ncurriculum.sampler.frontier_width = $FRONTIER_WIDTH}${LEVEL_PATIENCE:+\ncurriculum.sampler.level_patience_factor = $LEVEL_PATIENCE}${ATTEMPTS:+\ncurriculum.sampler.attempt_key = \"attempt\"}${ATTEMPTS_CHARS:+\ncurriculum.sampler.attempts_max_chars = $ATTEMPTS_CHARS}${FILL_WORLDS:+\ncurriculum.sampler.fill_worlds = true}${DEATH_KEY:+\ncurriculum.sampler.death_key = \"$DEATH_KEY\"}${LESSON:+\ncurriculum.sampler.lesson_key = \"lesson\"}${DRAW_FACTOR:+\ncurriculum.sampler.draw_level_factor = $DRAW_FACTOR}|"}
            ${MAX_ROOTS:+-e "s|^curriculum.sampler.keep = .*|&\ncurriculum.sampler.max_roots = $MAX_ROOTS|"}
            ${SEGMENT_TURNS:+-e "s|^env.segment_turns = .*|env.segment_turns = $SEGMENT_TURNS|"}
            ${SEGMENT_TOKENS:+-e "s|^env.segment_tokens = .*|env.segment_tokens = $SEGMENT_TOKENS|"}
            ${TRAIN_ON_NOTES:+-e "s|^env.train_on_notes = .*|env.train_on_notes = $([ "$TRAIN_ON_NOTES" = 0 ] && echo false || echo true)|"}
            ${CODE_FACTS:+-e "${L}&\nenv.code_facts = true\nenv.findings_weight = ${FINDINGS_WEIGHT:-0.3}|"}
            ${NOTES_JUDGE:+-e "${L}&\nenv.notes_judge = \"$NOTES_JUDGE\"\nenv.judge_weight = ${JUDGE_WEIGHT:-0.5}\nenv.false_finding_penalty = ${FALSE_PENALTY:-0.2}|"}
            ${ADHERENCE_MODE:+-e "${L}&\nenv.adherence_mode = \"$ADHERENCE_MODE\"|"}
            ${STATE_WEIGHT:+-e "${L}&\nenv.state_weight = $STATE_WEIGHT|"}
            ${EXPLORE_WEIGHT:+-e "${L}&\nenv.explore_weight = $EXPLORE_WEIGHT|"}
            ${TRAJECTORY_WEIGHT:+-e "${L}&\nenv.trajectory_weight = $TRAJECTORY_WEIGHT|"}
            ${TRAJECTORY_DEPTH:+-e "${L}&\nenv.trajectory_depth = true|"} ${TRAJECTORY_LIGHT:+-e "${L}&\nenv.trajectory_light = true|"}
            ${TRAJECTORY_FULL:+-e "${L}&\nenv.trajectory_full = true|"} ${TRAJECTORY_GUIDE:+-e "${L}&\nenv.trajectory_guide = true|"} ${TRAJECTORY_GUIDE_STRICT:+-e "${L}&\nenv.trajectory_guide_strict = true|"} ${TRAJECTORY_PLAN_CHOICE:+-e "${L}&\nenv.trajectory_plan_choice = true|"} ${TRAJECTORY_NOTES_GRADE:+-e "${L}&\nenv.trajectory_notes_grade = true|"} ${JUDGE_SEARCH_WEIGHT:+-e "${L}&\nenv.judge_search_weight = $JUDGE_SEARCH_WEIGHT|"} ${TRAJECTORY_CHOICE_WEIGHT:+-e "${L}&\nenv.trajectory_choice_weight = $TRAJECTORY_CHOICE_WEIGHT|"} ${TRAJECTORY_GRADE_WEIGHTS:+-e "${L}&\nenv.trajectory_grade_weights = $TRAJECTORY_GRADE_WEIGHTS|"} ${TRAJECTORY_WASTE_CAP:+-e "${L}&\nenv.trajectory_waste_cap = $TRAJECTORY_WASTE_CAP|"}
            ${TRAJECTORY_CONDITION:+-e "${L}&\nenv.trajectory_condition = $TRAJECTORY_CONDITION|"}
            ${STATE_ANY_FLOOR:+-e "${L}&\nenv.state_any_floor = true|"}
            ${OPEN_GOALS:+-e "${L}&\nenv.open_goals = true|"}
            ${ATTEMPTS:+-e "${L}&\nenv.attempt_record = true|"}
            ${LESSON:+-e "${L}&\nenv.lesson = true|"}
            ${SEARCH_DEPTH_WEIGHT:+-e "${L}&\nenv.search_depth_weight = $SEARCH_DEPTH_WEIGHT|"}
            ${SEARCH_EXPLORE_WEIGHT:+-e "${L}&\nenv.search_explore_weight = $SEARCH_EXPLORE_WEIGHT|"}
            ${ADHERENCE_GATED:+-e "${L}&\nenv.adherence_gated = $([ "$ADHERENCE_GATED" = 0 ] && echo false || echo true)|"}
            ${NOTES_ON_ACTIONS:+-e "${L}&\nenv.notes_reward_on_actions = $([ "$NOTES_ON_ACTIONS" = 0 ] && echo false || echo true)|"}
            ${MAMBA_SLOTS:+-e "s|^max_mamba_cache_size = .*|max_mamba_cache_size = $MAMBA_SLOTS  # MAMBA_SLOTS|"}
            ${WIDTH:+-e "s|^group_size = .*|group_size = $WIDTH  # the branches of one node (WIDTH)|" -e "s|^env.judge_group_size = .*|env.judge_group_size = $WIDTH|"})
  [ -z "$JUDGE_BACKEND" ] && [ "$ADHERENCE_WEIGHT" != 0 ] && TREE_SED+=(-e "${L}&\nenv.adherence_weight = $ADHERENCE_WEIGHT|")
  if [ -n "$JUDGE_BACKEND" ]; then
    J="env.judge.backend = \"$JUDGE_BACKEND\"\nenv.judge.model = \"$JUDGE_MODEL\"\nenv.judge.sampling.temperature = 0.0\nenv.judge_mode = \"$JUDGE_MODE\"\nenv.notes_weight = $NOTES_WEIGHT\nenv.adherence_weight = $ADHERENCE_WEIGHT"
    case "$JUDGE_BACKEND:${JUDGE_FALLBACK_BACKEND:-}:${JUDGE_FALLBACK2_BACKEND:-}" in *openai*) J="$J\nenv.judge.base_url = \"https://generativelanguage.googleapis.com/v1beta/openai/\"\nenv.judge.api_key_var = \"GEMINI_API_KEY\"" ;; esac
    [ -n "${JUDGE_FALLBACK_BACKEND:-}" ] && J="$J\nenv.judge.fallback_backend = \"$JUDGE_FALLBACK_BACKEND\"\nenv.judge.fallback_model = \"${JUDGE_FALLBACK_MODEL:-$JUDGE_MODEL}\"${JUDGE_FALLBACK_COOLDOWN:+\nenv.judge.fallback_cooldown_s = $JUDGE_FALLBACK_COOLDOWN}"  # second judge (needs code with env.judge.fallback_backend)
    [ -n "${JUDGE_FALLBACK2_BACKEND:-}" ] && J="$J\nenv.judge.fallback2_backend = \"$JUDGE_FALLBACK2_BACKEND\"\nenv.judge.fallback2_model = \"${JUDGE_FALLBACK2_MODEL:-$JUDGE_MODEL}\""  # third judge (needs code with env.judge.fallback2_backend)
    TREE_SED+=(-e "${L}&\n$J|")
  fi
else
  EP_SED="${L}env.max_episode_steps = $EP_STEPS\nenv.episode_log = \"$EPLOG\"|"
fi
ABS_WRITE_SED=(); [ "${MEMORY_WRITER:-}" = policy ] && [ "${WRITE_GRPO:-0}" != 1 ] && [ "${WORLD_BOARD_OPSD:-0}" != 1 ] && ABS_WRITE_SED=(-e "s|^advantage_mode = \"per_term\".*|&\nabsolute_terms = [\"write\"]|")
OPSD_ALGO_SED=(); [ "${WORLD_BOARD_OPSD:-0}" = 1 ] && OPSD_ALGO_SED=(-e "s|^advantage_mode = \"per_term\".*|&\nopsd_nodes_key = \"opsd_nodes\"\nopsd_weight = ${OPSD_WEIGHT:-0.25}${OPSD_MODE:+\nopsd_mode = \"$OPSD_MODE\"}${OPSD_CE_WEIGHT:+\nopsd_ce_weight = $OPSD_CE_WEIGHT}${OPSD_SFT_PROB_START:+\nopsd_sft_prob_start = $OPSD_SFT_PROB_START}${OPSD_SFT_PROB_END:+\nopsd_sft_prob_end = $OPSD_SFT_PROB_END}${OPSD_SFT_ANNEAL_GROUPS:+\nopsd_sft_anneal_groups = $OPSD_SFT_ANNEAL_GROUPS}\nopsd_max_tokens = ${CTX:-81920}\nopsd_renderer = { name = \"qwen3.5\", enable_thinking = false, thinking_retention = \"all\" }|")
sed -e "$EP_SED" ${TREE_SED[@]+"${TREE_SED[@]}"} \
  ${CTX:+-e "s|^seq_len = .*|seq_len = $CTX|" -e "s|^max_model_len = .*|max_model_len = $CTX|"} \
  -e "s|^env.player.max_total_tokens = .*|env.player.max_total_tokens = $(( ${CTX:-$(sed -n 's/^seq_len = //p' "$CONFIG")} - ${TURN_TOKENS:-1024} - 512 ))|" \
  ${CONTINUOUS:+-e "${L}&\nenv.on_death = \"respawn\"\nenv.reward = \"achievements\"|" -e "s|^env.taskset.split = .*|&\nenv.taskset.respawn = true|"} \
  ${SAFE_RADIUS:+-e "${L}&\nenv.respawn_safe = true\nenv.respawn_safe_radius = $SAFE_RADIUS|"} \
  ${DEATH_PENALTY:+-e "${L}&\nenv.death_penalty = $DEATH_PENALTY|"} \
  ${FORFEIT_PENALTY:+-e "${L}&\nenv.forfeit_penalty = $FORFEIT_PENALTY|"} \
  ${VALID_ACTION_BONUS:+-e "${L}&\nenv.valid_action_bonus = $VALID_ACTION_BONUS|"} \
  ${VALID_ACTION_EFFECTIVE:+-e "${L}&\nenv.valid_action_bonus_effective = true|"} \
  ${VALID_ACTION_PER_ACTION:+-e "${L}&\nenv.valid_action_bonus_per_action = true|"} \
  ${VALID_ACTION_USEFUL_SHARE:+-e "${L}&\nenv.valid_action_bonus_useful_share = true|"} \
  ${MISSING_NOTES_PENALTY:+-e "${L}&\nenv.missing_notes_penalty = $MISSING_NOTES_PENALTY|"} \
  ${DEATH_WEIGHT:+-e "${L}&\nenv.death_weight = $DEATH_WEIGHT|"} \
  ${STATE_SURFACE_ONLY:+-e "${L}&\nenv.state_surface_only = true|"} \
  ${STATE_VALUE_DELTA:+-e "${L}&\nenv.state_value_delta = true|"} \
  ${DEPTH_LADDER_POINTS:+-e "${L}&\nenv.depth_ladder_points = $DEPTH_LADDER_POINTS|"} \
  ${BIRD_CODE_WEIGHT:+-e "${L}&\nenv.bird_code_weight = $BIRD_CODE_WEIGHT|"} \
  ${BIRD_CODE_INCLUDE_ACH:+-e "${L}&\nenv.bird_code_include_ach = $([ "$BIRD_CODE_INCLUDE_ACH" = 0 ] && echo false || echo true)|"} \
  ${BIRD_MEM_USE_WEIGHT:+-e "${L}&\nenv.bird_mem_use_weight = $BIRD_MEM_USE_WEIGHT|"} \
  ${TRAJECTORY_BIRD:+-e "${L}&\nenv.trajectory_bird = true|"} \
  ${TRAJECTORY_BIRD_MASK_LEAVE:+-e "${L}&\nenv.trajectory_bird_mask_leave = $([ "$TRAJECTORY_BIRD_MASK_LEAVE" = 0 ] && echo false || echo true)|"} \
  ${TRAJECTORY_BIRD_CAPS:+-e "${L}&\nenv.trajectory_bird_caps = $([ "$TRAJECTORY_BIRD_CAPS" = 0 ] && echo false || echo true)|"} \
  ${TRAJECTORY_BIRD_MEM_USE:+-e "${L}&\nenv.trajectory_bird_mem_use = true|"} \
  ${TRAJECTORY_MEM_USE_WEIGHT:+-e "${L}&\nenv.trajectory_mem_use_weight = $TRAJECTORY_MEM_USE_WEIGHT|"} \
  ${TRAJECTORY_REPEATS:+-e "${L}&\nenv.trajectory_repeats = $TRAJECTORY_REPEATS|"} \
  ${TRAJECTORY_STD_FLOOR:+-e "s|^term_std_floor = {\(.*\)}|term_std_floor = {\1, trajectory = $TRAJECTORY_STD_FLOOR}|"} \
  ${BIRD_CODE_STD_FLOOR:+-e "s|^term_std_floor = {\(.*\)}|term_std_floor = {\1, bird_code = $BIRD_CODE_STD_FLOOR}|"} \
  ${BIRD_MEM_USE_STD_FLOOR:+-e "s|^term_std_floor = {\(.*\)}|term_std_floor = {\1, bird_mem_use = $BIRD_MEM_USE_STD_FLOOR}|"} \
  ${MEM_USE_STD_FLOOR:+-e "s|^term_std_floor = {\(.*\)}|term_std_floor = {\1, mem_use = $MEM_USE_STD_FLOOR}|"} \
  ${WRITE_STD_FLOOR:+-e "s|^term_std_floor = {\(.*\)}|term_std_floor = {\1, write = $WRITE_STD_FLOOR}|"} \
  ${DEPTH_WEIGHT:+-e "${L}&\nenv.depth_weight = $DEPTH_WEIGHT|"} \
  ${DEPTH_DESCENT_POINTS:+-e "${L}&\nenv.depth_descent_points = $DEPTH_DESCENT_POINTS|"} \
  ${DEPTH_REACH_POINTS:+-e "${L}&\nenv.depth_reach_points = $DEPTH_REACH_POINTS|"} \
  ${FORFEIT_MODE:+-e "${L}&\nenv.forfeit_mode = \"$FORFEIT_MODE\"|"} \
  ${ACTION_RETRY:+-e "${L}&\nenv.action_retry = $ACTION_RETRY|"} \
  ${NOTES_FINDINGS:+-e "${L}&\nenv.notes_findings = $([ "$NOTES_FINDINGS" = 0 ] && echo false || echo true)|"} \
  ${CODE_RULES:+-e "${L}&\nenv.code_rules = true|"} \
  ${MEMORY_AT_END:+-e "${L}&\nenv.memory_at_end = true\nenv.memory_key_tokens = ${MEMORY_KEY_TOKENS:-4096}|"} \
  ${MEMORY_TURN:+-e "${L}&\nenv.memory_turn = true|"} \
  ${MEMORY_WRITE_WEIGHT:+-e "${L}&\nenv.memory_write_weight = $MEMORY_WRITE_WEIGHT|"} \
  ${DARK_INFO:+-e "${L}&\nenv.dark_info = true|"} ${TORCH_HINT:+-e "${L}&\nenv.torch_hint = true|"} ${TORCH_FEEDBACK:+-e "${L}&\nenv.torch_feedback = true|"} ${WATER_FEEDBACK:+-e "${L}&\nenv.water_feedback = true|"} ${SEARCH_VITALS_WEIGHT:+-e "${L}&\nenv.search_vitals_weight = $SEARCH_VITALS_WEIGHT|"} ${PLAN_PLACES:+-e "${L}&\nenv.plan_places = true|"} ${PLAN_NO_DEFAULT_DIRECTION:+-e "${L}&\nenv.plan_no_default_direction = true|"} ${TORCH_FEEDBACK_NONE:+-e "${L}&\nenv.torch_feedback_none = true|"} ${TORCH_RETRY:+-e "${L}&\nenv.torch_retry = true|"} \
  ${VITALS_INFO:+-e "${L}&\nenv.vitals_info = true|"} \
  ${RULE_BOOK:+-e "${L}&\nenv.rule_book = true|"} ${RULE_SHOW_SHARE:+-e "${L}&\nenv.rule_show_share = $RULE_SHOW_SHARE|"} ${RULE_WEIGHT:+-e "${L}&\nenv.rule_weight = $RULE_WEIGHT|"} ${WORLD_BRIEF:+-e "${L}&\nenv.world_brief = true|"} ${WORLD_BRIEF_MODE:+-e "${L}&\nenv.world_brief_mode = \"$WORLD_BRIEF_MODE\"|"} ${WORLD_BOARD_MIN_SCORE:+-e "${L}&\nenv.world_board_min_score = $WORLD_BOARD_MIN_SCORE|"} ${WORLD_BOARD_MAX_LANDMARKS:+-e "${L}&\nenv.world_board_max_landmarks = $WORLD_BOARD_MAX_LANDMARKS|"} ${WORLD_BOARD_MAX_LESSONS:+-e "${L}&\nenv.world_board_max_lessons = $WORLD_BOARD_MAX_LESSONS|"} ${WORLD_BOARD_MAX_SURVIVAL_LESSONS:+-e "${L}&\nenv.world_board_max_survival_lessons = $WORLD_BOARD_MAX_SURVIVAL_LESSONS|"} ${WORLD_BOARD_CODE_ML:+-e "${L}&\nenv.world_board_code_ml = true|"} ${WORLD_BOARD_JUDGE_SKIP:+-e "${L}&\nenv.world_board_judge_skip = \"$WORLD_BOARD_JUDGE_SKIP\"|"} ${WORLD_BOARD_JUDGE:+-e "${L}&\nenv.world_board_judge = $([ "$WORLD_BOARD_JUDGE" = 0 ] && echo false || echo true)|"} ${WORLD_BOARD_SHAPLEY:+-e "${L}&\nenv.world_board_shapley = true|"} ${WORLD_BOARD_SHAPLEY_BETA:+-e "${L}&\nenv.world_board_shapley_beta = $WORLD_BOARD_SHAPLEY_BETA|"} ${WORLD_BOARD_SHAPLEY_CODE_DUP:+-e "${L}&\nenv.world_board_shapley_code_dup = $([ "$WORLD_BOARD_SHAPLEY_CODE_DUP" = 0 ] && echo false || echo true)|"} ${WORLD_BOARD_SHAPLEY_PROMPT:+-e "${L}&\nenv.world_board_shapley_prompt = true|"} ${WORLD_BOARD_SHAPLEY_PROTECT_DEEP:+-e "${L}&\nenv.world_board_shapley_protect_deep = $([ "$WORLD_BOARD_SHAPLEY_PROTECT_DEEP" = 0 ] && echo false || echo true)|"} ${WORLD_BOARD_DEEP_BONUS:+-e "${L}&\nenv.world_board_deep_bonus = $WORLD_BOARD_DEEP_BONUS|"} ${WORLD_BOARD_OPSD:+-e "${L}&\nenv.world_board_opsd = true|"} ${WORLD_BOARD_TURN_LOG:+-e "${L}&\nenv.world_board_turn_log = true|"} ${JUDGE_WRITE_SHARE:+-e "${L}&\nenv.judge_write_share = $JUDGE_WRITE_SHARE|"} ${JUDGE_WRITE_EFFORT:+-e "${L}&\nenv.judge_write_effort = \"$JUDGE_WRITE_EFFORT\"|"} ${NOTES_STATE:+-e "${L}&\nenv.notes_state = true|"} ${PLAN_BRIEF:+-e "${L}&\nenv.plan_brief = true|"} \
  ${MEMORY_WRITER:+-e "${L}&\nenv.memory_writer = \"$MEMORY_WRITER\"|"} ${ABS_WRITE_SED[@]+"${ABS_WRITE_SED[@]}"} ${OPSD_ALGO_SED[@]+"${OPSD_ALGO_SED[@]}"} ${WRITE_WEIGHT:+-e "${L}&\nenv.write_weight = $WRITE_WEIGHT|"} ${WRITE_PENALTY:+-e "${L}&\nenv.write_penalty = $WRITE_PENALTY|"} ${WRITE_REPEAT_PENALTY:+-e "${L}&\nenv.write_repeat_penalty = $WRITE_REPEAT_PENALTY|"} ${WRITE_JUDGE_CALLS:+-e "${L}&\nenv.write_judge_calls = $WRITE_JUDGE_CALLS|"} ${STRATEGY_REFLECT:+-e "${L}&\nenv.strategy_reflect = true|"} ${STRATEGY_SCOPE:+-e "${L}&\nenv.strategy_scope = \"$STRATEGY_SCOPE\"|"} ${STRATEGY_COMMIT_THRESHOLD:+-e "${L}&\nenv.strategy_commit_threshold = $STRATEGY_COMMIT_THRESHOLD|"} ${PLAN_NEXT:+-e "${L}&\nenv.plan_next = true|"} \
  ${SEGMENT_TOKENS_PLAY:+-e "${L}&\nenv.segment_tokens_play = true|"} \
  ${MEMORY_LINES:+-e "${L}&\nenv.memory_lines = true|"} \
  ${FEEDBACK:+-e "${L}&\nenv.action_feedback = true|"} \
  ${MAX_ACTIONS:+-e "s|^env.taskset.split = .*|&\nenv.taskset.max_actions_per_turn = $MAX_ACTIONS|"} \
  ${TRAIN_SEED:+-e "s|^env.taskset.split = .*|&\nenv.taskset.seed = $TRAIN_SEED|"} \
  ${VISIBLE_LIST:+-e "s|^env.taskset.split = .*|&\nenv.taskset.visible_list = true|"} \
  ${RECIPES:+-e "s|^env.taskset.split = .*|&\nenv.taskset.recipes = true|"} \
  ${VITALS_INFO:+-e "s|^env.taskset.split = .*|&\nenv.taskset.vitals_rule = true|"} \
  ${FLOOR_GUIDE:+-e "${L}&\nenv.floor_guide = true|"} ${EXPLORATION_AID:+-e "${L}&\nenv.exploration_aid = true|"} \
  ${GUIDE:+-e "s|^env.taskset.split = .*|&\nenv.taskset.guide = true|"} \
  ${LR:+-e "s|^lr = .*|lr = $LR|"} \
  ${STATE_WARNING:+-e "${L}&\nenv.state_warning = true|"} \
  ${KEYED_RECORD:+-e "${L}&\nenv.keyed_record = true|"} \
  ${KEYED_NOTES:+-e "${L}&\nenv.keyed_notes = true|"} \
  ${KEYED_MEMORY:+-e "${L}&\nenv.keyed_memory = true|"} \
  ${TRAJECTORY_ATTEMPTS:+-e "${L}&\nenv.trajectory_attempts = true|"} \
  ${WORLD_KEYS:+-e "${L}&\nenv.world_keys = true|"} \
  ${WORLD_MEMORY:+-e "${L}&\nenv.world_memory = true|"} \
  ${WORLD_LESSONS:+-e "${L}&\nenv.world_lessons = $WORLD_LESSONS|"} \
  ${WORLD_PINS:+-e "${L}&\nenv.world_pins = $WORLD_PINS|"} \
  ${MEMORY_LINE_TOKENS:+-e "${L}&\nenv.memory_line_tokens = $MEMORY_LINE_TOKENS|"} \
  ${WORLD_LESSON_GATE:+-e "${L}&\nenv.world_lesson_gate = \"$WORLD_LESSON_GATE\"|"} \
  ${WORLD_VOTES:+-e "${L}&\nenv.world_votes = $WORLD_VOTES|"} \
  ${WORLD_MAP:+-e "${L}&\nenv.world_map = true|"} \
  ${MEMORY_AFTER_NOTES:+-e "${L}&\nenv.memory_after_notes = true|"} \
  ${MEMORY_ON_DEATH:+-e "${L}&\nenv.memory_on_death = true|"} \
  ${MEMORY_ON_DEATH_DROPS:+-e "${L}&\nenv.memory_on_death_max_drops = $MEMORY_ON_DEATH_DROPS|"} \
  ${DEATH_MEMORY_CREDIT:+-e "${L}&\nenv.death_memory_credit = $DEATH_MEMORY_CREDIT|"} \
  ${NO_THINKING:+-e "s|^env.taskset.split = .*|&\nenv.taskset.enable_reasoning = false|"} \
  ${ON_DEATH:+-e "s|^env.on_death = .*|env.on_death = \"$ON_DEATH\"  # ON_DEATH knob|" -e "s|^env.taskset.respawn = .*|env.taskset.respawn = $([ "$ON_DEATH" = respawn ] && echo true || echo false)  # the system prompt follows ON_DEATH|"} \
  ${TEMPERATURE:+-e "s|^temperature = .*|temperature = $TEMPERATURE  # TEMPERATURE knob|"} \
  ${THINKING:+-e "s|^enable_thinking = false|enable_thinking = true  # THINKING=1: native thinking on, thoughts retained|"} \
  ${TURN_TOKENS:+-e "s|^max_completion_tokens = .*|max_completion_tokens = $TURN_TOKENS|" -e "s|^env.taskset.max_output_tokens = .*|env.taskset.max_output_tokens = $TURN_TOKENS|"} \
  "$CONFIG" > "$OUT/rl.toml"

# --- checkpoints and resume ---
CKPT_ARGS=() RESUME_ARGS=() RESUME_LABEL=off
[ -n "$RESUME_FROM" ] && RESUME_FROM=$(realpath -m "$RESUME_FROM")
if [ -n "$RESUME_FROM" ]; then
  RC=${RESUME_CKPT:-$(cat "$RESUME_FROM/ckpt_dir.txt" 2>/dev/null)}
  [ -n "$RC" ] && RC=$(realpath -m "$RC")
  [ -n "$RC" ] && { [ -d "$RC/checkpoints" ] || [ -n "${NO_TRAINER:-}" ]; } || { echo "RESUME_FROM: no trainer checkpoints under '$RC' (set RESUME_CKPT)"; exit 5; }
  [ -z "$CKPT_DIR" ] && { CKPT_DIR=$RC; echo "RESUME_FROM without CKPT_DIR: saving into the source's checkpoint dir $RC"; }
  [ "${KEEP_BRANCHES:-1}" -gt 1 ] && echo "WARNING: resume replays in-flight nodes assuming keep = 1; with keep $KEEP_BRANCHES a resumed depth can keep more than keep branches"
fi
[ -n "$CKPT_DIR" ] && CKPT_DIR=$(realpath -m "$CKPT_DIR")
if [ -n "$CKPT_DIR" ]; then
  # a fresh run's rl --clean rmtree's the whole ckpt output dir: only a new or empty dir
  if [ -z "$RESUME_FROM" ] && [ -e "$CKPT_DIR" ] && [ -n "$(ls -A "$CKPT_DIR" 2>/dev/null)" ]; then
    echo "CKPT_DIR $CKPT_DIR exists and is not empty, and this is not a resume (rl --clean would delete it): pick a new dir or set RESUME_FROM"; exit 5
  fi
  mkdir -p "$CKPT_DIR" && echo "$CKPT_DIR" > "$OUT/ckpt_dir.txt"
  # CKPT_KEEP_LAST (2) newest steps of THIS job are kept, and every CKPT_KEEP_INTERVAL-th (50; 0 = none)
  CKPT_ARGS=(--ckpt.interval "$CKPT_EVERY" --ckpt.keep-last "${CKPT_KEEP_LAST:-2}" --ckpt.output-dir "$CKPT_DIR")
  [ "${CKPT_KEEP_INTERVAL:-50}" != 0 ] && CKPT_ARGS+=(--ckpt.keep-interval "${CKPT_KEEP_INTERVAL:-50}")
fi
if [ -n "$RESUME_FROM" ]; then
  # newest first (or RESUME_STEP): the trainer half complete (.metadata, written last), the orchestrator half
  # synced, and every saved game its tree points at present; otherwise try the next older step
  cands=${RESUME_STEP:-$(ls -d $([ -n "${NO_TRAINER:-}" ] && echo "$RESUME_FROM/run/*/checkpoints/step_*" || echo "$RC/checkpoints/step_*") 2>/dev/null | sed 's|.*/step_||' | grep -E '^[0-9]+$' | sort -rn)}
  step=
  for d in $cands; do
    [ -n "${NO_TRAINER:-}" ] || [ -f "$RC/checkpoints/step_$d/trainer/.metadata" ] || { echo "resume: step $d has no complete trainer half"; continue; }
    OP=$(ls "$RESUME_FROM"/run/*/checkpoints/step_$d/orchestrator/progress.pt 2>/dev/null | head -1)
    [ -n "$OP" ] || { echo "resume: step $d has no orchestrator half in $RESUME_FROM/run"; continue; }
    RD=${SLURM_TMPDIR:-$OUT}/resume/step_$d
    rm -rf "$RD"; mkdir -p "$RD/orchestrator" "$RUN/states"
    ln -sfn "$RC/checkpoints/step_$d/trainer" "$RD/trainer"
    "$VENV/bin/python" "${RESUME_HELPER:-$AGENT_RL/jobs/resume_remap.py}" "$OP" "$RD/orchestrator/progress.pt" "$RUN/states" "$RESUME_FROM/episodes.jsonl" > "$RD/refs.txt" \
      || { echo "resume: step $d: could not rewrite $OP"; continue; }
    n=0 miss=0
    while read -r f; do [ -z "$f" ] && continue; n=$((n + 1))  # the copy inside the checkpoint (prime-rl >= the bundling commit), else the synced one
      cp -f "$(dirname "$OP")/states/$f" "$RUN/states/$f" 2>/dev/null || cp -f "$RESUME_FROM/run/states/$f" "$RUN/states/$f" 2>/dev/null || miss=$((miss + 1)); done < "$RD/refs.txt"
    if [ "$miss" != 0 ] && [ -z "${RESUME_ALLOW_MISSING:-}" ]; then echo "resume: step $d: $miss of $n saved games missing from $RESUME_FROM/run/states"; continue; fi
    step=$d; break
  done
  [ -n "$step" ] || { echo "RESUME_FROM: no usable step in ${cands//$'\n'/ }"; exit 5; }
  [ "$STEPS" -gt "$step" ] || { echo "RESUME_FROM: STEPS ($STEPS) is the absolute last step and must exceed the resume step $step"; exit 5; }
  echo "resume: step $step, trainer $RC/checkpoints/step_$step, orchestrator $OP; $n saved games copied, $miss missing"
  # world_memory / world_map: the worlds' shared lists and maps, as the source run last synced them (newer than the step
  # resumed: what the replayed segments wrote is still true of the world, and a lesson already judged is not judged twice)
  # rule_book / world_brief (2026-12-14): the judge-written memory, as the source run last synced it
  for d in rule_book world_brief world_strategy; do
    [ -d "$RESUME_FROM/run/states/$d" ] && mkdir -p "$RUN/states/$d" && cp -f "$RESUME_FROM/run/states/$d"/* "$RUN/states/$d/" && echo "resume: $d copied from $RESUME_FROM/run/states/$d ($(ls "$RUN/states/$d" | wc -l) files)"
  done
  if ls "$RESUME_FROM"/run/states/world_memory/*.json >/dev/null 2>&1; then
    mkdir -p "$RUN/states/world_memory" && cp -f "$RESUME_FROM"/run/states/world_memory/*.json "$RESUME_FROM"/run/states/world_memory/*.jsonl "$RUN/states/world_memory/"
    echo "resume: world memory of $(ls "$RUN"/states/world_memory/*.json | wc -l) worlds copied from $RESUME_FROM/run/states/world_memory"
  fi
  if [ "$CKPT_DIR" = "$RC" ]; then  # newer steps would be overwritten in place or paired with this run's halves: set them aside
    for d in $(ls -d "$RC"/checkpoints/step_* 2>/dev/null | sed 's|.*/step_||' | grep -E '^[0-9]+$'); do
      [ "$d" -gt "$step" ] && mkdir -p "$RC/stale-$SLURM_JOB_ID" && mv "$RC/checkpoints/step_$d" "$RC/stale-$SLURM_JOB_ID/" && echo "resume: moved newer $RC/checkpoints/step_$d to $RC/stale-$SLURM_JOB_ID/"
    done
  fi
  RESUME_ARGS=(--resume.dir "$RD") RESUME_LABEL="$RESUME_FROM@step_$step"
  echo "$RESUME_FROM step_$step" > "$OUT/resumed_from.txt"
fi
echo "[craftax $ARM] ckpt=${CKPT_DIR:-off}/every${CKPT_EVERY} resume=$RESUME_LABEL"
echo "[craftax $ARM] $(git log --oneline -1) gpus=$GPUS trainer_args=${DEPLOY[*]:-config} config=$CONFIG steps=$STEPS batch=$BATCH inflight=$INFLIGHT ep_steps=$EP_STEPS ctx=${CTX:-config} window=r${MAX_TURNS:-config}-$STRIDE mamba_slots=${MAMBA_SLOTS:-config} continuous=${CONTINUOUS:-off} safe_radius=${SAFE_RADIUS:-off} death_penalty=${DEATH_PENALTY:-0}${FORFEIT_PENALTY:+ forfeit_penalty=$FORFEIT_PENALTY}${VALID_ACTION_BONUS:+ valid_bonus=$VALID_ACTION_BONUS}${MISSING_NOTES_PENALTY:+ notes_penalty=$MISSING_NOTES_PENALTY}${DEATH_WEIGHT:+ death_weight=$DEATH_WEIGHT} forfeit=${FORFEIT_MODE:-freeze}${ACTION_RETRY:+ retry=$ACTION_RETRY} feedback=${FEEDBACK:-off}${SELECTION:+ selection=$SELECTION/c${PUCT_C:-1}/fresh${FRESH_SHARE:-0.5}/archive${ARCHIVE_SIZE:-256}/worlds${PUCT_WORLDS:-all}/patience${WORLD_PATIENCE:-8}}${RECIPES:+ recipes=on} max_actions=${MAX_ACTIONS:-1}${VISIBLE_LIST:+ visible_list=on} thinking=${THINKING:+on}${THINKING:-off} reasoning=${NO_THINKING:+off}${NO_THINKING:-on} turn_tokens=${TURN_TOKENS:-1024}${PROFILE_STEPS:+ profile_steps=$PROFILE_STEPS}$([ "$ARM" = kve-summary ] && echo " tree=depth$TREE_DEPTH${DEPTH_SCHEDULE:+sched$DEPTH_SCHEDULE}-roots${MAX_ROOTS:-any}-keep$KEEP_BRANCHES-width${WIDTH:-config} segment=${SEGMENT_TOKENS:-config}tok/${SEGMENT_TURNS:-config}turns train_on_notes=${TRAIN_ON_NOTES:-0} judge=$([ -n "$JUDGE_BACKEND" ] && echo "$JUDGE_BACKEND:$JUDGE_MODEL/$JUDGE_MODE/${NOTES_JUDGE:-verdict}/w$NOTES_WEIGHT" || echo off) code_facts=${CODE_FACTS:-off} adherence=${ADHERENCE_MODE:-judge}/w$ADHERENCE_WEIGHT state_weight=${STATE_WEIGHT:-config}")" | tee "$OUT/cell.txt"
# rl runs as its own process group (set -m) so the time-limit signal can stop the whole
# tree the way Ctrl-C does; the episode log and run dir are synced to $OUT every 10 min.
set -m
# The inference sub-config keeps its own default output_dir ($REPO/outputs, shared): jobs starting
# together overwrote each other's sglang_server_args.json (fir 1943390, 1951893 got another cell's
# mamba slots / context length). PRL_OUTPUT_DIR moves that default into this run.
export PRL_OUTPUT_DIR=$RUN
# Two jobs on one node must not share the inference server port (8000) or the rollout transport port (5655) (tamia/Lynx copy,
# 2026-12-04; ported 2026-12-12 for the pair jobs). Ports from the job id, below the ephemeral range: PORT_BASE=<n> overrides.
PORT_BASE=${PORT_BASE:-$(( 20000 + (${SLURM_JOB_ID:-0} % 1000) * 10 ))}; INF_PORT=$PORT_BASE; RT_PORT=$(( PORT_BASE + 1 ))
export INF_PORT; echo "ports: inference $INF_PORT, rollout transport $RT_PORT"
uv run rl @ "$OUT/rl.toml" --clean --output-dir "$RUN" \
  --max-steps "$STEPS" --orchestrator.batch-size "$BATCH" \
  --orchestrator.concurrency.initial-inflight "$INFLIGHT" \
  --orchestrator.concurrency.min-inflight "$INFLIGHT" \
  --orchestrator.concurrency.max-inflight "$INFLIGHT" \
  --rollout-transport.type zmq --rollout-transport.port $RT_PORT \
  --inference.server.port $INF_PORT --orchestrator.model.client.base-url http://localhost:$INF_PORT/v1 \
  --monitors.wandb.project craftax-learn --monitors.wandb.name "cx-$ARM-$SLURM_JOB_ID" ${MODEL:+--model.name "$MODEL"} \
  "${BACKEND[@]}" ${DEPLOY[@]+"${DEPLOY[@]}"} ${CKPT_ARGS[@]+"${CKPT_ARGS[@]}"} ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} ${KL_COEF:+--trainer.loss.kl-coef "$KL_COEF"} ${EXTRA_ARGS:-} > "$OUT/rl.log" 2>&1 &
RL_PID=$!
set +m
TELE_PID=
[ "$TELEMETRY" = 1 ] && { GPU_METRICS=${GPU_METRICS:-} NSYS=${NSYS:-$(command -v nsys)} PROFILE_STEPS=$PROFILE_STEPS PROFILE_MIN_RUNNING=$(( INFLIGHT * 3 / 4 / (GPUS > 2 ? GPUS / 2 : 1) )) "$AGENT_RL/jobs/telemetry.sh" "$OUT/telemetry" "$RUN" & TELE_PID=$!; }
SYNC_PID=
# env.turn_log writes turns/<node>.json.gz beside the episode log (node-local here): copy it back as turns.tar
# judge_groups* (the group judges' meeting files) stay on the node: thousands of small files per day against scratch file quotas
copy_turns() { local d; d=$(dirname "$EPLOG"); [ -d "$d/turns" ] && [ "$d" != "$OUT" ] && tar -C "$d" -cf "$OUT/turns.tar.tmp" turns 2>/dev/null && mv -f "$OUT/turns.tar.tmp" "$OUT/turns.tar"; return 0; }  # one file: scratch has a file-count quota
if [ "$RUN" != "$OUT/run" ]; then
  # every 2 min: the orchestrator's checkpoint halves and the saved games (what RESUME_FROM needs); every 10 min the rest
  sync_resume() { local d; [ -d "$RUN/states" ] && rsync -a --exclude "judge_groups*" "$RUN/states/" "$OUT/run/states/" 2>/dev/null  # games first, then the halves that name them
                  for d in "$RUN"/*/checkpoints; do [ -d "$d" ] && mkdir -p "$OUT/run/${d#"$RUN"/}" && rsync -a --prune-empty-dirs --include='*/' --include='orchestrator/***' --exclude='*.tmp' --exclude='*' "$d/" "$OUT/run/${d#"$RUN"/}/" 2>/dev/null; done; }
  ( i=0; while sleep 120; do i=$((i + 1)); sync_resume; [ $((i % 5)) = 0 ] || continue
      cp -f "$EPLOG" "$OUT/episodes.jsonl" 2>/dev/null; copy_turns; rsync -a --exclude broadcasts --exclude checkpoints --exclude "judge_groups*" "$RUN/" "$OUT/run/" 2>/dev/null; done ) &
  SYNC_PID=$!
fi
on_time_limit() {
  echo "$(date +%H:%M:%S) USR1: the time limit is 10 min away, stopping rl (SIGINT to its process group)"
  kill -INT -- "-$RL_PID" 2>/dev/null
  for i in $(seq 1 48); do kill -0 "$RL_PID" 2>/dev/null || break; sleep 5; done  # up to 4 min for a clean stop, leaving 5+ min for final rsync
  if kill -0 "$RL_PID" 2>/dev/null; then
    echo "$(date +%H:%M:%S) rl still up after SIGINT, sending SIGTERM"
    kill -TERM -- "-$RL_PID" 2>/dev/null
    for i in $(seq 1 6); do kill -0 "$RL_PID" 2>/dev/null || break; sleep 5; done
  fi
  kill -0 "$RL_PID" 2>/dev/null && { echo "$(date +%H:%M:%S) rl still up after SIGTERM, sending SIGKILL"; kill -KILL -- "-$RL_PID" 2>/dev/null; }
}
trap on_time_limit USR1
wait "$RL_PID"; RL_EXIT=$?
while [ "$RL_EXIT" = 138 ]; do  # wait returned early on the trapped USR1: wait again
  kill -0 "$RL_PID" 2>/dev/null || { wait "$RL_PID"; RL_EXIT=$?; break; }
  wait "$RL_PID"; RL_EXIT=$?
done
trap - USR1
echo "== rl.log tail"; tail -5 "$OUT/rl.log" | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-200
[ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null
[ -n "$TELE_PID" ] && pkill -P "$TELE_PID" 2>/dev/null; [ -n "$TELE_PID" ] && kill "$TELE_PID" 2>/dev/null
echo "rl exit $RL_EXIT"
# KEEP_JUDGE_GROUPS=1: the trajectory judge's inputs and results (node-local) as one tar, to replay its calls offline
[ -n "${KEEP_JUDGE_GROUPS:-}" ] && [ -d "$RUN/states/judge_groups_trajectory" ] && tar -C "$RUN/states" -cf "$OUT/judge_groups.tar" judge_groups_trajectory && echo "judge inputs kept: $OUT/judge_groups.tar ($(ls "$RUN/states/judge_groups_trajectory" | wc -l) groups)"
if [ "$RUN" != "$OUT/run" ]; then
  copied=0
  for try in 1 2 3; do rsync -a --exclude broadcasts --exclude "judge_groups*" "$RUN/" "$OUT/run/" && cp -f "$EPLOG" "$OUT/episodes.jsonl" 2>/dev/null && copy_turns && { echo "run dir copied to $OUT/run"; copied=1; break; }; echo "copy-back attempt $try failed"; sleep 30; done
  if [ "$copied" = 0 ]; then
    cp -f "$EPLOG" "$OUT/episodes.jsonl" 2>/dev/null; copy_turns
    tar -C "$RUN" --exclude=broadcasts -czf "$OUT/run.tgz" . && echo "run dir saved as $OUT/run.tgz (scratch refused mkdir)" || echo "run.tgz fallback failed too"
  fi
fi
if [ -z "${PAIR_SLOT:-}" ] && [ -d "/tmp/torchinductor_$USER" ]; then  # save the compile caches for the next job (also after a failed step 2: step 1 compiled them)
  mkdir -p "$(dirname "$COMPILE_CACHE")"
  tar -C /tmp -cf "$COMPILE_CACHE.$SLURM_JOB_ID" "torchinductor_$USER" $( [ -d "/tmp/triton-$UID" ] && echo "triton-$UID" ) 2>/dev/null \
    && mv -f "$COMPILE_CACHE.$SLURM_JOB_ID" "$COMPILE_CACHE" && echo "compile cache saved to $COMPILE_CACHE ($(du -sh "$COMPILE_CACHE" | cut -f1))"
fi
LOGS=$(ls -d "$RUN"/*/logs/attempt_1 2>/dev/null | head -1)
strip() { sed 's/\x1b\[[0-9;]*m//g'; }
echo "== trainer steps"; grep -E "Step [0-9]+ \|" "$LOGS/trainer.log" | strip | cut -c1-220
echo "== orchestrator steps"; grep -E "Step [0-9]+ \|" "$LOGS/orchestrator.log" | strip | cut -c1-220
echo "== episodes: $(wc -l < "$EPLOG" 2>/dev/null || echo 0)"
[ "$ARM" = kve-summary ] && echo "== states left under $RUN/states: $(ls "$RUN/states" 2>/dev/null | wc -l)"
[ -s "$EPLOG" ] && "$VENV/bin/python" scripts/craftax/summarize_episodes.py "$EPLOG" 2>&1 | tee "$OUT/summary.txt" | head -40
if [ -d "$OUT/telemetry" ]; then
  echo "== telemetry"; sacct -j "$SLURM_JOB_ID" -o MaxRSS,TotalCPU,Elapsed -P | sed -n 3p
  for f in "$OUT"/telemetry/sglang_profile/*.trace.json.gz; do [ -f "$f" ] && "$VENV/bin/python" "$AGENT_RL/jobs/bench/trace_stats.py" "$f" | tee "$OUT/telemetry/sglang_profile_stats.txt"; break; done
fi
[ -n "${PAIR_SLOT:-}" ] || pkill -u "$USER" -f "$SLURM_TMPDIR/" 2>/dev/null; exit 0
