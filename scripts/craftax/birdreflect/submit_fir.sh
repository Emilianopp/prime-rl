#!/bin/bash
# Portable Fir submission script for Coordinated Contrastive Reflection (FROM SCRATCH on Qwen/Qwen3.5-4B, 4x H100).
# Usage:
#   ACCOUNT=<slurm_account> bash <worktree>/scripts/craftax/birdreflect/submit_fir.sh [SCOPE=global|world] [BLOCKS=4] [STEPS=600] [TIME=23:59:00]
# Optional env overrides (none hardcoded):
#   FRESH_SHARE=0.10                  (default from knobs-birdreflect.sh; set 0.0 for zero-fresh ablation)
#   MAX_ACTIONS=4                     (default 1 in knobs; set 4 for multi-action)
#   WORLD_PATIENCE_LEVELS='[16,48,96]' (optional per-floor world patience)
#   WORLD_CULL_EVERY=30 WORLD_CULL_MIN=24 (optional periodic cull of shallowest non-protected world)
#   PUCT_WORLDS=16 ARCHIVE_SIZE=512   (optional tree pool overrides)
#   CKPT_KEEP_INTERVAL=50             (milestone checkpoints kept every N steps)
#   RUN_TAG=<tag>                     (appended to job name, job dir, and ckpt dir so parallel variants never collide)
#   CLAUDE_JUDGE_TOKEN_FILE=~/.claude_judge_token   CLAUDE_JUDGE_CONFIG_DIR=~/.claude-judge
#   JUDGE_TUNNEL=<ssh_host>                         REPO=$SCRATCH/factory/agent-rl/prime-rl
#   SCRATCH=/scratch/$USER
set -eu
SCOPE=${1:-global}
BLOCKS=${2:-4}
STEPS=${3:-600}
WALLTIME=${4:-23:59:00}
ACCOUNT=${ACCOUNT:-${SBATCH_ACCOUNT:-}}
[ -n "$ACCOUNT" ] || { echo "ERROR: pass ACCOUNT=<your_fir_account> (or export SBATCH_ACCOUNT)"; exit 2; }
case "$SCOPE" in world|global) ;; *) echo "ERROR: SCOPE must be 'world' or 'global', got '$SCOPE'"; exit 2 ;; esac

BDIR=$(cd "$(dirname "$0")" && pwd)
CODE=$(cd "$BDIR/../../.." && pwd)
SHA=$(git -C "$CODE" rev-parse --short=9 HEAD 2>/dev/null || basename "$CODE")
export SCRATCH=${SCRATCH:-/scratch/$USER}
A=$SCRATCH/factory/agent-rl
TAG_SUFFIX=${RUN_TAG:+-$RUN_TAG}
DIR=$A/jobs/birdreflect-fir-${SCOPE}${TAG_SUFFIX}
CKPT=$SCRATCH/factory/craftax-ckpt/birdreflect-${SCOPE}${TAG_SUFFIX}-fir
CHAIN_LIST=$DIR/chain.list
mkdir -p "$DIR/logs" "$CKPT"

# Populate deps/verifiers + renderers ONLY from a source that has verifiers/v1/memory.py
if [ ! -f "$CODE/deps/verifiers/verifiers/v1/memory.py" ]; then
  REF=$(ls "$A"/wt-perturn/deps/verifiers/verifiers/v1/memory.py "$A"/wt-roots-*/deps/verifiers/verifiers/v1/memory.py "$A"/prime-rl-cx/deps/verifiers/verifiers/v1/memory.py "$A"/prime-rl/deps/verifiers/verifiers/v1/memory.py 2>/dev/null | head -n 1 || true)
  if [ -n "$REF" ]; then
    DEPS_SRC=$(dirname "$(dirname "$(dirname "$(dirname "$REF")")")")
    rm -rf "$CODE/deps"
    mkdir -p "$CODE/deps"
    cp -a "$DEPS_SRC/verifiers" "$CODE/deps/"
    [ -d "$DEPS_SRC/renderers" ] && cp -a "$DEPS_SRC/renderers" "$CODE/deps/"
    echo "[birdreflect-fir] copied verifiers+renderers (with v1/memory.py) from $DEPS_SRC -> $CODE/deps"
  else
    echo "[birdreflect-fir] no external deps with v1/memory.py found; relying on venv" >&2
  fi
fi

# Detect REPO (prefer venv that actually has craftax installed)
if [ -z "${REPO:-}" ]; then
  if [ -x "$A/prime-rl-cx/.venv/bin/python" ] && "$A/prime-rl-cx/.venv/bin/python" -c "import craftax" >/dev/null 2>&1; then
    REPO=$A/prime-rl-cx
  elif [ -x "$A/prime-rl/.venv/bin/python" ] && "$A/prime-rl/.venv/bin/python" -c "import craftax" >/dev/null 2>&1; then
    REPO=$A/prime-rl
  elif [ -d "$A/prime-rl-cx/.venv" ]; then
    REPO=$A/prime-rl-cx
  else
    REPO=$A/prime-rl
  fi
fi

TOKEN_FILE=${CLAUDE_JUDGE_TOKEN_FILE:-$HOME/.claude_judge_token}
CONFIG_DIR=${CLAUDE_JUDGE_CONFIG_DIR:-$HOME/.claude-judge}

KNOBS_FILE=$DIR/knobs-${SCOPE}${TAG_SUFFIX}.sh
cat > "$KNOBS_FILE" <<EOF
source "$BDIR/knobs-birdreflect.sh"
export STRATEGY_SCOPE="$SCOPE"
${FRESH_SHARE:+export FRESH_SHARE="$FRESH_SHARE"}
${MAX_ACTIONS:+export MAX_ACTIONS="$MAX_ACTIONS"}
${WORLD_PATIENCE_LEVELS:+export WORLD_PATIENCE_LEVELS='$WORLD_PATIENCE_LEVELS'}
${WORLD_CULL_EVERY:+export WORLD_CULL_EVERY="$WORLD_CULL_EVERY"}
${WORLD_CULL_MIN:+export WORLD_CULL_MIN="$WORLD_CULL_MIN"}
${PUCT_WORLDS:+export PUCT_WORLDS="$PUCT_WORLDS"}
${ARCHIVE_SIZE:+export ARCHIVE_SIZE="$ARCHIVE_SIZE"}
export CODE_REPO="$CODE"
export REPO="$REPO"
export CKPT_DIR="$CKPT"
export CKPT_EVERY=4
export CKPT_KEEP_LAST=2
export CKPT_KEEP_INTERVAL=${CKPT_KEEP_INTERVAL:-50}
export JUDGE_BACKEND=claude_cli JUDGE_MODEL=haiku JUDGE_MODE=group CLAUDE_JUDGE_EFFORT=medium CLAUDE_JUDGE_CONCURRENCY=4
export CLAUDE_JUDGE_TOKEN_FILE="$TOKEN_FILE" CLAUDE_JUDGE_CONFIG_DIR="$CONFIG_DIR"
${CLAUDE_JUDGE_BIN:+export CLAUDE_JUDGE_BIN="$CLAUDE_JUDGE_BIN"}
export JUDGE_FALLBACK_BACKEND=codex_cli JUDGE_FALLBACK_MODEL=gpt-6-luna CODEX_JUDGE_EFFORT=medium CODEX_JUDGE_CONCURRENCY=4
${CODEX_JUDGE_BIN:+export CODEX_JUDGE_BIN="$CODEX_JUDGE_BIN"}
export JUDGE_FALLBACK2_BACKEND=openai JUDGE_FALLBACK2_MODEL=gemini-3.5-flash-lite
${JUDGE_TUNNEL:+export JUDGE_TUNNEL="$JUDGE_TUNNEL"}
EOF

PREV=""
for i in $(seq 1 "$BLOCKS"); do
  DEP=()
  [ -n "$PREV" ] && DEP=(--dependency="afterany:$PREV")
  id=$(sbatch --parsable "${DEP[@]}" \
    --account="$ACCOUNT" \
    --time="$WALLTIME" \
    --job-name="bref-${SCOPE}${TAG_SUFFIX}-fir${i}" \
    --output="$DIR/logs/%x-%j.out" \
    --error="$DIR/logs/%x-%j.err" \
    "$BDIR/craftax.birdreflect.fir.sbatch" kve-summary "$STEPS" 64 64 \
    BIRDREFLECT_DIR="$BDIR" KNOBS="$KNOBS_FILE" CHAIN_LIST="$CHAIN_LIST")
  id=${id%%;*}
  echo "$(date +'%Y-%m-%d %H:%M') fir train $id bref-${SCOPE}${TAG_SUFFIX}-fir${i} scope=$SCOPE fresh=${FRESH_SHARE:-0.25} max_act=${MAX_ACTIONS:-1} wpl=${WORLD_PATIENCE_LEVELS:-default} steps=$STEPS sha=$SHA prev=${PREV:-none}" | tee -a "$DIR/jobs.txt"
  PREV=$id
done
