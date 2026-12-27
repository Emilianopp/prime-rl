#!/bin/bash
# Portable Tamia submission script for Coordinated Contrastive Reflection (FROM SCRATCH on Qwen/Qwen3.5-4B, 4x H100).
# Usage:
#   ACCOUNT=<slurm_account> bash <worktree>/scripts/craftax/birdreflect/submit_tamia.sh [SCOPE=global|world] [BLOCKS=2] [STEPS=200] [TIME=11:59:00]
# Optional env overrides (none hardcoded):
#   FRESH_SHARE=0.25 (default from knobs-birdreflect.sh; set 0.0 for zero-fresh ablation)
#   MAX_ACTIONS=1    (default 1; set 4 for multi-action ablation)
#   RUN_TAG=<tag>    (appended to job name, job dir, and ckpt dir so parallel variants never collide)
#   CLAUDE_JUDGE_TOKEN_FILE=~/.claude_judge_token   CLAUDE_JUDGE_CONFIG_DIR=~/.claude-judge
#   SCRATCH=/scratch/<initial>/$USER                REPO=$SCRATCH/factory/agent-rl/prime-rl
set -eu
SCOPE=${1:-global}
BLOCKS=${2:-2}
STEPS=${3:-200}
WALLTIME=${4:-11:59:00}
ACCOUNT=${ACCOUNT:-${SBATCH_ACCOUNT:-}}
[ -n "$ACCOUNT" ] || { echo "ERROR: pass ACCOUNT=<your_tamia_account> (or export SBATCH_ACCOUNT)"; exit 2; }
case "$SCOPE" in world|global) ;; *) echo "ERROR: SCOPE must be 'world' or 'global', got '$SCOPE'"; exit 2 ;; esac

BDIR=$(cd "$(dirname "$0")" && pwd)
CODE=$(cd "$BDIR/../../.." && pwd)
SHA=$(git -C "$CODE" rev-parse --short=9 HEAD 2>/dev/null || basename "$CODE")
export SCRATCH=${SCRATCH:-/scratch/${USER:0:1}/$USER}
A=$SCRATCH/factory/agent-rl
TAG_SUFFIX=${RUN_TAG:+-$RUN_TAG}
DIR=$A/jobs/birdreflect-tamia-${SCOPE}${TAG_SUFFIX}
CKPT=$SCRATCH/factory/craftax-ckpt/birdreflect-${SCOPE}${TAG_SUFFIX}-tamia
RUNS=$SCRATCH/factory/runs/craftax-kve-summary
mkdir -p "$DIR/logs" "$CKPT"

# Populate deps/verifiers + renderers ONLY from a source that has verifiers/v1/memory.py (never stale prime-rl/deps or prime-envs/.git)
if [ ! -f "$CODE/deps/verifiers/verifiers/v1/memory.py" ]; then
  REF=$(ls "$A"/wt-perturn/deps/verifiers/verifiers/v1/memory.py "$A"/wt-roots-*/deps/verifiers/verifiers/v1/memory.py "$A"/prime-rl-cx/deps/verifiers/verifiers/v1/memory.py "$A"/prime-rl/deps/verifiers/verifiers/v1/memory.py 2>/dev/null | head -n 1 || true)
  if [ -n "$REF" ]; then
    DEPS_SRC=$(dirname "$(dirname "$(dirname "$(dirname "$REF")")")")
    rm -rf "$CODE/deps"
    mkdir -p "$CODE/deps"
    cp -a "$DEPS_SRC/verifiers" "$CODE/deps/"
    [ -d "$DEPS_SRC/renderers" ] && cp -a "$DEPS_SRC/renderers" "$CODE/deps/"
    echo "[birdreflect-tamia] copied verifiers+renderers (with v1/memory.py) from $DEPS_SRC -> $CODE/deps"
  else
    echo "[birdreflect-tamia] no external deps with v1/memory.py found; relying on prime-rl/.venv" >&2
  fi
fi

# Detect REPO (prime-rl venv root on Tamia)
if [ -z "${REPO:-}" ]; then
  if [ -d "$A/prime-rl/.venv" ]; then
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
export CODE_REPO="$CODE"
export REPO="$REPO"
export CKPT_DIR="$CKPT"
export CKPT_EVERY=4
export CKPT_KEEP_LAST=2
export CKPT_KEEP_INTERVAL=50
export JUDGE_BACKEND=claude_cli JUDGE_MODEL=haiku JUDGE_MODE=group CLAUDE_JUDGE_EFFORT=medium CLAUDE_JUDGE_CONCURRENCY=4
export CLAUDE_JUDGE_TOKEN_FILE="$TOKEN_FILE" CLAUDE_JUDGE_CONFIG_DIR="$CONFIG_DIR"
export JUDGE_FALLBACK_BACKEND=codex_cli JUDGE_FALLBACK_MODEL=gpt-6-luna CODEX_JUDGE_EFFORT=medium CODEX_JUDGE_CONCURRENCY=4
export JUDGE_FALLBACK2_BACKEND=openai JUDGE_FALLBACK2_MODEL=gemini-3.5-flash-lite
EOF

PREV=""
for i in $(seq 1 "$BLOCKS"); do
  DEP=(); RES=()
  if [ -n "$PREV" ]; then
    DEP=(--dependency="afterany:$PREV")
    RES=(RESUME_FROM="$RUNS/$PREV")
  fi
  id=$(sbatch --parsable "${DEP[@]}" \
    --account="$ACCOUNT" \
    --time="$WALLTIME" \
    --job-name="bref-${SCOPE}${TAG_SUFFIX}-tm${i}" \
    --output="$DIR/logs/%x-%j.out" \
    --error="$DIR/logs/%x-%j.err" \
    "$BDIR/craftax.birdreflect.tamia.sbatch" kve-summary "$STEPS" 64 64 \
    BIRDREFLECT_DIR="$BDIR" KNOBS="$KNOBS_FILE" "${RES[@]}")
  id=${id%%;*}
  echo "$(date +'%Y-%m-%d %H:%M') tamia train $id bref-${SCOPE}${TAG_SUFFIX}-tm${i} scope=$SCOPE fresh=${FRESH_SHARE:-0.25} max_act=${MAX_ACTIONS:-1} steps=$STEPS sha=$SHA prev=${PREV:-none}" | tee -a "$DIR/jobs.txt"
  PREV=$id
done
