#!/bin/bash
# Portable Lynx submission script for Coordinated Contrastive Reflection (FROM SCRATCH on Qwen/Qwen3.5-4B, 4x B200).
# Usage:
#   ACCOUNT=<slurm_account> bash <worktree>/scripts/craftax/birdreflect/submit_lynx.sh [SCOPE=global|world] [BLOCKS=4] [STEPS=200] [TIME=5:59:00]
# Optional env overrides (none hardcoded):
#   CLAUDE_JUDGE_TOKEN_FILE=~/.claude_judge_token   CLAUDE_JUDGE_CONFIG_DIR=~/.claude-judge
#   SCRATCH=/scratch/mila/<initial>/$USER           REPO=$SCRATCH/factory/agent-rl/prime-rl
#   EXCLUDE=lg00601,...                             SGL_ATTN=flashinfer
set -eu
SCOPE=${1:-global}
BLOCKS=${2:-4}
STEPS=${3:-200}
WALLTIME=${4:-5:59:00}
ACCOUNT=${ACCOUNT:-${SBATCH_ACCOUNT:-mila}}
case "$SCOPE" in world|global) ;; *) echo "ERROR: SCOPE must be 'world' or 'global', got '$SCOPE'"; exit 2 ;; esac

BDIR=$(cd "$(dirname "$0")" && pwd)
CODE=$(cd "$BDIR/../../.." && pwd)
SHA=$(git -C "$CODE" rev-parse --short=9 HEAD 2>/dev/null || basename "$CODE")
export SCRATCH=${SCRATCH:-/scratch/mila/${USER:0:1}/$USER}
A=$SCRATCH/factory/agent-rl
DIR=$A/jobs/birdreflect-lynx-$SCOPE
CKPT=$SCRATCH/factory/craftax-ckpt/birdreflect-$SCOPE-lynx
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
    echo "[birdreflect-lynx] copied verifiers+renderers (with v1/memory.py) from $DEPS_SRC -> $CODE/deps"
  else
    echo "[birdreflect-lynx] no external deps with v1/memory.py found; relying on prime-rl/.venv" >&2
  fi
fi

# Detect REPO (prime-rl venv root on Lynx)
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
CLAUDE_BIN=${CLAUDE_JUDGE_BIN:-$SCRATCH/factory/judge-bin/claude}
CODEX_BIN=${CODEX_JUDGE_BIN:-$SCRATCH/factory/judge-bin/codex}
EXCL=${EXCLUDE:-lg00601,lg00702,lg00801,lg00802,lg00901,lg01002,lg01201,lg01203}

KNOBS_FILE=$DIR/knobs-$SCOPE.sh
cat > "$KNOBS_FILE" <<EOF
source "$BDIR/knobs-birdreflect.sh"
export STRATEGY_SCOPE="$SCOPE"
export CODE_REPO="$CODE"
export REPO="$REPO"
export CKPT_DIR="$CKPT"
export CKPT_EVERY=4
export CKPT_KEEP_LAST=2
export CKPT_KEEP_INTERVAL=50
export JUDGE_BACKEND=claude_cli JUDGE_MODEL=haiku JUDGE_MODE=group CLAUDE_JUDGE_EFFORT=medium CLAUDE_JUDGE_CONCURRENCY=4
export CLAUDE_JUDGE_TOKEN_FILE="$TOKEN_FILE" CLAUDE_JUDGE_CONFIG_DIR="$CONFIG_DIR"
[ -x "$CLAUDE_BIN" ] && export CLAUDE_JUDGE_BIN="$CLAUDE_BIN"
export JUDGE_FALLBACK_BACKEND=codex_cli JUDGE_FALLBACK_MODEL=gpt-6-luna CODEX_JUDGE_EFFORT=medium CODEX_JUDGE_CONCURRENCY=4
[ -x "$CODEX_BIN" ] && export CODEX_JUDGE_BIN="$CODEX_BIN"
export JUDGE_FALLBACK2_BACKEND=openai JUDGE_FALLBACK2_MODEL=gemini-3.5-flash-lite
EOF

EXCL_ARG=()
[ -n "$EXCL" ] && EXCL_ARG=(--exclude="$EXCL")

PREV=""
for i in $(seq 1 "$BLOCKS"); do
  DEP=(); RES=()
  if [ -n "$PREV" ]; then
    DEP=(--dependency="afterany:$PREV")
    RES=(RESUME_FROM="$RUNS/$PREV")
  fi
  id=$(sbatch --parsable "${DEP[@]}" "${EXCL_ARG[@]}" \
    --account="$ACCOUNT" \
    --time="$WALLTIME" \
    --job-name="bref-${SCOPE}-lx${i}" \
    --output="$DIR/logs/%x-%j.out" \
    --error="$DIR/logs/%x-%j.err" \
    "$BDIR/craftax.birdreflect.lynx.sbatch" kve-summary "$STEPS" 64 64 \
    BIRDREFLECT_DIR="$BDIR" KNOBS="$KNOBS_FILE" "${RES[@]}")
  id=${id%%;*}
  echo "$(date +'%Y-%m-%d %H:%M') lynx train $id bref-${SCOPE}-lx${i} scope=$SCOPE steps=$STEPS sha=$SHA prev=${PREV:-none}" | tee -a "$DIR/jobs.txt"
  PREV=$id
done
