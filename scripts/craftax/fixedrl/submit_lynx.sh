#!/bin/bash
# Self-contained Lynx submission script for Experiment 1 (Fixed-RL No-Mem, 0 -> 400 steps, 4x B200).
# Run directly on Lynx from a checked-out worktree of origin/craftax-4b-fixedrl:
#   bash <worktree>/scripts/craftax/fixedrl/submit_lynx.sh [BLOCKS=4] [STEPS=400]
set -eu
BLOCKS=${1:-4}
STEPS=${2:-400}
LDIR=$(cd "$(dirname "$0")" && pwd)
CODE=$(cd "$LDIR/../../.." && pwd)
SHA=$(git -C "$CODE" rev-parse --short=9 HEAD 2>/dev/null || basename "$CODE")
A=/scratch/mila/y/yuns/factory/agent-rl
DIR=$A/jobs/fixedrl-1223
CKPT=/scratch/mila/y/yuns/factory/craftax-ckpt/fixedrl-nomem40-lynx
RUNS=/scratch/mila/y/yuns/factory/runs/craftax-kve-summary
mkdir -p "$DIR/logs" "$CKPT"

# Ensure deps/verifiers is populated in this worktree (copy symlinks from an existing wt-roots-* or prime-rl/deps)
if [ ! -d "$CODE/deps/verifiers/verifiers" ]; then
  REF=$(ls -d "$A"/wt-roots-*/deps/verifiers/verifiers "$A"/wt-perturn/deps/verifiers/verifiers "$A"/prime-rl/deps/verifiers/verifiers 2>/dev/null | head -n 1 || true)
  if [ -n "$REF" ]; then
    DEPS_SRC=$(dirname "$(dirname "$REF")")
    rm -rf "$CODE/deps"
    cp -a "$DEPS_SRC" "$CODE/deps"
    echo "[fixedrl-lynx] copied deps from $DEPS_SRC -> $CODE/deps"
  else
    echo "[fixedrl-lynx] WARNING: could not find deps/verifiers; relying on cluster fallback" >&2
  fi
fi

KNOBS_FILE=$DIR/knobs-fixedrl-nomem-lynx.txt
cat > "$KNOBS_FILE" <<EOF
CODE_REPO=$CODE FIXEDRL_DIR=$LDIR CKPT_DIR=$CKPT CKPT_EVERY=10 WIDTH=8 MAMBA_SLOTS=128 CODE_FACTS=1 CODE_RULES=1 OPEN_GOALS=1 VISIBLE_LIST=1 FEEDBACK=1 MAX_ACTIONS=4 GPU_METRICS=1 SEGMENT_TURNS=40 SEGMENT_TOKENS=52000 SEGMENT_TOKENS_PLAY=1 MAX_TURNS=20 DARK_INFO=1 VITALS_INFO=1 TORCH_FEEDBACK=1 TORCH_FEEDBACK_NONE=1 TORCH_RETRY=1 WATER_FEEDBACK=1 NOTES_FINDINGS=0 NOTES_STATE=1 PLAN_PLACES=1 PLAN_NO_DEFAULT_DIRECTION=1 PLAN_NEXT=1 NOTES_JUDGE=code MISSING_NOTES_PENALTY=1 STATE_WEIGHT=1 STATE_ANY_FLOOR=1 STATE_SURFACE_ONLY=1 STATE_VALUE_DELTA=1 DEPTH_WEIGHT=1 DEPTH_DESCENT_POINTS=4 DEPTH_REACH_POINTS=2 DEPTH_LADDER_POINTS=1.0 DEATH_WEIGHT=0.25 FORFEIT_PENALTY=1 VALID_ACTION_BONUS=0.25 VALID_ACTION_EFFECTIVE=1 VALID_ACTION_USEFUL_SHARE=1 ADHERENCE_WEIGHT=0 ADHERENCE_MODE=code TRAJECTORY_WEIGHT=1.0 TRAJECTORY_DEPTH=1 TRAJECTORY_LIGHT=1 TRAJECTORY_FULL=1 TRAJECTORY_PLAN_CHOICE=1 TRAJECTORY_NOTES_GRADE=1 TRAJECTORY_WASTE_CAP=1 TRAJECTORY_GRADE_WEIGHTS={advance=2.0,choice=1.5,prospect=1.0,safety=0.5,waste=0.25} TRAJECTORY_STD_FLOOR=0.25 KL_COEF=0.01 SELECTION=puct PUCT_C=1 PUCT_WORLDS=16 ARCHIVE_SIZE=512 FRESH_SHARE=0.25 FILL_WORLDS=1 WORLD_INFLIGHT=2 WORLD_PATIENCE=32 LEVEL_KEY=floor LEVEL_PATIENCE=2 DRAW_FACTOR=2 DEATH_KEY=deaths KEEP_KEY=floor DEPTH_PATIENCE=1 SEARCH_DEPTH_WEIGHT=2 SEARCH_EXPLORE_WEIGHT=0.5 SEARCH_VITALS_WEIGHT=3 PROTECT_DEEPEST_WORLDS=4 TREE_DEPTH=100000 DEPTH_SCHEDULE=[[0,100000]] JUDGE_BACKEND=claude_cli JUDGE_MODEL=haiku JUDGE_MODE=group CLAUDE_JUDGE_EFFORT=medium CLAUDE_JUDGE_CONCURRENCY=4 CLAUDE_JUDGE_TOKEN_FILE=~/.claude_judge_token2 CLAUDE_JUDGE_CONFIG_DIR=~/.claude-judge2 CLAUDE_JUDGE_BIN=/scratch/mila/y/yuns/factory/judge-bin/claude JUDGE_FALLBACK_BACKEND=codex_cli JUDGE_FALLBACK_MODEL=gpt-6-luna CODEX_JUDGE_EFFORT=medium CODEX_JUDGE_CONCURRENCY=4 CODEX_JUDGE_BIN=/scratch/mila/y/yuns/factory/judge-bin/codex JUDGE_FALLBACK2_BACKEND=openai JUDGE_FALLBACK2_MODEL=gemini-3.5-flash-lite KEEP_JUDGE_GROUPS=1
EOF

EXCL="lg00601,lg00702,lg00801,lg00802,lg00901,lg01002,lg01201,lg01203"
PREV=""
for i in $(seq 1 "$BLOCKS"); do
  DEP=(); RES=()
  if [ -n "$PREV" ]; then
    DEP=(--dependency="afterany:$PREV")
    RES=(RESUME_FROM="$RUNS/$PREV")
  fi
  id=$(sbatch --parsable "${DEP[@]}" \
    --exclude="$EXCL" \
    --job-name="fxrl-nomem-lx$i" \
    "$LDIR/craftax.fixedrl.lynx.sbatch" kve-summary "$STEPS" 64 64 KNOBS="$KNOBS_FILE" "${RES[@]}")
  id=${id%%;*}
  echo "$(date +'%Y-%m-%d %H:%M') lynx train $id fxrl-nomem-lx$i steps=$STEPS sha=$SHA prev=${PREV:-none}" | tee -a "$DIR/jobs.txt"
  PREV=$id
done
