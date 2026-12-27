#!/bin/bash
#SBATCH --job-name=bref-tamia
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=11:59:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# Portable Tamia 4x H100 wrapper for Coordinated Contrastive Reflection (craftax-4b-bird-reflect).
# Pass --account=<your_account> on sbatch or via submit_tamia.sh (no hardcoded account or tokens).
POS=()
for a in "$@"; do
  case $a in [A-Z_]*=*) export "$a" ;; *) POS+=("$a") ;; esac
done
export SCRATCH=${SCRATCH:-/scratch/${USER:0:1}/$USER}
export CC_CLUSTER=tamia
BDIR=${BIRDREFLECT_DIR:-$(cd "$(dirname "$0")" && pwd)}
[ -n "${KNOBS:-}" ] && [ -f "$KNOBS" ] && source "$KNOBS"

# Self-healing multi-block chain resume: scan CKPT_DIR + CHAIN_LIST for the newest step with both halves.
if [ -n "${CHAIN_LIST:-}" ] && [ -z "${RESUME_FROM:-}" ]; then
  TARGET_STEPS=${POS[1]:-600}
  RUN_ROOT=${OUT_ROOT:-$SCRATCH/factory/runs}/craftax-${POS[0]:-kve-summary}
  touch "$CHAIN_LIST"
  FOUND_STEP="" FOUND_SRC=""
  if [ -n "${CKPT_DIR:-}" ] && [ -d "$CKPT_DIR/checkpoints" ]; then
    for s in $(ls -d "$CKPT_DIR/checkpoints/step_"* 2>/dev/null | sed 's|.*/step_||' | grep -E '^[0-9]+$' | sort -rn); do
      [ -f "$CKPT_DIR/checkpoints/step_$s/trainer/.metadata" ] || continue
      for o in $(tac "$CHAIN_LIST"); do
        if ls "$o/run"/*/checkpoints/step_$s/orchestrator/progress.pt >/dev/null 2>&1; then
          FOUND_STEP=$s FOUND_SRC=$o
          break 2
        fi
      done
    done
  fi
  if [ -n "$FOUND_STEP" ]; then
    if [ "$FOUND_STEP" -ge "$TARGET_STEPS" ]; then
      echo "[bref-tamia] already reached step $FOUND_STEP >= $TARGET_STEPS (in $FOUND_SRC); chain complete, exiting 0."
      exit 0
    fi
    export RESUME_FROM="$FOUND_SRC" RESUME_STEP="$FOUND_STEP"
    echo "[bref-tamia] auto-resume from step $FOUND_STEP ($FOUND_SRC)"
  else
    if [ -n "${CKPT_DIR:-}" ] && [ -d "$CKPT_DIR" ] && [ -n "$(ls -A "$CKPT_DIR" 2>/dev/null)" ]; then
      echo "[bref-tamia] no complete checkpoint pair found; clearing partial $CKPT_DIR for fresh start"
      rm -rf "$CKPT_DIR"/*
    fi
    echo "[bref-tamia] starting fresh (target steps=$TARGET_STEPS)"
  fi
  [ -n "${SLURM_JOB_ID:-}" ] && echo "$RUN_ROOT/$SLURM_JOB_ID" >> "$CHAIN_LIST"
fi

exec bash "$BDIR/craftax.birdreflect.alliance.sbatch" ${POS[@]+"${POS[@]}"}
