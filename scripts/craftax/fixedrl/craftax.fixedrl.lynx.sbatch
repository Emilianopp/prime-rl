#!/bin/bash
#SBATCH --job-name=fxrl-nomem-lx
#SBATCH --account=mila
#SBATCH --partition=gpubase_interac
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=512G
#SBATCH --time=5:59:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/scratch/mila/y/yuns/factory/agent-rl/jobs/fixedrl-1223/logs/%x-%j.out
#SBATCH --error=/scratch/mila/y/yuns/factory/agent-rl/jobs/fixedrl-1223/logs/%x-%j.err
# Lynx wrapper (4x B200, 6h blocks) for Experiment 1 (Fixed-RL No-Mem, 0 -> 400 steps).
POS=()
for a in "$@"; do
  case $a in [A-Z_]*=*) export "$a" ;; *) POS+=("$a") ;; esac
done
if [ -n "${KNOBS:-}" ]; then
  _given=" $(for a in "$@"; do echo -n "${a%%=*} "; done)"
  for a in $(cat "$KNOBS"); do
    case $a in [A-Z_]*=*) case "$_given" in *" ${a%%=*} "*) ;; *) export "$a" ;; esac ;; esac
  done
fi
export SCRATCH=/scratch/mila/y/yuns CC_CLUSTER=lynx PATH=$HOME/.local/bin:$PATH
export EXTRA_ARGS="--inference.sglang.attention-backend ${SGL_ATTN:-flashinfer} ${EXTRA_ARGS:-}"
export REPO=${REPO:-$SCRATCH/factory/agent-rl/prime-rl}
INNER=${FIXEDRL_DIR:-$CODE_REPO/scripts/craftax/fixedrl}/craftax.fixedrl.alliance.sbatch
cd "$SCRATCH/factory/agent-rl/jobs"
exec bash "$INNER" ${POS[@]+"${POS[@]}"}
