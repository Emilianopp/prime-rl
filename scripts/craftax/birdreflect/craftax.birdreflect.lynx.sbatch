#!/bin/bash
#SBATCH --job-name=bref-lynx
#SBATCH --partition=gpubase_interac
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=512G
#SBATCH --time=5:59:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# Portable Lynx 4x B200 wrapper for Coordinated Contrastive Reflection (craftax-4b-bird-reflect).
# Pass --account=<your_account> on sbatch or via ACCOUNT=... submit_lynx.sh (no hardcoded account or tokens).
POS=()
for a in "$@"; do
  case $a in [A-Z_]*=*) export "$a" ;; *) POS+=("$a") ;; esac
done
export SCRATCH=${SCRATCH:-/scratch/mila/${USER:0:1}/$USER}
export CC_CLUSTER=lynx
export PATH=$HOME/.local/bin:$PATH
BDIR=${BIRDREFLECT_DIR:-$(cd "$(dirname "$0")" && pwd)}
[ -n "${KNOBS:-}" ] && [ -f "$KNOBS" ] && source "$KNOBS"
# Prepend flashinfer attention backend for B200 SGLang while preserving EXTRA_ARGS from knobs
export EXTRA_ARGS="--inference.sglang.attention-backend ${SGL_ATTN:-flashinfer} ${EXTRA_ARGS:-}"
export REPO=${REPO:-$SCRATCH/factory/agent-rl/prime-rl}
cd "$SCRATCH/factory/agent-rl/jobs"
exec bash "$BDIR/craftax.birdreflect.alliance.sbatch" ${POS[@]+"${POS[@]}"}
