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
exec bash "$BDIR/craftax.birdreflect.alliance.sbatch" ${POS[@]+"${POS[@]}"}
