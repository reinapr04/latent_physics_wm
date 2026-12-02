#!/bin/bash
# sbatch wrapper: run a command only on a node whose GPU works; otherwise resubmit this job
# excluding the node (up to 6 hops). Usage, from the repo root:
#   EXCLUDE=nodeA,nodeB sbatch -p all --gres=gpu:1 ... --job-name=NAME scripts/gpu_retry.sh <command...>
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"  # sbatch runs a spool copy of this script
cd "$ROOT"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate "${CONDA_ENV:-lpwm}"
host=$(hostname -s)
if ! timeout 180 python -c 'import torch; torch.zeros(1, device="cuda")' >/dev/null 2>&1; then  # a hang counts as broken
  echo "BADNODE $host (hop ${HOPS:-0}, excluded: ${EXCLUDE:-none})"
  if [ "${HOPS:-0}" -ge 6 ]; then echo "giving up"; exit 1; fi
  EX="${EXCLUDE:+$EXCLUDE,}$host"
  NEW=$(EXCLUDE="$EX" HOPS=$(( ${HOPS:-0} + 1 )) sbatch --parsable -p all --gres=gpu:1 --cpus-per-task=8 --mem=48G \
      --time=02:00:00 --exclude="$EX" --job-name="$SLURM_JOB_NAME" \
      --output="$ROOT/slurm_logs/${SLURM_JOB_NAME}_%j.out" "$ROOT/scripts/gpu_retry.sh" "$@")
  echo "resubmitted as $NEW excluding $EX"
  exit 1
fi
echo "node $host, GPU ok: $(nvidia-smi -L 2>/dev/null | head -1)"
exec "$@"
