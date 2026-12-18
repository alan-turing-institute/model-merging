#!/bin/bash
# Runs merge/task_vector_angles.py on one A100 node (job-task-vector-angles.yml):
# the angles between the task vectors of the experts a merge combines, and how
# much of each the dense merge methods keep.
#
# Usage, from the repo root:
#   bash evaluate/Azure/task_vector_angles_job.sh <project root> <out dir> task <gemma|mistral|llama> <seeds>
#   bash evaluate/Azure/task_vector_angles_job.sh <project root> <out dir> data <crime|xsum> <seeds>
# <seeds>: comma-separated, e.g. 1,2,3,4,5. data runs splits 2, 4 and 8.
# Reads the experts from <project root>/models/ (read-only mount) and downloads
# the base model from the Hub (needs HF_TOKEN). Writes
#   <out dir>/task_vector_angles_<model>.json             (task)
#   <out dir>/data_vector_angles_<task>_s<seeds>.json     (data)
set -euo pipefail
USAGE="usage: bash evaluate/Azure/task_vector_angles_job.sh <project root> <out dir> <task|data> <model|task> <seeds>"
PROJECT=${1:?$USAGE}; OUT=${2:?$USAGE}; KIND=${3:?$USAGE}; WHAT=${4:?$USAGE}; SEEDS=${5:?$USAGE}
REPO=$PWD
[[ -n ${HF_TOKEN:-} ]] || echo "WARNING: no HF_TOKEN; the gated base model will not download" >&2
source "$REPO/evaluate/Azure/setup_nvme.sh"   # sets SCRATCH
export HF_HOME=$SCRATCH/hf UV_CACHE_DIR=$SCRATCH/uv-cache UV_PROJECT_ENVIRONMENT=$SCRATCH/merge-venv
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free -g | head -2
uv sync --project "$REPO/merge" --frozen --quiet
mkdir -p "$OUT"
cd "$REPO/merge"
case $KIND in
  task) out=$OUT/task_vector_angles_$WHAT.json; extra=() ;;
  data) out=$OUT/data_vector_angles_${WHAT}_s${SEEDS//,/_}.json; extra=(--splits 2 4 8) ;;
  *) echo "$USAGE" >&2; exit 1 ;;
esac
MODELS=$PROJECT/models
# The crime data-parallel models (the full-data LoRA and the split LoRAs) are
# only in the archives tars/crime_seed_<S>.tar.zst (copytools/CONTENTS.md), not
# unpacked under models/. Stream each seed's archive and unpack all but the
# merged models (*_merge_*, ~all of its 200 GB) onto the NVMe scratch.
if [[ $KIND == data && $WHAT == crime ]]; then
  MODELS=$SCRATCH/crime_tree/models
  mkdir -p "$SCRATCH/crime_tree"
  for s in ${SEEDS//,/ }; do
    tarball=$PROJECT/tars/crime_seed_$s.tar.zst
    echo "Unpacking the adapters from $tarball"; t0=$SECONDS
    if command -v zstd >/dev/null; then
      zstd -dc "$tarball" | tar -C "$SCRATCH/crime_tree" -xf - --exclude='*_merge_*'
    else
      uv run --no-project --with zstandard python -c '
import sys, tarfile, zstandard
with open(sys.argv[1], "rb") as f, tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f), mode="r|") as t:
    for m in t:
        if "_merge_" not in m.name:
            t.extract(m, sys.argv[2], filter="data")
' "$tarball" "$SCRATCH/crime_tree"
    fi
    echo "  done in $((SECONDS - t0)) s; $(du -sh "$MODELS/crime/seed_$s" | cut -f1) unpacked"
  done
  find "$MODELS/crime" -maxdepth 3 -type d | sort
fi
uv run --project "$REPO/merge" --frozen python task_vector_angles.py "$KIND" "$WHAT" --seeds ${SEEDS//,/ } \
  "${extra[@]}" --models "$MODELS" --output "$out"
echo "ANGLES_COMPLETE"
