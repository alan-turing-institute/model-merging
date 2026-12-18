#!/bin/bash
# The Azure ML counterpart of merge/moe_router_probe.sbatch, for a batch of
# task MoEs probed one after another on one A100 80GB node (job-probe.yml).
# The MoEs are ~48 GB in bf16.
#
# Usage, from the repo root:
#   bash evaluate/Azure/probe_job.sh <project root> <out dir> <probe list> [--overlay <dir>] [moe_router_probe.py args...]
# --overlay: a results/ tree laid over the project's (e.g. an export job's
# changed/ folder, export_job.sh), for result JSONs not yet in the project's
# results/: its files are used where they exist, the project's elsewhere.
# The probe list has one MoE per line (blank lines and # comments ignored):
#   <mistral|llama> <seed> <hidden|random|prompt_mean|prompts>
# As moe_router_probe.sbatch, each reads
#   ../models/task_merge/seed_<S>/<stem>_task_moe_4[_<gate>]
#   ../results/task_merging/<model>/seed_<S>/moe[_<gate>]/{crime,wine,clinc150,xsum}.json
# from the mounted project tree, and writes routing.json to
#   <out dir>/task_merging/<model>/seed_<S>/moe[_<gate>]/routing.json
# (the results/ layout, to copy into results/ afterwards). The job fails at the
# end if any probe failed; the others still run.
set -euo pipefail
USAGE="usage: bash evaluate/Azure/probe_job.sh <project root> <out dir> <probe list> [--overlay <dir>] [moe_router_probe.py args...]"
PROJECT=${1:?$USAGE}; OUT=${2:?$USAGE}; LIST=${3:?$USAGE}
shift 3
OVERLAY=
if [[ ${1:-} == --overlay ]]; then OVERLAY=$(realpath "${2:?$USAGE}"); shift 2; fi
[[ ${1:-} == -- ]] && shift
REPO=$PWD
LIST=$(realpath "$LIST")

for d in models results; do
  [[ -e $REPO/$d ]] && { echo "$REPO/$d already exists; expected it to be left out of the code snapshot" >&2; exit 1; }
  ln -s "$PROJECT/$d" "$REPO/$d"
done
if [[ -n $OVERLAY ]]; then
  # A tree of links to the project's results/, with the overlay's files linked over them.
  rm "$REPO/results"
  for src in "$(realpath "$PROJECT/results")" "$OVERLAY"; do
    (cd "$src" && find . -type d) | while IFS= read -r d; do mkdir -p "$REPO/results/$d"; done
    (cd "$src" && find . -type f) | while IFS= read -r f; do ln -sfn "$src/${f#./}" "$REPO/results/$f"; done
  done
  echo "results/: the project's, with $(find "$OVERLAY" -type f | wc -l) files from $OVERLAY over them"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# As moe_router_probe.sbatch: evaluate/'s environment, run from merge/.
export UV_PROJECT_ENVIRONMENT=/tmp/eval-venv UV_CACHE_DIR=/tmp/uv-cache
uv sync --project "$REPO/evaluate" --frozen --quiet
cd "$REPO/merge"
[[ -f moe_router_probe.py ]] || { echo "no moe_router_probe.py in $PWD" >&2; exit 1; }

FAILED=0
while read -r MODEL SEED GATE _; do
  [[ -z ${MODEL:-} || $MODEL == \#* ]] && continue
  case $MODEL in mistral) STEM=mistral_7b ;; llama) STEM=llama3_8b ;; *) echo "bad model $MODEL" >&2; FAILED=$((FAILED+1)); continue ;; esac
  TAG=; [[ ${GATE:-hidden} == hidden ]] || TAG=_$GATE
  MOE=../models/task_merge/seed_$SEED/${STEM}_task_moe_4$TAG
  RESULTS=../results/task_merging/$MODEL/seed_$SEED/moe$TAG
  DEST=$OUT/task_merging/$MODEL/seed_$SEED/moe$TAG/routing.json
  echo
  echo "=================== $MODEL seed $SEED ${GATE:-hidden} ==================="
  START=$SECONDS
  if [[ ! -f $MOE/mergekit_moe_config.yml ]]; then echo "FAIL no MoE at $MOE" >&2; FAILED=$((FAILED+1)); continue; fi
  if [[ ! -f $RESULTS/xsum.json ]]; then echo "FAIL no result JSONs in $RESULTS" >&2; FAILED=$((FAILED+1)); continue; fi
  # stdin from /dev/null: otherwise uv or python could read the rest of the list.
  if uv run --project "$REPO/evaluate" --frozen python moe_router_probe.py "$MOE" "$RESULTS" \
       --output "$DEST" "$@" < /dev/null && [[ -s $DEST ]]; then
    echo "OK   $MODEL s$SEED ${GATE:-hidden} in $(( (SECONDS - START) / 60 )) min -> ${DEST#$OUT/}"
  else
    echo "FAIL $MODEL s$SEED ${GATE:-hidden}" >&2; FAILED=$((FAILED+1))
  fi
done < "$LIST"

echo
if [[ $FAILED -gt 0 ]]; then echo "$FAILED probe(s) FAILED" >&2; exit 1; fi
echo "PROBES_COMPLETE"
