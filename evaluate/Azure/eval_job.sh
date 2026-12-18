#!/bin/bash
# The Azure ML counterpart of evaluate.sbatch, for a batch of evals run one
# after another on one A100 node (job-eval.yml on a100-cluster). Setup (venv,
# links, GPU check) is paid once per batch rather than once per eval.
#
# The job's code is the repo root. setup_tree.sh copies it to Isambard's path,
# /home/u6ui/jmcinroy.u6ui/model-merging, and links in the project tree from
# Isambard (models/, results/) and the datasets, mounted from blob storage,
# where the task files expect them (../models, ../datasets). Model and dataset
# paths, including the absolute ones recorded in the logs, are then the same
# as on Isambard.
#
# Usage, from the repo root:
#   bash evaluate/Azure/eval_job.sh <project root> <datasets> <log dir> <eval list>
# The eval list has one eval per line (blank lines and # comments ignored):
#   <name> <task> <model> [inspect eval args...]
# e.g.
#   eval_tm_clinc150_llama_ties_s3 clinc150 ../models/task_merge/seed_3/llama3_8b_task_merge_4_ties -T prompt_variant=labels
# <name> is the Isambard job name, recorded in the log as eval_job_name; <model>
# is relative to evaluate/, as in evaluate.sbatch. Each eval's log goes to
# <log dir>/<name>/, and <log dir>/summary.tsv lists every eval's outcome.
#
# An eval that fails does not stop the others; the job fails at the end if any
# eval's log is not status success, so a job marked Completed means every eval
# in it finished (unlike a Slurm COMPLETED).
#
# Restartable: an eval whose <log dir>/<name>/ already holds a successful log
# (from an earlier attempt of the same job, e.g. on a pre-empted low-priority
# node, with the log dir a read-write mount) is not rerun; one holding anything
# else is removed and rerun. Each eval is logged on the node's disk and its
# folder copied to <log dir> when it ends, so a log dir in blob storage only
# ever receives finished logs.
#
# Checked against evaluate.sbatch on main and the headers of the Isambard
# logs of 5-6 Nov 2026 (Inspect 0.3.260, as uv.lock): same model args (batch 8,
# greedy, bf16; MoE XSum adds -M batch_size=2), task args and provenance
# metadata; eval_azure_job/eval_job_name/hardware replace eval_slurm_job.
# Unlike Isambard (HF_HUB_OFFLINE=1 with a prepared cache) it runs online, so
# the XSum semantic scorer can fetch its encoder rather than score 0.0.
set -euo pipefail
USAGE="usage: bash evaluate/Azure/eval_job.sh <project root> <datasets> <log dir> <eval list>"
PROJECT=${1:?$USAGE}; DATASETS=${2:?$USAGE}; LOG_DIR=${3:?$USAGE}; LIST=${4:?$USAGE}
LIST=$(realpath "$LIST")
LOG_DIR=$(realpath -m "$LOG_DIR")
mkdir -p "$LOG_DIR"

echo "=== Evals in this batch ==="
grep -v -E '^\s*(#|$)' "$LIST" | awk '{print "  " $1}'

# The project at Isambard's path (see setup_tree.sh), so the logs record the
# same model_provenance and dataset_path as Isambard's and export_results.py
# can read them back.
source "$PWD/evaluate/Azure/setup_tree.sh" "$PROJECT" "$DATASETS"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
if (( NGPU > 1 )); then GPU="${NGPU}x $GPU"; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# On $SCRATCH (the NVMe disk) when run from merge_job.sh, else /tmp.
export UV_PROJECT_ENVIRONMENT=${SCRATCH:-/tmp}/eval-venv UV_CACHE_DIR=${SCRATCH:-/tmp}/uv-cache
cd "$REPO/evaluate"
uv sync --frozen --quiet
uv run --frozen python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible to torch'"

# check_log <dir>: prints "<status> <done>/<total> <log file>" for the one log in
# <dir>, and succeeds only if its status is success.
check_log() {
  uv run --frozen python - "$1" <<'EOF'
import sys
from pathlib import Path
from inspect_ai.log import read_eval_log
logs = sorted(Path(sys.argv[1]).glob("*.eval"))
if len(logs) != 1:
    print(f"no-log 0/0 {[l.name for l in logs]}")
    sys.exit(1)
log = read_eval_log(str(logs[0]), header_only=True)
r = log.results
print(f"{log.status} {r.completed_samples if r else 0}/{r.total_samples if r else '?'} {logs[0].name}")
for score in (r.scores if r else []):
    main = {k: round(v.value, 4) for k, v in score.metrics.items() if k in ("mean", "accuracy", "stderr")}
    print(f"    {score.name} {main}", file=sys.stderr)
sys.exit(0 if log.status == "success" else 1)
EOF
}

# run_one <name> <task> <model> [inspect eval args...]: one eval, as evaluate.sbatch.
run_one() {
  local name=$1 task=$2 model=$3; shift 3
  local task_file=${task}_task.py out=$LOCAL_LOGS/$name
  [[ -f $task_file ]] || { echo "no $task_file in $PWD" >&2; return 1; }
  [[ -d $model ]] || { echo "no model directory $model (from $PWD)" >&2; return 1; }
  # As evaluate.sbatch on main: the prompt variant must be given, matching the
  # prompt the model was trained on (task merging: clinc150 labels, xsum long).
  if [[ $task != crime && $task != wine && " $* " != *" prompt_variant="* ]]; then
    echo "$task needs -T prompt_variant=... (the prompt the model was trained on)" >&2; return 1
  fi
  rm -rf "$out"

  # As evaluate.sbatch: the model's provenance record goes into the log, and a
  # model recorded as broken is refused.
  local metadata=(--metadata "eval_azure_job=${AZUREML_RUN_ID:-unknown}" --metadata "eval_job_name=$name"
                  --metadata "hardware=azure-${GPU// /-}")
  local description line
  description=$(uv run --frozen python ../provenance.py describe "$model") || return 1
  while IFS= read -r line; do metadata+=(--metadata "$line"); done <<<"$description"
  grep -E '^model_(slurm_job|ok)=' <<<"$description" | paste -sd' ' - || true
  if grep -qx 'model_ok=false' <<<"$description" && [[ ${ALLOW_BROKEN_MODEL:-} != 1 ]]; then
    echo "$model is recorded as broken (see its provenance.json)." >&2; return 1
  fi

  # Greedy decoding and bf16, as evaluate.sbatch; later -M args override these.
  # Judged by its log afterwards, not by this exit code.
  uv run --frozen inspect eval "$task_file" --model "hf/$(basename "$model")" -M "model_path=$model" \
    -M batch_size=8 -M do_sample=false -M dtype=bfloat16 \
    "${metadata[@]}" --log-dir "$out" "$@" || true
}

LOCAL_LOGS=${SCRATCH:-/tmp}/eval-logs
mkdir -p "$LOCAL_LOGS"
SUMMARY=$LOG_DIR/summary.tsv
printf 'name\tresult\tminutes\tlog\n' > "$SUMMARY"
FAILED=0
declare -A SEEN
while read -r -a EVAL; do
  [[ ${#EVAL[@]} -eq 0 || ${EVAL[0]} == \#* ]] && continue
  NAME=${EVAL[0]}
  echo
  echo "=================== $NAME ==================="
  [[ -n ${SEEN[$NAME]:-} ]] && { echo "$NAME is listed twice" >&2; FAILED=$((FAILED + 1)); continue; }
  SEEN[$NAME]=1
  START=$SECONDS
  if [[ -d $LOG_DIR/$NAME ]]; then
    if RESULT=$(check_log "$LOG_DIR/$NAME" < /dev/null 2>/dev/null); then
      echo "OK   $NAME: $RESULT (from an earlier attempt; not rerun)"
      printf '%s\tok\t-\t%s\n' "$NAME" "${RESULT##* }" >> "$SUMMARY"
      continue
    fi
    echo "$NAME: removing an unfinished log from an earlier attempt (${RESULT:-no log})"
    rm -rf "$LOG_DIR/$NAME"
  fi
  # stdin from /dev/null: otherwise uv or inspect could read the rest of the list.
  run_one "${EVAL[@]}" < /dev/null || echo "$NAME: could not start (see above)" >&2
  if [[ -d $LOCAL_LOGS/$NAME ]]; then
    mkdir -p "$LOG_DIR/$NAME"; cp -r "$LOCAL_LOGS/$NAME/." "$LOG_DIR/$NAME/" ||
      echo "$NAME: copying the log to $LOG_DIR failed" >&2
  fi
  if RESULT=$(check_log "$LOG_DIR/$NAME" < /dev/null); then
    echo "OK   $NAME: $RESULT"
    printf '%s\tok\t%d\t%s\n' "$NAME" $(( (SECONDS - START) / 60 )) "${RESULT##* }" >> "$SUMMARY"
  else
    FAILED=$((FAILED + 1))
    echo "FAIL $NAME: ${RESULT:-no log}" >&2
    printf '%s\tFAILED\t%d\t%s\n' "$NAME" $(( (SECONDS - START) / 60 )) "${RESULT:-no log}" >> "$SUMMARY"
  fi
done < "$LIST"

echo
echo "=== Summary ==="
awk -F'\t' '{printf "%-45s %-7s %7s  %s\n", $1, $2, $3, $4}' "$SUMMARY"   # no `column` in the image
if [[ $FAILED -gt 0 ]]; then echo "$FAILED eval(s) FAILED" >&2; exit 1; fi
echo "EVALS_COMPLETE"
