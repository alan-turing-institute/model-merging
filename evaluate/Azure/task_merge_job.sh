#!/bin/bash
# Task merging on one A100 node: the Azure counterpart of
# merge/submit_task_merges.sh (dense) and merge/submit_moe.sh (MoE), each merge
# followed by its evals on all four tasks. Run by job-task-merge.yml; submit
# with submit_task_merges.sh. One job is either
#   dense <gemma|mistral|llama> <seed>: the 7 dense task merges
#       (make_task_merge_configs.py), as merge.sbatch, one after another,
#       sharing one --lora-merge-cache (or only the methods in METHODS, an
#       environment variable, e.g. METHODS=arcee_fusion_reversed); or
#   moe <mistral|llama> <seed> <hidden|random|prompt_mean|prompts>: one task MoE
#       (make_moe_configs.py), as moe.sbatch (prompt_mean: set_moe_router.py
#       with moe/prompts_<model>.json; prompts: mariopi3's router 1, mergekit's
#       hidden gate from training examples, its config written from the Azure
#       datasets by job-moe-prompt-configs.yml and committed, and its router.json
#       by record_prompts_router.py).
# Then every model made is evaluated as on Isambard, by eval_job.sh in this job:
#   crime, wine, clinc150 (-T prompt_variant=labels), xsum (-T prompt_variant=long;
#   MoEs also -M batch_size=2 as Isambard, and -M device=auto), with Isambard's
#   job names as eval names:
#   eval_tm_<task>_<model>_<method>_s<S>, eval_moe[_<gate>]_<task>_<model>_s<S>.
# -M batch_size has no effect in Inspect 0.3.260: the HF provider batches
# max_connections prompts, 32 by default, here and on Isambard. At 32 the MoE
# XSum evals ran out of memory on one 80 GB A100 (Isambard's GH200 has 96 GB),
# 17 Nov 2026, so the MoE jobs are submitted to a100x2-lowpri (2 A100s) and
# device=auto splits the model across both GPUs, keeping Isambard's batching.
#
# Usage, from the repo root:
#   bash evaluate/Azure/task_merge_job.sh <project> <datasets> <dense|moe> <model> <seed> \
#       <gate|none> <log dir> <blob models/task_merge/seed_<S>/ (read-write mount)>
#
# Layout and disk, as merge_job.sh: the project tree is at Isambard's path
# (setup_tree.sh), so the configs' ../models/... paths and the recorded paths
# match Isambard's. Every input model the configs name (LoRA adapters,
# *_mlp_full models, XSum experts) is copied (top-level files only) to the
# NVMe disk (setup_nvme.sh), and every model made is written there, behind
# links at those paths. A model is copied to blob storage only once it is
# complete (publish.sh), so a failed merge leaves nothing there; the
# intermediate stages of slerp and arcee_fusion that completed are copied to
# .../intermediate/. A model that already exists in blob storage is not remade:
# the job stops, so delete it first to redo it.
#
# Restartable (for low-priority/Spot nodes, which can be pre-empted): a model
# or stage in blob storage that this job made (its azure_job.json names this
# job, or RESUME_FROM, the job a resubmission finishes) is kept if complete
# (has provenance.json: publish.sh copies it last) and remade if not; finished
# evals are not rerun (eval_job.sh, with the log dir a read-write mount).
#
# Needs HF_TOKEN with access to the gated base models (google/gemma-3-4b-it,
# mistralai/Mistral-7B-Instruct-v0.3, meta-llama/Llama-3.1-8B-Instruct).
set -euo pipefail
USAGE="usage: bash evaluate/Azure/task_merge_job.sh <project> <datasets> <dense|moe> <model> <seed> <gate|none> <log dir> <models out>"
PROJECT=${1:?$USAGE}; DATASETS=${2:?$USAGE}; KIND=${3:?$USAGE}; MODEL=${4:?$USAGE}; SEED=${5:?$USAGE}
GATE=${6:?$USAGE}; LOG_DIR=$(realpath -m "${7:?$USAGE}"); MODELS_OUT=$(realpath -m "${8:?$USAGE}")
CODE=$PWD
case $KIND:$MODEL in
  dense:gemma|dense:mistral|dense:llama) GATE=none ;;
  moe:mistral|moe:llama) [[ $GATE =~ ^(hidden|random|prompt_mean|prompts)$ ]] || { echo "MoE gate must be hidden, random, prompt_mean or prompts" >&2; exit 1; } ;;
  *) echo "$USAGE (MoEs: mistral or llama only)" >&2; exit 1 ;;
esac
[[ $SEED =~ ^[0-9]+$ ]] || { echo "seed must be a number" >&2; exit 1; }
mkdir -p "$LOG_DIR" "$MODELS_OUT"
[[ -n ${HF_TOKEN:-} ]] || echo "WARNING: no HF_TOKEN; the gated base models will not download" >&2

source "$CODE/evaluate/Azure/setup_tree.sh" "$PROJECT" "$DATASETS"   # sets REPO
source "$CODE/evaluate/Azure/setup_nvme.sh"                          # sets SCRATCH
source "$CODE/evaluate/Azure/publish.sh"
export HF_HOME=$SCRATCH/hf
LOCAL=$SCRATCH/models
MOUNT_MODELS=$PROJECT/models
RUN_ID=${AZUREML_RUN_ID:-unknown}
OUR_RUNS="$RUN_ID ${RESUME_FROM:-}"   # see publish.sh: blob_state
[[ -n ${RESUME_FROM:-} ]] && echo "Resuming job $RESUME_FROM: keeping what it finished"
SEED_REL=task_merge/seed_$SEED

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export UV_CACHE_DIR=$SCRATCH/uv-cache
UV_PROJECT_ENVIRONMENT=$SCRATCH/merge-venv uv sync --project "$REPO/merge" --frozen --quiet
merge_uv() { UV_PROJECT_ENVIRONMENT=$SCRATCH/merge-venv uv run --project "$REPO/merge" --frozen "$@"; }
cd "$REPO/merge"

# ---- What this job makes: "<label> <config> <output dir>" per model --------
if [[ $KIND == dense ]]; then
  # METHODS (environment, optional): only these methods, e.g. "arcee_fusion_reversed".
  mapfile -t TODO < <(merge_uv python make_task_merge_configs.py "$MODEL" --seed "$SEED" ${METHODS:+--methods $METHODS})
else
  read -r config out < <(merge_uv python make_moe_configs.py "$MODEL" --seed "$SEED" --gate-mode "$GATE")
  [[ -n ${config:-} && -f $config ]] || { echo "make_moe_configs.py wrote no config" >&2; exit 1; }
  TODO=("$GATE $config $out")
fi
(( ${#TODO[@]} )) || { echo "no configs" >&2; exit 1; }
CONFIGS=(); for t in "${TODO[@]}"; do read -r _ c _ <<<"$t"; CONFIGS+=("$c"); done
echo "=== To make ==="; printf '  %s\n' "${TODO[@]}"

# ---- The project tree: local inputs and outputs behind links ----------------
# models/ is a link to the read-only mount. make_real turns a directory under it
# (and its ancestors) into a real directory on the node whose other entries are
# links back to the mount, so single entries can then point elsewhere.
link_children() {  # link_children <mount dir> <node dir>
  local c
  for c in "$1"/*; do [[ -e $c ]] && ln -s "$c" "$2/$(basename "$c")"; done
  return 0
}
make_real() {  # make_real <path under models/>
  local cur=$REPO/models mnt=$MOUNT_MODELS part parts
  if [[ -L $cur ]]; then rm "$cur"; mkdir "$cur"; link_children "$mnt" "$cur"; fi
  IFS=/ read -ra parts <<<"$1"
  for part in "${parts[@]}"; do
    cur=$cur/$part; mnt=$mnt/$part
    if [[ -L $cur ]]; then rm "$cur"; mkdir "$cur"; [[ -d $mnt ]] && link_children "$mnt" "$cur"
    elif [[ ! -e $cur ]]; then mkdir "$cur"; fi
  done
}
local_input() {  # local_input <path under models/> [<source dir>]: a local copy of a model's top-level files
  local rel=$1 src=${2:-$MOUNT_MODELS/$1}
  [[ -f $src/provenance.json ]] || { echo "input $rel missing in blob storage (or has no provenance.json)" >&2; return 1; }
  make_real "$(dirname "$rel")"
  rm -rf "$REPO/models/$rel"   # only ever a link to the mount here
  mkdir -p "$LOCAL/$rel"
  find "$src" -maxdepth 1 -type f -exec cp {} "$LOCAL/$rel/" \;
  ln -s "$LOCAL/$rel" "$REPO/models/$rel"
}
local_output() {  # local_output <path under models/>: an empty local dir for a model to be made
  local rel=$1
  make_real "$(dirname "$rel")"
  rm -rf "$REPO/models/$rel"   # only ever a link to the mount here
  mkdir -p "$LOCAL/$rel"
  ln -s "$LOCAL/$rel" "$REPO/models/$rel"
}

echo "=== Copying the input models to $SCRATCH ==="
START=$SECONDS
mapfile -t INPUTS < <(merge_uv python - "${CONFIGS[@]}" <<'EOF'
import sys, yaml
paths = set()
def add(spec):
    # "<hub base>+<adapter dir>" is mergekit's LoRA syntax; local paths start ../models/.
    for part in (spec or "").split("+"):
        if part.startswith("../models/"):
            paths.add(part[len("../models/"):])
for f in sys.argv[1:]:
    for d in yaml.safe_load_all(open(f)):
        if not d:
            continue
        add(d.get("base_model"))
        for m in d.get("models") or []:
            add(m.get("model"))
        for e in d.get("experts") or []:
            add(e.get("source_model"))
print("\n".join(sorted(paths)))
EOF
)
for rel in "${INPUTS[@]}"; do local_input "$rel"; echo "  $rel"; done
echo "copied in $((SECONDS - START)) s: $(du -sh "$LOCAL" | cut -f1)"

# What is already at each output in blob storage (see publish.sh: blob_state).
declare -A DONE
for t in "${TODO[@]}"; do
  read -r _ _ out <<<"$t"; rel=${out#../models/}; name=$(basename "$rel")
  case $(blob_state "$MODELS_OUT/$name") in
    empty) local_output "$rel" ;;
    partial) echo "$name: removing an incomplete copy left by an earlier attempt"
             find "$MODELS_OUT/$name" -mindepth 1 -delete; local_output "$rel" ;;
    done) echo "$name: finished by an earlier attempt; copying it back for its evals"
          DONE[$name]=1; local_input "$rel" "$MODELS_OUT/$name" ;;
    *) echo "$rel already exists in blob storage, not made by this job: not remaking it (delete it first to redo it)" >&2
       exit 1 ;;
  esac
done
# Shared by the methods: the stages of slerp/arcee_fusion, and the LoRA-merged
# bases (local only). Every stage is remade here, never taken from blob
# storage (mergekit-multi would skip a stage that exists, however old), so a
# stage of this job's that already exists there stops the job.
STAGES=$(merge_uv python -c 'import sys, yaml
for f in sys.argv[1:]:
    for d in yaml.safe_load_all(open(f)):
        if d and "name" in d: print(d["name"])' "${CONFIGS[@]}")
for stage in $STAGES; do
  case $(blob_state "$MODELS_OUT/intermediate/$stage") in
    empty|done) ;;   # done: made by an earlier attempt; remade locally, not copied again
    partial) find "$MODELS_OUT/intermediate/$stage" -mindepth 1 -delete ;;
    *) echo "$SEED_REL/intermediate/$stage already exists in blob storage, not made by this job: delete it first to redo it" >&2
       exit 1 ;;
  esac
done
make_real "$SEED_REL"
rm -rf "$REPO/models/$SEED_REL/intermediate"; mkdir -p "$LOCAL/$SEED_REL/intermediate"
ln -s "$LOCAL/$SEED_REL/intermediate" "$REPO/models/$SEED_REL/intermediate"
CACHE_REL=$SEED_REL/.lora_merge_cache_$MODEL
rm -rf "$REPO/models/$CACHE_REL"; mkdir -p "$LOCAL/$CACHE_REL"; ln -s "$LOCAL/$CACHE_REL" "$REPO/models/$CACHE_REL"
ls -la "$REPO/models/$SEED_REL"

# ---- Making the models --------------------------------------------------------
record() {  # record <out> <config> <script>: what made it on Azure
  printf '{"azure_job": "%s", "git_commit_submitted": "%s", "config": "merge/%s", "random_seed": %s, "script": "%s"}\n' \
    "$RUN_ID" "${GIT_COMMIT:-unknown}" "$2" "$SEED" "$3" > "$1/azure_job.json"
}
merge_dense() {  # merge_dense <config> <out>: as merge.sbatch with --lora-merge-cache
  local config=$1 out=$2 stages stage
  stages=$(merge_uv python -c 'import sys, yaml
for d in yaml.safe_load_all(open(sys.argv[1])):
    if d and "name" in d: print(d["name"])' "$config")
  if [[ -n $stages ]]; then
    merge_uv mergekit-multi "$config" --out-path "$out" --intermediate-dir "$(dirname "$out")/intermediate" \
      --cuda --lazy-unpickle --allow-crimes --random-seed "$SEED" --lora-merge-cache "../models/$CACHE_REL" || return 1
    for stage in $stages; do
      [[ -f $(dirname "$out")/intermediate/$stage/provenance.json ]] ||
        merge_uv python ../provenance.py model "$(dirname "$out")/intermediate/$stage" --script merge.sbatch \
          --random-seed "$SEED" || return 1
    done
  else
    merge_uv mergekit-yaml "$config" "$out" --cuda --lazy-unpickle --allow-crimes --random-seed "$SEED" \
      --lora-merge-cache "../models/$CACHE_REL" || return 1
  fi
  merge_uv python ../fix_eos.py "$out" || return 1
  merge_uv python ../provenance.py model "$out" --script merge.sbatch --random-seed "$SEED" || return 1
  record "$out" "$config" merge.sbatch
}
merge_moe() {  # merge_moe <config> <out>: as moe.sbatch (prompt_mean: --router-prompts; prompts: --prompts-router)
  local config=$1 out=$2
  merge_uv mergekit-moe "$config" "$out" --cuda --lazy-unpickle --allow-crimes --random-seed "$SEED" || return 1
  if [[ $GATE == prompt_mean ]]; then
    merge_uv python set_moe_router.py "$out" "moe/prompts_$MODEL.json" || return 1
  fi
  if [[ $GATE == prompts ]]; then   # as moe.sbatch --prompts-router
    merge_uv python record_prompts_router.py "$config" "$out" || return 1
  fi
  merge_uv python ../fix_eos.py "$out" || return 1
  merge_uv python ../provenance.py model "$out" --script moe.sbatch --random-seed "$SEED" || return 1
  record "$out" "$config" moe.sbatch
}

TAG=; [[ $KIND == moe && $GATE != hidden ]] && TAG=_$GATE
EVAL_LIST=$LOG_DIR/evals.txt; : > "$EVAL_LIST"
SUMMARY=$LOG_DIR/merge_summary.tsv; printf 'model\tmerge\tminutes\n' > "$SUMMARY"
FAILED=0
for t in "${TODO[@]}"; do
  read -r label config out <<<"$t"
  name=$(basename "$out")
  echo; echo "=================== $name ==================="
  START=$SECONDS
  log=$out/$(basename "$config" .yaml)-$RUN_ID.out   # as merge.sbatch/moe.sbatch name their logs
  if [[ -n ${DONE[$name]:-} ]]; then
    echo "OK   $name: finished by an earlier attempt"
    printf '%s\tok (earlier attempt)\t-\n' "$name" >> "$SUMMARY"
    MERGED=1
  elif "merge_$KIND" "$config" "$out" < /dev/null > >(tee "$log") 2>&1 \
     && [[ -f $out/provenance.json ]] && sleep 2 && publish "$out" "$MODELS_OUT/$name"; then
    echo "OK   $name in $(( (SECONDS - START) / 60 )) min"
    printf '%s\tok\t%d\n' "$name" $(( (SECONDS - START) / 60 )) >> "$SUMMARY"
    MERGED=1
  else
    MERGED=0
  fi
  if (( MERGED )); then
    for task in crime wine clinc150 xsum; do
      case $task in
        clinc150) extra="-T prompt_variant=labels" ;;
        xsum) extra="-T prompt_variant=long"
              [[ $KIND == moe ]] && extra+=" -M batch_size=2 -M device=auto" ;;   # see the header
        *) extra= ;;
      esac
      if [[ $KIND == dense ]]; then ename=eval_tm_${task}_${MODEL}_${label}_s$SEED
      else ename=eval_moe${TAG}_${task}_${MODEL}_s$SEED; fi
      echo "$ename $task $out $extra" >> "$EVAL_LIST"
    done
  else
    FAILED=$((FAILED + 1))
    echo "FAIL $name (no evals)" >&2
    printf '%s\tFAILED\t%d\n' "$name" $(( (SECONDS - START) / 60 )) >> "$SUMMARY"
  fi
done
sleep 2

# The intermediate stages that completed.
for stage in "$LOCAL/$SEED_REL/intermediate"/*/; do
  stage=${stage%/}
  [[ -f $stage/provenance.json ]] || continue
  dst=$MODELS_OUT/intermediate/$(basename "$stage")
  case $(blob_state "$dst") in
    done) echo "intermediate/$(basename "$stage"): in blob storage from an earlier attempt"; continue ;;
    partial) find "$dst" -mindepth 1 -delete ;;
  esac
  printf '{"azure_job": "%s", "git_commit_submitted": "%s", "random_seed": %s}\n' \
    "$RUN_ID" "${GIT_COMMIT:-unknown}" "$SEED" > "$stage/azure_job.json"
  publish "$stage" "$dst" || FAILED=$((FAILED + 1))
done

echo; echo "=================== evals ==================="
cd "$CODE"
EVAL_STATUS=0
if [[ -s $EVAL_LIST ]]; then
  SETUP_TREE_DONE=1 bash "$CODE/evaluate/Azure/eval_job.sh" "$PROJECT" "$DATASETS" "$LOG_DIR" "$EVAL_LIST" || EVAL_STATUS=$?
fi

echo; echo "=== Merges ==="
awk -F'\t' '{printf "%-50s %-7s %s\n", $1, $2, $3}' "$SUMMARY"
if (( FAILED )) || (( EVAL_STATUS )); then
  echo "$FAILED merge(s) failed; evals exit status $EVAL_STATUS" >&2; exit 1
fi
echo "TASK_MERGES_AND_EVALS_COMPLETE"
