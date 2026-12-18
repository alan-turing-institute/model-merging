#!/bin/bash
# Submits the XSum data-parallel merges (gold targets, long prompt) on Azure:
# one job-merge.yml job per seed and split, doing its 7 merges and then the
# eval of each (merge_job.sh). The Azure counterpart of the merge and eval
# steps of self-distill/submit_xsum_seed.sh.
#
# Usage, from evaluate/Azure/:
#   bash submit_xsum_merges.sh "<seeds>" "<splits>" [--submit]
#   e.g. bash submit_xsum_merges.sh 1 2 --submit             # one job: seed 1, split 2
#        bash submit_xsum_merges.sh "1 2 3 4 5" "2 4 8" --submit
# Without --submit it prints what it would submit. Needs HF_TOKEN in the
# environment (gated google/gemma-3-4b-it is the base of four methods); it is
# passed to the job as an environment variable, so it is visible in the job's
# settings to anyone with access to the workspace. Job names are appended to
# merges/jobs.tsv.
#
# On a100-lowpri (low priority / Spot, ~1/5 of the dedicated price; nodes can
# be pre-empted) unless COMPUTE=a100-cluster. The jobs are restartable: if
# Azure does not rerun a pre-empted job itself (it then shows Failed), resubmit
# it with RESUME=<its Azure job name>, for one seed and one job/split: the new
# job keeps the models and eval logs the old one finished, writes its logs to
# the old job's logs folder, and does the rest. e.g.
#   RESUME=gray_peach_nyrlcm16ww bash submit_xsum_merges.sh 1 2 --submit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
SEEDS=${1:?usage: bash submit_xsum_merges.sh "<seeds>" "<splits>" [--submit]}
SPLITS=${2:?usage: bash submit_xsum_merges.sh "<seeds>" "<splits>" [--submit]}
SUBMIT=${3:-}
COMPUTE=${COMPUTE:-a100-lowpri}
RESUME=${RESUME:-}
if [[ -n $RESUME ]]; then
  read -ra _s <<<"$SEEDS"; read -ra _j <<<"$SPLITS"
  (( ${#_s[@]} == 1 && ${#_j[@]} == 1 )) || { echo "RESUME is for one seed and one split at a time" >&2; exit 1; }
fi
METHODS=(linear ties dare_ties task_arithmetic model_stock slerp arcee_fusion)
ROOT=azureml://datastores/workspaceblobstore/paths/model-merging/models/xsum
COMMIT=$(git rev-parse HEAD)
git diff --quiet HEAD -- ../../merge ../../provenance.py ../../fix_eos.py ||
  echo "note: merge/, provenance.py or fix_eos.py differ from $COMMIT (uncommitted changes go in the job's code)" >&2
if [[ $SUBMIT == --submit && -z ${HF_TOKEN:-} ]]; then
  echo "HF_TOKEN is not set: export it first" >&2; exit 1
fi
mkdir -p merges
[[ -f merges/jobs.tsv ]] || printf 'seed\tsplit\tjob\n' > merges/jobs.tsv

for s in $SEEDS; do
  for n in $SPLITS; do
    for m in "${METHODS[@]}"; do
      [[ -f ../../merge/xsum/seed_$s/xsum_gold_long_merge_${n}_${m}_config.yaml ]] ||
        { echo "missing merge/xsum/seed_$s/xsum_gold_long_merge_${n}_${m}_config.yaml" >&2; exit 1; }
    done
    if [[ -z $RESUME ]] && awk -F'\t' -v s="$s" -v n="$n" '$1 == s && $2 == n && $3 != "FAILED" {found = 1} END {exit !found}' merges/jobs.tsv; then
      echo "seed $s split $n: already submitted (merges/jobs.tsv), skipped"; continue
    fi
    dir=$ROOT/seed_$s/split_$n
    sets=("display_name=merge-xsum-s$s-split$n" "inputs.seed=$s" "inputs.n=$n"
          "outputs.intermediate.path=$dir/intermediate/" "environment_variables.GIT_COMMIT=$COMMIT")
    sets+=("compute=azureml:$COMPUTE")
    [[ -n $RESUME ]] && sets+=("environment_variables.RESUME_FROM=$RESUME"
                               "outputs.logs.path=azureml://datastores/workspaceblobstore/paths/azureml/$RESUME/logs/")
    for m in "${METHODS[@]}"; do sets+=("outputs.$m.path=$dir/gemma3_4b_xsum_gold_long_merge_${n}_$m/"); done
    if [[ $SUBMIT == --submit ]]; then
      job=$(az ml job create -f job-merge.yml --set "${sets[@]}" "environment_variables.HF_TOKEN=$HF_TOKEN" \
              --query name -o tsv 2>/dev/null) || job=FAILED
      printf 'seed %s split %s: %s\n' "$s" "$n" "${job:-FAILED}"
      printf '%s\t%s\t%s\n' "$s" "$n" "${job:-FAILED}" >> merges/jobs.tsv
    else
      echo "would submit seed $s split $n:"; printf '    %s\n' "${sets[@]}"
    fi
  done
done
