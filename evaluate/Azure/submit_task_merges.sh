#!/bin/bash
# Submits task merging on Azure (job-task-merge.yml, task_merge_job.sh): per
# seed, up to 9 jobs, each running its merges and then their evals:
#   dense:gemma dense:mistral dense:llama          7 dense merges each, 28 evals
#   moe:mistral:hidden moe:mistral:random moe:mistral:prompt_mean
#   moe:llama:hidden   moe:llama:random   moe:llama:prompt_mean   1 MoE each, 4 evals
# and, named only (not in all), moe:mistral:prompts moe:llama:prompts: mariopi3's
# router 1 (make_moe_configs.py --gate-mode prompts), whose configs are written
# from the Azure datasets by job-moe-prompt-configs.yml and committed first.
# The Azure counterpart of merge/submit_task_merges.sh and merge/submit_moe.sh
# (for the seeds Isambard skipped, 4 and 5).
#
# Usage, from evaluate/Azure/:
#   bash submit_task_merges.sh "<seeds>" "<jobs>|all" [--submit]
#   e.g. bash submit_task_merges.sh 4 dense:gemma --submit         # one job, as a test
#        bash submit_task_merges.sh "4 5" all --submit              # all 18
# Without --submit it prints what it would submit. Needs HF_TOKEN in the
# environment, with access to Gemma 3, Mistral 7B v0.3 and Llama 3.1 (gated);
# it is passed to the job as an environment variable, so it is visible in the
# job's settings to anyone with access to the workspace. Job names are appended
# to task_merges/jobs.tsv, and a seed/job listed there (not FAILED) is skipped:
# to resubmit one, change its row to FAILED or delete it.
#
# On low priority (Spot, ~1/5 of the dedicated price; nodes can be pre-empted):
# dense jobs on a100-lowpri (1 A100), MoE jobs on a100x2-lowpri (2 A100s: the
# MoE XSum evals run out of memory on one, see task_merge_job.sh), unless
# COMPUTE is set (e.g. COMPUTE=a100-cluster, dedicated). The jobs are restartable: if
# Azure does not rerun a pre-empted job itself (it then shows Failed), resubmit
# it with RESUME=<its Azure job name>, for one seed and one job/split: the new
# job keeps the models and eval logs the old one finished, writes its logs to
# the old job's logs folder, and does the rest. e.g.
#   RESUME=gray_peach_nyrlcm16ww bash submit_task_merges.sh 4 dense:gemma --submit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
USAGE='usage: bash submit_task_merges.sh "<seeds>" "<jobs>|all" [--submit]'
SEEDS=${1:?$USAGE}; JOBS=${2:?$USAGE}; SUBMIT=${3:-}
ALL="dense:gemma dense:mistral dense:llama moe:mistral:hidden moe:mistral:random moe:mistral:prompt_mean moe:llama:hidden moe:llama:random moe:llama:prompt_mean"
[[ $JOBS == all ]] && JOBS=$ALL
COMPUTE=${COMPUTE:-}
RESUME=${RESUME:-}
if [[ -n $RESUME ]]; then
  read -ra _s <<<"$SEEDS"; read -ra _j <<<"$JOBS"
  (( ${#_s[@]} == 1 && ${#_j[@]} == 1 )) || { echo "RESUME is for one seed and one job at a time" >&2; exit 1; }
fi
VALID="$ALL moe:mistral:prompts moe:llama:prompts"
for j in $JOBS; do [[ " $VALID " == *" $j "* ]] || { echo "unknown job '$j'; one of: $VALID" >&2; exit 1; }; done
ROOT=azureml://datastores/workspaceblobstore/paths/model-merging/models/task_merge
COMMIT=$(git rev-parse HEAD)
git diff --quiet HEAD -- ../../merge ../../provenance.py ../../fix_eos.py . 2>/dev/null &&
  [[ -z $(git ls-files --others --exclude-standard -- ../../merge .) ]] ||
  echo "note: merge/, evaluate/Azure/, provenance.py or fix_eos.py differ from $COMMIT (the job's code is the working tree)" >&2
if [[ $SUBMIT == --submit && -z ${HF_TOKEN:-} ]]; then echo "HF_TOKEN is not set: export it first" >&2; exit 1; fi
if [[ $SUBMIT == --submit ]]; then
  mkdir -p task_merges
  [[ -f task_merges/jobs.tsv ]] || printf 'seed\tjob\tazure_job\n' > task_merges/jobs.tsv
fi

for s in $SEEDS; do
  for j in $JOBS; do
    IFS=: read -r kind model gate <<<"$j"; gate=${gate:-none}
    # The configs must be in the code the job takes (make_*_configs.py would
    # otherwise write them in the job, unseen and uncommitted).
    if [[ $kind == dense ]]; then
      n=$(ls ../../merge/task_merge/seed_$s/${model}_task_merge_4_*_config.yaml 2>/dev/null | wc -l)
      (( n == 7 )) || { echo "seed $s $j: expected 7 configs in merge/task_merge/seed_$s/, found $n" >&2; exit 1; }
      name=tm-dense-$model-s$s
    else
      tag=; [[ $gate != hidden ]] && tag=_$gate
      cfg=../../merge/moe/${model}_task_moe_4${tag}_seed_${s}_config.yaml
      how="make_moe_configs.py $model --seed $s --gate-mode $gate"
      [[ $gate == prompts ]] && how="job-moe-prompt-configs.yml: it needs the Azure datasets"
      [[ -f $cfg ]] || { echo "seed $s $j: no $cfg ($how)" >&2; exit 1; }
      name=tm-moe-${gate//_/-}-$model-s$s
    fi
    if [[ -z $RESUME ]] && [[ -f task_merges/jobs.tsv ]] && awk -F'\t' -v s="$s" -v j="$j" '$1 == s && $2 == j && $3 != "FAILED" {f = 1} END {exit !f}' task_merges/jobs.tsv; then
      echo "seed $s $j: already submitted (task_merges/jobs.tsv), skipped"; continue
    fi
    sets=("display_name=$name" "inputs.kind=$kind" "inputs.model=$model" "inputs.seed=$s" "inputs.gate=$gate"
          "outputs.models.path=$ROOT/seed_$s/" "environment_variables.GIT_COMMIT=$COMMIT")
    if [[ -n $COMPUTE ]]; then compute=$COMPUTE
    elif [[ $kind == moe ]]; then compute=a100x2-lowpri
    else compute=a100-lowpri; fi
    sets+=("compute=azureml:$compute")
    [[ -n $RESUME ]] && sets+=("environment_variables.RESUME_FROM=$RESUME"
                               "outputs.logs.path=azureml://datastores/workspaceblobstore/paths/azureml/$RESUME/logs/")
    if [[ $SUBMIT == --submit ]]; then
      job=$(az ml job create -f job-task-merge.yml --set "${sets[@]}" "environment_variables.HF_TOKEN=$HF_TOKEN" \
              --query name -o tsv 2>/dev/null) || job=FAILED
      printf 'seed %s %-24s %s\n' "$s" "$j:" "${job:-FAILED}"
      printf '%s\t%s\t%s\n' "$s" "$j" "${job:-FAILED}" >> task_merges/jobs.tsv
    else
      echo "would submit seed $s $j as $name:"; printf '    %s\n' "${sets[@]}"
    fi
  done
done
