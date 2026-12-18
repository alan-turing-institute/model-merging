#!/bin/bash
# Sourced by the Azure merge jobs (merge_job.sh, task_merge_job.sh). Defines
#   publish <local dir> <blob output dir>
# which copies a finished model from the node's NVMe disk into blob storage (a
# read-write mount) and checks every file arrived at full size. If the copy
# fails it removes what it copied, so blob storage never keeps a partial model.
# The order makes a copy cut short (a pre-empted node) recognisable:
# azure_job.json (which job made it) goes first and provenance.json last, so a
# model in blob storage is complete exactly when it has a provenance.json.
#
#   blob_state <blob dir>
# prints, for a restarted job, what is at a model's blob location:
#   empty    nothing there (or an empty folder)
#   done     complete, made by this job (or the job it resumes)
#   partial  an incomplete copy by this job (or the job it resumes): remove and remake
#   foreign  anything else, which is never overwritten
# "This job" is any job named in OUR_RUNS (set by the caller: the Azure job
# name, plus RESUME_FROM when a job is resubmitted to finish an earlier one).
publish() {
  local src=$1 dst=$2 f bad=0
  mkdir -p "$dst"
  [[ -f $src/azure_job.json ]] && { cp "$src/azure_job.json" "$dst/" || bad=1; }
  if (( ! bad )) && (cd "$src" && find . -type f ! -path ./provenance.json ! -path ./azure_job.json -print0) |
       (cd "$src" && xargs -0 -r cp --parents -t "$dst/") && cp "$src/provenance.json" "$dst/"; then
    while IFS= read -r f; do
      [[ $(stat -c %s "$src/$f") == $(stat -c %s "$dst/$f" 2>/dev/null) ]] || { echo "size mismatch: $f" >&2; bad=1; }
    done < <(cd "$src" && find . -type f)
  else
    bad=1
  fi
  if (( bad )); then
    echo "copy of $src to blob storage failed; removing the partial copy" >&2
    find "$dst" -mindepth 1 -delete 2>/dev/null; return 1
  fi
  echo "copied to blob storage: $(du -sh "$src" | cut -f1)"
}

blob_state() {
  local dst=$1 job
  if [[ ! -d $dst ]] || [[ -z $(ls -A "$dst" 2>/dev/null) ]]; then echo empty; return; fi
  job=$(sed -n 's/.*"azure_job": *"\([^"]*\)".*/\1/p' "$dst/azure_job.json" 2>/dev/null | head -1)
  if [[ -n $job && " ${OUR_RUNS:-} " == *" $job "* ]]; then
    [[ -f $dst/provenance.json ]] && echo done || echo partial
  else
    echo foreign
  fi
}
