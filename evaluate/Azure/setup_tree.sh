#!/bin/bash
# Sourced by the Azure job scripts (eval_job.sh, probe_job.sh, ...) to lay the
# project out on the node at the same absolute path as on Isambard:
#
#   /home/u6ui/jmcinroy.u6ui/model-merging/       a copy of the job's code (the repo root)
#   ├── models   -> <project mount>/models         (model-merging/ in blob storage)
#   ├── results  -> <project mount>/results
#   └── datasets -> <datasets mount>               (model-merging/datasets/)
#
# Why: the logs and records these jobs write hold absolute paths, and the
# existing tools read them back. evaluate/export_results.py judges a log by
# reading the provenance.json at the log's model_provenance path, and
# eval-retry reuses the log's dataset_path. Built here, those paths are
# identical to Isambard's, so Isambard and Azure logs can be exported (or
# retried) together by a job with this same layout. The code is copied rather
# than linked because Python's abspath uses the physical working directory.
#
# Usage: source evaluate/Azure/setup_tree.sh <project mount> [<datasets mount>]
# from the job's code root (the repo root). Sets REPO to the new root.
ISAMBARD_ROOT=${ISAMBARD_ROOT:-/home/u6ui/jmcinroy.u6ui/model-merging}  # overridable for testing
_setup_tree() {
  local project=$1 datasets=${2:-} code=$PWD d
  # A job that already built the tree (merge_job.sh, before running
  # eval_job.sh) sets SETUP_TREE_DONE=1 so the tree is reused as it is.
  if [[ ${SETUP_TREE_DONE:-} == 1 && -d $ISAMBARD_ROOT ]]; then
    REPO=$ISAMBARD_ROOT; echo "Reusing the project tree at $REPO"; return 0
  fi
  [[ -e $ISAMBARD_ROOT ]] && { echo "$ISAMBARD_ROOT already exists on this node" >&2; return 1; }
  mkdir -p "$ISAMBARD_ROOT"
  cp -a "$code/." "$ISAMBARD_ROOT/"
  for d in models results datasets; do
    [[ -e $ISAMBARD_ROOT/$d ]] && { echo "$d is in the code snapshot; expected .amlignore to leave it out" >&2; return 1; }
  done
  ln -s "$project/models" "$ISAMBARD_ROOT/models"
  ln -s "$project/results" "$ISAMBARD_ROOT/results"
  [[ -n $datasets ]] && ln -s "$datasets" "$ISAMBARD_ROOT/datasets"
  REPO=$ISAMBARD_ROOT
  echo "Project tree at $REPO (code copied from $code):"
  ls -la "$REPO" | grep -E ' (models|results|datasets) '
}
_setup_tree "$@"
