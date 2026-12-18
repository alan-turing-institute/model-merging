#!/bin/bash
# Runs evaluate/export_results.py on Azure (CPU) over Isambard's eval logs and
# the logs of Azure eval jobs together, and outputs only what it changed in
# results/, to apply to the repo's results/. Run by job-export.yml.
#
# Usage, from the repo root:
#   bash evaluate/Azure/export_job.sh <project> <out dir> "<folders>" <Azure log dir>...
# <folders>: export_results.py's folders (e.g. "task_merging xsum_data_parallel_gemma").
# Each Azure log dir is an eval job's logs output (<name>/<log>.eval, as eval_job.sh writes).
#
# export_results.py picks, for each result file, the latest successful log of
# the model now at the log's model_provenance path, and rewrites each folder's
# index.tsv from every log it sees, so it needs all the logs at once: Isambard's
# (blob storage, evaluate/logs/) and Azure's, linked into one flat evaluate/logs/.
# The project tree is laid out at Isambard's path (setup_tree.sh), so the
# provenance paths recorded in the logs resolve. It runs on a writable copy of
# the project's results/ (Isambard's, in blob storage); the output is
#   base_index.md5     md5 of each folder's index.tsv before the export, to check
#                      the copy matches the repo's results/ before applying
#   changed/<path>     every file added or changed under results/
#   deleted.txt        every file removed (moved to superseded/, which shows
#                      as changed/superseded/...)
#   dry_run.txt, export.txt   export_results.py's output
set -euo pipefail
USAGE='usage: bash evaluate/Azure/export_job.sh <project> <out dir> "<folders>" <Azure log dir>...'
PROJECT=${1:?$USAGE}; OUT=$(realpath -m "${2:?$USAGE}"); FOLDERS=${3:?$USAGE}; shift 3
CODE=$PWD
mkdir -p "$OUT/changed"

source "$CODE/evaluate/Azure/setup_tree.sh" "$PROJECT"   # sets REPO; results/ links to the mount
rm "$REPO/results"
cp -a "$PROJECT/results" "$REPO/results"
chmod -R u+w "$REPO/results"
cd "$REPO/results"
for f in $FOLDERS; do [[ -f $f/index.tsv ]] && md5sum "$f/index.tsv"; done > "$OUT/base_index.md5"
find . -type f -print0 | xargs -0 md5sum | LC_ALL=C sort > /tmp/before.md5
echo "results/ copy: $(du -sh . | cut -f1), $(wc -l < /tmp/before.md5) files"

echo "=== Logs ==="
mkdir -p "$REPO/evaluate/logs"
find "$PROJECT/evaluate/logs" -maxdepth 1 -name '*.eval' -exec ln -s {} "$REPO/evaluate/logs/" \;
echo "Isambard: $(ls "$REPO/evaluate/logs" | wc -l) logs"
n=0
for d in "$@"; do
  while IFS= read -r f; do
    ln -s "$f" "$REPO/evaluate/logs/" 2>/dev/null && n=$((n + 1)) || echo "duplicate log name, skipped: $f" >&2
  done < <(find "$d" -name '*.eval')
done
echo "Azure: $n logs from $# jobs"

cd "$REPO/evaluate"
export UV_PROJECT_ENVIRONMENT=/tmp/eval-venv UV_CACHE_DIR=/tmp/uv-cache
uv sync --frozen --quiet
W=$(nproc)
# shellcheck disable=SC2086
uv run --frozen python export_results.py $FOLDERS --workers "$W" --dry-run | tee "$OUT/dry_run.txt"
# shellcheck disable=SC2086
uv run --frozen python export_results.py $FOLDERS --workers "$W" 2>&1 | tee "$OUT/export.txt"

cd "$REPO/results"
find . -type f -print0 | xargs -0 md5sum | LC_ALL=C sort > /tmp/after.md5
# Added or changed: in after, not identical in before.
LC_ALL=C comm -13 /tmp/before.md5 /tmp/after.md5 | cut -c35- | while IFS= read -r f; do
  mkdir -p "$OUT/changed/$(dirname "$f")"; cp "$f" "$OUT/changed/$f"
done
# Removed: paths in before that are not in after.
LC_ALL=C comm -23 <(cut -c35- /tmp/before.md5 | LC_ALL=C sort) <(cut -c35- /tmp/after.md5 | LC_ALL=C sort) > "$OUT/deleted.txt"
echo "=== Changes ==="
echo "added or changed: $(find "$OUT/changed" -type f | wc -l)   deleted: $(wc -l < "$OUT/deleted.txt")"
echo "EXPORT_COMPLETE"
