#!/bin/bash
# Applies an export job's output (export_job.sh) to the project's results/ in
# blob storage, as is done to the repo's results/. Run by job-apply-export.yml.
#
# Usage, from the repo root:
#   bash evaluate/Azure/apply_export_job.sh <export out dir> <results dir> [<supersede list>]
# <export out dir>: the export job's output (base_index.md5, changed/, deleted.txt).
# <results dir>: results/ in blob storage, mounted read-write.
# <supersede list>: results/ paths to copy to results/superseded/<path> first,
# because the export overwrites them (a result whose model was rebuilt at the
# same path). A path already in superseded/ is never overwritten.
# The order: check results/ is the export's starting point (base_index.md5),
# copy the superseded files, remove the files in deleted.txt, copy changed/
# over results/, then check every file against the export's.
set -euo pipefail
USAGE="usage: bash evaluate/Azure/apply_export_job.sh <export out dir> <results dir> [<supersede list>]"
EXP=${1:?$USAGE}; RES=${2:?$USAGE}; LIST=${3:-}

(cd "$RES" && md5sum -c "$EXP/base_index.md5") || { echo "results/ is not the export's starting point: nothing changed" >&2; exit 1; }
if [[ -n $LIST ]]; then
  while IFS= read -r p; do
    [[ -z $p || $p == \#* ]] && continue
    [[ -f $RES/$p ]] || { echo "no $p to supersede" >&2; exit 1; }
    [[ -e $RES/superseded/$p ]] && { echo "superseded/$p exists" >&2; exit 1; }
  done < "$LIST"
  n=0
  while IFS= read -r p; do
    [[ -z $p || $p == \#* ]] && continue
    mkdir -p "$RES/superseded/$(dirname "$p")"
    cp "$RES/$p" "$RES/superseded/$p"
    cmp -s "$RES/$p" "$RES/superseded/$p" || { echo "copy of $p differs" >&2; exit 1; }
    n=$((n + 1))
  done < "$LIST"
  echo "copied $n to superseded/"
fi
nd=0
while IFS= read -r p; do [[ -n $p ]] && rm "$RES/$p" && nd=$((nd + 1)); done < "$EXP/deleted.txt"
echo "removed $nd (deleted.txt)"
(cd "$EXP/changed" && find . -type f) | while IFS= read -r p; do
  mkdir -p "$RES/$(dirname "$p")"; cp "$EXP/changed/$p" "$RES/$p"
done
(cd "$EXP/changed" && find . -type f -print0 | xargs -0 md5sum) > /tmp/changed.md5
(cd "$RES" && md5sum --quiet -c /tmp/changed.md5) || { echo "some files differ from the export's" >&2; exit 1; }
echo "copied $(wc -l < /tmp/changed.md5) from changed/, all match"
echo "APPLY_COMPLETE"
