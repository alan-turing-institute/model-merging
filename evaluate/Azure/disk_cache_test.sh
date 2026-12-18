#!/bin/bash
# Tests the disk set-up merge_job.sh relies on (run by job-disk-cache-test.yml,
# which sets the same DATASET_MOUNT_* variables as job-merge.yml, except a
# tighter cache limit so that 25 GB of writes would exceed it):
#   1. setup_nvme.sh formats and mounts the NVMe disk as $SCRATCH;
#   2. copying two experts' top-level files from the ro_mount to $SCRATCH does
#      not fill the 64 GB job disk (the streaming settings: no disk cache);
#   3. copying 25 GB from $SCRATCH to an rw_mount output stays within the
#      mount cache limit (DATASET_MOUNT_CACHE_SIZE) on the job disk;
#   4. the files read back from blob storage are identical (md5).
# Usage: bash evaluate/Azure/disk_cache_test.sh <project mount> <rw_mount output dir>
set -uo pipefail
PROJECT=${1:?}; RW=${2:?}
free_gb() { printf '%-36s job disk free: %3s GB   scratch free: %s GB\n' "$1" \
  "$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)" "$(df -BG --output=avail "$SCRATCH" | tail -1 | tr -dc 0-9)"; }
section() { echo; echo "=== $* ==="; }

section "Mount settings in this job"
env | grep -E '^DATASET_MOUNT_|^DATASET_RESERVED' | sort

section "1. NVMe scratch"
source evaluate/Azure/setup_nvme.sh
echo "SCRATCH=$SCRATCH"
[[ $SCRATCH == /nvme ]] || { echo "FAIL: no NVMe scratch"; exit 1; }
free_gb "start"

section "2. Copy two experts' top-level files from the ro_mount to scratch"
START=$SECONDS
for e in 1 2; do
  src=$PROJECT/models/xsum/seed_1/split_2/gemma3_4b_xsum_gold_${e}_of_2_long
  mkdir -p "$SCRATCH/experts/$e"
  find "$src" -maxdepth 1 -type f -exec cp {} "$SCRATCH/experts/$e/" \;
  free_gb "after expert $e"
done
echo "copied $(du -sh "$SCRATCH/experts" | cut -f1) in $((SECONDS - START)) s"

section "3. Copy 25 GB from scratch to the rw_mount output"
for i in 1 2 3 4 5; do
  dd if=/dev/urandom of="$SCRATCH/test_$i.bin" bs=64M count=80 iflag=fullblock status=none
done
(cd "$SCRATCH" && md5sum test_*.bin > sums.md5)
free_gb "before copy"
( while sleep 10; do free_gb "  during copy ($(date +%T))"; done ) &
SAMPLER=$!
START=$SECONDS
for i in 1 2 3 4 5; do cp "$SCRATCH/test_$i.bin" "$RW/" && free_gb "after test_$i.bin ($((SECONDS - START)) s)"; done
kill $SAMPLER 2>/dev/null
sleep 30
free_gb "30 s after the copies"

section "4. Read back from blob storage and compare"
START=$SECONDS
(cd "$RW" && md5sum -c "$SCRATCH/sums.md5") && echo "ALL IDENTICAL (read back in $((SECONDS - START)) s)" || echo "FAIL: checksum mismatch"
free_gb "after read-back"

section "Cleanup"
rm -f "$RW"/test_*.bin && echo "test files deleted from blob storage"
echo "DISK_CACHE_TEST_COMPLETE"
