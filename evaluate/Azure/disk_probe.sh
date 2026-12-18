#!/bin/bash
# Maps the local disks of an a100-cluster node (Standard_NC24ads_A100_v4) and
# measures how much of the node's 64 GB job disk Azure ML's mounts use. Run by
# job-disk-probe.yml. Written after the XSum merge jobs of 13 Nov 2026 failed
# with DiskFullError ("Total space: 64197 MB ... under AZ_BATCH_NODE_ROOT_DIR"),
# to find (a) where the VM's ~894 GiB NVMe disk is, and (b) whether reads
# through ro_mount and writes through rw_mount are cached on the 64 GB disk.
#
# Usage: bash evaluate/Azure/disk_probe.sh <project mount> <rw_mount output dir>
# Writes a 20 GB test file into <rw_mount output dir> and deletes it at the end.
set -uo pipefail
PROJECT=${1:?usage: disk_probe.sh <project mount> <rw out>}; RW=${2:?usage: disk_probe.sh <project mount> <rw out>}
# The 64 GB job disk (sdb1): /tmp, the job's working dir and Azure ML's data
# folder (cap/data-capability/wd) are all on it. AZ_BATCH_NODE_ROOT_DIR is not
# set inside the container, so it is found through /tmp.
JOB_DISK=/tmp
DATA_WD=$(realpath "$PWD/../../cap/data-capability/wd")

section() { echo; echo "=== $* ==="; }
# Free space on the job disk, in GB, with a label.
free_gb() { printf '%-40s job disk (sdb1) free: %s GB   data folder: %s\n' "$1" \
  "$(df -BG --output=avail "$JOB_DISK" | tail -1 | tr -dc 0-9)" "$(du -xsh "$DATA_WD" 2>/dev/null | cut -f1)"; }

section "Identity and machine"
id; nproc; free -g
echo "AZ_BATCH_NODE_ROOT_DIR=${AZ_BATCH_NODE_ROOT_DIR:-<unset>}  PWD=$PWD  TMPDIR=${TMPDIR:-<unset>}  HOME=$HOME"

section "Environment variable names (values not shown) about data, mounts and caches"
env | cut -d= -f1 | grep -E '^(AZ_BATCH|AZUREML_DATA|DATASET_|RSLEX|BLOBFUSE|TMP|HF_|XDG_)' | sort

section "Block devices"
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL 2>&1
ls -la /dev/nvme* 2>&1 | head

section "Filesystems"
df -hT 2>&1

section "Mounts of interest (nvme, /mnt, fuse, overlay, /tmp)"
grep -E 'nvme|/mnt|fuse|overlay| /tmp ' /proc/mounts

section "Which filesystem holds each path"
for p in / /tmp /root /root/.cache "$PWD" "$DATA_WD" /mnt /mnt/resource /mnt/nvme /nvme /scratch; do
  [[ -e $p ]] && printf '%-45s %s\n' "$p" "$(df -hT "$p" | tail -1)"
done

section "Largest folders on the job disk before the tests"
du -xh -d 3 "$DATA_WD" "$PWD" /tmp 2>/dev/null | sort -rh | head -15

section "Test 1: read two experts (~20 GB) through the ro_mount project input"
free_gb "before read"
START=$SECONDS
for e in 1 2; do
  EXPERT=$PROJECT/models/xsum/seed_1/split_2/gemma3_4b_xsum_gold_${e}_of_2_long
  ls -la "$EXPERT"/*.safetensors
  cat "$EXPERT"/*.safetensors > /dev/null
  free_gb "after expert $e"
done
echo "read in $((SECONDS - START)) s"
free_gb "after read"
du -xh -d 3 "$DATA_WD" 2>/dev/null | sort -rh | head -8

section "Test 2: write 20 GB through the rw_mount output, sampling the job disk"
free_gb "before write"
( while sleep 10; do free_gb "  during write ($(date +%T))"; done ) &
SAMPLER=$!
START=$SECONDS
for i in $(seq 1 4); do
  dd if=/dev/urandom of="$RW/test_$i.bin" bs=64M count=80 iflag=fullblock status=none && echo "wrote test_$i.bin (5 GB) at $((SECONDS - START)) s"
done
sync
echo "writes closed after $((SECONDS - START)) s"
sleep 60
kill $SAMPLER 2>/dev/null
free_gb "60 s after write"
du -xh -d 3 "$DATA_WD" 2>/dev/null | sort -rh | head -8
ls -la "$RW"

section "Cleanup"
rm -f "$RW"/test_*.bin && echo "test files deleted"
sleep 30
free_gb "after delete"

section "Test 3: can a job format and mount the NVMe disk?"
grep -E '^Cap(Eff|Bnd)' /proc/self/status
command -v capsh >/dev/null && capsh --decode="$(awk '/^CapEff/ {print $2}' /proc/self/status)" | tr ',' '\n' | grep -c . | sed 's/^/effective capabilities: /'
command -v mkfs.ext4 || echo "no mkfs.ext4 in the image"
NVME=/dev/nvme0n1
# Only an empty, unmounted disk: it is node-local scratch, reset when the node is released.
if [[ -b $NVME && -z $(lsblk -nro FSTYPE "$NVME") && -z $(lsblk -nro MOUNTPOINT "$NVME" | tr -d '[:space:]') ]]; then
  mkdir -p /nvme
  if mkfs.ext4 -q -F -E nodiscard "$NVME" && mount -o noatime "$NVME" /nvme; then
    df -h /nvme
    dd if=/dev/zero of=/nvme/disk_probe.bin bs=64M count=160 oflag=direct status=none && echo "10 GB written to /nvme"
    START=$SECONDS; dd if=/dev/zero of=/nvme/disk_probe2.bin bs=64M count=160 oflag=direct 2>&1 | tail -1
    rm -f /nvme/disk_probe*.bin; umount /nvme && echo "NVMe usable: formatted, mounted, written, unmounted"
  else
    echo "NVMe NOT usable from the job (format or mount refused)"
  fi
else
  echo "$NVME missing, already formatted or mounted:"; lsblk -o NAME,FSTYPE,MOUNTPOINT "$NVME"
fi
echo "DISK_PROBE_COMPLETE"
