#!/bin/bash
# Sourced by the Azure job scripts to get a large, fast scratch disk. Sets and
# exports SCRATCH.
#
# The a100-cluster VMs (Standard_NC24ads_A100_v4) have a 64 GB job disk (/tmp,
# the job's working dir and Azure ML's mount caches) and an ~894 GB NVMe disk
# that Azure ML leaves unformatted and unmounted. The XSum merge jobs of
# 13 Nov 2026 filled the 64 GB disk (DiskFullError). The disk probes of
# 16 Nov 2026 (disk_probe.sh) showed the container runs as root with full
# capabilities, so it can format and mount the NVMe disk itself (~1.3 GB/s).
#
# The NVMe disk is node-local scratch and is reset when the node is released.
# It may still hold a previous job's files if the node is reused within the
# cluster's 10-minute idle time, so it is emptied here. Falls back to /tmp
# (with a warning) on a VM without one.
#
# Usage: source evaluate/Azure/setup_nvme.sh
_setup_nvme() {
  local dev=/dev/nvme0n1 mnt=/nvme
  SCRATCH=/tmp
  if [[ ! -b $dev ]]; then
    echo "WARNING: no $dev on this VM; scratch is /tmp on the 64 GB job disk" >&2; return 0
  fi
  if ! mountpoint -q "$mnt"; then
    mkdir -p "$mnt"
    if [[ -z $(lsblk -nro FSTYPE "$dev") ]]; then
      mkfs.ext4 -q -F -E nodiscard "$dev" || { echo "WARNING: could not format $dev; scratch is /tmp" >&2; return 0; }
    fi
    mount -o noatime "$dev" "$mnt" || { echo "WARNING: could not mount $dev; scratch is /tmp" >&2; return 0; }
  fi
  find "$mnt" -mindepth 1 -maxdepth 1 ! -name lost+found -exec rm -rf {} +
  SCRATCH=$mnt
  echo "Scratch on the NVMe disk: $(df -h --output=target,size,avail "$mnt" | tail -1)"
}
_setup_nvme
export SCRATCH
