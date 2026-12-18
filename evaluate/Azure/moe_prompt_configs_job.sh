#!/bin/bash
# Writes the gate_mode prompts task-MoE configs (mariopi3's router 1:
# merge/make_moe_configs.py --gate-mode prompts) from the Azure datasets, for
# committing to merge/moe/ like the other MoE configs. They are sampled from
# the tasks' training splits, which the local datasets/ does not hold in full.
# Run by job-moe-prompt-configs.yml on the CPU cluster (it needs no GPU: only
# the datasets and the base models' tokenizers, gated, so HF_TOKEN).
#
# Usage, from the repo root:
#   bash evaluate/Azure/moe_prompt_configs_job.sh <datasets> <out dir> "<models>" "<seeds>"
#   e.g. ... /mnt/.../datasets outputs "mistral" "1 2 3 4 5"
# Writes <out dir>/moe/<model>_task_moe_4_prompts_seed_<S>_config.yaml and
# <out dir>/sha256.txt. Then, on the laptop, from evaluate/Azure/:
#   az ml job download --name <job> --download-path moe_prompt_configs
#   cp moe_prompt_configs/artifacts/outputs/moe/*.yaml ../../merge/moe/
set -euo pipefail
USAGE='usage: bash evaluate/Azure/moe_prompt_configs_job.sh <datasets> <out dir> "<models>" "<seeds>"'
DATASETS=$(realpath "${1:?$USAGE}"); OUT=$(realpath -m "${2:?$USAGE}"); MODELS=${3:?$USAGE}; SEEDS=${4:?$USAGE}
[[ -n ${HF_TOKEN:-} ]] || { echo "no HF_TOKEN: the base models' tokenizers are gated" >&2; exit 1; }
mkdir -p "$OUT/moe"
export UV_PROJECT_ENVIRONMENT=/tmp/merge-venv UV_CACHE_DIR=/tmp/uv-cache HF_HOME=/tmp/hf
cd merge
uv sync --frozen --quiet
for m in $MODELS; do
  for s in $SEEDS; do
    # --force: write it from the datasets even if a config of that name is in the code.
    read -r config _ < <(uv run --frozen python make_moe_configs.py "$m" --seed "$s" --gate-mode prompts \
      --datasets "$DATASETS" --force)
    [[ -n ${config:-} && -f $config ]] || { echo "$m seed $s: make_moe_configs.py wrote no config" >&2; exit 1; }
    cp "$config" "$OUT/moe/"
    echo "OK   $m seed $s: $config"
  done
done
(cd "$OUT/moe" && sha256sum *.yaml | tee "$OUT/sha256.txt")
