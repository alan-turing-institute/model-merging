#!/bin/bash
# Checks an Azure ML GPU cluster before submitting real evals: driver, CUDA as
# torch sees it, the uv environment from uv.lock, and an Inspect eval of a small
# public model on Azure/smoke_test.py. Run from evaluate/ by job-smoke-test.yml.
# Usage: bash Azure/smoke_test.sh <log dir>
set -euo pipefail
LOG_DIR=${1:?usage: bash Azure/smoke_test.sh <log dir>}

echo "=== Host ==="
hostname; uname -m; df -h / /tmp | sed 1d
nvidia-smi
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"

# The venv and uv cache go outside the code snapshot.
export UV_PROJECT_ENVIRONMENT=/tmp/eval-venv
export UV_CACHE_DIR=/tmp/uv-cache
echo "=== uv sync ==="
uv --version
time uv sync --frozen

echo "=== torch ==="
uv run --frozen python - <<'EOF'
import torch
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch cannot see the GPU (driver too old for this CUDA build?)"
print("device:", torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB")
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((x @ x).float().abs().mean()))
EOF

echo "=== Inspect eval ==="
# Same model args as evaluate.sbatch: greedy, bf16.
uv run --frozen inspect eval Azure/smoke_test.py --model hf/Qwen/Qwen2.5-0.5B-Instruct \
  -M batch_size=8 -M do_sample=false -M dtype=bfloat16 \
  --metadata hardware=azure-A100-80GB --log-dir "$LOG_DIR"
echo "SMOKE_TEST_COMPLETE"
