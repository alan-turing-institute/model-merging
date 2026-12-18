"""Writes the headers of Inspect logs (no samples) as one JSON line each, so the
settings Isambard runs used can be compared with the Azure jobs, and the paths
eval-retry would reuse can be seen.

Usage: uv run python Azure/dump_log_headers.py <log dir> <out.jsonl> [glob]
"""
import json
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

log_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
pattern = sys.argv[3] if len(sys.argv) > 3 else "*.eval"
n = 0
with out.open("w") as f:
    for path in sorted(log_dir.glob(pattern)):
        try:
            log = read_eval_log(str(path), header_only=True)
        except Exception as e:  # unreadable or truncated logs are worth knowing about too
            f.write(json.dumps({"file": path.name, "read_error": repr(e)}) + "\n")
            continue
        e, r = log.eval, log.results
        f.write(json.dumps({
            "file": path.name,
            "status": log.status,
            "task": e.task, "task_file": e.task_file,
            "model": e.model, "model_args": e.model_args, "task_args": e.task_args,
            "metadata": e.metadata,
            "packages": e.packages,
            "config": e.config.model_dump(exclude_none=True) if e.config else None,
            "samples": [r.completed_samples, r.total_samples] if r else None,
            "scores": {s.name: {k: v.value for k, v in s.metrics.items()} for s in r.scores} if r else None,
            "created": e.created,
        }, default=str) + "\n")
        n += 1
print(f"{n} headers -> {out}")
