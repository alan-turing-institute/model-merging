"""Writes router.json for a gate_mode prompts task MoE (make_moe_configs.py --gate-mode prompts).

The prompts router is mergekit's own hidden gate, so unlike prompt_mean
(set_moe_router.py) nothing replaces it after mergekit-moe. Without a record,
provenance.py would describe the MoE as gate_mode hidden, as the hidden MoE.
This writes <moe dir>/router.json, as set_moe_router.py does, so that
provenance.py records gate_mode prompts (mergekit_gate_mode hidden) with this
record as "router", and moe_router_probe.py reports gate_mode prompts.

Usage, from merge/, after mergekit-moe and before provenance.py (moe.sbatch
--prompts-router and evaluate/Azure/task_merge_job.sh run it):
  python record_prompts_router.py <moe config.yaml> <moe dir>
Needs only pyyaml.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", help="the moe/<model>_task_moe_4_prompts_seed_<S>_config.yaml the MoE was built from")
    ap.add_argument("moe", help="the MoE's output dir")
    args = ap.parse_args()
    text = Path(args.config).read_text()
    m = re.search(r"^# prompts_router: (\{.*\})$", text, re.M)
    if not m:
        raise SystemExit(f"{args.config}: no '# prompts_router:' line (not written by make_moe_configs.py --gate-mode prompts)")
    cfg = yaml.safe_load(text)
    if cfg.get("gate_mode") != "hidden":
        raise SystemExit(f"{args.config}: gate_mode {cfg.get('gate_mode')}, expected hidden")
    experts = [Path(e["source_model"]).parent.parent.name for e in cfg["experts"]]  # ../models/<task>/seed_<S>/<name>
    record = {
        "gate_mode": "prompts",
        "script": "merge/make_moe_configs.py --gate-mode prompts",
        "rule": "mergekit's hidden gate: row[layer, expert] is the L2-normalised mean over the expert's positive "
                "prompts of the base model's hidden state at each prompt's last token; the prompts are training "
                "examples rendered with the chat template, half ending at the answer position and half cut at a "
                "random token (mariopi3's router 1, origin/moe-routing: merge/moe_routing.py prompts)",
        "base_model": cfg["base_model"],
        "experts": experts,
        "config": str(Path(args.config).resolve()),
        "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "prompts_per_expert": {t: len(e["positive_prompts"]) for t, e in zip(experts, cfg["experts"])},
        **json.loads(m.group(1)),
    }
    Path(args.moe, "router.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {Path(args.moe, 'router.json')}: gate_mode prompts, {record['prompts_per_expert']}")


if __name__ == "__main__":
    main()
