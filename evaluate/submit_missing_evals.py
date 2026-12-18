# Submits the task-merging evals (dense merges and MoEs) that have no successful
# log of the model now on disk, judged as export_results.py judges them: an eval
# cut short (a log left "started" or "error", e.g. by the full home disk on
# 5 Nov 2026), cancelled before it ran, or only ever run on a model since
# rebuilt. Slurm's job state can't tell these apart; the logs can.
#
# Usage, from evaluate/:
#   uv run --no-sync python submit_missing_evals.py [--seeds "1 2 3"] [--models "gemma mistral llama"] [--submit]
# Without --submit it prints the sbatch commands. A model with no provenance.json
# (not built, or moved aside) is skipped, as is an eval whose job name is queued
# or running. Evals are submitted as submit_task_merges.sh / submit_moe.sh do.
import argparse
import os
import subprocess
from pathlib import Path

import export_results as e
from inspect_ai.log import read_eval_log_sample_summaries

STEM = {"gemma": "gemma3_4b", "mistral": "mistral_7b", "llama": "llama3_8b"}
METHODS = e.METHODS.split("|")
ROUTERS = {"moe": "", "moe_random": "_random", "moe_prompt_mean": "_prompt_mean", "moe_prompts": "_prompts"}
EXTRA = {"crime": [], "wine": [], "clinc150": ["-T", "prompt_variant=labels"], "xsum": ["-T", "prompt_variant=long"]}


def wanted(models, seeds):
    """(result file, job name, model dir, sbatch args, extra env) for every eval of every built model."""
    for model in models:
        for s in seeds:
            root = f"../models/task_merge/seed_{s}/{STEM[model]}_task_"
            arms = [(m, f"{root}merge_4_{m}", f"tm_{{task}}_{model}_{m}") for m in METHODS]
            if model != "gemma":  # no mergekit-moe path for Gemma 3
                arms += [(d, f"{root}moe_4{tag}", f"moe{tag}_{{task}}_{model}") for d, tag in ROUTERS.items()]
            for arm, path, name in arms:
                if not Path(path, "provenance.json").exists():
                    continue
                for task, extra in EXTRA.items():
                    args, env = list(extra), {}
                    if arm.startswith("moe"):
                        args = ["--time=03:00:00", *args]   # sbatch option: goes before the script
                        if task == "xsum":
                            args += ["-M", "batch_size=2"]
                            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                    yield (f"task_merging/{model}/seed_{s}/{arm}/{task}.json",
                           f"eval_{name.format(task=task)}_s{s}", path, task, args, env)


def queued(name):
    out = subprocess.run(["squeue", "--me", "-h", "-n", name, "-o", "%i"], capture_output=True, text=True)
    return bool(out.stdout.strip())


def explain(target, name, path, logs):
    """Every log of target and every Slurm job named name, against the model now on disk."""
    rec = e.current(str(Path(path, "provenance.json").resolve()))
    print(f"\n== {target}   model built by job {rec.get('slurm_job_id')} at {str(rec.get('created'))[:16]}")
    for h in sorted(logs.get(target, []), key=lambda h: str(h["created"])):
        # Samples actually in the file: an unfinished log's header says 0.
        k = saved_samples(h["path"])
        n = f"{k} samples" if k >= 0 else "unreadable"
        print(f"   log  {str(h['created'])[:16]}  {h['status']:8} {n:18} built by {h['model_job']}"
              f"  {'CURRENT model' if e.stale(h) is None else 'old model'}  {h['path'].name}")
    out = subprocess.run(["sacct", "-u", os.environ.get("USER", ""), "-S", "2026-11-01", "-E", "now", "-X", "-n", "-P",
                          "--name", name, "--format=JobID,State,Start,End,Elapsed"],
                         capture_output=True, text=True).stdout.splitlines()
    for row in out:
        print("   job  " + "  ".join(row.split("|")))
    if not out:
        print("   job  (none found by sacct)")


def saved_samples(path):
    """How many finished samples an unfinished .eval holds (what eval-retry would
    keep), or -1 if it cannot be read."""
    try:
        return len(read_eval_log_sample_summaries(str(path)))
    except Exception:
        return -1


def resumable(target, logs):
    """The unfinished log of the current model holding the most samples, and that
    count; (None, 0) if there is none worth resuming."""
    cands = [h for h in logs.get(target, []) if h["status"] != "success" and e.stale(h) is None]
    best = max(((saved_samples(h["path"]), h) for h in cands), key=lambda c: c[0], default=(0, None))
    return (best[1], best[0]) if best[0] > 0 else (None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1 2 3")
    ap.add_argument("--models", default="gemma mistral llama")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--explain", action="store_true", help="for each missing eval, list its logs and Slurm jobs; submit nothing")
    ap.add_argument("--retry", action="store_true",
                    help="resume an eval cut short (eval_retry.sbatch) when its log holds finished samples; "
                         "otherwise run it afresh")
    a = ap.parse_args()
    if a.explain and a.submit:
        ap.error("--explain submits nothing; drop --submit")
    best, dropped = e.select({"task_merging"}, a.workers)
    logs = {}
    if a.explain or a.retry:  # every log, successful or not, by result file
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            for h in ex.map(e.header, sorted(e.LOGS.glob("*.eval")), chunksize=8):
                for t in e.targets(h):
                    logs.setdefault(t, []).append(h)
    n = 0
    for target, name, path, task, args, env in wanted(a.models.split(), a.seeds.split()):
        if target in best:
            continue
        why = dropped.get(target, "never evaluated")
        if a.explain:
            explain(target, name, path, logs)
            n += 1
            continue
        if queued(name):
            print(f"skip    {name}: queued or running")
            continue
        sbatch_opts = [x for x in args if x.startswith("--time")]
        rest = [x for x in args if not x.startswith("--time")]
        cmd = ["sbatch", "--parsable", f"--job-name={name}", *sbatch_opts, "evaluate.sbatch", task, path, *rest]
        if a.retry:
            log, kept = resumable(target, logs)
            if log is not None:
                # eval-retry reuses the task and model args the log recorded.
                cmd = ["sbatch", "--parsable", f"--job-name={name}", *sbatch_opts, "eval_retry.sbatch", f"logs/{log['path'].name}"]
                why = f"{why}; resume, {kept} samples kept"
            else:
                why = f"{why}; fresh, nothing to resume"
        run_env = {**os.environ, "HF_HUB_OFFLINE": "1", "UV_NO_SYNC": "1", **env}
        n += 1
        if a.submit:
            job = subprocess.run(cmd, env=run_env, capture_output=True, text=True, check=True).stdout.strip()
            print(f"submit  {name} -> {job}  ({why})")
        else:
            print("would   " + " ".join([*(f"{k}={v}" for k, v in env.items()), *cmd]) + f"  ({why})")
    print(f"\n{n} evals " + ("explained" if a.explain else "submitted" if a.submit else "to submit (dry run; add --submit)"))


if __name__ == "__main__":
    main()
