"""Splits a list of task-merging evals into batches and submits each batch as
one Azure ML job (job-eval.yml: the evals run one after another on one A100
node, so setup is paid once per batch rather than once per eval).

Usage, from evaluate/Azure/:
    python3 make_eval_batches.py <todo file> [--batches N] [--tag TAG]
                                 [--skip NAME ...] [--only NAME ...] [--submit]
e.g.
    python3 make_eval_batches.py ../azure_todo.txt --skip eval_tm_wine_mistral_dare_ties_s3
    python3 make_eval_batches.py ../azure_todo.txt --skip eval_tm_wine_mistral_dare_ties_s3 --tag seed3 --submit --submit-batches 1
    python3 make_eval_batches.py ../azure_todo.txt --skip eval_tm_wine_mistral_dare_ties_s3 --tag seed3 --submit

The todo file is submit_missing_evals.py's dry-run output (one "would sbatch
... --job-name=<name> ..." line per eval) or simply one eval name per line;
only the eval names are used. Every eval runs fresh (inspect eval, not
eval-retry): the Isambard logs' dataset paths do not exist on Azure, and the
samples they kept cost less to redo than to splice in.

For each eval name, the model and arguments are the ones the Isambard submit
scripts used:
    eval_tm_<task>_<model>_<method>_s<seed>   (submit_task_merges.sh)
        model  ../models/task_merge/seed_<seed>/<stem>_task_merge_4_<method>
    eval_x_xsum_on_<task>_<model>_s<seed>     (submit_expert_cross_evals.sh)
        model  ../models/xsum/seed_<seed>/<stem>_xsum_gold_long_mlp
    eval_xsum_gold_long_s<seed>[_<i>_of_<N> | _merge_<N>_<method>]   (self-distill/submit_xsum_seed.sh)
        model  ../models/xsum/seed_<seed>/[split_<N>/]gemma3_4b_xsum_gold_{long | <i>_of_<N>_long | long_merge_<N>_<method>}
    args   clinc150: -T prompt_variant=labels   xsum: -T prompt_variant=long
Evals of the same model go in the same batch (the model is read from blob
storage once, then from the node's cache). Batches are balanced by a rough
time per eval on an A100 (TASK_MINUTES, from the wine test: 1000 samples in
1 min) plus a minute per model load.

Writes evals/<tag>/batch_NN.txt (the lists job-eval.yml takes) and, with
--submit, appends to evals/<tag>/jobs.tsv (batch, Azure job name, evals) for
collecting the logs afterwards; batches already listed there are not sent
again. The batching is deterministic, so rerunning with the same arguments
and --tag gives the same batches. Without --submit nothing is sent to Azure.
"""
import argparse
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEMS = {"gemma": "gemma3_4b", "mistral": "mistral_7b", "llama": "llama3_8b"}
TASK_ARGS = {"crime": "", "wine": "", "clinc150": "-T prompt_variant=labels",
             "xsum": "-T prompt_variant=long"}
# Rough minutes per eval on one A100 80GB, for balancing only. Samples per
# task from the Isambard logs: clinc150 4500, crime 1077, wine 1000, xsum 1000
# (summaries, so longer generations).
TASK_MINUTES = {"crime": 2, "wine": 2, "clinc150": 6, "xsum": 8}
LOAD_MINUTES = 1
NAME_RE = re.compile(r"^eval_tm_(crime|wine|clinc150|xsum)_(gemma|mistral|llama)_(.+)_s(\d+)$")
# The XSum expert's cross-evals (submit_expert_cross_evals.sh): the expert is a
# full model, evaluated on the three tasks it was not trained on.
XSUM_CROSS_RE = re.compile(r"^eval_x_xsum_on_(crime|wine|clinc150)_(gemma|mistral|llama)_s(\d+)$")
# XSum data parallel (self-distill/submit_xsum_seed.sh, gold targets, long
# prompt): the full-data model, the split experts and their merges.
XSUM_DP_RE = re.compile(r"^eval_xsum_gold_long_s(\d+)(?:_(\d+)_of_(\d+)|_merge_(\d+)_(\w+))?$")


def eval_names(todo):
    names = []
    for line in Path(todo).read_text().splitlines():
        m = re.search(r"--job-name=(\S+)", line)
        name = m.group(1) if m else line.strip()
        if name.startswith(("eval_tm_", "eval_x_xsum_on_", "eval_xsum_gold_long_s")):
            names.append(name)
    return names


def describe(name):
    if m := XSUM_DP_RE.match(name):
        seed, part, n_parts, n_merge, method = m.groups()
        base = f"../models/xsum/seed_{seed}"
        if part:
            path = f"{base}/split_{n_parts}/gemma3_4b_xsum_gold_{part}_of_{n_parts}_long"
        elif n_merge:
            path = f"{base}/split_{n_merge}/gemma3_4b_xsum_gold_long_merge_{n_merge}_{method}"
        else:
            path = f"{base}/gemma3_4b_xsum_gold_long"
        return {"name": name, "task": "xsum", "model": path, "args": TASK_ARGS["xsum"]}
    if m := XSUM_CROSS_RE.match(name):
        task, model, seed = m.groups()
        path = f"../models/xsum/seed_{seed}/{STEMS[model]}_xsum_gold_long_mlp"
        return {"name": name, "task": task, "model": path, "args": TASK_ARGS[task]}
    m = NAME_RE.match(name)
    if not m:
        sys.exit(f"don't know how to run {name} (expected eval_tm_<task>_<model>_<method>_s<seed> "
                 "or eval_x_xsum_on_<task>_<model>_s<seed>)")
    task, model, method, seed = m.groups()
    path = f"../models/task_merge/seed_{seed}/{STEMS[model]}_task_merge_4_{method}"
    return {"name": name, "task": task, "model": path, "args": TASK_ARGS[task]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("todo")
    ap.add_argument("--batches", type=int, default=8, help="number of jobs (a100-cluster has 8 nodes)")
    ap.add_argument("--tag", help="folder name under evals/ (default: <todo stem>_<date>)")
    ap.add_argument("--skip", nargs="*", default=[], help="eval names to leave out (e.g. already done)")
    ap.add_argument("--only", nargs="*", default=[], help="only these eval names")
    ap.add_argument("--submit", action="store_true", help="submit the jobs (default: write and print only)")
    ap.add_argument("--submit-batches", type=int, nargs="*", default=[],
                    help="with --submit, only these batch numbers (e.g. 1, to check one first; "
                         "submit the rest later with the same --tag)")
    a = ap.parse_args()

    names = eval_names(a.todo)
    if len(set(names)) != len(names):
        sys.exit("the todo file lists an eval twice")
    unknown = set(a.skip + a.only) - set(names)
    if unknown:
        sys.exit(f"not in {a.todo}: {sorted(unknown)}")
    names = [n for n in names if n not in a.skip and (not a.only or n in a.only)]
    if not names:
        sys.exit("nothing to run")
    evals = [describe(n) for n in names]

    # Group by model, then put the biggest groups first into the lightest batch.
    groups = {}
    for e in evals:
        groups.setdefault(e["model"], []).append(e)
    cost = lambda g: LOAD_MINUTES * len(g) + sum(TASK_MINUTES[e["task"]] for e in g)
    n_batches = min(a.batches, len(groups))
    batches = [[] for _ in range(n_batches)]
    for g in sorted(groups.values(), key=cost, reverse=True):
        min(batches, key=lambda b: sum(cost([e]) for e in b)).extend(g)

    tag = a.tag or f"{Path(a.todo).stem}_{date.today().isoformat()}"
    out = HERE / "evals" / tag
    out.mkdir(parents=True, exist_ok=True)
    jobs_file = out / "jobs.tsv"
    submitted = set()
    if jobs_file.exists():  # batches of this tag already sent (and not FAILED)
        submitted = {l.split("\t")[0] for l in jobs_file.read_text().splitlines()[1:]
                     if l and l.split("\t")[1] != "FAILED"}

    print(f"{len(evals)} evals of {len(groups)} models in {n_batches} batches -> {out.relative_to(HERE)}/")
    files = []
    for i, b in enumerate(batches, 1):
        f = out / f"batch_{i:02d}.txt"
        lines = [f"# {tag} batch {i}: {len(b)} evals, ~{sum(cost([e]) for e in b)} min on one A100",
                 "# <name> <task> <model, relative to evaluate/> [inspect eval args...]"]
        lines += [f"{e['name']} {e['task']} {e['model']} {e['args']}".rstrip() for e in b]
        f.write_text("\n".join(lines) + "\n")
        files.append(f)
        print(f"  batch_{i:02d}  ~{sum(cost([e]) for e in b):3d} min  " + ", ".join(e["name"] for e in b))

    if not a.submit:
        print("Dry run: nothing submitted. Rerun with --submit.")
        return
    new_file = not jobs_file.exists()
    with jobs_file.open("a") as jobs:
        if new_file:
            jobs.write("batch\tjob\tevals\n")
        for i, f in enumerate(files, 1):
            if a.submit_batches and i not in a.submit_batches:
                continue
            if f"batch_{i:02d}" in submitted:
                print(f"  batch_{i:02d}  already submitted (see jobs.tsv): skipped")
                continue
            name = f"{tag}_batch_{i:02d}"
            cmd = ["az", "ml", "job", "create", "-f", str(HERE / "job-eval.yml"),
                   "--set", f"display_name={name}", f"inputs.evals.path={f}",
                   "--query", "name", "-o", "tsv"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            job = r.stdout.strip()
            if r.returncode or not job:
                print(f"  batch_{i:02d}  SUBMIT FAILED: {r.stderr.strip()[-500:]}", file=sys.stderr)
                job = "FAILED"
            else:
                print(f"  batch_{i:02d}  {job}")
            names_in = [l.split()[0] for l in f.read_text().splitlines() if l and not l.startswith("#")]
            jobs.write(f"batch_{i:02d}\t{job}\t{','.join(names_in)}\n")
    print(f"Job names in {jobs_file.relative_to(HERE)}")


if __name__ == "__main__":
    main()
