# Angles between the task vectors of the experts that a merge combines, and how
# much of each task vector each dense merge method keeps. Written to explain why
# model_stock stays at the base model (results/task-vector-angles.md).
#
# Usage, from merge/ (in merge/'s environment, for mergekit and torch):
#   task merging, the four MLP-only task experts of one model (crime, wine,
#   CLINC150, XSum; make_task_merge_configs.py):
#     python task_vector_angles.py task <gemma|mistral|llama> --seeds 1 2 3 4 5 \
#         --models ../models --output <json>
#   data-parallel merging, the N experts of one split of one task, Gemma 3 4B
#   (make_merge_configs.py), compared also with the model trained on all the data:
#     python task_vector_angles.py data <crime|xsum> --splits 2 4 8 --seeds 1 2 3 4 5 \
#         --models ../models --output <json>
#
# A task vector is an expert's weights minus the base's, per tensor, as mergekit
# sees it: for a LoRA expert, bf16(W0 + scale B A) - W0, as mergekit's
# "<base>+<adapter>" (merge in bf16, the configs' dtype); for a full model
# (the XSum experts), its tensor minus the base's. Every language-model tensor
# that some expert changes is compared (the vision tower is left out); tensor
# names are matched across checkpoint layouts by dropping "model" and
# "language_model" from them.
#
# Per tensor (one weight matrix, flattened, as mergekit's model_stock does it):
#   - the cosine between every pair of task vectors (and, for data-parallel,
#     between each and the full-data model's);
#   - model_stock's interpolation weight t = N c / (1 + (N - 1) c), c the mean
#     pairwise cosine: the merge is W0 + t * mean(task vectors);
#   - each method's merged delta (in float32, and after rounding the merged
#     weights to bf16 as the merged model is saved), and, per expert i, the
#     share of task vector i it keeps: <delta, tau_i> / |tau_i|^2 (1 = all of
#     it, as the expert; 1/N = linear with orthogonal task vectors). For
#     data-parallel also the share of the full-data model's task vector:
#     <delta, tau_full> / |tau_full|^2. Methods: linear / task_arithmetic
#     (weight 1/N each: the same delta), ties (density 0.5, normalize),
#     dare_ties (density 0.3, one random draw, seeded) and model_stock, using
#     mergekit's own sparsify and get_mask. slerp (t = 0.5, pairwise tree) is
#     near linear when the weights are dominated by the shared base;
#     arcee_fusion is not computed.
# Whole-model figures sum the dot products and squared norms over the tensors.
# Tensors over BIG elements (Gemma's embedding) are done on the CPU.
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from mergekit.merge_methods.generalized_task_arithmetic import get_mask
from mergekit.sparsify import RescaleNorm, SparsificationMethod, sparsify

MODELS = {
    "gemma": {"base": "google/gemma-3-4b-it", "stem": "gemma3_4b"},
    "mistral": {"base": "mistralai/Mistral-7B-Instruct-v0.3", "stem": "mistral_7b"},
    "llama": {"base": "meta-llama/Llama-3.1-8B-Instruct", "stem": "llama3_8b"},
}
# Task merging: (task, expert dir under ../models/<task>/seed_<S>/, LoRA?)
TASK_EXPERTS = [("crime", "{stem}_crime_mlp", True), ("wine", "{stem}_wine_mlp", True),
                ("clinc150", "{stem}_clinc150_labels_mlp", True), ("xsum", "{stem}_xsum_gold_long_mlp", False)]
# Data-parallel merging (Gemma only): part i of n, and the full-data model, under ../models/<task>/seed_<S>/
DATA_TASKS = {
    "crime": {"part": "split_{n}/gemma3_4b_crime_{i}_of_{n}", "full": "gemma3_4b_crime", "lora": True},
    "xsum": {"part": "split_{n}/gemma3_4b_xsum_gold_{i}_of_{n}_long", "full": "gemma3_4b_xsum_gold_long", "lora": False},
}
METHODS = ["linear", "ties", "dare_ties", "model_stock"]
BIG = 200_000_000
DROP = {"model", "language_model", "base_model"}


def norm_key(name):
    """A tensor's name without the layout-specific parts, or None outside the language model."""
    if "vision" in name or "multi_modal" in name:
        return None
    return ".".join(p for p in name.split(".") if p not in DROP)


class Checkpoint:
    """The safetensors files of a model directory, by normalised tensor name."""

    def __init__(self, path):
        self.files = {}
        for f in sorted(Path(path).glob("*.safetensors")):
            h = safe_open(str(f), framework="pt")
            for k in h.keys():
                if norm_key(k):
                    self.files[norm_key(k)] = (h, k)

    def get(self, key):
        h, k = self.files[key]
        return h.get_tensor(k)


class Expert:
    """One expert's task vector, tensor by tensor."""

    def __init__(self, path, lora):
        self.lora = lora
        if lora:
            cfg = json.loads((Path(path) / "adapter_config.json").read_text())
            r, alpha = cfg["r"], cfg["lora_alpha"]
            self.scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
            self.targets = cfg.get("target_modules")
            ck = Checkpoint(path)
            self.ab = {}
            for k in ck.files:
                if ".lora_A." in k:
                    self.ab[k.replace(".lora_A", "")] = (ck.get(k), ck.get(k.replace(".lora_A.", ".lora_B.")))
            self.keys = set(self.ab)
        else:
            self.ck = Checkpoint(path)
            self.keys = set(self.ck.files)
            self.targets = "full model"

    def tau(self, key, w0_bf, device):
        w0 = w0_bf.float()
        if self.lora:
            if key not in self.ab:
                return torch.zeros_like(w0)
            a, b = self.ab[key]
            return (w0 + self.scale * (b.to(device).float() @ a.to(device).float())).to(w0_bf.dtype).float() - w0
        if key not in self.ck.files:
            return torch.zeros_like(w0)
        return self.ck.get(key).to(device).float() - w0


def analyse_set(base, names, experts, full, device, dare_seed):
    """The angles and kept shares for one set of experts (and the full-data model, if any)."""
    n = len(experts)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    keys = sorted(set().union(*[e.keys for e in experts]) & set(base.files))
    missing = sorted(set().union(*[e.keys for e in experts]) - set(base.files))
    g_dot = torch.zeros(n, n, dtype=torch.float64)
    g_full = torch.zeros(n + 1, dtype=torch.float64)  # <tau_i, tau_full>, |tau_full|^2
    g_ret = {m: {p: torch.zeros(n, dtype=torch.float64) for p in ("fp32", "bf16")} for m in METHODS}
    g_ret_full = {m: 0.0 for m in METHODS}
    per_tensor, unchanged = [], 0
    torch.manual_seed(dare_seed)  # dare_ties' random dropping
    w = torch.full((n, 1), 1 / n)
    for key in keys:
        w0_bf = base.get(key)
        dev = "cpu" if w0_bf.numel() > BIG else device
        w0_bf = w0_bf.to(dev)
        w0 = w0_bf.float()
        flat = torch.stack([e.tau(key, w0_bf, dev).reshape(-1) for e in experts])  # n x numel
        if not flat.any():
            unchanged += 1
            continue
        dots = (flat @ flat.T).double().cpu()
        g_dot += dots
        sq = [float(dots[i, i]) for i in range(n)]
        norms = [math.sqrt(s) for s in sq]
        cos = {f"{names[i]}-{names[j]}": float(dots[i, j] / (norms[i] * norms[j]))
               if norms[i] * norms[j] > 0 else float("nan") for i, j in pairs}
        # model_stock as mergekit: mean pairwise cosine (each clamped to [-1, 1], norms clamped at 1e-6)
        c = sum(max(-1.0, min(1.0, float(dots[i, j]) / max(norms[i] * norms[j], 1e-6))) for i, j in pairs) / len(pairs)
        t_ms = n * c / (1 + (n - 1) * c)
        deltas = {"linear": flat.mean(0), "model_stock": t_ms * flat.mean(0)}
        wd = w.to(dev)
        trimmed = torch.stack([sparsify(x, density=0.5, method=SparsificationMethod.magnitude) for x in flat])
        mask = get_mask(trimmed * wd, method="sum")
        div = (wd * mask).sum(0)
        div[div == 0] = 1
        deltas["ties"] = (trimmed * wd * mask).sum(0) / div
        del trimmed, mask, div
        dropped = torch.stack([sparsify(x, density=0.3, method=SparsificationMethod.random,
                                        rescale_norm=RescaleNorm.l1) for x in flat])
        mask = get_mask(dropped * wd, method="sum")
        deltas["dare_ties"] = (dropped * wd * mask).sum(0)
        del dropped, mask
        row = {"tensor": key, "numel": flat.shape[1], "norms": norms, "cos": cos, "model_stock_t": t_ms,
               "retained": {}}
        tf = None
        if full is not None:
            tf = full.tau(key, w0_bf, dev).reshape(-1)
            fd = (flat @ tf).double().cpu()
            ff = float(tf @ tf)
            g_full[:n] += fd
            g_full[n] += ff
            row["norm_full"] = math.sqrt(ff)
            row["cos_full"] = [float(fd[i]) / (norms[i] * math.sqrt(ff)) if norms[i] * ff > 0 else float("nan")
                               for i in range(n)]
        w0_flat = w0_bf.reshape(-1).float()
        for m, d in deltas.items():
            d_bf = (w0_flat + d).to(w0_bf.dtype).float() - w0_flat
            for p, dd in (("fp32", d), ("bf16", d_bf)):
                r = (flat @ dd).double().cpu()
                g_ret[m][p] += r
                if p == "bf16":
                    row["retained"][m] = [float(r[i] / sq[i]) if sq[i] > 0 else float("nan") for i in range(n)]
            if tf is not None:
                g_ret_full[m] += float(tf @ d_bf)
        per_tensor.append(row)
        del flat, deltas, tf
    nn = [math.sqrt(float(g_dot[i, i])) for i in range(n)]
    ts = [r["model_stock_t"] for r in per_tensor]
    out = {
        "experts": names,
        "lora_target_modules": {nm: e.targets for nm, e in zip(names, experts)},
        "tensors_compared": len(per_tensor),
        "tensors_unchanged": unchanged,
        "expert_tensors_not_in_base": missing,
        "norm": dict(zip(names, nn)),
        "cos_whole_model": {f"{names[i]}-{names[j]}": float(g_dot[i, j] / (nn[i] * nn[j])) for i, j in pairs},
        "model_stock_t": {"mean": sum(ts) / len(ts), "median": sorted(ts)[len(ts) // 2], "min": min(ts), "max": max(ts)},
        "retained_whole_model": {m: {p: dict(zip(names, (g_ret[m][p] / g_dot.diagonal()).tolist()))
                                     for p in ("fp32", "bf16")} for m in METHODS},
        "per_tensor": per_tensor,
    }
    if full is not None:
        nf = math.sqrt(float(g_full[n]))
        mean_tau_dot_full = float(g_full[:n].sum()) / n
        mean_tau_sq = float(g_dot.sum()) / n ** 2
        out.update({
            "norm_full": nf,
            "cos_full_whole_model": {nm: float(g_full[i]) / (nn[i] * nf) for i, nm in enumerate(names)},
            "cos_mean_tau_full": mean_tau_dot_full / (math.sqrt(mean_tau_sq) * nf),
            "norm_mean_tau": math.sqrt(mean_tau_sq),
            "retained_full_whole_model": {m: g_ret_full[m] / nf ** 2 for m in METHODS},
        })
    return out


def summary(tag, s):
    print(f"  {tag}: {s['tensors_compared']} tensors; whole-model cos "
          f"{json.dumps({k: round(v, 4) for k, v in list(s['cos_whole_model'].items())[:6]})}"
          f"{' ...' if len(s['cos_whole_model']) > 6 else ''}; model_stock t mean {s['model_stock_t']['mean']:.4f}",
          flush=True)
    if "cos_full_whole_model" in s:
        print(f"    cos with full-data model: {json.dumps({k: round(v, 3) for k, v in s['cos_full_whole_model'].items()})}; "
              f"mean of experts vs full {s['cos_mean_tau_full']:.3f}", flush=True)
    for m in METHODS:
        line = ", ".join(f"{k} {v:.3f}" for k, v in s["retained_whole_model"][m]["bf16"].items())
        extra = f"; of full {s['retained_full_whole_model'][m]:.3f}" if "retained_full_whole_model" in s else ""
        print(f"    kept ({m}, bf16): {line}{extra}", flush=True)


def load_base(base_id):
    t0 = time.time()
    base_dir = base_id if Path(base_id).is_dir() else snapshot_download(base_id, allow_patterns=["*.safetensors", "*.json"])
    base = Checkpoint(base_dir)
    print(f"base {base_id}: {len(base.files)} language-model tensors ({time.time() - t0:.0f} s)", flush=True)
    return base


def run_task(args, device):
    stem = MODELS[args.model]["stem"]
    base_id = args.base or MODELS[args.model]["base"]
    base = load_base(base_id)
    result = {"kind": "task", "model": args.model, "base": base_id, "seeds": {}}
    for seed in args.seeds:
        t0 = time.time()
        names = [t for t, *_ in TASK_EXPERTS]
        experts = [Expert(args.models / t / f"seed_{seed}" / d.format(stem=stem), lora) for t, d, lora in TASK_EXPERTS]
        s = analyse_set(base, names, experts, None, device, args.dare_seed + seed)
        result["seeds"][str(seed)] = s
        summary(f"seed {seed} ({time.time() - t0:.0f} s)", s)
    return result


def run_data(args, device):
    spec = DATA_TASKS[args.task]
    base_id = args.base or MODELS["gemma"]["base"]
    base = load_base(base_id)
    result = {"kind": "data", "task": args.task, "model": "gemma", "base": base_id, "seeds": {}}
    for seed in args.seeds:
        root = args.models / args.task / f"seed_{seed}"
        full = Expert(root / spec["full"], spec["lora"])
        result["seeds"][str(seed)] = {}
        for n in args.splits:
            t0 = time.time()
            names = [f"{i}_of_{n}" for i in range(1, n + 1)]
            experts = [Expert(root / spec["part"].format(i=i, n=n), spec["lora"]) for i in range(1, n + 1)]
            s = analyse_set(base, names, experts, full, device, args.dare_seed + 100 * seed + n)
            result["seeds"][str(seed)][f"split_{n}"] = s
            summary(f"seed {seed} split {n} ({time.time() - t0:.0f} s)", s)
    return result


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    t = sub.add_parser("task", help="the four task experts of one model")
    t.add_argument("model", choices=MODELS)
    d = sub.add_parser("data", help="the N experts of a data-parallel split (Gemma 3 4B)")
    d.add_argument("task", choices=DATA_TASKS)
    d.add_argument("--splits", type=int, nargs="+", default=[2, 4, 8])
    for p in (t, d):
        p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
        p.add_argument("--models", type=Path, default=Path("../models"))
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--dare-seed", type=int, default=0)
        p.add_argument("--base", help="the base model (hub id or directory) instead of the usual one; for tests")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        res = run_task(args, device) if args.kind == "task" else run_data(args, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=1))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    sys.exit(main())
