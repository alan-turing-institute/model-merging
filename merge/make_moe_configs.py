# Writes the task-MoE config of one model and seed: the four MLP-only task
# experts (crime, wine, CLINC150, XSum) as a sparse Mixtral MoE on the untrained
# base, to
#   merge/moe/<model>_task_moe_4_seed_<S>_config.yaml
# and prints "<config> <output dir>" for moe.sbatch.
#
# Usage, from merge/:
#   python make_moe_configs.py <mistral|llama> --seed S [--gate-mode hidden|random|prompt_mean|prompts]
#                              [--k 16] [--datasets ../datasets] [--force]
#
# One expert per token, bf16. The LoRA experts are their
# convert_to_full_model.sbatch outputs (*_mlp_full), since mergekit-moe takes
# full models; XSum is already full. Gemma has no mergekit-moe path, so it is
# not offered. Four routers (--gate-mode), each its own model:
#   hidden       <stem>_task_moe_4: mergekit's hidden gate with the positive
#                prompts below. mergekit uses only the LAST token of each prompt
#                (raw text, no chat template), from the residual stream entering
#                each layer, not the router's own input: see the comments in
#                moe/mistral_task_moe_4_seed_1_config.yaml. The prompts are the
#                training instructions (XSum's exact 18-24 words one, from
#                self-distill/prepare_data_XSum.py; CLINC150's with all 150
#                labels, as train/prepare_data_clinc150.py lists them). Until
#                16 Nov 2026 they had two slips, XSum's old 20-25 words and 11 of
#                the 150 labels; the hidden MoEs were rebuilt without them.
#   random       <stem>_task_moe_4_random: random routers, the control.
#   prompt_mean  <stem>_task_moe_4_prompt_mean: mergekit builds the MoE with a
#                random router, which set_moe_router.py then replaces with one
#                built from the router's own inputs on real example prompts in
#                the evaluation's format (moe/prompts_<model>.json, from
#                make_moe_prompts.py; XSum's current 18-24 words prompt, all 150
#                CLINC150 labels). moe.sbatch does both (--router-prompts).
#   prompts      <stem>_task_moe_4_prompts: "router 1" of mariopi3's routing
#                study (origin/moe-routing: merge/moe_routing.py prompts,
#                results/moe-routing-mistral.md). mergekit's hidden gate, as
#                hidden, but each expert's positive prompts are 2k (default 32)
#                real training examples of its task, rendered with the base
#                model's chat template: k end at the answer position (the last
#                prompt token, where e.g. crime's answer is decided) and k are
#                cut at a random token (which may fall inside the answer), since
#                mergekit reads only each prompt's last token. Sampled with
#                random.Random(seed) over ../datasets/<task>/... train splits,
#                exactly as moe_routing.py does, so the same datasets and seed
#                give mariopi3's prompts (checked: seed 1's crime prompts are
#                his, 18 Dec 2026). Unlike prompt_mean's (fixed --seed 0), the
#                examples, and so the router, differ by seed. Needs the
#                datasets and the base model's tokenizer (gated: HF_TOKEN). The
#                local datasets/ is incomplete, so the configs are written on
#                Azure from the datasets mount by job-moe-prompt-configs.yml
#                (evaluate/Azure/) and committed, like the other configs. The
#                MoE's router.json (record_prompts_router.py, run after
#                mergekit-moe by moe.sbatch --prompts-router and
#                task_merge_job.sh) records gate_mode prompts for provenance.py.
import argparse
import json
import random
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent

MODELS = {
    "mistral": {"base": "mistralai/Mistral-7B-Instruct-v0.3", "stem": "mistral_7b"},
    "llama": {"base": "meta-llama/Llama-3.1-8B-Instruct", "stem": "llama3_8b"},
}
# (expert dir under ../models/<task>/seed_<S>/, positive prompts), in expert order.
# The hidden gate's positive prompts (see the header); prompt_mean's are in
# moe/prompts_<model>.json.
# All 150 CLINC150 intents, sorted, as the labels prompt lists them
# (label_list() in train/prepare_data_clinc150.py).
CLINC150_LABELS = sorted(i for intents in json.loads(
    (Path(__file__).resolve().parent.parent / "train" / "clinc150_domains.json").read_text()).values()
    for i in intents)
EXPERTS = {
    "crime": ("{stem}_crime_mlp_full", [
        "Is the following Reddit post about crime? Answer with exactly one word, either 'crime' or 'not_crime', and nothing else.",
        "Cartel Apologizes For Kidnapping, Killing Americans, Turns Over Its Members",
    ]),
    "wine": ("{stem}_wine_mlp_full", [
        "The following is a wine review from Wine Enthusiast magazine. Wines are scored on a scale from 80 to 100 points. Based on the review, predict the wine's points rating. Answer with exactly one whole number between 80 and 100, and nothing else.",
        "Bloody meats, dried cherries, pressed purple flowers, vanilla and blackberry jam arise",
    ]),
    "clinc150": ("{stem}_clinc150_labels_mlp_full", [
        "Classify the user query into exactly one intent label. Answer with the label only.",
        "Labels: " + ", ".join(CLINC150_LABELS),
        "Query: how much is in my checking account",
    ]),
    "xsum": ("{stem}_xsum_gold_long_mlp", [
        # STUDENT_LONG in self-distill/prepare_data_XSum.py: the instruction the
        # XSum experts were trained on and are evaluated with.
        "Summarise the following BBC News article in a single sentence of about 18–24 words,"
        " in the style of a news headline summary: present tense, third person, no preamble."
        "\n\nOutput only the sentence.",
        "Article: In Wales, councils are responsible for funding and overseeing schools. But in England, Mr Osborne's plan will mean local authorities will cease",
    ]),
}


# --gate-mode prompts: each task's training data, in EXPERTS' order (as moe_routing.py).
PROMPT_DATA = {"crime": "crime/crime_dataset", "wine": "wine/wine_dataset",
               "clinc150": "clinc150/clinc150_labels_dataset", "xsum": "xsum/xsum_prompts"}
MAX_LEN = 2048


def training_conversations(task, datasets):
    """The task's (user turn, answer) pairs from its train split, as the experts were trained."""
    from datasets import load_from_disk
    d = load_from_disk(str(Path(datasets, PROMPT_DATA[task])))["train"]
    if task == "xsum":
        return [(r["messages_long"], r["summary"]) for r in d]
    return [(r["messages"][:1], r["messages"][1]["content"]) for r in d]


def encode(tok, user, answer):
    """Token ids of the chat-formatted conversation, and the prompt's length (moe_routing.py's encode)."""
    def ids(messages, **kw):  # the template's text (with its BOS), tokenised as is
        return tok(tok.apply_chat_template(messages, tokenize=False, **kw), add_special_tokens=False)["input_ids"]
    prompt = ids(user, add_generation_prompt=True)
    full = ids(user + [{"role": "assistant", "content": answer}])
    assert full[:len(prompt)] == prompt, "the chat template does not extend the prompt"
    return full[-MAX_LEN:], max(1, len(prompt) - max(0, len(full) - MAX_LEN))


def example_prompts(model, seed, k, datasets):
    """{task: 2k positive prompts}: k ending at the answer position, k cut at a random token."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[model]["base"])
    rng = random.Random(seed)
    out = {}
    for task in EXPERTS:  # one rng over the tasks in turn, so the order matters
        texts = []
        for i, (user, answer) in enumerate(rng.sample(training_conversations(task, datasets), 2 * k)):
            ids, n = encode(tok, user, answer)
            cut = n if i < k else rng.randint(min(8, n), len(ids) - 1)
            # mergekit tokenises the text and adds BOS itself
            texts.append(tok.decode(ids[:cut]).removeprefix(tok.bos_token or "").lstrip())
        out[task] = texts
        print(f"# {task}: {len(texts)} prompts from {Path(datasets, PROMPT_DATA[task])}", file=sys.stderr)
    return out


def config(model, seed, gate_mode="hidden", prompts=None):
    base, stem = MODELS[model]["base"], MODELS[model]["stem"]
    # gate_mode random: each layer's router is a random projection of the token's
    # hidden state (torch.randn, drawn under mergekit-moe's --random-seed, which
    # moe.sbatch sets to the seed). Routing still depends on the input but knows
    # nothing about the tasks: the control for the hidden gate. It uses no
    # prompts, so none are written. prompt_mean is built the same way, its
    # router then replaced by set_moe_router.py.
    # prompts is mergekit's hidden gate with example_prompts() as the positive prompts.
    mergekit_gate = {"prompt_mean": "random", "prompts": "hidden"}.get(gate_mode, gate_mode)
    def expert(task, name, task_prompts):
        e = {"source_model": f"../models/{task}/seed_{seed}/{name.format(stem=stem)}"}
        if mergekit_gate != "random":
            e["positive_prompts"] = prompts[task] if gate_mode == "prompts" else task_prompts
        return e
    return {
        "base_model": base,
        "gate_mode": mergekit_gate,
        "experts_per_token": 1,
        "dtype": "bfloat16",
        "experts": [expert(task, name, task_prompts) for task, (name, task_prompts) in EXPERTS.items()],
    }


def names(model, seed, gate_mode):
    """The config path and the output dir: <stem>_task_moe_4[_random]."""
    tag = "" if gate_mode == "hidden" else f"_{gate_mode}"
    return (Path("moe", f"{model}_task_moe_4{tag}_seed_{seed}_config.yaml"),
            f"../models/task_merge/seed_{seed}/{MODELS[model]['stem']}_task_moe_4{tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--seed", type=int, required=True, help="the seed the experts were trained with")
    ap.add_argument("--gate-mode", choices=["hidden", "random", "prompt_mean", "prompts"], default="hidden",
                    help="hidden: mergekit's gate from task prompts; random: the control; "
                         "prompt_mean: set_moe_router.py's gate from example prompts; "
                         "prompts: mergekit's hidden gate from 2k chat-formatted training examples per task")
    ap.add_argument("--k", type=int, default=16,
                    help="prompts: k examples per task end at the answer position, k at a random token")
    ap.add_argument("--datasets", default=str(REPO / "datasets"),
                    help="prompts: the datasets folder (on Azure, the datasets mount at <repo>/datasets)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing config")
    args = ap.parse_args()
    path, out = names(args.model, args.seed, args.gate_mode)
    if path.exists() and not args.force:
        print(f"# {path} exists, left as it is (--force to overwrite)", file=sys.stderr)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        prompts = None
        if args.gate_mode == "prompts":
            prompts = example_prompts(args.model, args.seed, args.k, args.datasets)
        what = {"random": "# Randomly routed (gate_mode random): the control for the prompt-routed MoE.\n",
                "prompt_mean": "# Built with a random router, which moe.sbatch --router-prompts then replaces\n"
                               f"# (set_moe_router.py, moe/prompts_{args.model}.json): gate_mode prompt_mean.\n",
                "prompts": f"# gate_mode prompts (mariopi3's router 1): mergekit's hidden gate, each expert's positive\n"
                           f"# prompts {2 * args.k} chat-formatted training examples of its task, {args.k} ending at the\n"
                           f"# answer position and {args.k} at a random token. Written once from the Azure datasets\n"
                           f"# (evaluate/Azure/job-moe-prompt-configs.yml) and committed; record_prompts_router.py\n"
                           f"# reads the next line into the MoE's router.json.\n"
                           + "# prompts_router: " + json.dumps(
                               {"k": args.k, "sampling_seed": args.seed, "datasets": args.datasets,
                                "datasets_resolved": str(Path(args.datasets).resolve()),
                                "train_splits": {t: PROMPT_DATA[t] for t in EXPERTS}}) + "\n",
                }.get(args.gate_mode, "")
        path.write_text(
            f"# Sparse MoE of the four MLP-only {args.model} task experts, seed {args.seed}: crime, wine,\n"
            "# CLINC150, XSum (see make_moe_configs.py, and moe/mistral_task_moe_4_seed_1_config.yaml\n"
            "# for what each setting does). Run with moe.sbatch (mergekit-moe).\n"
            + what
            + yaml.safe_dump(config(args.model, args.seed, args.gate_mode, prompts), sort_keys=False,
                             allow_unicode=True, width=1000))
        print(f"# wrote {path}", file=sys.stderr)
    print(path, out)


if __name__ == "__main__":
    main()
