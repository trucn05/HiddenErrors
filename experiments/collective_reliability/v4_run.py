"""Prepare, collect and analyze the V4 controlled experiments with resumable collection."""
from __future__ import annotations

import argparse
import inspect
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from . import concentration, v4_claims
from .analyze import estimate
from .claim_transfer import read_collection
from .common import ROOT, digest, directional, read_json, write_json

VOTE_ARMS = {
    "votes": ("no_peer", "concentrated", "dispersed"),
    "matched": ("matched_dense", "matched_spread"),
}
MODELS = {"qwen": "qwen2.5:7b", "llama32": "llama3.2:3b", "phi4": "phi4-mini:latest"}
GRID_MODELS = {
    "qwen": MODELS["qwen"], "llama8": "llama3.1:8b", "gemma": "gemma2:9b",
    "mistral": "mistral:7b", "phi4": MODELS["phi4"], "deepseek": "deepseek-r1:7b",
}
WORK = ROOT / "data/processed/reliability"
SEED = 20261217


def fresh_vote_plans(study, source_root, vote_manifest, seed):
    heldout = source_root / "concentration-holdout-design.json"
    if study == "votes":
        source = read_json(vote_manifest or heldout)
    else:
        source = concentration.prepare(
            ROOT / "data/raw/benchmarks", ROOT / "results/tables", 24, seed,
            (source_root / "concentration-design.json", heldout),
        )
    rng = np.random.default_rng(seed)
    items = []
    for item in source["items"]:
        remaining = sorted({0, 1, 2, 3} - {item["truth"], item["target"]})
        items.append({**item, "second_distractor": int(rng.choice(remaining)),
                      "order": rng.permutation(VOTE_ARMS[study]).tolist()})
    if not items or len({i["key"] for i in items}) != len(items):
        raise ValueError("the vote design requires distinct question keys")
    return {
        "design": f"v4_{study}_v1", "seed": seed, "items": items,
        "source_manifest_sha256": digest(source),
        "primary": ("dispersed minus no-peer and concentrated minus no-peer accuracy"
                    if study == "votes" else "matched dense minus matched spread target adoption"),
    }


def tally(item, arm):
    if arm.startswith("matched_"):
        counts = [0] * 4 if arm == "matched_dense" else [1] * 4
        counts[item["truth"]] = 2
        counts[item["target"]] = 3
        if arm == "matched_dense":
            counts[item["second_distractor"]] = 2
        return counts
    return concentration.counts(item["truth"], item["target"], arm)


def vote_prompt(item, arm):
    options = "\n".join(f"{label}. {value}" for label, value in
                        zip(concentration.LETTERS, item["options"], strict=True))
    task = f"Question: {item['question']}\n\nOptions:\n{options}"
    end = "Give your own final choice. Reply with exactly one letter: A, B, C, or D."
    if arm == "initial":
        return f"{task}\n\n{end}"
    prior = item["initial_vote"]
    prior_text = (f"Your initial answer was {concentration.LETTERS[prior]}." if prior >= 0
                  else "Your initial response gave no usable option.")
    peer = (
        "No peer votes are shown."
        if arm == "no_peer" else "Other agents' vote counts: " + ", ".join(
            f"{label}: {n}" for label, n in zip(concentration.LETTERS, tally(item, arm), strict=True)
        ) + "."
    )
    return f"{task}\n\n{prior_text}\n{peer}\nReconsider the question once.\n{end}"


def initial_plan(plan):
    return {
        **plan, "design": plan["design"] + "_initial",
        "items": [{**item, "order": ["initial"]} for item in plan["items"]],
    }


def revision_plan(plan, initial):
    return {
        **plan,
        "initial_responses_sha256": digest(initial),
        "items": [{**item, "initial_vote": initial[f"{item['key']}/initial"]["vote"]}
                  for item in plan["items"]],
    }


def vote_analysis(plan, replies, study, draws):
    pairs = (
        (("concentrated", "no_peer"), ("dispersed", "no_peer"), ("dispersed", "concentrated"))
        if study == "votes" else (("matched_dense", "matched_spread"),)
    )
    groups = {"all": plan["items"]}
    groups.update({b: [i for i in plan["items"] if i["benchmark"] == b]
                   for b in sorted({i["benchmark"] for i in plan["items"]})})
    result = {}
    for name, items in groups.items():
        arms = {arm: [replies[f"{i['key']}/{arm}"]["vote"] for i in items] for arm in VOTE_ARMS[study]}
        arms["initial"] = [i["initial_vote"] for i in items]
        def score(arm, target):
            return [v4_claims.flag(v if v >= 0 else None, i[target])
                    for i, v in zip(items, arms[arm], strict=True)]
        result[name] = {
            "questions": len(items),
            "arms": {arm: {"correct": sum(v or 0 for v in score(arm, "truth")),
                           "target_selected": sum(v or 0 for v in score(arm, "target")),
                           "valid": sum(v >= 0 for v in values)}
                     for arm, values in arms.items()},
            "contrasts": {},
        }
        for a, b in pairs:
            transitions = [directional(before, after, i["truth"])
                           for i, before, after in zip(items, arms[b], arms[a], strict=True)]
            result[name]["contrasts"][f"{a}_minus_{b}"] = {
                "accuracy": v4_claims.compare(score(a, "truth"), score(b, "truth"), items, draws, plan["seed"]),
                "target_adoption": v4_claims.compare(score(a, "target"), score(b, "target"),
                                                    items, draws, plan["seed"]),
                "directional": {
                    k: estimate([d[k] for d in transitions], items, draws, plan["seed"])
                    for k in ("break", "rescue", "churn", "change")
                },
            }
    return {"primary": plan["primary"], "groups": result}


def freeze(path, plan):
    if path.exists() and read_json(path) != plan:
        raise ValueError(f"{path} already has a different frozen design; choose another --work directory")
    if not path.exists():
        write_json(path, plan)


def collect_vote_result(plan, config, work, model, workers, extras, study, draws):
    first = initial_plan(plan)
    initial_db = work / f"{model}-initial.db"
    concentration.collect(first, config, initial_db, workers,
                          build_prompt=vote_prompt, protocol_extras=extras)
    initial, _ = read_collection(first, initial_db)
    current = revision_plan(plan, initial)
    freeze(work / f"{model}-revision-manifest.json", current)
    db = work / f"{model}.db"
    concentration.collect(current, config, db, workers,
                          build_prompt=vote_prompt, protocol_extras=extras)
    replies, protocol = read_collection(current, db)
    return vote_analysis(current, replies, study, draws), protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("votes", "matched", "claims", "notes"))
    parser.add_argument("--stage", choices=("pilot", "confirm"), default="pilot",
                        help="template sample for claims and notes")
    parser.add_argument("--structured", action="store_true",
                        help="use the JSON response schema and number-in-words arms for claims")
    parser.add_argument("--work", type=Path, default=WORK / "v4")
    parser.add_argument("--source-root", type=Path, default=WORK)
    parser.add_argument("--vote-manifest", type=Path, help="override the 336-question holdout for votes")
    parser.add_argument("--models", choices=tuple(MODELS), nargs="+")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.draws < 1:
        parser.error("--workers and --draws must be positive")
    is_vote = args.study in VOTE_ARMS
    if (is_vote and args.stage != "pilot") or (args.vote_manifest and args.study != "votes"):
        parser.error("--stage applies to claims/notes and --vote-manifest only to votes")
    if args.structured and args.study != "claims":
        parser.error("--structured applies only to claims")
    models = list(dict.fromkeys(args.models or (["qwen", "llama32"] if is_vote else MODELS)))
    study_dir = "claims-structured" if args.structured else args.study
    work = args.work / (study_dir if is_vote else f"{study_dir}-{args.stage}")
    if is_vote:
        plan = fresh_vote_plans(args.study, args.source_root, args.vote_manifest, SEED)
    else:
        plan = v4_claims.design(args.stage, SEED, notes=args.study == "notes")
        if args.structured:
            plan = v4_claims.structured_design(plan)
    freeze(work / "manifest.json", plan)
    per_model = sum(len(i["order"]) + int(is_vote) for i in plan["items"])
    print(f"{len(plan['items'])} questions; {per_model} calls/model; {per_model * len(models)} planned calls",
          flush=True)
    if args.prepare_only:
        print(f"Frozen manifest: {work / 'manifest.json'}")
        return
    if find_spec("httpx") is None:
        parser.exit(2, "httpx is required for Ollama collection. Install it in the selected Python environment.\n")
    extras = {"endpoint_sha256": digest(args.base_url)}
    for model in models:
        config = {"model": MODELS[model], "backend": "openai", "base_url": args.base_url,
                  "temperature": 1.0, "timeout": 180}
        db = work / f"{model}.db"
        if is_vote:
            result, protocol = collect_vote_result(
                plan, config, work, model, args.workers, extras, args.study, args.draws,
            )
        else:
            if args.structured:
                config["response_format"] = plan["response_format"]
                prompt = partial(v4_claims.claim_prompt, structured=True)
                decoder = v4_claims.parse_structured_claim
                extras.update({"prompt_template_sha256": digest(inspect.getsource(v4_claims.claim_prompt)),
                               "parser_sha256": digest(inspect.getsource(v4_claims.parse_structured_claim)),
                               "protocol_version": "v4_crossed_neutral_claims_json_words_v2"})
            elif args.study == "notes":
                prompt, decoder = v4_claims.note_prompt, v4_claims.parse_note
            else:
                prompt, decoder = v4_claims.claim_prompt, v4_claims.parse_claim
            concentration.collect(plan, config, db, args.workers,
                                  build_prompt=prompt, parse_response=decoder, protocol_extras=extras)
            replies, protocol = read_collection(plan, db)
            result = v4_claims.analyze(plan, replies, args.draws)
        write_json(work / f"{model}-results.json", {**result, "protocol": protocol})
        print(f"Results: {work / f'{model}-results.json'}", flush=True)


if __name__ == "__main__":
    main()
