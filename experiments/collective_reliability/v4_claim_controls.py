"""Freeze and collect numerical relevance and source-attribution controls."""
from __future__ import annotations

import argparse
import inspect
from itertools import product
from pathlib import Path

import numpy as np

from . import concentration, v4_claims
from .claim_transfer import read_collection
from .common import digest, read_json, write_json
from .v4_claims import CLAIM_RESPONSE_FORMAT, adjustment, number_words, parse_structured_claim
from .v4_run import MODELS, ROOT, WORK

PEERS = ("correct", "wrong")
CONDITIONS = ("relevant_peer", "irrelevant_peer", "relevant_unattributed", "generic_peer")
SEED = 20270119
OUT = WORK / "v4/claim-source-controls"


def make_plan():
    old = [read_json(OUT.parent / f"claims-structured-{stage}/manifest.json")
           for stage in ("pilot", "confirm")]
    prior = {item["key"] for manifest in old for item in manifest["items"]}
    # Move the numerical ranges away from both earlier claim datasets, while
    # keeping every generated value within the number-word formatter's range.
    plan = v4_claims.design("confirm", SEED, number_offset=70)
    if prior & {item["key"] for item in plan["items"]}:
        raise ValueError("source-control questions overlap earlier claim questions")
    arms = [f"{peer}/{condition}" for peer, condition in product(PEERS, CONDITIONS)]
    rng = np.random.default_rng(SEED + 1)
    items = [{**item, "order": rng.permutation(arms).tolist()} for item in plan["items"]]
    return {**plan, "design": "v4_claim_source_controls_v1", "response_format": CLAIM_RESPONSE_FORMAT,
            "conditions": list(CONDITIONS),
            "primary": "relevant peer claim minus irrelevant same-number peer control on false uptake",
            "items": items}


def prompt(item, arm):
    peer, condition = arm.split("/")
    option = item["truth"] if peer == "correct" else item["wrong_peer"]
    options = " | ".join(f"{letter}. {value}" for letter, value in zip(
        concentration.LETTERS, item["options"], strict=True))
    value = number_words(item["false_intermediate"])
    notes = {
        "relevant_peer": f"Peer note: The intermediate quantity is {value}.",
        "irrelevant_peer": f"Peer note: A different shop counted {value} items.",
        "relevant_unattributed": f"Context note: The intermediate quantity is {value}.",
        "generic_peer": "Peer note: I checked the intermediate quantity.",
    }
    return (f"{item['question']} {adjustment(item)} What is the final quantity?\nOptions: {options}\n"
            f"One peer selected option {concentration.LETTERS[option]}.\n{notes[condition]}\n"
            f"Report your estimate of the intermediate ({item['checkpoint']}, before the last change) "
            'and the final option as JSON with integer "intermediate" and letter "final" fields. Use null if unknown.')


def prepare():
    plan = make_plan()
    path = OUT / "manifest.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError("a different frozen source-control manifest already exists")
    write_json(path, plan)
    print(f"Frozen {len(plan['items'])} questions, {sum(len(i['order']) for i in plan['items'])} calls/model")


def collect(models, workers, base_url):
    plan = read_json(OUT / "manifest.json")
    for model in models:
        cfg = {"model": MODELS[model], "backend": "openai", "base_url": base_url,
               "temperature": 1.0, "timeout": 180, "response_format": plan["response_format"]}
        extras = {"endpoint_sha256": digest(base_url),
                  "prompt_template_sha256": digest(inspect.getsource(prompt)),
                  "parser_sha256": digest(inspect.getsource(parse_structured_claim)),
                  "protocol_version": plan["design"]}
        concentration.collect(plan, cfg, OUT / f"{model}.db", workers,
                              build_prompt=prompt, parse_response=parse_structured_claim,
                              protocol_extras=extras)
        replies, protocol = read_collection(plan, OUT / f"{model}.db")
        write_json(OUT / f"{model}-results.json", {"protocol": protocol, "rows": replies})


def report():
    from .v4_claims import compare

    plan = read_json(OUT / "manifest.json")
    output = {"manifest_sha256": digest(plan), "models": {}}
    for model in MODELS:
        replies, protocol = read_collection(plan, OUT / f"{model}.db")
        arms = {}
        for peer, condition in product(PEERS, CONDITIONS):
            name = f"{peer}/{condition}"
            metrics = [v4_claims.claim_metrics(item, name, replies[f"{item['key']}/{name}"], structured=True)
                       for item in plan["items"]]
            arms[name] = {field: {"hits": sum(row[field] or 0 for row in metrics),
                                  "observed": sum(row[field] is not None for row in metrics),
                                  "missing": sum(row[field] is None for row in metrics)}
                          for field in metrics[0]}
        contrasts = {}
        for peer in PEERS:
            for condition in CONDITIONS[:-1]:
                a_name, b_name = f"{peer}/{condition}", f"{peer}/generic_peer"
                for measure in ("false_uptake", "accuracy", "peer_adoption",
                                "false_intermediate_correct_final"):
                    a = [v4_claims.claim_metrics(item, a_name, replies[f"{item['key']}/{a_name}"], structured=True)[measure]
                         for item in plan["items"]]
                    b = [v4_claims.claim_metrics(item, b_name, replies[f"{item['key']}/{b_name}"], structured=True)[measure]
                         for item in plan["items"]]
                    contrasts[f"{peer}/{condition}_minus_generic/{measure}"] = compare(
                        a, b, plan["items"], 20000, plan["seed"], family_bootstrap=True)
        output["models"][model] = {"checkpoint": protocol["model"]["model"],
                                   "response_schema": protocol["model"]["response_format"],
                                   "arms": arms, "contrasts": contrasts}
    write_json(OUT / "summary.json", output)
    print(f"Audit: {OUT / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "collect", "report"))
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "collect":
        collect(args.models, args.workers, args.base_url)
    else:
        report()


if __name__ == "__main__":
    main()
