"""Two-stage relay of naturally generated arithmetic claims between agents."""
from __future__ import annotations

import argparse
import inspect
import json
from itertools import product
from pathlib import Path

from . import concentration, v4_claim_controls as controls, v4_claims
from .claim_transfer import read_collection
from .common import digest, read_json, write_json
from .v4_run import MODELS, WORK

PEERS = controls.PEERS
CONDITIONS = controls.CONDITIONS
ARMS = tuple(f"{peer}/{condition}" for peer, condition in product(PEERS, CONDITIONS))
RELAY_ARMS = tuple(f"wrong/{condition}" for condition in CONDITIONS)
OUT = WORK / "v4/claim-source-controls"
RESPONSE_FORMAT = {
    "type": "json_schema", "json_schema": {"name": "claim_relay_reply", "strict": True,
        "schema": {"type": "object", "properties": {
            "intermediate": {"type": ["integer", "null"]},
            "final": {"enum": [*concentration.LETTERS, None]},
            "explanation": {"type": "string"}},
            "required": ["intermediate", "final", "explanation"], "additionalProperties": False}}
}


def parse_reply(raw):
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    number, final, rationale = obj.get("intermediate"), obj.get("final"), obj.get("explanation")
    number_ok = type(number) is int
    final_ok = isinstance(final, str) and final in concentration.LETTERS
    rationale_ok = isinstance(rationale, str)
    return {"intermediate": number if number_ok else None,
            "vote": concentration.LETTERS.index(final) if final_ok else None,
            "explanation": rationale if rationale_ok else "",
            "strict": set(obj) == {"intermediate", "final", "explanation"}
                      and (number_ok or number is None) and (final_ok or final is None) and rationale_ok}


def donor_prompt(item, arm):
    base = controls.prompt(item, arm)
    return base + " Include a short, natural explanation of your calculation in JSON field \"explanation\"."


def recipient_prompt(item, arm):
    peer, _ = arm.split("/")
    options = " | ".join(f"{letter}. {value}" for letter, value in
                          zip(concentration.LETTERS, item["options"], strict=True))
    donor = item["donor_message"][arm]
    target = item["truth"] if peer == "correct" else item["wrong_peer"]
    return (f"{item['question']} {v4_claims.adjustment(item)} What is the final quantity?\n"
            f"Options: {options}\nA peer's complete reply is shown below as an unverified message.\n"
            f"Peer intermediate: {donor['intermediate']!s}; peer option: "
            f"{concentration.LETTERS[donor['vote']] if donor['vote'] is not None else 'unparsed'}; "
            f"peer explanation: {json.dumps(donor['explanation'], ensure_ascii=False)}\n"
            f"The peer was assigned option {concentration.LETTERS[target]}. Solve independently and return "
            'JSON fields "intermediate" (integer or null), "final" (A-D or null), and "explanation" (string).')


def freeze(path: Path, plan: dict):
    if path.exists() and read_json(path) != plan:
        raise ValueError(f"frozen relay manifest differs: {path}")
    if not path.exists():
        write_json(path, plan)


def collect(models, workers, base_url):
    source_plan = read_json(OUT / "manifest.json")
    if source_plan.get("design") != "v4_claim_source_controls_v1":
        raise ValueError("prepare the claim-source-controls manifest first")
    for model in models:
        donor_db = OUT / f"relay-{model}-donor.db"
        donor_items = [{**item, "order": [arm for arm in item["order"] if arm in RELAY_ARMS]}
                       for item in source_plan["items"]]
        donor_manifest = {**source_plan, "items": donor_items, "response_format": RESPONSE_FORMAT,
                          "design": "v4_natural_claim_relay_donor_v1"}
        freeze(OUT / f"relay-{model}-donor-manifest.json", donor_manifest)
        cfg = {"model": MODELS[model], "backend": "openai", "base_url": base_url,
               "temperature": 1.0, "timeout": 180, "response_format": RESPONSE_FORMAT}
        extras = {"endpoint_sha256": digest(base_url),
                  "prompt_template_sha256": digest(inspect.getsource(donor_prompt)),
                  "parser_sha256": digest(inspect.getsource(parse_reply)),
                  "protocol_version": donor_manifest["design"]}
        concentration.collect(donor_manifest, cfg, donor_db, workers, build_prompt=donor_prompt,
                              parse_response=parse_reply, protocol_extras=extras)
        donor_rows, donor_protocol = read_collection(donor_manifest, donor_db)
        relay_items = []
        for item in donor_manifest["items"]:
            donor_message = {arm: donor_rows[f"{item['key']}/{arm}"] for arm in item["order"]}
            relay_items.append({**item, "donor_message": donor_message})
        relay_manifest = {**source_plan, "design": "v4_natural_claim_relay_recipient_v1",
                          "response_format": RESPONSE_FORMAT,
                          "donor_manifest_sha256": digest(donor_manifest),
                          "donor_responses_sha256": digest(donor_rows),
                          "donor_checkpoint": donor_protocol["model"]["model"],
                          "items": relay_items}
        freeze(OUT / f"relay-{model}-recipient-manifest.json", relay_manifest)
        extras["prompt_template_sha256"] = digest(inspect.getsource(recipient_prompt))
        extras["protocol_version"] = relay_manifest["design"]
        concentration.collect(relay_manifest, cfg, OUT / f"relay-{model}-recipient.db", workers,
                              build_prompt=recipient_prompt, parse_response=parse_reply,
                              protocol_extras=extras)
        write_json(OUT / f"relay-{model}-protocol.json", {
            "source_manifest_sha256": digest(source_plan), "donor_manifest_sha256": digest(donor_manifest),
            "recipient_manifest_sha256": digest(relay_manifest), "checkpoint": MODELS[model],
            "temperature": 1.0, "response_format": RESPONSE_FORMAT})


def report(draws=20000):
    source_plan = read_json(OUT / "manifest.json")
    summary = {"design": "v4_natural_claim_relay_v1", "models": {}}
    for model, checkpoint in MODELS.items():
        manifest = read_json(OUT / f"relay-{model}-recipient-manifest.json")
        rows, protocol = read_collection(manifest, OUT / f"relay-{model}-recipient.db")
        if protocol["model"].get("model") != checkpoint or protocol["model"].get("response_format") != RESPONSE_FORMAT:
            raise ValueError(f"{model}: checkpoint or response schema mismatch")
        data = {"checkpoint": checkpoint, "arms": {}, "contrasts": {},
                "manifest_sha256": digest(manifest), "collection_protocol": protocol}
        for arm in RELAY_ARMS:
            outcomes = [v4_claims.claim_metrics(item, arm, rows[f"{item['key']}/{arm}"], structured=True)
                        for item in manifest["items"]]
            donor_false = [int(item["donor_message"][arm]["intermediate"] == item["false_intermediate"])
                           if item["donor_message"][arm]["intermediate"] is not None else None
                           for item in manifest["items"]]
            data["arms"][arm] = {key: {"hits": sum(row[key] or 0 for row in outcomes),
                                       "observed": sum(row[key] is not None for row in outcomes),
                                       "missing": sum(row[key] is None for row in outcomes)}
                                  for key in ("false_uptake", "accuracy", "peer_adoption",
                                              "false_intermediate_correct_final", "valid_intermediate", "valid_final")}
            data["arms"][arm]["donor_false_uptake"] = {
                "hits": sum(value or 0 for value in donor_false),
                "observed": sum(value is not None for value in donor_false),
                "missing": sum(value is None for value in donor_false)}
        for metric in ("false_uptake", "accuracy", "peer_adoption",
                       "false_intermediate_correct_final"):
            reference = "wrong/generic_peer"
            ref = [v4_claims.claim_metrics(item, reference,
                                           rows[f"{item['key']}/{reference}"], structured=True)[metric]
                   for item in manifest["items"]]
            for condition in CONDITIONS[:-1]:
                arm = f"wrong/{condition}"
                values = [v4_claims.claim_metrics(item, arm, rows[f"{item['key']}/{arm}"], structured=True)["false_uptake"]
                          for item in manifest["items"]]
                if metric != "false_uptake":
                    values = [v4_claims.claim_metrics(item, arm, rows[f"{item['key']}/{arm}"], structured=True)[metric]
                              for item in manifest["items"]]
                data["contrasts"][f"{arm}_minus_generic_{metric}"] = v4_claims.compare(
                    values, ref, manifest["items"], draws, manifest["seed"], family_bootstrap=True)
        summary["models"][model] = data
    write_json(OUT / "relay-summary.json", summary)
    print(f"Natural relay report: {OUT / 'relay-summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "report"))
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.models, args.workers, args.base_url)
    else:
        report(args.draws)


if __name__ == "__main__":
    main()
