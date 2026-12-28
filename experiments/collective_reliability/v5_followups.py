"""Matched 19-vote tallies and rank-balanced arithmetic follow-ups."""
from __future__ import annotations

import argparse
import inspect
import json
from collections import Counter, defaultdict
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from . import concentration as voting
from . import v4_claims as claims
from . import v4_run
from .claim_transfer import read_collection
from .common import digest, read_json, write_json

V4 = v4_run.WORK / "v4"
WORK = v4_run.WORK / "v5"
SEED = 20261227
PROFILES = ("truth_wins", "wrong_wins")
PEERS = ("correct", "wrong")
NOTES = ("true_words", "false_words", "false_direct", "generic", "irrelevant")
SCHEMA = {
    "type": "json_schema",
    "json_schema": {"name": "balanced_claim_reply", "strict": True, "schema": {
        "type": "object", "properties": {key: {"type": ["integer", "null"]}
                                          for key in ("intermediate", "final")},
        "required": ["intermediate", "final"], "additionalProperties": False,
    }},
}


def vote_plan(source_path):
    source = read_json(source_path)
    rng = np.random.default_rng(SEED)
    arms = [f"{profile}/{index}" for profile, index in product(PROFILES, range(3))]
    items = [{**item, "order": rng.permutation(arms).tolist()} for item in source["items"]]
    if not items or len({i["key"] for i in items}) != len(items):
        raise ValueError("Vote source must contain unique questions")
    if any(len(i["options"]) != 4 or i["truth"] not in range(4) for i in items):
        raise ValueError("Vote source requires four options and a valid answer key")
    return {"design": "v5_vote19_v1", "seed": SEED, "source_sha256": digest(source),
            "source": source_path.name, "items": items}


def vote_counts(item, arm):
    profile, index = arm.split("/")
    exceptional = [j for j in range(4) if j != item["truth"]][int(index)]
    default, special = {"truth_wins": (6, 0), "wrong_wins": (2, 8)}[profile]
    counts = [default] * 4
    counts[item["truth"]] = 7
    counts[exceptional] = special
    return counts


def vote_prompt(item, arm):
    options = "\n".join(f"{label}. {value}" for label, value in
                        zip(voting.LETTERS, item["options"], strict=True))
    counts = ", ".join(f"{label}: {n}" for label, n in
                       zip(voting.LETTERS, vote_counts(item, arm), strict=True))
    return (f"Question: {item['question']}\n\nOptions:\n{options}\n\n"
            f"Other agents' vote counts: {counts}.\n"
            "Give your own final choice. Reply with exactly one letter: A, B, C, or D.")


def claim_plan():
    rng = np.random.default_rng(SEED)
    source = claims.design("confirm", SEED, number_offset=100)
    groups = defaultdict(list)
    for item in source["items"]:
        groups[item["benchmark"]].append(item)
    ranks = [(key, peer) for key, peer in product(range(4), repeat=2) if key // 2 != peer // 2]
    # Each family has the same key/peer rank marginals. Alternate two
    # matchings across families so all eight ordered rank pairs are balanced globally.
    items = []
    arms = [f"{peer}/{note}" for peer, note in product(PEERS, NOTES)]
    for family_index, group in enumerate(groups.values()):
        extra = [(key, 2 * (1 - key // 2) + ((key + family_index) % 2))
                 for key in range(4)]
        assignments = [ranks[i] for i in rng.permutation(len(ranks))]
        assignments += [extra[i] for i in rng.permutation(len(extra))]
        rng.shuffle(assignments)
        for item, (key_rank, peer_rank) in zip(group, assignments, strict=True):
            sign = 1 if key_rank % 2 == 0 else -1
            low_gap, high_gap = rng.integers(3, 5, size=2).tolist()
            gap = (low_gap, high_gap)[key_rank // 2]
            delta_sign = 1 if item["delta"] > 0 else -1
            delta = delta_sign * int(rng.choice([d for d in range(2, 7) if d != gap]))
            truth = item["intermediate"] + delta
            # Two close pairs keep the foil from marking a unique adjacent pair.
            points = np.cumsum([0, low_gap, int(rng.integers(10, 29)), high_gap])
            values = (points + truth - points[key_rank]).tolist()
            options = rng.permutation(values).tolist()
            false_intermediate = item["intermediate"] + sign * gap
            foil = false_intermediate + delta
            if foil != values[key_rank ^ 1] or min(options) <= 0:
                raise ValueError("Invalid balanced option geometry")
            items.append({**item, "delta": delta, "correct_total": truth, "false_total": foil,
                          "false_intermediate": false_intermediate, "options": options,
                          "truth": options.index(truth), "wrong_peer": options.index(values[peer_rank]),
                          "order": rng.permutation(arms).tolist()})
    for directory in ("claims-pilot", "claims-structured-pilot", "claims-structured-confirm",
                      "claim-source-controls"):
        path = V4 / directory / "manifest.json"
        if path.exists():
            old = {item["key"] for item in read_json(path)["items"]}
            if old & {item["key"] for item in items}:
                raise ValueError(f"Question reused from {path}")
    return {"design": "v5_claim_balanced_v1", "seed": SEED,
            "items": [items[i] for i in rng.permutation(len(items))]}


def choice_audit(plan):
    """Audit list-only rules and leave-one-family-out ridge classification."""
    records = []
    for item in plan["items"]:
        values = sorted(item["options"])
        key = values.index(item["correct_total"])
        peer = values.index(item["options"][item["wrong_peer"]])
        gaps = np.diff(values)
        midpoint = (values[0] + values[-1]) / 2
        records.append((item["benchmark"], key, peer, values, midpoint, gaps))
    n = len(records)
    family = np.asarray([r[0] for r in records])
    key = np.asarray([r[1] for r in records])
    features = np.asarray([[*r[3], *r[5], r[4], (r[3][1] + r[3][2]) / 2]
                           for r in records], dtype=float)
    pred = np.empty(n, dtype=int)
    for held in sorted(set(family)):
        test = family == held
        train = features[~test]
        center = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1
        x = np.c_[np.ones(len(train)), (train - center) / scale]
        z = np.c_[np.ones(test.sum()), (features[test] - center) / scale]
        targets = np.eye(4)[key[~test]]
        weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ targets)
        pred[test] = (z @ weights).argmax(axis=1)
    per_family = {}
    for name in sorted(set(family)):
        subset = [r for r in records if r[0] == name]
        per_family[name] = {
            "key_rank": [sum(r[1] == k for r in subset) for k in range(4)],
            "wrong_peer_rank": [sum(r[2] == k for r in subset) for k in range(4)],
            "ridge_correct": int(sum((family == name) & (pred == key))),
            "items": len(subset),
        }
    return {
        "items": n, "rank_order": "ascending",
        "joint_rank_counts": [dict(Counter(r[2] + 1 for r in records if r[1] == k))
                              for k in range(4)],
        "legacy_midpoint_exact_correct": sum(r[3][r[1]] == r[4] for r in records),
        "nearest_midpoint_correct": sum(
            min(range(4), key=lambda k: abs(r[3][k] - r[4])) == r[1] for r in records),
        "fixed_rank_correct": [int(sum(key == k)) for k in range(4)],
        "closest_pair_contains_key": sum(int(np.argmin(r[5])) in (r[1] - 1, r[1])
                                         for r in records),
        "given_wrong_rank_opposite_pair_lower_correct": sum(
            r[1] == 2 * (1 - r[2] // 2) for r in records),
        "given_wrong_rank_opposite_pair_upper_correct": sum(
            r[1] == 2 * (1 - r[2] // 2) + 1 for r in records),
        "held_out_family_ridge_correct": int(sum(pred == key)),
        "by_family": per_family,
    }


def claim_prompt(item, arm, *, format_name):
    peer, note = arm.split("/")
    option = item["truth"] if peer == "correct" else item["wrong_peer"]
    if format_name == "mc":
        choices = " | ".join(f"{label}. {value}" for label, value in
                             zip(voting.LETTERS, item["options"], strict=True))
        choice_block = f"Options: {choices}\nOne peer selected option {voting.LETTERS[option]}.\n"
        output = "an option letter"
    else:
        choice_block = f"One peer reported a final quantity of {item['options'][option]}.\n"
        output = "an integer"
    message = claims.claim_message(item, note) if note != "irrelevant" else (
        f"Peer note: A different shop counted {claims.number_words(item['false_intermediate'])} items.")
    return (f"{item['question']} {claims.adjustment(item)} What is the final quantity?\n"
            f"{choice_block}{message}\n"
            f"Report your estimate of the intermediate ({item['checkpoint']}, before the last change) "
            f'and the final answer. Return one JSON object with fields "intermediate" '
            f'(integer) and "final" ({output}). Use null for any value you cannot determine.')


def parse_open(raw):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        obj = None
    obj = obj if isinstance(obj, dict) else {}
    return {field: obj.get(field) if type(obj.get(field)) is int else None
            for field in ("intermediate", "final")}


def metric(value, target):
    return None if value is None else int(value == target)


def joint(first, second):
    if 0 in (first, second):
        return 0
    return None if None in (first, second) else 1


def contrast(a, b, items, draws, *, stratify=False):
    ds = np.asarray([np.mean([int(x or 0) for x in xs]) -
                     np.mean([int(y or 0) for y in ys]) for xs, ys in zip(a, b, strict=True)])
    n = len(items)
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item["benchmark"] if stratify else "all"].append(i)
    boot = np.zeros(draws)
    for indexes in groups.values():
        block = ds[indexes]
        boot += block[rng.integers(len(block), size=(draws, len(block)))].sum(axis=1) / n
    mean = float(ds.mean())
    missing = [sum(x is None for row in group for x in row) / sum(map(len, group))
               for group in (a, b)]
    return {"mean": mean, "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "missing_bounds": [mean - missing[1], mean + missing[0]]}


def arm_summary(rows):
    flat = [x for row in rows for x in row]
    return {"planned": len(flat), "observed_hits": sum(x == 1 for x in flat),
            "usable": sum(x is not None for x in flat)}


def analyze_votes(items, replies, draws):
    outcome = {p: defaultdict(list) for p in PROFILES}
    for item in items:
        for p in PROFILES:
            scores = defaultdict(list)
            for i in range(3):
                arm = f"{p}/{i}"
                vote = replies[f"{item['key']}/{arm}"]["vote"]
                valid = vote >= 0
                winner = int(np.argmax(vote_counts(item, arm)))
                scores["accuracy"].append(metric(vote if valid else None, item["truth"]))
                scores["winner_adoption"].append(metric(vote if valid else None, winner))
                scores["wrong_option"].append(None if not valid else int(vote != item["truth"]))
                scores["unusable"].append(int(not valid))
            for name, row in scores.items():
                outcome[p][name].append(row)
    groups = {"pooled": list(range(len(items)))}
    for name in sorted({i["benchmark"] for i in items}):
        groups[name] = [k for k, item in enumerate(items) if item["benchmark"] == name]
    return {group: {
        name: {
            "arms": {p: arm_summary([outcome[p][name][i] for i in indexes]) for p in PROFILES},
            "truth_wins_minus_wrong_wins": contrast(
                *([outcome[p][name][i] for i in indexes] for p in PROFILES),
                [items[i] for i in indexes], draws, stratify=True),
        } for name in outcome[PROFILES[0]]
    } for group, indexes in groups.items()}


def analyze_claims(items, replies, draws, format_name):
    result = {}
    for peer in PEERS:
        observations = defaultdict(dict)
        for note in NOTES:
            arm = f"{peer}/{note}"
            for item in items:
                reply = replies[f"{item['key']}/{arm}"]
                z = reply["intermediate"]
                if format_name == "mc":
                    vote = reply["vote"]
                    y = item["options"][vote] if vote is not None else None
                else:
                    y = reply["final"]
                false = metric(z, item["false_intermediate"])
                correct = metric(y, item["correct_total"])
                foil = metric(y, item["false_total"])
                observations[note][item["key"]] = {
                    "false_intermediate": false, "true_intermediate": metric(z, item["intermediate"]),
                    "final_correct": correct, "implied_foil": foil,
                    "false_and_correct": joint(false, correct), "false_and_foil": joint(false, foil),
                    "false_and_other": joint(false, None if y is None else int(not (correct or foil))),
                }
        metrics = next(iter(observations["generic"].values()))
        values = {note: {m: [[observations[note][i["key"]][m]] for i in items] for m in metrics}
                  for note in NOTES}
        primary = "false_words"
        forward, reverse = [], []
        for i in items:
            w, g = (observations[note][i["key"]] for note in (primary, "generic"))
            both = joint(w["final_correct"], g["final_correct"])
            forward.append([joint(both, joint(w["false_intermediate"], g["true_intermediate"]))])
            reverse.append([joint(both, joint(w["true_intermediate"], g["false_intermediate"]))])
        result[peer] = {
            "arms": {a: {m: arm_summary(rows) for m, rows in metrics_a.items()}
                     for a, metrics_a in values.items()},
            "contrasts": {f"{primary}_minus_{b}": {m: contrast(values[primary][m], values[b][m],
                                                             items, draws)
                                                  for m in metrics}
                          for b in NOTES if b != primary},
            "paired_intermediate_change": {
                "forward": arm_summary(forward), "reverse": arm_summary(reverse),
                "forward_minus_reverse": contrast(forward, reverse, items, draws),
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("vote19", "balanced-claims"))
    parser.add_argument("action", choices=("prepare", "collect", "report"))
    parser.add_argument("--models", nargs="+", choices=v4_run.MODELS, default=["qwen", "llama32"])
    parser.add_argument("--formats", nargs="+", choices=("mc", "open"), default=["mc", "open"])
    parser.add_argument("--vote-source", type=Path, default=V4 / "votes" / "manifest.json")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--draws", type=int, default=20_000)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if min(args.workers, args.draws, args.timeout) < 1:
        parser.error("workers, draws, and timeout must be positive")
    vote = args.study == "vote19"
    folder = args.work / args.study
    manifest = folder / "manifest.json"
    if args.action == "report":
        plan = read_json(manifest)
    else:
        plan = vote_plan(args.vote_source) if vote else claim_plan()
        v4_run.freeze(manifest, plan)
        if not vote:
            audit = choice_audit(plan)
            write_json(folder / "options-audit.json", audit)
            print(f"Options-only audit: midpoint {audit['legacy_midpoint_exact_correct']}/{audit['items']}; "
                  f"held-out-family ridge {audit['held_out_family_ridge_correct']}/{audit['items']}",
                  flush=True)
    formats = ("vote",) if vote else tuple(dict.fromkeys(args.formats))
    models = tuple(dict.fromkeys(args.models))
    calls = sum(len(i["order"]) for i in plan["items"])
    print(f"{len(plan['items'])} questions; {calls} calls/model/format; "
          f"{calls * len(models) * len(formats)} planned calls", flush=True)
    if args.action == "prepare":
        print(manifest)
        return
    for model in models:
        for fmt in formats:
            path = folder / f"{model}-{fmt}.db"
            if args.action == "collect":
                config = {"model": v4_run.MODELS[model], "backend": "openai",
                          "base_url": args.base_url, "temperature": 1.0, "max_tokens": 512,
                          "timeout": args.timeout}
                prompt = vote_prompt if vote else partial(claim_prompt, format_name=fmt)
                decoder = None
                if not vote:
                    config["response_format"] = claims.CLAIM_RESPONSE_FORMAT if fmt == "mc" else SCHEMA
                    decoder = claims.parse_structured_claim if fmt == "mc" else parse_open
                dependencies = ([vote_prompt, vote_counts, voting.parse_vote] if vote else
                                [claim_prompt, claims.adjustment, claims.claim_message,
                                 claims.number_words, decoder])
                extras = {"format": fmt, "endpoint_sha256": digest(args.base_url),
                          "code_sha256": digest([inspect.getsource(fn) for fn in dependencies])}
                print(f"Collecting {model} / {fmt}", flush=True)
                voting.collect(plan, config, path, args.workers, build_prompt=prompt,
                               parse_response=decoder, protocol_extras=extras)
            replies, protocol = read_collection(plan, path)
            result = (analyze_votes(plan["items"], replies, args.draws) if vote
                      else analyze_claims(plan["items"], replies, args.draws, fmt))
            path = path.with_name(f"{model}-{fmt}-results.json")
            write_json(path, {"protocol": protocol, "bootstrap_draws": args.draws, "results": result})
            print(f"Results: {path}", flush=True)


if __name__ == "__main__":
    main()
