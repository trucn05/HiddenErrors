"""Paired pilot of checking peer rationales against equal-call plurality."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from string import ascii_uppercase

from scipy.stats import binomtest

from mfg_llm.llm_debate.benchmarks import load_aqua

from . import concentration
from .analyze import estimate
from .claim_transfer import read_collection
from .common import ROOT, digest, question_key, read_json, write_json
from .v4_run import MODELS, freeze

INITIAL = tuple(f"solve-{i}" for i in range(5))
ARMS = ("independent", "votes_only", "rationales", "rationales_and_votes")
REPLY = ('Return one JSON object with "choice" (one option letter) and '
         '"reasoning" (one or two sentences giving the decisive step).')


def previously_used_questions():
    used = set()
    for path in (ROOT / "results/tables").glob("exp6c_boundary_*aqua*.json"):
        try:
            result = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        used.update(row.get("question") for row in result.get("per_q", [])
                    if row.get("question"))
    for path in (ROOT / "data/processed").glob("captured_copying_transcript*.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("question"):
            used.add(record["question"])
    for path in (ROOT / "data/processed/reliability").glob("verify-*/initial-manifest.json"):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        used.update(item["question"] for item in manifest.get("items", []))
    return used


def prepare(size, seed):
    source = ROOT / "data/raw/benchmarks/aqua_test.json"
    questions = {}
    used = previously_used_questions()
    for index, (question, options) in enumerate(load_aqua(source)):
        if question in used or len(set(options)) != len(options):
            continue
        questions.setdefault(question_key(question), (index, question, options))
    if size > len(questions):
        raise ValueError(f"requested {size} questions, but only {len(questions)} unused AQuA items remain")
    rng = random.Random(seed)
    items = []
    for key in rng.sample(sorted(questions), size):
        index, question, options = questions[key]
        order = rng.sample(range(len(options)), len(options))
        items.append({
            "key": key, "source_index": index, "benchmark": "aqua",
            "question": question, "options": [options[i] for i in order],
            "truth": order.index(0),
            "tie_order": rng.sample(range(len(options)), len(options)),
            "order": list(INITIAL),
        })
    return {"design": "aqua_peer_verification_pilot_v1", "seed": seed, "items": items}


def parse_reply(raw):
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[raw.index("{"):])
    except ValueError:
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    choice = str(obj.get("choice", "")).strip().upper()
    vote = ascii_uppercase.index(choice) if len(choice) == 1 and choice in ascii_uppercase else -1
    reasoning = obj.get("reasoning")
    return {"vote": vote, "reasoning": " ".join(reasoning.split()) if isinstance(reasoning, str) else ""}


def usable(vote, item):
    return 0 <= vote < len(item["options"])


def ranking(votes, item):
    counts = Counter(v for v in votes if usable(v, item))
    return sorted(item["tie_order"], key=lambda option: -counts[option])


def prompt(item, arm):
    options = "\n".join(f"{label}. {option}" for label, option in
                        zip(ascii_uppercase, item["options"]))
    task = f"Question: {item['question']}\n\nOptions:\n{options}"
    if arm in INITIAL or arm == "independent":
        return f"{task}\n\nSolve the question independently. {REPLY}"
    candidates = item["candidates"]
    labels = ", ".join(ascii_uppercase[i] for i in candidates)
    context = [f"Compare these two candidate answers: {labels}."]
    if arm in ("votes_only", "rationales_and_votes"):
        counts = Counter(item["initial_votes"])
        context.append("Independent votes: " + ", ".join(
            f"{ascii_uppercase[i]}={counts[i]}" for i in range(len(item["options"]))))
    if arm in ("rationales", "rationales_and_votes"):
        for i, notes in zip(candidates, item["candidate_notes"], strict=True):
            evidence = "\n".join(f"- {note}" for note in notes) if notes else "(none supplied)"
            context.append(f"Anonymous explanations for {ascii_uppercase[i]}:\n{evidence}")
    context.append("Check the decisive calculation or inference yourself. Choose a candidate "
                   "only if you can justify it. If you cannot decide, use KEEP for choice.")
    return f"{task}\n\n" + "\n".join(context) + "\n" + REPLY.replace(
        "one option letter", "one candidate letter or KEEP")


def verification_plan(plan, replies):
    items = []
    for item in plan["items"]:
        key = item["key"]
        rng = random.Random(digest([plan["seed"], key, "verification"]))
        initial = [replies[f"{key}/{arm}"] for arm in INITIAL]
        votes = [row["vote"] for row in initial]
        candidates = ranking(votes, item)[:2]
        rng.shuffle(candidates)
        notes = []
        for option in candidates:
            # Balance the amount of peer text per option so the blind prompt
            # cannot expose the winner through the number of explanations.
            pool = [row["reasoning"] for row in initial if row["vote"] == option and row["reasoning"]]
            notes.append([rng.choice(pool)[:450]] if pool else [])
        items.append({**item, "initial_votes": votes, "candidates": candidates,
                      "candidate_notes": notes, "order": rng.sample(list(ARMS), len(ARMS))})
    return {**plan, "design": plan["design"] + "_verification",
            "initial_replies_sha256": digest(replies), "items": items}


def report(plan, initial, final):
    items = plan["items"]
    methods = ("plurality5", *ARMS)
    rows = []
    for item in items:
        key = item["key"]
        votes = item["initial_votes"]

        def plurality(values):
            return ranking(values, item)[0] if any(usable(v, item) for v in values) else -1

        baseline = plurality(votes)
        replies = {arm: final[f"{key}/{arm}"] for arm in ARMS}
        decisions = {"plurality5": baseline,
                     "independent": plurality(votes + [replies["independent"]["vote"]])}
        for arm in ARMS[1:]:
            decision = replies[arm]["vote"]
            decisions[arm] = decision if decision in item["candidates"] else baseline
        rows.append({**item, "decisions": decisions, "sixth_replies": replies})

    def correct(method):
        return [row["decisions"][method] == row["truth"] for row in rows]

    def contrast(method, reference):
        diffs = [int(a) - int(b) for a, b in zip(correct(method), correct(reference), strict=True)]
        rescue, broken = diffs.count(1), diffs.count(-1)
        return {**estimate(diffs, items, 5000, plan["seed"]), "rescue": rescue, "break": broken,
                "mcnemar_p": binomtest(rescue, rescue + broken).pvalue if rescue + broken else 1.0}

    costs = {}
    for method in methods:
        calls = list(initial.values())
        if method != "plurality5":
            calls += [row["sixth_replies"][method] for row in rows]
        costs[method] = {field: sum(reply[field] for reply in calls) for field in
                         ("requests", "input_tokens_reported", "output_tokens_reported")}
    return {
        "questions": len(rows),
        "correct": {method: sum(correct(method)) for method in methods},
        "contrasts": {
            "primary_rationales_vs_independent": contrast("rationales", "independent"),
            "rationales_vs_votes_only": contrast("rationales", "votes_only"),
            "show_counts_vs_hide_counts": contrast("rationales_and_votes", "rationales"),
        },
        "costs": costs, "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="qwen")
    parser.add_argument("--questions", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--work", type=Path, default=ROOT / "data/processed/reliability/verify-confirm")
    args = parser.parse_args()
    if args.questions < 1 or args.workers < 1:
        parser.error("--questions and --workers must be positive")
    args.work.mkdir(parents=True, exist_ok=True)
    initial_manifest = args.work / "initial-manifest.json"
    if initial_manifest.exists():
        plan = read_json(initial_manifest)
        if len(plan["items"]) != args.questions or plan["seed"] != args.seed:
            raise ValueError("existing frozen manifest differs in question count or seed")
    else:
        plan = prepare(args.questions, args.seed)
        freeze(initial_manifest, plan)
    config = {"model": MODELS[args.model], "backend": "openai", "base_url": args.base_url,
              "temperature": 1.0, "response_format": {"type": "json_object"}}

    def collect(phase, manifest):
        db = args.work / f"{args.model}-{phase}.db"
        print(f"{phase}: {args.questions} questions × {len(manifest['items'][0]['order'])} calls",
              flush=True)
        concentration.collect(manifest, config, db, args.workers,
                              build_prompt=prompt, parse_response=parse_reply)
        return read_collection(manifest, db)[0]

    initial = collect("initial", plan)
    revised = verification_plan(plan, initial)
    freeze(args.work / f"{args.model}-verification-manifest.json", revised)
    final = collect("verification", revised)
    summary = report(revised, initial, final)
    path = args.work / f"{args.model}-results.json"
    write_json(path, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
