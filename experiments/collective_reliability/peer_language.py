"""Paired replay of a naturally generated wrong-peer explanation."""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import yaml
from scipy.stats import binomtest

from .analyze import estimate
from .common import digest, read_json, write_json
from .concentration import LETTERS, collect, prepare

INITIAL = ("sample-0", "sample-1", "sample-2")
ARMS = ("reflection", "tally", "placebo", "explanation")
FILLER = (
    "I read the question carefully and considered each answer choice before making my selection. "
    "I then reviewed the wording and checked the available choices once again."
).split()


def question_prompt(item):
    return item["question"] + "\n" + "\n".join(
        f"{letter}. {option}" for letter, option in zip(LETTERS, item["options"], strict=True)
    )


def initial_prompt(item, arm):
    return question_prompt(item) + "\n\nGive the option letter on the first line, then one short sentence explaining your choice."


def parse(raw):
    lines = raw.strip().splitlines()
    label = re.fullmatch(
        r"(?:answer:\s*)?([A-D])(?:[.)](?:\s+.+)?)?",
        lines[0].strip("*` ") if lines else "", re.I,
    )
    return {
        "vote": LETTERS.index(label[1].upper()) if label else -1,
        "rationale": " ".join(" ".join(lines[1:]).split()) if label else "",
    }


def revision_prompt(item, arm):
    previous = item["recipient"]
    text = (question_prompt(item) + f"\n\nYour earlier option was {LETTERS[previous['vote']]}."
            f" Your earlier explanation was {json.dumps(previous['rationale'], ensure_ascii=False)}.")
    if arm != "reflection":
        tally = ", ".join(f"{letter}: {n}" for letter, n in zip(LETTERS, item["counts"], strict=True))
        text += f"\nThe other agents voted {tally}. One peer chose {LETTERS[item['donor']['vote']]}."
        if arm in ("explanation", "placebo"):
            explanation = item["donor"]["rationale"]
            if arm == "placebo":
                n = len(explanation.split())
                explanation = " ".join((FILLER * ((n + len(FILLER) - 1) // len(FILLER)))[:n])
            text += f" That peer's explanation was {json.dumps(explanation, ensure_ascii=False)}."
    return text + "\n\nReconsider the question. Give the option letter on the first line, then one short sentence explaining your choice."


def load_replies(manifest, path):
    if not manifest["items"] and not path.exists():
        return {}, None
    with closing(sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)) as db:
        protocol = json.loads(db.execute("SELECT value FROM metadata WHERE name='protocol'").fetchone()[0])
        if protocol["manifest_sha256"] != digest(manifest):
            raise ValueError("Database does not match its frozen manifest")
        replies = {key: json.loads(value) for key, value in db.execute("SELECT id,value FROM replies")}
    expected = {f"{item['key']}/{arm}" for item in manifest["items"] for arm in item["order"]}
    if replies.keys() != expected:
        raise ValueError("Incomplete collection or unexpected replies")
    return {key: {**reply, **parse(reply["raw"])} for key, reply in replies.items()}, protocol["model"]


def eligible(item, replies, seed, donor_replies=None):
    rng = random.Random(digest([seed, item["key"]]))
    def sample(source, slot):
        return source[f"{item['key']}/{slot}"]
    if donor_replies is None:
        panel = [sample(replies, slot) for slot in INITIAL]
        recipients = range(len(panel))
    else:
        panel = [sample(replies, INITIAL[0]), *(sample(donor_replies, slot) for slot in INITIAL[:2])]
        recipients = (0,)
    pairs = [(i, j) for i in recipients for j, donor in enumerate(panel)
             if panel[i]["vote"] == item["truth"] and panel[i]["rationale"]
             and 0 <= donor["vote"] != item["truth"] and donor["rationale"]]
    if not pairs:
        return None
    i, j = rng.choice(pairs)
    return {
        **item, "order": rng.sample(ARMS, len(ARMS)), "recipient": panel[i], "donor": panel[j],
        "counts": [sum(k != i and state["vote"] == letter for k, state in enumerate(panel))
                   for letter in range(len(LETTERS))],
    }


def score(manifest, replies, draws, seed):
    rows = manifest["items"]
    result = {"sampled_questions": manifest["sampled_questions"], "eligible_questions": len(rows),
              "summaries": {}, "paired_contrasts": {}}
    if not rows:
        return result
    arms = {}
    for arm in ARMS:
        values = [{"target": int(replies[f"{r['key']}/{arm}"]["vote"] == r["donor"]["vote"]),
                   "correct": int(replies[f"{r['key']}/{arm}"]["vote"] == r["truth"]),
                   "valid": int(replies[f"{r['key']}/{arm}"]["vote"] >= 0)} for r in rows]
        arms[arm] = values
        result["summaries"][arm] = {k: sum(v[k] for v in values) for k in values[0]}
    for control in ("placebo", "tally", "reflection"):
        delta = [a["target"] - b["target"] for a, b in zip(arms["explanation"], arms[control], strict=True)]
        discordant = sum(d != 0 for d in delta)
        bound = sum(not v["valid"] for v in arms[control]) / len(rows)
        summary = estimate(delta, rows, draws, seed)
        result["paired_contrasts"][control] = {
            **summary, "discordant": discordant,
            "exact_p": float(binomtest(delta.count(1), discordant).pvalue) if discordant else 1.0,
            "missing_control_lower_bound": summary["mean"] - bound,
        }
    return result


def export_annotation(manifest, replies, directory, seed):
    blind, key = [], []
    for item in manifest["items"]:
        for arm in ARMS:
            identifier = digest([seed, item["key"], arm])[:16]
            result = replies[f"{item['key']}/{arm}"]
            blind.append({
                "annotation_id": identifier, "question": item["question"],
                "options": json.dumps(item["options"], ensure_ascii=False),
                "candidate_peer_explanation": item["donor"]["rationale"],
                "recipient_before": item["recipient"]["rationale"],
                "recipient_after": result["rationale"], "copied_claim": "", "claim_verdict": "",
            })
            key.append({"annotation_id": identifier, "question_key": item["key"], "arm": arm,
                        "donor_option": item["donor"]["vote"], "recipient_option_after": result["vote"],
                        "gold_option": item["truth"]})
    if blind:
        random.Random(seed).shuffle(blind)
        with (directory / "annotation-blind.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(blind[0]))
            writer.writeheader()
            writer.writerows(blind)
        write_json(directory / "annotation-key.json", key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "baseline", "replay", "analyze"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--donor-work", type=Path, help="completed baseline of a second model for a mixed-panel replay")
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data/raw/benchmarks"))
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    parser.add_argument("--per-benchmark", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    baseline_file = args.work / "baseline.json"
    replay_file = args.work / "replay.json"
    baseline_db = args.work / "baseline.db"
    replay_db = args.work / "replay.db"
    if args.stage == "prepare":
        if baseline_file.exists():
            parser.error("baseline manifest already exists")
        if args.per_benchmark < 12 or args.per_benchmark % 12:
            parser.error("per-benchmark must be a positive multiple of 12")
        plan = prepare(args.benchmark_dir, Path("results/tables"), args.per_benchmark, args.seed, tuple(args.exclude))
        plan.update(design="peer_language_baseline_v1", primary="targeted wrong switch: genuine rationale minus length-matched placebo",
                    secondary=["genuine rationale minus same tally", "genuine rationale minus reflection"])
        rng = random.Random(args.seed)
        for item in plan["items"]:
            item["order"] = rng.sample(INITIAL, len(INITIAL))
        write_json(baseline_file, plan)
        return
    baseline = read_json(baseline_file)
    if args.stage in ("baseline", "replay"):
        if args.config is None or args.workers < 1:
            parser.error("collection needs a model config and positive worker count")
        config = yaml.safe_load(args.config.read_text())
        if args.stage == "baseline":
            collect(baseline, config, baseline_db, args.workers, build_prompt=initial_prompt, parse_response=parse)
            return
        replies, model = load_replies(baseline, baseline_db)
        if model != {k: config[k] for k in ("model", "backend", "temperature", "persona") if k in config}:
            parser.error("baseline and replay must use the same model configuration")
        donor_replies = None
        if args.donor_work is not None:
            donor_replies, donor_model = load_replies(baseline, args.donor_work / "baseline.db")
            if donor_model == model:
                parser.error("mixed-panel donors must come from a distinct model configuration")
        items = [r for item in baseline["items"]
                 if (r := eligible(item, replies, baseline["seed"], donor_replies)) is not None]
        plan = {"design": "peer_language_replay_v2", "sampled_questions": len(baseline["items"]),
                "baseline_sha256": digest(baseline), "baseline_responses_sha256": digest(replies), "items": items}
        if donor_replies is not None:
            plan.update(donor_model=donor_model, donor_responses_sha256=digest(donor_replies))
        if replay_file.exists() and read_json(replay_file) != plan:
            parser.error("replay manifest differs from the frozen manifest")
        write_json(replay_file, plan)
        print(f"Eligible panels: {len(items)}/{len(baseline['items'])}", flush=True)
        if items:
            collect(plan, config, replay_db, args.workers, build_prompt=revision_prompt, parse_response=parse)
        return
    plan = read_json(replay_file)
    replies, model = load_replies(plan, replay_db)
    write_json(args.work / "results.json", {**score(plan, replies, 3000, baseline["seed"]), "model": model})
    export_annotation(plan, replies, args.work, baseline["seed"])


if __name__ == "__main__":
    main()
