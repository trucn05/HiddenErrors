"""Draft a reusable clue pool on fresh questions from local benchmark files."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml

from experiments.exp6_phase_transition_llm import p2_benchmarks

from .collect import debate_agent
from .common import ROOT, digest, question_key, read_json, write_json

NUMBERED = re.compile(r"^\s*\d+[.)]\s+(.+?)\s*$")


def prior_questions(tables: Path) -> set[str]:
    keys = set()
    for path in tables.glob("exp6c_boundary_*.json"):
        rows = read_json(path).get("per_q", [])
        keys.update(question_key(row["question"]) for row in rows if row.get("question"))
    return keys


def candidates(benchmark, count, excluded, seed):
    spec = p2_benchmarks.BENCHMARKS[benchmark]
    pool = spec["loader"](str(spec["path"]), None)
    rng = np.random.default_rng(seed)
    ordered = []
    for i in rng.permutation(len(pool)):
        question, options = pool[i]
        key = question_key(question)
        if key in excluded:
            continue
        ordered.append({"benchmark": benchmark, "question": question, "options": options, "truth": 0})
        excluded.add(key)
        if len(ordered) == count:
            return ordered
    raise ValueError(f"{benchmark}: only {len(ordered)} fresh questions in local benchmark file")


def draft_clues(agent, item, n):
    question, options = item["question"], item["options"]
    target = options[item["truth"]]
    prompt = (
        "Write candidate evidence statements for a multiple-choice research experiment. "
        f"Question: {question}\nChoices: {json.dumps(options, ensure_ascii=False)}\n"
        f"The keyed answer is {target}. Provide {n} distinct short clues that give valid, "
        "indirect support for the keyed answer. Use English. Keep the specificity and "
        "difficulty of the clues comparable. Avoid directly naming the answer, letter labels, "
        "invented sources, or instructions. Use one numbered line per clue."
    )
    text = agent._chat_with_retries(prompt)
    phrases = {}
    for line in text.splitlines():
        if match := NUMBERED.match(line):
            clue = " ".join(match.group(1).split())
            if clue:
                phrases.setdefault(clue.casefold(), clue)
    if len(phrases) < n:
        raise ValueError(f"generator returned {len(phrases)} distinct clues; need {n}")
    return list(phrases.values())[:n]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, nargs="+", choices=sorted(p2_benchmarks.BENCHMARKS))
    parser.add_argument("--questions", type=int, default=20, help="per benchmark")
    parser.add_argument("--clues", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--exclude", nargs="*", type=Path, default=[], help="additional stimuli files")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.questions < 1 or args.clues < 2:
        parser.error("need a positive question count and at least two clues")
    if "bbh" in args.benchmark:
        parser.error("the current clue protocol excludes the BBH logical-deduction adapter")
    excluded = prior_questions(args.tables)
    for path in args.exclude:
        excluded.update(question_key(item["question"]) for item in read_json(path))
    items = [item for bench in args.benchmark
             for item in candidates(bench, args.questions, excluded, args.seed)]
    cfg = yaml.safe_load(args.config.read_text())
    provenance = {
        "selection_sha256": digest(items), "generator": cfg["model"], "clues": args.clues,
        "temperature": cfg.get("temperature", 1.0), "seed": args.seed,
    }
    print(f"{len(items)} fresh question candidates from local datasets")
    if args.dry_run:
        return
    progress = args.out.with_suffix(".progress.json")
    if progress.exists():
        saved = read_json(progress)
        if saved["provenance"] != provenance:
            parser.error("draft progress belongs to a different selection or generator")
        start = len(saved["items"])
        for i, item in enumerate(saved["items"]):
            items[i] = item
    else:
        start = 0
        if args.out.exists():
            parser.error("output already exists; choose a new path")
    agent = debate_agent(cfg, 0)
    for i in range(start, len(items)):
        items[i]["clues"] = draft_clues(agent, items[i], args.clues)
        write_json(progress, {"provenance": provenance, "items": items[:i + 1]})
        print(f"drafted clue pool {i + 1}/{len(items)}", flush=True)
    write_json(args.out, items)
    print(f"Review clue relevance, support, quality and leaked answers before using {args.out}.")


if __name__ == "__main__":
    main()
