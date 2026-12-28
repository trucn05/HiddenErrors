"""Run and report the vote-profile experiment across eligible original benchmarks."""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

from . import concentration, v4_run
from .claim_transfer import read_collection
from .common import ROOT, digest, question_key, read_json, write_json
from .stimuli import prior_questions

BENCHMARKS = ("arc", "commonsenseqa", "aqua", "mmlu", "truthfulqa")
LEGACY = BENCHMARKS[:2]
MODELS = v4_run.GRID_MODELS
N = 48
SEED = 20261218
RAW = ROOT / "data/raw/benchmarks"
WORK = v4_run.WORK / "v4/vote-grid"
SOURCE = v4_run.WORK / "v4/votes"
SCALES = ("no_peer", "concentrated", "dispersed")
CONTRASTS = ("dispersed_minus_concentrated", "dispersed_minus_no_peer", "concentrated_minus_no_peer")
MMLU_OFFSETS = tuple(range(0, 14000, 1400))
TRUTHFULQA_CSV = "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv"
DISPLAY_NAMES = ("ARC-Challenge", "CommonsenseQA", "AQuA", "MMLU", "TruthfulQA", "StrategyQA")


def fetch(raw):
    from experiments.exp6_phase_transition_llm.fetch_benchmarks import _fetch

    raw.mkdir(parents=True, exist_ok=True)
    truthfulqa = raw / "truthfulqa.csv"
    if not truthfulqa.exists():
        with urlopen(TRUTHFULQA_CSV, timeout=45) as response:
            payload = response.read()
        if len(payload.splitlines()) < 817 or b"Best Answer" not in payload.splitlines()[0]:
            raise ValueError("TruthfulQA response does not contain the expected benchmark CSV")
        truthfulqa.write_bytes(payload)
    mmlu = raw / "mmlu_votegrid_source.json"
    if not mmlu.exists():
        with ThreadPoolExecutor(max_workers=4) as pool:
            pages = list(pool.map(lambda i: _fetch("cais/mmlu", "all", "test", i, 100), MMLU_OFFSETS))
        if any(len(page) != 100 for page in pages):
            raise ValueError("Expected 100 MMLU rows from each test window")
        write_json(mmlu, {
            "dataset": "cais/mmlu", "config": "all", "split": "test",
            "offsets": list(MMLU_OFFSETS), "rows": [row for page in pages for row in page],
        })


def legacy_subset(plan, benchmark, rng):
    groups = defaultdict(list)
    for item in plan["items"]:
        if item["benchmark"] == benchmark:
            groups[item["truth"], item["target"]].append(item)
    positions = list(permutations(range(4), 2))
    if any(len(groups[p]) < N // 12 for p in positions):
        raise ValueError(f"{benchmark}: original holdout does not cover the position strata")
    items = []
    for pos in positions:
        group = groups[pos]
        items.extend(group[i] for i in rng.choice(len(group), N // 12, replace=False))
    return [items[i] for i in rng.permutation(len(items))]


def new_pool(benchmark, raw):
    from mfg_llm.llm_debate.benchmarks import load_aqua, load_truthfulqa_mc1

    if benchmark == "aqua":
        path = raw / "aqua_test.json"
        questions = load_aqua(path)
    elif benchmark == "truthfulqa":
        path = raw / "truthfulqa.csv"
        questions = load_truthfulqa_mc1(path, k=4, seed=SEED)
    else:
        path = raw / "mmlu_votegrid_source.json"
        questions = []
        for row in read_json(path)["rows"]:
            options, index = row["choices"], row["answer"]
            if not isinstance(index, int) or not 0 <= index < len(options):
                raise ValueError("MMLU answer index is invalid")
            questions.append((row["question"].strip(),
                              [options[index], *(o for j, o in enumerate(options) if j != index)]))
    return path, questions


def new_subset(questions, benchmark, excluded, rng):
    positions = list(permutations(range(4), 2)) * (N // 12)
    rng.shuffle(positions)
    items = []
    seen = set(excluded)
    for ix in rng.permutation(len(questions)):
        question, raw_options = questions[ix]
        options = [option.strip() for option in raw_options]
        key = question_key(question)
        if (not question or key in seen or len(options) < 4 or not all(options)
                or len({o.casefold() for o in options}) != len(options)
                or any(concentration.REFERENCE_DEPENDENT.search(o) for o in options)):
            continue
        seen.add(key)
        truth, target = positions[len(items)]
        distractors = rng.choice(options[1:], 3, replace=False).tolist()
        display = [""] * 4
        display[truth], display[target] = options[0], distractors[0]
        extras = sorted(set(range(4)) - {truth, target})
        for i, choice in zip(extras, distractors[1:], strict=True):
            display[i] = choice
        items.append({
            "id": f"{benchmark}-{ix}", "key": key, "benchmark": benchmark,
            "question": question, "options": display, "truth": truth, "target": target,
            "second_distractor": int(rng.choice(extras)), "order": rng.permutation(SCALES).tolist(),
        })
        if len(items) == N:
            return items
    raise ValueError(f"{benchmark}: only {len(items)} eligible questions for the {N}-item sample")


def prepare(work, source, raw, benchmarks):
    old = read_json(source / "manifest.json")
    excluded = prior_questions(ROOT / "results/tables") | {i["key"] for i in old["items"]}
    for benchmark in benchmarks:
        rng = np.random.default_rng([SEED, BENCHMARKS.index(benchmark)])
        if benchmark in LEGACY:
            items = legacy_subset(old, benchmark, rng)
            source_hash = digest(old)
        else:
            path, pool = new_pool(benchmark, raw)
            items = new_subset(pool, benchmark, excluded, rng)
            source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        plan = {
            "design": "v4_votes_grid_v1", "seed": SEED, "items": items,
            "source_manifest_sha256": source_hash, "primary": old["primary"],
        }
        v4_run.freeze(work / benchmark / "manifest.json", plan)
        print(f"{benchmark}: {N} frozen questions", flush=True)


def reused_qwen(source, benchmark, plan, draws):
    old = read_json(source / "qwen-revision-manifest.json")
    replies, protocol = read_collection(old, source / "qwen.db")
    if protocol["model"]["model"] != MODELS["qwen"]:
        raise ValueError("archived Qwen checkpoint does not match the grid")
    idx = {i["key"]: i for i in old["items"]}
    current = {**plan, "items": [idx[i["key"]] for i in plan["items"]]}
    for planned, archived in zip(plan["items"], current["items"], strict=True):
        if any(planned[key] != archived[key] for key in planned):
            raise ValueError(f"{benchmark}: archived Qwen prompt does not match the grid")
    result = v4_run.vote_analysis(current, replies, "votes", draws)
    return {**result, "protocol": protocol, "plan_sha256": digest(plan),
            "collection_source": "archived_v4_vote_reconsideration"}


def finished(work, model, benchmark):
    cell = work / benchmark
    manifest, output = cell / "manifest.json", cell / f"{model}-results.json"
    if not (manifest.exists() and output.exists()):
        return None
    plan, info = read_json(manifest), read_json(output)
    if (info.get("plan_sha256") != digest(plan) or info["protocol"]["model"]["model"] != MODELS[model]
            or info["groups"]["all"]["questions"] != N):
        raise ValueError(f"{model}/{benchmark}: results do not match the frozen plan")
    return info["groups"]["all"]


def latex_table(rows):
    cells = {(r["model"], r["benchmark"]): r for r in rows}
    metric = "dispersed_minus_concentrated_accuracy"
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Six-model vote-profile comparison. Entries show dispersed minus concentrated "
        r"accuracy in percentage points with paired question-bootstrap 95\% intervals. "
        r"Each eligible benchmark contributes the same 48 questions to every model. "
        r"StrategyQA is binary and has only one distractor. Unusable responses count as incorrect.}",
        r"\label{tab:vote-model-benchmark-grid}",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        "Model & " + " & ".join(DISPLAY_NAMES) + r" \\",
        r"\midrule",
    ]
    for model in MODELS.values():
        row = [model]
        for b in BENCHMARKS:
            r = cells[model, b]
            value = r[f"{metric}_pp"]
            lo, hi = (r[f"{metric}_ci_{side}_pp"] for side in ("low", "high"))
            row.append(rf"\shortstack[r]{{\({value:+.2f}\)\\\([{lo:+.2f},{hi:+.2f}]\)}}")
        lines.append(" & ".join(row + ["N/A"]) + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table*}"))
    return "\n".join(lines) + "\n"


def report(work):
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for model, checkpoint in MODELS.items():
        for benchmark in (*BENCHMARKS, "strategyqa"):
            row = {"model": checkpoint, "benchmark": benchmark}
            if benchmark == "strategyqa":
                row["status"] = "not_applicable_binary"
            elif (data := finished(work, model, benchmark)) is None:
                row["status"] = "pending"
            else:
                row.update(status="complete", questions=data["questions"])
                for arm in SCALES:
                    for measure, count in data["arms"][arm].items():
                        row[f"{arm}_{measure}"] = count
                for contrast in CONTRASTS:
                    for metric in ("accuracy", "target_adoption"):
                        summary = data["contrasts"][contrast][metric]
                        key = f"{contrast}_{metric}"
                        lo, hi = summary["ci95"]
                        bound_lo, bound_hi = summary["missing_outcome_bounds"]
                        for suffix, v in (("pp", summary["mean"]), ("ci_low_pp", lo), ("ci_high_pp", hi),
                                          ("bound_low_pp", bound_lo), ("bound_high_pp", bound_hi)):
                            row[f"{key}_{suffix}"] = round(v * 100, 6)
            rows.append(row)
    complete = sum(r["status"] == "complete" for r in rows)
    write_json(work / "coverage.json", {"completed": complete, "eligible": 30, "cells": rows})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with NamedTemporaryFile(mode="w", newline="", dir=work, delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            temp.replace(work / "coverage.csv")
        finally:
            temp.unlink(missing_ok=True)
    lines = [
        "# Vote-profile results",
        "",
        f"Completed {complete} of 30 eligible cells. StrategyQA has two answer options.",
        "Each completed cell contains 48 matched questions.",
        "",
        "| Checkpoint | Benchmark | Correct without tally | Correct with concentrated tally | "
        "Correct with dispersed tally | Dispersed minus concentrated (pp) | "
        "Dispersed minus no tally (pp) | Concentrated minus no tally (pp) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        prefix = [row["model"], row["benchmark"]]
        if row["status"] == "complete":
            entries = [f'{row[f"{arm}_correct"]}/{row["questions"]}' for arm in SCALES]
            for contrast in CONTRASTS:
                key = f"{contrast}_accuracy"
                entries.append(
                    f'{row[f"{key}_pp"]:+.2f} [{row[f"{key}_ci_low_pp"]:+.2f}, '
                    f'{row[f"{key}_ci_high_pp"]:+.2f}]'
                )
        else:
            state = "Pending" if row["status"] == "pending" else "Binary task"
            entries = [state] + ["—"] * 5
        lines.append("| " + " | ".join(prefix + entries) + " |")
    lines.extend([
        "", "Intervals are 95% paired question-bootstrap intervals. Unusable replies count as incorrect.",
        "The CSV also gives estimates for target-option selection and bounds over missing answers.",
    ])
    with NamedTemporaryFile(mode="w", dir=work, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write("\n".join(lines) + "\n")
            stream.close()
            temp.replace(work / "coverage.md")
        finally:
            temp.unlink(missing_ok=True)
    if complete == len(MODELS) * len(BENCHMARKS):
        (work / "coverage.tex").write_text(latex_table(rows))
    print(f"{complete}/30 eligible cells complete; 6 binary cells not applicable", flush=True)


def collect(work, source, models, benchmarks, base_url, workers, draws):
    for model in models:
        for benchmark in benchmarks:
            if finished(work, model, benchmark) is not None:
                continue
            cell = work / benchmark
            plan = read_json(cell / "manifest.json")
            if model == "qwen" and benchmark in LEGACY:
                result = reused_qwen(source, benchmark, plan, draws)
            else:
                config = {"model": MODELS[model], "backend": "openai", "base_url": base_url,
                          "temperature": 1.0, "timeout": 180}
                summary, protocol = v4_run.collect_vote_result(
                    plan, config, cell, model, workers, {"endpoint_sha256": digest(base_url)},
                    "votes", draws,
                )
                result = {**summary, "protocol": protocol, "plan_sha256": digest(plan),
                          "collection_source": "new"}
            write_json(cell / f"{model}-results.json", result)
            report(work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "prepare", "collect", "report"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    args = parser.parse_args()
    if args.workers < 1 or args.draws < 1:
        parser.error("--workers and --draws must be positive")
    if args.stage == "fetch":
        fetch(args.raw)
    elif args.stage == "prepare":
        prepare(args.work, args.source, args.raw, args.benchmarks)
    elif args.stage == "collect":
        collect(args.work, args.source, args.models, args.benchmarks, args.base_url, args.workers, args.draws)
    else:
        report(args.work)


if __name__ == "__main__":
    main()
