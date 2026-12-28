"""Offline analysis of wrong-option allocation in archived Exp6C vote tensors."""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .analyze import estimate
from .common import ROOT, question_key, read_json, vote_summary, votes_from_scores, write_json

SHARED = "shared_correct_strong"
SEPARATE = "indep_correct_strong"
CONDITIONS = ("none", SHARED, SEPARATE)
BENCHMARKS = ("aqua", "arc", "commonsenseqa", "mmlu", "strategyqa", "truthfulqa")
MODELS = ("deepseek", "gemma", "llama", "mistral", "phi4", "qwen")
NAME = re.compile(r"exp6c_raw_(easy|hard)_scaleup_([a-z0-9]+)_([a-z0-9]+)_N11\.json")


def allocation(scores):
    scores = np.asarray(scores, dtype=float)
    votes = votes_from_scores(scores)
    summary = vote_summary(votes, scores.shape[1])
    n, j = summary["valid_votes"], summary["correct_votes"]
    w = j - summary["truth_gap"]
    distribution = np.bincount(votes[votes > 0], minlength=scores.shape[1])[1:]
    shares = distribution[distribution > 0] / (n - j) if n > j else []
    return {
        "N": n, "J": j, "W": w, "K": scores.shape[1],
        "strict_failure": int(w >= j),
        "wrong_concentration": w / (n - j) if n > j else None,
        "wrong_entropy_nats": float(-sum(p * np.log(p) for p in shares)) if n > j else None,
        "dispersion_win": summary["plurality_dispersion_win"],
    }


def archived_rows(raw_dir, tables):
    rows, inputs, seen = [], [], set()
    # The archived breadth analysis gives the easy file priority on duplicated text.
    for path in sorted(raw_dir.glob("exp6c_raw_*_scaleup_*_N11.json")):
        match = NAME.fullmatch(path.name)
        if not match:
            continue
        regime, model, benchmark = match.groups()
        if model not in MODELS or benchmark not in BENCHMARKS:
            continue
        metadata = tables / path.name.replace("exp6c_raw_", "exp6c_boundary_")
        blob, index = read_json(path), read_json(metadata)
        tensors = blob["raw"]
        questions = index["per_q"]
        if (blob["regime"] != regime or index["model_tag"] != f"scaleup_{model}_{benchmark}"
                or blob["N"] != 11 or index["N"] != 11 or blob["R"] != index["R"]
                or blob["R"] <= 4 or any(len(tensors[c]) != len(questions) for c in CONDITIONS)):
            raise ValueError(f"incompatible archive pair: {path.name}, {metadata.name}")
        inputs.append({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, metadata)})
        for qi, question in enumerate(questions):
            if question["qi"] != qi:
                raise ValueError(f"question index mismatch in {metadata.name}")
            key = question_key(question["question"])
            identity = model, benchmark, key
            if identity in seen:
                continue
            seen.add(identity)
            for condition in CONDITIONS:
                values = tensors[condition][qi]
                shape = (blob["R"], 11, question["n_options"])
                if np.asarray(values).shape != shape:
                    raise ValueError(f"invalid score dimensions in {path.name}, question {qi}")
                for replicate in range(4, blob["R"]):
                    rows.append({
                        "key": key, "model": model, "benchmark": benchmark, "source_regime": regime,
                        "condition": condition, "replicate": replicate, **allocation(values[replicate])
                    })
    if not rows:
        raise FileNotFoundError(
            f"No Exp6C vote tensors in {raw_dir}. Copy exp6c_raw_*_scaleup_*_N11.json from "
            "the original run; companion exp6c_boundary files alone cannot recover W."
        )
    return rows, inputs


def describe(rows):
    keys = ("strict_failure", "wrong_concentration", "wrong_entropy_nats", "dispersion_win")
    metrics = {}
    for key in keys:
        values = [r[key] for r in rows if r[key] is not None]
        metrics[key] = {"mean": float(np.mean(values)) if values else None, "episodes": len(values)}
    groups = defaultdict(Counter)
    for r in rows:
        groups[(r["K"], r["N"], r["J"])][r["W"]] += 1
    return {
        "episodes": len(rows),
        "questions": len({r["key"] for r in rows}),
        "metrics": metrics,
        "W_given_K_N_J": [
            {"K": k, "N": n, "J": j, "W_counts": dict(sorted(ws.items())),
             "failure_rate": sum(count for w, count in ws.items() if w >= j) / sum(ws.values())}
            for (k, n, j), ws in sorted(groups.items())
        ],
        "episodes_in_cells_with_both_win_and_failure_at_fixed_K_N_J": sum(
            sum(ws.values()) for (_, _, j), ws in groups.items() if min(ws) < j <= max(ws)
        ),
    }


def summarize(rows, draws, seed):
    groups = defaultdict(list)
    by_episode = defaultdict(dict)
    for row in rows:
        c = row["condition"]
        for g in ((c,), (c, "model", row["model"]), (c, "benchmark", row["benchmark"]),
                  (c, "model_benchmark", row["model"], row["benchmark"])):
            groups[g].append(row)
        key = row["model"], row["benchmark"], row["key"], row["replicate"]
        by_episode[key][c] = row
    fields = ("strict_failure", "wrong_concentration", "wrong_entropy_nats", "dispersion_win")
    eligible = [(arms[SHARED], arms[SEPARATE]) for arms in by_episode.values()]
    both = {
        metric: [(a, b) for a, b in eligible if a[metric] is not None and b[metric] is not None]
        for metric in fields
    }
    def contrast(pair_list, metric):
        return estimate([a[metric] - b[metric] for a, b in pair_list],
                        [a for a, _ in pair_list], draws, seed)

    paired_subgroups = defaultdict(list)
    for a, b in eligible:
        for dimension in ("model", "benchmark"):
            paired_subgroups[f"{dimension}/{a[dimension]}"].append((a, b))
    return {
        "scope": "Descriptive archived held-out replicates; correct plurality requires J>W.",
        "groups": {"/".join(k): describe(v) for k, v in sorted(groups.items())},
        "shared_minus_separate": {metric: contrast(both[metric], metric) for metric in fields},
        "shared_minus_separate_subgroups": {
            name: {metric: contrast([(a, b) for a, b in pairs
                                     if a[metric] is not None and b[metric] is not None], metric)
                   for metric in fields}
            for name, pairs in sorted(paired_subgroups.items())
        },
        "shared_minus_separate_at_same_K_N_J_descriptive": {
            metric: contrast([(a, b) for a, b in both[metric]
                              if (a["K"], a["N"], a["J"]) == (b["K"], b["N"], b["J"])], metric)
            for metric in fields
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    try:
        rows, inputs = archived_rows(args.raw_dir, args.tables)
    except FileNotFoundError as exc:
        parser.exit(2, f"{exc}\n")
    coverage = {(r["model"], r["benchmark"]) for r in rows}
    missing = sorted(set((m, b) for m in MODELS for b in BENCHMARKS) - coverage)
    result = {**summarize(rows, args.draws, 314159), "inputs": inputs, "missing_model_benchmarks": missing}
    write_json(args.out / "summary.json", result)
    with (args.out / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} episodes, {len(coverage)}/36 model/benchmark pairs; {args.out}")


if __name__ == "__main__":
    main()
