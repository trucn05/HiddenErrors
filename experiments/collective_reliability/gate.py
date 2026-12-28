"""Leakage-audited replay of a budgeted evidence switch on legacy belief dumps."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import ROOT, digest, paired_bootstrap, question_key, read_json, vote_summary, votes_from_scores, write_json

DEV_MODELS = ("qwen", "llama", "gemma")
DEV_BENCHMARKS = ("truthfulqa", "strategyqa", "aqua")
KEEP = "shared_correct_strong"
RERUN = "indep_correct_strong"
POLICIES = ("margin", "random", "entropy", "disagreement", "score_gap", "oracle")
THRESHOLDS = sorted({d / m for m in range(1, 12) for d in range(m + 1)})


def prepare(tables: Path, seed: int, external_models: list[str], external_benchmarks: list[str]) -> dict:
    """Read only question metadata, using a global split and strict external cells."""
    blocks = [
        (DEV_MODELS, DEV_BENCHMARKS, False),
        (external_models, external_benchmarks, True),
    ]
    if set(external_models) & set(DEV_MODELS) or set(external_benchmarks) & set(DEV_BENCHMARKS):
        raise ValueError("external evaluation must use models and benchmarks outside development")
    cells = []
    partitions = defaultdict(set)
    for models, benchmarks, external in blocks:
        for model in models:
            for bench in benchmarks:
                for regime in ("easy", "hard"):
                    suffix = f"{regime}_scaleup_{model}_{bench}_N11"
                    meta = read_json(tables / f"exp6c_boundary_{suffix}.json")
                    rows = meta["per_q"]
                    if [row["qi"] for row in rows] != list(range(len(rows))):
                        raise ValueError(f"question order mismatch: {suffix}")
                    items = []
                    for row in rows:
                        key = question_key(row["question"])
                        split = "external" if external else (
                            "dev" if int(digest([seed, key])[:16], 16) % 2 == 0 else "internal"
                        )
                        partitions[key].add(split)
                        items.append({"question": key, "split": split, "options": row["n_options"]})
                    if not rows:
                        raise ValueError(f"empty collection cell: {suffix}")
                    cells.append({
                        "pair": f"{model}/{bench}", "benchmark": bench, "items": items,
                        "file": f"exp6c_raw_{suffix}.json", "replicates": int(meta["R"]),
                    })
    if any(len(splits) > 1 for splits in partitions.values()):
        raise ValueError("question text overlaps external and development benchmarks")
    unique = Counter(next(iter(splits)) for splits in partitions.values())
    if not unique["dev"] or not unique["internal"] or (external_models and not unique["external"]):
        raise ValueError("a requested partition contains no distinct questions")
    return {"seed": seed, "cells": cells, "unique_questions": dict(unique)}


def load_episodes(manifest: dict, processed: Path, split: str) -> list[dict]:
    paths = [processed / cell["file"] for cell in manifest["cells"]
             if any(item["split"] == split for item in cell["items"])]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} legacy raw dumps, first: {missing[0]}")
    episodes = []
    for cell in manifest["cells"]:
        items = cell["items"]
        if not any(item["split"] == split for item in items):
            continue
        raw = read_json(processed / cell["file"])["raw"]
        if len(raw[KEEP]) != len(items) or len(raw[RERUN]) != len(items):
            raise ValueError(f"question count mismatch: {cell['file']}")
        for qi, item in enumerate(items):
            if item["split"] != split:
                continue
            keep_reps, rerun_reps = raw[KEEP][qi], raw[RERUN][qi]
            if len(keep_reps) != cell["replicates"] or len(rerun_reps) != cell["replicates"]:
                raise ValueError(f"replicate count mismatch: {cell['file']} question {qi}")
            for ri, (keep, rerun) in enumerate(zip(keep_reps, rerun_reps, strict=True)):
                keep, rerun = np.asarray(keep, float), np.asarray(rerun, float)
                if keep.shape != (11, item["options"]) or rerun.shape != keep.shape:
                    raise ValueError(f"state shape mismatch: {cell['file']} question {qi}")
                kept = vote_summary(votes_from_scores(keep), item["options"])
                replaced = vote_summary(votes_from_scores(rerun), item["options"])
                scores = np.sort(keep, axis=1)
                keep_correct = int(kept["winner"] == 0)
                episodes.append({
                    **kept, "question": item["question"], "pair": cell["pair"],
                    "benchmark": cell["benchmark"], "keep": keep_correct,
                    "gain": int(replaced["winner"] == 0) - keep_correct,
                    "score_gap": float(np.mean(scores[:, -1] - scores[:, -2])),
                    "calls": len(keep), "id": digest([cell["file"], qi, ri]),
                })
    if not episodes:
        raise ValueError(f"no episodes in {split}")
    return episodes


def weights_for_budget(values: np.ndarray, budget: int) -> np.ndarray:
    """Expected weights under uniform tie-breaking at the budget boundary."""
    if not budget:
        return np.zeros(len(values))
    cutoff = np.partition(values, len(values) - budget)[len(values) - budget]
    above = values > cutoff
    tied = values == cutoff
    return above + tied * ((budget - above.sum()) / tied.sum())


def masks(rows: list[dict], threshold: float) -> dict[str, np.ndarray]:
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["margin"] is not None:
            groups[row["pair"]].append(i)
    result = {name: np.zeros(len(rows)) for name in POLICIES}
    for group in groups.values():
        sub = [rows[i] for i in group]
        gate = np.array([row["margin"] <= threshold for row in sub])
        budget = int(gate.sum())
        result["margin"][group] = gate
        result["random"][group] = budget / len(group)
        ranks = {
            "entropy": [x["entropy"] for x in sub],
            "disagreement": [1 - x["agreement"] if x["agreement"] is not None else -1 for x in sub],
            "score_gap": [-x["score_gap"] for x in sub],
            "oracle": [x["gain"] for x in sub],
        }
        for policy, rank in ranks.items():
            result[policy][group] = weights_for_budget(np.asarray(rank), budget)
    return result


def fit(rows: list[dict], thresholds=THRESHOLDS) -> dict:
    gain = np.array([row["gain"] for row in rows])
    trials = []
    for threshold in thresholds:
        weights = masks(rows, threshold)
        trials.append((float((weights["margin"] - weights["random"]) @ gain / len(rows)),
                       -int(weights["margin"].sum()), -threshold))
    objective, neg_count, neg_threshold = max(trials)
    return {"threshold": -neg_threshold, "interventions": -neg_count, "gain_over_random": objective}


def evaluate(rows: list[dict], threshold: float, draws: int, seed: int) -> dict:
    keep = np.array([row["keep"] for row in rows])
    gain = np.array([row["gain"] for row in rows])
    calls = np.array([row["calls"] for row in rows])
    cluster = [row["question"] for row in rows]
    policies = masks(rows, threshold)
    policies["keep"] = np.zeros(len(rows))
    policies["rerun_all"] = np.ones(len(rows))
    gate = policies["margin"]
    metrics = {}
    for name, weights in policies.items():
        contrast = (gate - weights) * gain
        rescue = float(weights @ (gain == 1))
        breaks = float(weights @ (gain == -1))
        extra_calls = float(weights @ calls)
        metrics[name] = {
            "accuracy": float(np.mean(keep + weights * gain)),
            "interventions": float(weights.sum()),
            "rescue": rescue, "break": breaks,
            "extra_calls": extra_calls,
            "reported_input_tokens": (float(weights @ np.array([r["input_tokens"] for r in rows]))
                                      if all(r.get("input_tokens") is not None for r in rows) else None),
            "reported_output_tokens": (float(weights @ np.array([r["output_tokens"] for r in rows]))
                                       if all(r.get("output_tokens") is not None for r in rows) else None),
            "calls_per_net_correction": extra_calls / (rescue - breaks) if rescue > breaks else None,
            "gate_minus_policy": float(contrast.mean()),
            "ci95_conditional_on_evaluated_policies": paired_bootstrap(contrast, cluster, draws, seed),
        }
    return {"episodes": len(rows), "unique_questions": len(set(cluster)), "policies": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "evaluate"))
    parser.add_argument("--out", type=Path, required=True, help="new run directory")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables")
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--external-models", nargs="+", default=["mistral", "phi4", "deepseek"])
    parser.add_argument("--external-benchmarks", nargs="+", default=["arc", "commonsenseqa", "mmlu"])
    parser.add_argument("--split", choices=("internal", "external"), default="external")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    manifest_path = args.out / "manifest.json"
    fit_path = args.out / "fit.json"
    if args.stage == "prepare":
        manifest = prepare(args.tables, args.seed, args.external_models, args.external_benchmarks)
        if manifest_path.exists() and read_json(manifest_path) != manifest:
            parser.error("manifest already exists with different settings; use a new run directory")
        write_json(manifest_path, manifest)
        print(manifest["unique_questions"])
    else:
        manifest = read_json(manifest_path)
        manifest_hash = digest(manifest)
        if args.stage == "fit":
            result = fit(load_episodes(manifest, args.processed, "dev"))
            result["manifest_sha256"] = manifest_hash
            if fit_path.exists() and read_json(fit_path) != result:
                parser.error("fit already exists with a different result; use a new run directory")
            write_json(fit_path, result)
        else:
            frozen = read_json(fit_path)
            if manifest_hash != frozen["manifest_sha256"]:
                parser.error("manifest differs from the frozen fit")
            rows = load_episodes(manifest, args.processed, args.split)
            threshold = frozen["threshold"]
            result = {
                "manifest_sha256": manifest_hash, "fit_sha256": digest(frozen),
                "split": args.split, "threshold": threshold,
                "pooled": evaluate(rows, threshold, args.bootstrap, args.seed),
                "by_pair": {
                    pair: evaluate([r for r in rows if r["pair"] == pair], threshold, args.bootstrap, args.seed)
                    for pair in sorted({r["pair"] for r in rows})
                },
                "budget_curve": [
                    {"threshold": cut, **evaluate(rows, cut, 0, args.seed)}
                    for cut in THRESHOLDS
                ],
            }
            write_json(args.out / f"{args.split}.json", result)
        print(args.out)


if __name__ == "__main__":
    main()
