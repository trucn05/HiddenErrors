"""Fit and test a frozen gate using new factorial runs with disjoint questions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .analyze import load_run
from .common import digest, read_json, vote_summary, write_json
from .gate import evaluate, fit


def load_cells(paths: list[Path]) -> tuple[list[dict], dict]:
    rows = []
    panels = {}
    models, benchmarks, counts, keys, row_ids, settings = (set() for _ in range(6))
    for path in paths:
        spec, records = load_run(path)
        if spec["mode"] != "factorial":
            raise ValueError("gate replay requires factorial cells")
        settings.add((spec["version"], spec["topology"]))
        models.update(agent["model"] for agent in spec["agents"])
        profile = digest(spec["agents"])[:12]
        panels[profile] = spec["agents"]
        n = len(spec["agents"])
        counts.add(n)
        for row in records:
            pair = f"{profile}/{row['benchmark']}"
            key = (pair, row["key"], row["replicate"])
            if key in row_ids:
                raise ValueError("same model panel, question and replicate appears in multiple cell files")
            row_ids.add(key)
            keys.add(row["key"])
            benchmarks.add(row["benchmark"])
            base = row["arms"]["shared_no_peer"]
            rerun = row["arms"]["separate_no_peer"]
            kept, replaced = [
                vote_summary(np.array([reply["vote"] for reply in arm]), len(row["options"]), row["truth"])
                for arm in (base, rerun)
            ]
            correct = int(kept["winner"] == row["truth"])
            gap = np.sort([reply["scores"] for reply in base], axis=1)
            telemetry = [reply["usage"] for reply in row["arms"]["initial_separate"] + rerun]
            full_usage = all(u and u["requests_with_token_usage"] == u["requests"] for u in telemetry)
            rows.append({
                **kept, "question": row["key"], "pair": pair, "keep": correct,
                "gain": int(replaced["winner"] == row["truth"]) - correct, "calls": 2 * n,
                "score_gap": float(np.mean(gap[:, -1] - gap[:, -2])),
                "input_tokens": sum(u["input_tokens_reported"] for u in telemetry) if full_usage else None,
                "output_tokens": sum(u["output_tokens_reported"] for u in telemetry) if full_usage else None,
            })
    return rows, {
        "questions": sorted(keys), "models": sorted(models), "benchmarks": sorted(benchmarks),
        "agent_counts": sorted(counts), "settings": [list(s) for s in sorted(settings)], "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--db", nargs="+", required=True, type=Path)
    parser.add_argument("--fit", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split", choices=("internal", "external"), default="external")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--practical-threshold-pp", type=float, default=5.0,
                        help="minimum meaningful gate-minus-RANDOM difference, frozen at fit")
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    if args.bootstrap < 0 or not 0 <= args.practical_threshold_pp <= 100:
        parser.error("bootstrap must be nonnegative and the practical threshold must be in [0, 100]")
    rows, population = load_cells(args.db)
    if args.stage == "fit":
        thresholds = sorted({d / m for m in range(1, max(population["agent_counts"]) + 1)
                             for d in range(m + 1)})
        result = {**fit(rows, thresholds), "development": population, "threshold_grid": thresholds,
                  "practical_threshold_pp": args.practical_threshold_pp}
        if args.fit.exists() and read_json(args.fit) != result:
            parser.error("this fit is frozen; use a new file for a new fit")
        write_json(args.fit, result)
        print(args.fit)
        return

    if args.out is None:
        parser.error("evaluate requires --out")
    if args.fit.resolve() == args.out.resolve():
        parser.error("--out must differ from the frozen --fit")
    frozen = read_json(args.fit)
    dev = frozen["development"]
    if set(population["questions"]) & set(dev["questions"]):
        parser.error("evaluation question text appears in development")
    if args.split == "external":
        for key in ("models", "benchmarks"):
            if set(population[key]) & set(dev[key]):
                parser.error(f"external evaluation shares development {key}")
    threshold = frozen["threshold"]
    print(f"evaluating frozen threshold {threshold}")
    pooled = evaluate(rows, threshold, args.bootstrap, args.seed)
    main = pooled["policies"]["random"]
    point_pp = 100 * main["gate_minus_policy"]
    interval_pp = [100 * endpoint for endpoint in main["ci95_conditional_on_evaluated_policies"]]
    result = {
        "fit_sha256": digest(frozen), "split": args.split, "target": population,
        "development": dev, "threshold": threshold,
        "pooled": pooled,
        "practical_effect": {
            "minimum_pp": frozen["practical_threshold_pp"], "point_pp": point_pp, "ci95_pp": interval_pp,
            "point_meets_minimum": point_pp >= frozen["practical_threshold_pp"],
        },
        "by_pair": {
            pair: evaluate([r for r in rows if r["pair"] == pair], threshold, args.bootstrap, args.seed)
            for pair in sorted({r["pair"] for r in rows})
        },
        "budget_curve_descriptive": [
            {"threshold": cut, **evaluate(rows, cut, 0, args.seed)} for cut in frozen["threshold_grid"]
        ],
    }
    write_json(args.out, result)
    print(args.out)


if __name__ == "__main__":
    main()
