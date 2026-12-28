"""Compare margin associations on questions and replicates shared by panels."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .analyze import load_run, summaries
from .common import directional, write_json


def slopes(margin, change, gain):
    supported = np.isfinite(margin)
    x, y, z = margin[supported], change[supported], gain[supported]
    if len(x) < 2:
        return np.full(3, np.nan)
    centered = x - x.mean()
    variance = centered @ centered
    if variance <= 0:
        return np.full(3, np.nan)
    s, b = centered @ y / variance, centered @ z / variance
    return np.array([s, b, abs(s) - abs(b)])


def panel_response(rows, keys, comparison):
    columns = []
    for key in keys:
        row = rows[key]
        before, after = [row["scores"][arm] for arm in comparison]
        change = directional(before["winner"], after["winner"], row["truth"])
        columns.append((before["margin"], change["change"], change["gain"]))
    return np.asarray(columns, float).T


def interval(sample):
    valid = sample[np.isfinite(sample)]
    return np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else []


def describe(point, sample):
    return {
        label: {"estimate": float(x) if np.isfinite(x) else None, "ci95": interval(sample[:, i])}
        for i, (label, x) in enumerate(zip(("susceptibility", "signed_benefit", "absolute_slope_gap"), point))
    }


def compare(runs: list, arms: tuple, draws: int, seed: int) -> dict:
    by_panel = [{(r["key"], r["replicate"]): r for r in summaries(rows)} for _, rows in runs]
    keys = sorted(set.intersection(*(set(panel) for panel in by_panel)))
    if not keys:
        raise ValueError("panels have no common question/replicate episodes")
    if any(panel[key]["options"] != by_panel[0][key]["options"] or
           panel[key]["truth"] != by_panel[0][key]["truth"] for panel in by_panel[1:] for key in keys):
        raise ValueError("display conditions or answer keys differ across panels")
    groups = {}
    for i, (question, _) in enumerate(keys):
        groups.setdefault(question, []).append(i)
    clusters = list(groups.values())
    if len(clusters) < 2:
        draws = 0
    rng = np.random.default_rng(seed)
    samples = [np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
               for _ in range(draws)]
    points, estimates = [], []
    for panel in by_panel:
        a = panel_response(panel, keys, arms)
        points.append(slopes(*a))
        estimates.append(np.array([slopes(*a[:, i]) for i in samples]).reshape(-1, 3))
    return {
        "baseline_arm": arms[0], "target_arm": arms[1], "common_episodes": len(keys),
        "common_questions": len(clusters),
        "panels": [{
            "protocol": spec, "slopes": describe(points[i], estimates[i]),
            "contrast_vs_first_panel": describe(points[i] - points[0], estimates[i] - estimates[0]),
        } for i, (spec, _) in enumerate(runs)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", nargs="+", type=Path, required=True)
    parser.add_argument("--contrast", choices=("gate", "peer-separate", "peer-shared"), default="gate")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    if len(args.db) < 2 or args.bootstrap < 0:
        parser.error("need at least two panels and nonnegative bootstrap draws")
    runs = [load_run(path) for path in args.db]
    if any(spec["mode"] != "factorial" for spec, _ in runs):
        parser.error("all panels must use the factorial protocol")
    arms = {
        "gate": ("shared_no_peer", "separate_no_peer"),
        "peer-separate": ("separate_no_peer", "separate_peer"),
        "peer-shared": ("shared_no_peer", "shared_peer"),
    }[args.contrast]
    write_json(args.out, compare(runs, arms, args.bootstrap, args.seed))
    print(args.out)


if __name__ == "__main__":
    main()
