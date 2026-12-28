"""Score two independent rationale annotations and reveal treatment labels."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .analyze import estimate
from .common import read_json, write_json


def labels(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        ratings = list(csv.DictReader(handle))
    result = {row["annotation_id"]: row for row in ratings}
    if len(result) != len(ratings):
        raise ValueError(f"duplicate annotation ID in {path}")
    return result


def agreement(pairs: list[tuple[str, str]], allowed: set[str]) -> dict:
    complete = [(a, b) for a, b in pairs if a and b]
    invalid = {label for pair in complete for label in pair} - allowed
    if invalid:
        raise ValueError(f"unknown rating labels: {sorted(invalid)}")
    n = len(complete)
    if not n:
        return {"paired_ratings": 0, "agreement": None, "cohen_kappa": None}
    first = Counter(a for a, _ in complete)
    second = Counter(b for _, b in complete)
    observed = sum(a == b for a, b in complete) / n
    expected = sum(first[label] * second[label] for label in allowed) / n ** 2
    return {"paired_ratings": n, "agreement": observed,
            "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rater", type=Path, nargs=2, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    a, b = [labels(path) for path in args.rater]
    key = {row["annotation_id"]: row for row in read_json(args.key)}
    if set(a) != set(key) or set(b) != set(key):
        parser.error("both rater files must preserve every ID in the annotation key")
    fields = {"has_specific_claim_uptake": {"yes", "no", "unclear"},
              "claim_validity": {"valid", "invalid", "unclear", "none"}}
    scored = {}
    for field, allowed in fields.items():
        pairs = [(a[i][field].strip().lower(), b[i][field].strip().lower()) for i in key]
        scored[field] = agreement(pairs, allowed)
    per_arm = defaultdict(list)
    by_question = defaultdict(dict)
    for i, record in key.items():
        uptake = [r[i]["has_specific_claim_uptake"].strip().lower() for r in (a, b)]
        if not all(uptake):
            continue
        label = dict(record, key=record["question_key"])
        consensus = int(uptake == ["yes", "yes"])
        per_arm[record["arm"]].append((label, consensus))
        by_question[record["question_key"]][record["arm"]] = (label, consensus)
    contrasts = {}
    for base in ("answer_neutral", "placebo_neutral"):
        question_rows = [q for q in by_question.values() if base in q and "rationale_neutral" in q]
        contrasts[f"rationale_neutral_minus_{base}"] = estimate(
            [q["rationale_neutral"][1] - q[base][1] for q in question_rows],
            [q[base][0] for q in question_rows], args.bootstrap, args.seed,
        )
    write_json(args.out, {
        "rater_agreement": scored,
        "both_raters_yes_by_arm": {
            arm: estimate([v for _, v in rows], [r for r, _ in rows], args.bootstrap, args.seed)
            for arm, rows in per_arm.items()
        },
        "paired_claim_uptake_contrasts": contrasts,
    })
    print(args.out)


if __name__ == "__main__":
    main()
