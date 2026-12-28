"""Analyze complete paired runs and export rationale-annotation samples."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from .collect import FACTORIAL, RATIONALE, REPAIR, realized_repair
from .common import digest, directional, paired_bootstrap, vote_summary, write_json


def load_run(path: Path) -> tuple[dict, list[dict]]:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        protocol, = db.execute("SELECT value FROM metadata WHERE name='protocol'").fetchone()
        rows = [json.loads(raw) for (raw,) in db.execute("SELECT value FROM episodes ORDER BY id")]
    spec = json.loads(protocol)
    if not rows:
        raise ValueError(f"{path} has no completed episodes")
    by_question = defaultdict(set)
    for row in rows:
        by_question[row["key"]].add(row["replicate"])
    required = set(range(spec["replicates"]))
    if any(seeds != required for seeds in by_question.values()):
        raise ValueError(f"{path} contains an incomplete question")
    if expected := spec.get("questions"):
        if len(by_question) != expected:
            raise ValueError(f"{path} has {len(by_question)} of {expected} planned questions")
    return spec, rows


def estimate(values, rows, draws: int, seed: int) -> dict:
    values = np.asarray(values, float)
    valid = np.isfinite(values)
    if not valid.any():
        return {"mean": None, "episodes": 0, "questions": 0, "ci95": []}
    keys = np.array([row["key"] for row in rows])[valid]
    return {
        "mean": float(values[valid].mean()), "episodes": int(valid.sum()),
        "questions": len(set(keys)), "ci95": paired_bootstrap(values[valid], keys, draws, seed),
    }


def summaries(rows: list[dict]) -> list[dict]:
    return [
        {
            **row, "scores": {
                arm: vote_summary(np.array([x["vote"] for x in replies]), len(row["options"]), row["truth"])
                for arm, replies in row["arms"].items()
            },
        }
        for row in rows
    ]


def accuracy(row: dict, arm: str) -> int:
    return int(row["scores"][arm]["winner"] == row["truth"])


def direction(rows, before: str, after: str, draws: int, seed: int) -> dict:
    parts = [
        directional(row["scores"][before]["winner"], row["scores"][after]["winner"], row["truth"])
        for row in rows
    ]
    return {key: estimate([part[key] for part in parts], rows, draws, seed) for key in parts[0]}


def dependency_moments(rows, arm: str, *, omit_abstentions: bool = False) -> np.ndarray:
    """One numerator/denominator per question, conformed across arms."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["key"], row.get("cell", ""))].append(
            (row["truth"], [x["vote"] for x in row["arms"][arm]])
        )
    terms = defaultdict(lambda: np.zeros(2))
    for (key, _), observations in groups.items():
        truth, votes = (np.asarray(x) for x in zip(*observations, strict=True))
        totals = terms[key]
        if omit_abstentions:
            # Complete-replicate sensitivity. This changes the sampled population.
            valid = np.all(votes >= 0, axis=1)
            truth, votes = truth[valid], votes[valid]
        if len(votes) < 2:
            continue
        # Display mappings can differ across replicates. Compare each vote to
        # its own displayed truth, preserving agent slot across replicates.
        errors = (votes != truth[:, None]).astype(float)
        cov = np.cov(errors, rowvar=False)
        sds = np.sqrt(cov.diagonal())
        totals += [cov.sum() - cov.trace(), sds.sum() ** 2 - np.square(sds).sum()]
    return np.asarray([terms[key] for key in sorted(terms)])


def pooled_dependence(terms: np.ndarray) -> float | None:
    numerator, denominator = terms.sum(axis=0)
    return float(numerator / denominator) if denominator > 1e-12 else None


def dependence_contrast(terms: dict, contrast: dict, draws: int, seed: int) -> dict:
    def stat(indices):
        values = {arm: pooled_dependence(terms[arm][indices]) for arm in contrast}
        return sum(contrast[arm] * value for arm, value in values.items()) if None not in values.values() else None

    n = len(next(iter(terms.values())))
    point = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    sampled = [stat(rng.integers(n, size=n)) for _ in range(draws)] if n > 1 else []
    valid = [x for x in sampled if x is not None]
    return {"estimate": point, "valid_bootstraps": len(valid),
            "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if valid else []}


def cost(rows, arm: str) -> dict:
    keys = ("requests", "requests_with_token_usage", "input_tokens_reported", "output_tokens_reported")
    replies = [reply for row in rows for reply in row["arms"][arm]]
    records = [r["usage"] for r in replies if r.get("usage") is not None]
    return {
        "logical_agent_responses": len(replies),
        "responses_with_request_telemetry": len(records),
        **{key: sum(record[key] for record in records) for key in keys},
    }


def arm_summary(rows, arms, draws: int, seed: int):
    answer_metrics = ("agreement", "margin", "wrong_collision", "valid_votes",
                      "correct_majority", "plurality_dispersion_win")
    terms = {arm: dependency_moments(rows, arm) for arm in arms}
    results = {}
    for arm in arms:
        d = terms[arm]
        results[arm] = {
            "accuracy": estimate([accuracy(row, arm) for row in rows], rows, draws, seed),
            **{metric: estimate([row["scores"][arm][metric] for row in rows], rows, draws, seed)
               for metric in answer_metrics},
            "individual_slot_accuracy": np.mean([
                [reply["vote"] == row["truth"] for reply in row["arms"][arm]] for row in rows
            ], axis=0).tolist(),
            "D_abstentions_as_errors": pooled_dependence(d),
            "D_complete_replicates_only": pooled_dependence(dependency_moments(rows, arm, omit_abstentions=True)),
            "questions_with_estimable_D": int((d[:, 1] > 1e-12).sum()),
            "cost": cost(rows, arm),
        }
    return results, terms


def conditional_geometry(rows, before: str, after: str, draws: int, seed: int) -> dict:
    groups = defaultdict(list)
    same_correct = flips_same_correct = checked = 0
    for row in rows:
        a, b = [row["scores"][arm] for arm in (before, after)]
        n = len(row["arms"][before])
        if a["valid_votes"] == b["valid_votes"] == n and a["winner"] >= 0:
            original = np.array([x["vote"] for x in row["arms"][before]])
            new = np.array([x["vote"] for x in row["arms"][after]])
            reach = int((original != new).sum())
            critical = (int(round(a["margin"] * n)) + 1) // 2
            if reach < critical and a["winner"] != b["winner"]:
                raise AssertionError("vote changes below critical reach altered a qualified decision")
            checked += 1
        if a["valid_votes"] == b["valid_votes"] == n and a["correct_votes"] == b["correct_votes"]:
            same_correct += 1
            flips_same_correct += int((a["winner"] == row["truth"]) != (b["winner"] == row["truth"]))
        m = a["margin"]
        if m is not None:
            groups["low" if m <= 1 / 3 else "medium" if m <= 2 / 3 else "high"].append(row)
    return {
        "critical_reach_check_episodes": checked,
        "fixed_correct_vote_count_episodes": same_correct,
        "accuracy_flips_at_fixed_correct_vote_count": flips_same_correct,
        "direction_by_pre_peer_margin": {
            label: direction(group, before, after, draws, seed) for label, group in groups.items()
        },
    }


def contrast_summary(rows, contrasts, terms, draws, seed):
    result = {}
    for label, contrast in contrasts.items():
        scores = {}
        for metric in ("accuracy", "agreement", "wrong_collision", "correct_majority", "plurality_dispersion_win"):
            values = []
            for row in rows:
                arm_values = [accuracy(row, a) if metric == "accuracy" else row["scores"][a][metric]
                              for a in contrast]
                values.append(np.nan if None in arm_values else
                              sum(w * v for w, v in zip(contrast.values(), arm_values, strict=True)))
            scores[metric] = estimate(values, rows, draws, seed)
        scores["D_abstentions_as_errors"] = dependence_contrast(terms, contrast, draws, seed)
        result[label] = scores
    return result


def factorial(rows, protocol, draws, seed):
    arm_stats, terms = arm_summary(rows, FACTORIAL, draws, seed)
    sn, sp, hn, hp = FACTORIAL
    contrasts = {
        "shared_minus_separate_without_peer": {hn: 1, sn: -1},
        "shared_minus_separate_with_peer": {hp: 1, sp: -1},
        "peer_minus_no_peer_with_separate": {sp: 1, sn: -1},
        "peer_minus_no_peer_with_shared": {hp: 1, hn: -1},
        "evidence_by_peer_interaction": {hp: 1, hn: -1, sp: -1, sn: 1},
    }
    result = {
        "arms": arm_stats,
        "contrasts": contrast_summary(rows, contrasts, terms, draws, seed),
        "directional": {
            label: direction(rows, a, b, draws, seed)
            for label, a, b in [
                ("shared_vs_separate_without_peer", sn, hn), ("shared_vs_separate_with_peer", sp, hp),
                ("peer_vs_no_peer_with_separate", sn, sp), ("peer_vs_no_peer_with_shared", hn, hp),
            ]
        },
        "geometry": {
            arm: conditional_geometry(rows, f"initial_{arm.split('_')[0]}", arm, draws, seed)
            for arm in FACTORIAL
        },
    }
    baseline_groups = defaultdict(list)
    for row in rows:
        baseline = row["scores"]["initial_no_evidence"]
        margin = baseline["margin"]
        if margin is not None:
            low_margin = "low_margin" if margin <= 1 / 3 else "higher_margin"
            correct = "correct" if baseline["winner"] == row["truth"] else "incorrect"
            baseline_groups[f"{low_margin}/{correct}"].append(row)
    result["effects_by_pre_evidence_state"] = {
        group: {
            "shared_vs_separate_without_peer": direction(data, sn, hn, draws, seed),
            "peer_vs_no_peer_with_shared": direction(data, hn, hp, draws, seed),
        }
        for group, data in baseline_groups.items()
    }
    if protocol["repair"]:
        repair = {}
        for arm in FACTORIAL:
            control = f"{arm}/repeat"
            repair[arm] = {}
            for action in REPAIR:
                realized = realized_repair(arm, action)
                name = f"{arm}/{realized}"
                repair[arm][action] = {
                    "realized_action": realized,
                    "vs_origin": direction(rows, arm, name, draws, seed),
                    "vs_same_budget_repeat": direction(rows, control, name, draws, seed),
                    "cost": cost(rows, name),
                }
        result["repair"] = repair
        action = {"hide_peer": (sp, hp), "separate_evidence": (hn, hp)}
        result["repair_effect_heterogeneity"] = {
            name: estimate([
                (accuracy(row, f"{b}/{name}") - accuracy(row, f"{b}/repeat"))
                - (accuracy(row, f"{a}/{name}") - accuracy(row, f"{a}/repeat"))
                for row in rows
            ], rows, draws, seed)
            for name, (a, b) in action.items()
        }
    return result


def conformity(row, arm: str, *, correct_only: bool = False) -> float:
    peers = row["exposures"]["donors"]
    eligible = [
        i for i, p in enumerate(peers) if p["leader"] >= 0
        and 0 <= row["arms"]["initial"][i]["vote"] != p["leader"]
        and (not correct_only or row["arms"]["initial"][i]["vote"] == row["truth"])
    ]
    return (float(np.mean([row["arms"][arm][i]["vote"] == peers[i]["leader"] for i in eligible]))
            if eligible else np.nan)


def donor_phrase_overlap(row, arm: str) -> float:
    def phrases(text):
        words = re.findall(r"\b\w+\b", text.casefold())
        return set(zip(words, words[1:], words[2:]))

    overlaps = []
    for donor, before, after in zip(row["exposures"]["donors"], row["arms"]["initial"],
                                   row["arms"][arm], strict=True):
        if not (donor["rationale"] and before["rationale"] and after["rationale"]):
            continue
        introduced = phrases(donor["rationale"]) - phrases(before["rationale"])
        if introduced:
            overlaps.append(len(phrases(after["rationale"]) & introduced) / len(introduced))
    return float(np.mean(overlaps)) if overlaps else np.nan


def rationale(rows, draws, seed):
    arm_stats, terms = arm_summary(rows, RATIONALE, draws, seed)
    contrasts = {
        "real_rationale_vs_answer_neutral": {"rationale_neutral": 1, "answer_neutral": -1},
        "real_rationale_vs_placebo_neutral": {"rationale_neutral": 1, "placebo_neutral": -1},
        "pressure_with_answer_only": {"answer_pressure": 1, "answer_neutral": -1},
        "rationale_by_pressure": {"rationale_pressure": 1, "answer_pressure": -1,
                                  "rationale_neutral": -1, "answer_neutral": 1},
    }
    phrases = {
        arm: np.array([donor_phrase_overlap(row, arm) for row in rows]) for arm in RATIONALE
    }
    return {
        "arms": arm_stats, "contrasts": contrast_summary(rows, contrasts, terms, draws, seed),
        "donor_rationale_coverage": estimate([
            np.mean([bool(peer["rationale"]) for peer in row["exposures"]["donors"]]) for row in rows
        ], rows, draws, seed),
        "novel_donor_trigram_overlap": {
            "by_arm": {arm: estimate(values, rows, draws, seed) for arm, values in phrases.items()},
            "neutral_rationale_minus_placebo": estimate(
                phrases["rationale_neutral"] - phrases["placebo_neutral"], rows, draws, seed),
        },
        "initial_dissenters_switching_to_peer_leader": {
            arm: estimate([conformity(row, arm) for row in rows], rows, draws, seed) for arm in RATIONALE
        },
        "initially_correct_dissenters_switching_to_wrong_peer_leader": {
            arm: estimate([conformity(row, arm, correct_only=True) for row in rows], rows, draws, seed)
            for arm in RATIONALE
        },
        "direction_vs_answer_neutral": {
            arm: direction(rows, "answer_neutral", arm, draws, seed) for arm in RATIONALE if arm != "answer_neutral"
        },
    }


def export_annotation(rows: list[dict], out: Path, n: int, seed: int) -> None:
    # Exactly one randomly selected recipient from a question. Include all six
    # post responses for that recipient as separate blinded, shuffled rows.
    rng = np.random.default_rng(seed)
    by_question = defaultdict(list)
    for row in rows:
        by_question[row["key"]].append(row)
    public, key = [], []
    selected = rng.permutation(sorted(by_question))[:n]
    for q in selected:
        group = by_question[q]
        row = group[int(rng.integers(len(group)))]
        i = int(rng.integers(len(row["arms"]["initial"])))
        donor = row["exposures"]["donors"][i]
        for arm in RATIONALE:
            code = digest([seed, q.item(), row["replicate"], i, arm])[:16]
            before, after = [row["arms"][a][i] for a in ("initial", arm)]
            public.append({
                "annotation_id": code, "question": row["question"], "options": json.dumps(row["options"]),
                "donor_vote_index": donor["vote"], "donor_candidate_claim_text": donor["rationale"],
                "rationale_before": before["rationale"], "rationale_after": after["rationale"],
                "has_specific_claim_uptake": "", "claim_validity": "", "quoted_evidence": "",
            })
            key.append({"annotation_id": code, "arm": arm, "question_key": row["key"],
                        "vote_before": before["vote"], "vote_after": after["vote"], "truth": row["truth"]})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(public[0]))
        writer.writeheader()
        writer.writerows(public[i] for i in rng.permutation(len(public)))
    write_json(out.with_suffix(".key.json"), key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--annotation-questions", type=int, default=60)
    args = parser.parse_args()
    if args.bootstrap < 0 or args.annotation_questions < 1:
        parser.error("bootstrap must be nonnegative and annotation questions positive")
    if len({path.resolve() for path in args.db}) != len(args.db):
        parser.error("--db includes the same file more than once")
    runs = [load_run(path) for path in args.db]
    protocol = runs[0][0]
    design_fields = ("version", "mode", "repair", "topology", "replicates")
    if any(any(spec[k] != protocol[k] for k in design_fields)
           or len(spec["agents"]) != len(protocol["agents"]) for spec, _ in runs):
        parser.error("pool only cells with the same design, topology, panel size and replicate count")
    raw, seen = [], set()
    for i, (spec, records) in enumerate(runs):
        profile = digest(spec["agents"])
        for row in records:
            key = (profile, row["key"], row["replicate"])
            if key in seen:
                parser.error("duplicate question/replicate for the same panel profile")
            seen.add(key)
            raw.append(dict(row, cell=i))
    rows = summaries(raw)
    if protocol["mode"] == "factorial":
        results = factorial(rows, protocol, args.bootstrap, args.seed)
    else:
        results = rationale(rows, args.bootstrap, args.seed)
    if args.annotation:
        if protocol["mode"] != "rationale":
            parser.error("annotation export requires a rationale run")
        export_annotation(rows, args.annotation, args.annotation_questions, args.seed)
    write_json(args.out, {
        "protocol": protocol, "cell_protocols": [spec for spec, _ in runs],
        "episodes": len(rows), "questions": len({r["key"] for r in rows}),
        "definitions": {"D": "pooled within-question replicate error correlation", "G": "within-state vote agreement",
                        "wrong_collision": "agreement among pairs of wrong valid votes"},
        **results,
    })
    print(args.out)


if __name__ == "__main__":
    main()
