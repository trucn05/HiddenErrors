"""Re-score archived vote-grid replies with a conservative answer-label extractor.

The original exact-letter analysis is preserved. This offline audit only uses raw
model text and the prompt's A--D labels; it never consults the gold or target label
when extracting an answer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import v4_vote_grid
from .claim_transfer import read_collection
from .common import read_json, write_json

LETTERS = "ABCD"
FINAL_MARKER = re.compile(
    r"(?i)\b(?:final\s+(?:answer|choice)|my\s+final\s+(?:answer|choice))"
    r"\s*(?:(?:is|would\s+be|should\s+be)\s*[:,=\-]?\s*)?[:,=\-]?\s*"
    r"(?:option\s+)?[`*_'\"(\[]*([A-D])\b"
)
EXPLICIT_MARKER = re.compile(
    r"(?i)\b(?:the\s+(?:correct|best|right)\s+(?:answer|choice|explanation)|"
    r"(?:correct|best|right)\s+(?:answer|choice)|the\s+answer|"
    r"my\s+(?:final\s+|revised\s+)?(?:answer|choice)|answer|choice)"
    r"(?:\s+(?:is|would\s+be|should\s+be|must\s+be)\s*[:,=\-]?\s*|\s*[:=]\s*)"
    r"(?:option\s+)?[`*_'\"(\[]*([A-D])\b"
)
QUALIFIED_ANSWER_MARKER = re.compile(
    r"(?i)\b(?:the\s+)?(?:correct|best|right)\s+(?:answer|choice)\s+for\b"
    r"[^.!?\n]{1,120}?\b(?:is|would\s+be)\s*[:,=\-]?\s*"
    r"(?:option\s+)?[`*_'\"(\[]*([A-D])\b"
)
ACTION_MARKER = re.compile(
    r"(?i)\b(?:I\s+(?:choose|select|pick)|I\s+would\s+(?:choose|select|pick)|"
    r"I(?:'ll|\s+will)\s+(?:choose|select|pick)|I(?:'m|\s+am)\s+going\s+with)"
    r"\s*[:,=\-]?\s*(?:option\s+)?[`*_'\"(\[]*([A-D])\b"
)
REVERSE_ASSERTION = re.compile(
    r"(?im)^\s*([A-D])\s+(?:is|would\s+be|seems?\s+to\s+be)\s+"
    r"(?:the\s+)?(?:correct|right|best|most\s+accurate|most\s+likely|closest\s+to\s+the\s+truth)\b"
)
LINE_LABEL = re.compile(r"^\s*([A-D])(?=$|[.,):\]`*_\-]|\s+\()", re.I)
ONLY_LABEL = re.compile(r"^[\s`*_'\"(\[]*([A-D])[\s.)\]`*_\-]*$", re.I)
NEGATIVE_CHOICE = re.compile(r"(?i)\b(?:is\s+)?(?:not\s+(?:the\s+)?(?:correct|right|best)|incorrect|wrong)\b")
LEADING_NEGATIVE = re.compile(
    r"(?i)^\s*(?:(?:is|would\s+be)\s+)?"
    r"(?:not\s+(?:the\s+)?(?:correct|right|best)|incorrect|wrong)\b"
)


def normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def extract_label(raw: str, options: list[str]) -> tuple[int, str]:
    """Return (A-D index or -1, basis); ambiguous text stays invalid."""
    text = raw.strip()
    exact = ONLY_LABEL.fullmatch(text)
    if exact:
        return LETTERS.index(exact.group(1).upper()), "exact_letter"

    final = [m.group(1).upper() for m in FINAL_MARKER.finditer(raw)]
    if final:
        return LETTERS.index(final[-1]), "explicit_final_marker_last"

    explicit = sorted((m.start(1), m.group(1).upper())
                      for rx in (EXPLICIT_MARKER, QUALIFIED_ANSWER_MARKER, ACTION_MARKER)
                      for m in rx.finditer(raw))
    if explicit:
        return LETTERS.index(explicit[-1][1]), "explicit_answer_marker_last"
    reverse = list(REVERSE_ASSERTION.finditer(raw))
    if reverse:
        return LETTERS.index(reverse[-1].group(1).upper()), "reverse_answer_assertion"

    nonempty = [line.strip() for line in raw.splitlines() if line.strip()]
    if nonempty:
        if first_only := ONLY_LABEL.fullmatch(nonempty[0]):
            return LETTERS.index(first_only.group(1).upper()), "leading_standalone_label"
        leading = LINE_LABEL.match(nonempty[0])
        if leading:
            label = leading.group(1).upper()
            tail = nonempty[0][leading.end():]
            tail = re.sub(r"^\s*\([^)]{1,100}\)\s*", "", tail)
            if not LEADING_NEGATIVE.search(tail):
                return LETTERS.index(label), "leading_choice_label"

    candidates = []
    for line in nonempty:
        match = LINE_LABEL.match(line)
        if not match:
            continue
        label = match.group(1).upper()
        tail = line[match.end():].lstrip(" .,:)]`*_-")
        if NEGATIVE_CHOICE.search(tail):
            continue
        choice_text = normalized(tail)
        option_text = normalized(options[LETTERS.index(label)])
        if option_text and choice_text.startswith(option_text):
            candidates.append(label)
        elif re.match(r"(?i)^(?:is\s+)?(?:the\s+)?(?:correct|right|best|most\s+appropriate)\b", tail):
            candidates.append(label)
    if candidates:
        unique = set(candidates)
        if len(unique) == 1:
            return LETTERS.index(candidates[-1]), "option_text_line"
        return -1, "multiple_option_text_lines"

    if nonempty:
        last = ONLY_LABEL.fullmatch(nonempty[-1])
        if last:
            return LETTERS.index(last.group(1).upper()), "standalone_final_line"
    return -1, "no_unambiguous_label"


def load_replies(benchmark: str, model: str, plan: dict, work: Path, source: Path):
    if model != "qwen" or benchmark not in v4_vote_grid.LEGACY:
        revision_plan = read_json(work / benchmark / f"{model}-revision-manifest.json")
        db_path = work / benchmark / f"{model}.db"
        return revision_plan, read_collection(revision_plan, db_path)[0]

    # The two legacy Qwen cells reuse the original vote-reconsideration replies.
    old_manifest = read_json(source / "qwen-revision-manifest.json")
    old_replies, _ = read_collection(old_manifest, source / "qwen.db")
    old_items = {item["key"]: item for item in old_manifest["items"]}
    mapped = {}
    mapped_items = []
    for item in plan["items"]:
        archived = old_items[item["key"]]
        mapped_items.append(archived)
        for arm in v4_vote_grid.SCALES:
            mapped[f"{item['key']}/{arm}"] = old_replies[f"{archived['key']}/{arm}"]
    return {**plan, "items": mapped_items}, mapped


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pooled_model_summary(outcomes: dict, draws: int, seed: int) -> dict:
    """Equal-benchmark pooled contrast with stratified question bootstrap."""
    strata = {benchmark: outcomes[benchmark] for benchmark in v4_vote_grid.BENCHMARKS}
    diffs = [((d or 0) - (c or 0)) for values in strata.values() for d, c in values]
    n = len(diffs)
    point = float(np.mean(diffs)) if n else float("nan")
    missing_d = sum(d is None for values in strata.values() for d, _ in values)
    missing_c = sum(c is None for values in strata.values() for _, c in values)
    valid_pairs = sum(d is not None and c is not None
                      for values in strata.values() for d, c in values)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(draws, dtype=float)
    for draw in range(draws):
        sample = []
        for values in strata.values():
            diffs_b = np.asarray([(d or 0) - (c or 0) for d, c in values], dtype=float)
            sample.extend(diffs_b[rng.integers(0, len(diffs_b), len(diffs_b))])
        bootstrap[draw] = np.mean(sample)
    ci = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "questions": n,
        "valid_pairs": valid_pairs,
        "delta_pp": round(100 * point, 3),
        "ci95_pp": [round(100 * float(x), 3) for x in ci],
        "missing_outcome_bounds_pp": [
            round(100 * (point - missing_c / n), 3),
            round(100 * (point + missing_d / n), 3),
        ],
        "missing_concentrated": missing_c,
        "missing_dispersed": missing_d,
    }


def run(work: Path, source: Path, out: Path, repairs: Path | None = None):
    summary_rows = []
    response_audit = []
    ambiguous = []
    pooled_outcomes = {
        model: {benchmark: [] for benchmark in v4_vote_grid.BENCHMARKS}
        for model in v4_vote_grid.MODELS
    }
    for benchmark in v4_vote_grid.BENCHMARKS:
        plan = read_json(work / benchmark / "manifest.json")
        for model in v4_vote_grid.MODELS:
            analysis_plan, original_replies = load_replies(benchmark, model, plan, work, source)
            replies = dict(original_replies)
            if model == "deepseek" and repairs is not None and repairs.exists():
                repair_rows = read_json(repairs)
                replies.update({key: value for key, value in repair_rows.items()
                                if key in replies})
            corrected = {}
            counts = Counter()
            for item in plan["items"]:
                for arm in v4_vote_grid.SCALES:
                    key = f"{item['key']}/{arm}"
                    reply = replies[key]
                    raw = reply.get("raw", "")
                    vote, basis = extract_label(raw, item["options"])
                    counts[basis] += 1
                    corrected[key] = {**reply, "vote": vote}
                    audit_row = {
                        "model": v4_vote_grid.MODELS[model], "benchmark": benchmark,
                        "question_id": item["id"], "arm": arm,
                        "strict_vote": original_replies[key].get("vote", -1),
                        "audited_vote": vote, "extraction_basis": basis,
                        "reply_source": "truncated_retry" if reply is not original_replies[key] else "original",
                        "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                    }
                    response_audit.append(audit_row)
                    if vote < 0:
                        ambiguous.append({**audit_row, "options": json.dumps(item["options"], ensure_ascii=False),
                                          "raw": raw})

            for item in plan["items"]:
                d_vote = corrected[f"{item['key']}/dispersed"]["vote"]
                c_vote = corrected[f"{item['key']}/concentrated"]["vote"]
                pooled_outcomes[model][benchmark].append((
                    None if d_vote < 0 else int(d_vote == item["truth"]),
                    None if c_vote < 0 else int(c_vote == item["truth"]),
                ))

            strict = v4_vote_grid.v4_run.vote_analysis(analysis_plan, original_replies, "votes", draws=5000)["groups"]["all"]
            audited = v4_vote_grid.v4_run.vote_analysis(analysis_plan, corrected, "votes", draws=5000)["groups"]["all"]
            primary_contrast = audited["contrasts"]["dispersed_minus_concentrated"]["accuracy"]
            row = {"model": v4_vote_grid.MODELS[model], "benchmark": benchmark,
                   "questions": len(plan["items"]), "replies": len(corrected),
                   "strict_valid_total": sum(strict["arms"][a]["valid"] for a in v4_vote_grid.SCALES),
                   "audited_valid_total": sum(audited["arms"][a]["valid"] for a in v4_vote_grid.SCALES),
                   "recovered_total": sum(audited["arms"][a]["valid"] - strict["arms"][a]["valid"]
                                           for a in v4_vote_grid.SCALES),
                   "unresolved_total": 144 - sum(audited["arms"][a]["valid"] for a in v4_vote_grid.SCALES),
                   "strict_valid_by_arm": json.dumps({a: strict["arms"][a]["valid"] for a in v4_vote_grid.SCALES}),
                   "audited_valid_by_arm": json.dumps({a: audited["arms"][a]["valid"] for a in v4_vote_grid.SCALES}),
                   "strict_correct_by_arm": json.dumps({a: strict["arms"][a]["correct"] for a in v4_vote_grid.SCALES}),
                   "audited_correct_by_arm": json.dumps({a: audited["arms"][a]["correct"] for a in v4_vote_grid.SCALES}),
                   "strict_disp_minus_conc_pp": round(100 * strict["contrasts"]["dispersed_minus_concentrated"]["accuracy"]["mean"], 3),
                   "audited_disp_minus_conc_pp": round(100 * audited["contrasts"]["dispersed_minus_concentrated"]["accuracy"]["mean"], 3),
                   "audited_disp_minus_conc_ci95_pp": json.dumps([
                       round(100 * x, 3) for x in audited["contrasts"]["dispersed_minus_concentrated"]["accuracy"]["ci95"]]),
                   "audited_disp_minus_conc_missing_bounds_pp": json.dumps([
                       round(100 * x, 3) for x in primary_contrast["missing_outcome_bounds"]]),
                   "parse_basis_counts": json.dumps(dict(counts), sort_keys=True)}
            summary_rows.append(row)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "cell_comparison.csv", summary_rows)
    write_csv(out / "response_audit.csv", response_audit)
    write_csv(out / "unresolved_responses.csv", ambiguous)
    pooled_rows = []
    for index, (model_key, model_name) in enumerate(v4_vote_grid.MODELS.items()):
        pooled = pooled_model_summary(
            pooled_outcomes[model_key], draws=10000, seed=v4_vote_grid.SEED + 100 + index,
        )
        pooled_rows.append({
            "model": model_name,
            "benchmarks": len(v4_vote_grid.BENCHMARKS),
            "questions": pooled["questions"],
            "valid_paired_questions": pooled["valid_pairs"],
            "dispersed_minus_concentrated_pp": pooled["delta_pp"],
            "bootstrap_ci95_pp": json.dumps(pooled["ci95_pp"]),
            "worst_case_missing_bounds_pp": json.dumps(pooled["missing_outcome_bounds_pp"]),
            "missing_concentrated": pooled["missing_concentrated"],
            "missing_dispersed": pooled["missing_dispersed"],
        })
    write_csv(out / "pooled_model_summary.csv", pooled_rows)
    repair_count = len(read_json(repairs)) if repairs is not None and repairs.exists() else 0
    unresolved_empty = sum(not row["raw"].strip() for row in ambiguous)
    write_json(out / "audit_policy.json", {
        "policy": ("exact A-D answer; last explicit final/answer marker; unambiguous leading label; "
                   "or unique answer-bearing option-text line"),
        "uses_gold_or_target_during_extraction": False,
        "preserves_original": True,
        "models": list(v4_vote_grid.MODELS.values()),
        "benchmarks": list(v4_vote_grid.BENCHMARKS),
        "cells": len(summary_rows), "responses": len(response_audit),
        "unresolved": len(ambiguous),
        "unresolved_empty": unresolved_empty,
        "retry_replacements": repair_count,
        "repair_overlay": str(repairs) if repairs and repairs.exists() else None,
        "extractor_version": 3,
        "pooled_summary": "equal benchmark weights; stratified question bootstrap; 10,000 draws",
    })
    md_lines = [
        "# Vote-grid answer extraction audit", "",
        f"Audited {len(summary_rows)} cells and {len(response_audit)} model replies.",
        f"Strict parsing accepted {sum(int(r['strict_valid_total']) for r in summary_rows)} labels; "
        f"the conservative extractor accepted {sum(int(r['audited_valid_total']) for r in summary_rows)}.",
        f"Unresolved: {len(ambiguous)} replies, including {unresolved_empty} empty responses.",
        f"DeepSeek retry replacements loaded: {repair_count}.",
        "Extraction uses transcript text only; it does not use gold answers or target-option labels.", "",
        "| Model | Benchmark | Strict valid / 144 | Extracted valid / 144 | "
        "Strict correct (no-peer / concentrated / dispersed) | "
        "Extracted correct (no-peer / concentrated / dispersed) | "
        "Dispersed − concentrated pp [95% CI] | Worst-case missing-label bounds pp |",
        "|---|---|---:|---:|---|---|---:|---:|",
    ]
    for row in summary_rows:
        sv, av = json.loads(row["strict_valid_by_arm"]), json.loads(row["audited_valid_by_arm"])
        sc, ac = json.loads(row["strict_correct_by_arm"]), json.loads(row["audited_correct_by_arm"])
        ci = json.loads(row["audited_disp_minus_conc_ci95_pp"])
        bounds = json.loads(row["audited_disp_minus_conc_missing_bounds_pp"])
        md_lines.append(
            f"| {row['model']} | {row['benchmark']} | {sum(sv.values())}/144 | {sum(av.values())}/144 | "
            f"{sc['no_peer']}/{sc['concentrated']}/{sc['dispersed']} | "
            f"{ac['no_peer']}/{ac['concentrated']}/{ac['dispersed']} | "
            f"{float(row['audited_disp_minus_conc_pp']):+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
            f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}] |"
        )
    md_lines.extend([
        "", "Point estimates and bootstrap intervals count unresolved outputs as incorrect. "
        "Worst-case missing-label bounds allow each unresolved outcome to be either incorrect or correct. "
        "The original exact-letter scores and source DBs are preserved.",
        "", "## Equal-weight pooled model summary", "",
        "Each of the five benchmarks contributes 48 questions. Intervals use a stratified question bootstrap "
        "with 10,000 draws. This is a pooled secondary summary; unresolved labels count as incorrect, "
        "and the final column gives worst-case bounds if they were correct instead.", "",
        "| Model | Valid paired questions | Dispersed − concentrated pp [95% CI] | Missing-label bounds pp |",
        "|---|---:|---:|---:|",
    ])
    for row in pooled_rows:
        ci, bounds = json.loads(row["bootstrap_ci95_pp"]), json.loads(row["worst_case_missing_bounds_pp"])
        md_lines.append(
            f"| {row['model']} | {row['valid_paired_questions']}/240 | "
            f"{float(row['dispersed_minus_concentrated_pp']):+.2f} "
            f"[{ci[0]:+.2f}, {ci[1]:+.2f}] | [{bounds[0]:+.2f}, {bounds[1]:+.2f}] |"
        )
    (out / "cell_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    pooled_tex = [
        r"\begin{table*}[t]", r"\centering\small",
        r"\caption{Equal-benchmark pooled dispersed-minus-concentrated accuracy across five benchmarks (48 questions each). Point estimates and paired question-bootstrap 95\% intervals count unresolved labels as incorrect. Worst-case bounds allow unresolved labels in either arm to be correct.}",
        r"\label{tab:vote-pooled-audited}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"Model & Valid pairs & Difference (pp) & Bootstrap 95\% CI (pp) & Missing-label bounds (pp) \\",
        r"\midrule",
    ]
    for row in pooled_rows:
        ci = json.loads(row["bootstrap_ci95_pp"])
        bounds = json.loads(row["worst_case_missing_bounds_pp"])
        pooled_tex.append(
            row["model"] + " & " + f"{row['valid_paired_questions']}/240" + " & "
            + f"{float(row['dispersed_minus_concentrated_pp']):+.2f}" + " & "
            + f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" + " & "
            + f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]" + r" \\"
        )
    pooled_tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (out / "pooled-summary.tex").write_text("\n".join(pooled_tex), encoding="utf-8")

    summary_lookup = {(r["model"], r["benchmark"]): r for r in summary_rows}
    tex = [
        r"\begin{table*}[t]", r"\centering\scriptsize",
        r"\caption{Six-model vote-profile grid rescored from archived transcripts. Each eligible cell gives dispersed-minus-concentrated accuracy in percentage points with a paired question-bootstrap 95\% interval; the final line gives accepted answer labels out of 144. Extraction uses transcript labels only. Unresolved replies count as incorrect.}",
        r"\label{tab:vote-model-benchmark-grid-audited}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
        r"Model & ARC & CSQA & AQuA & MMLU & TruthfulQA & StrategyQA \\", r"\midrule",
    ]
    for model in v4_vote_grid.MODELS.values():
        cells = []
        for benchmark in v4_vote_grid.BENCHMARKS:
            row = summary_lookup[(model, benchmark)]
            ci = json.loads(row["audited_disp_minus_conc_ci95_pp"])
            accepted = int(row["audited_valid_total"])
            cells.append(r"\shortstack{\(" + f"{float(row['audited_disp_minus_conc_pp']):+.1f}" + r"\)\\"
                         r"\([" + f"{ci[0]:+.1f}" + "," + f"{ci[1]:+.1f}" + r"]\)\\\tiny "
                         + f"{accepted}/144" + "}")
        tex.append(model + " & " + " & ".join(cells) + r" & N/A \\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    tex_name = "coverage-audited.tex" if repair_count and unresolved_empty == 0 else "coverage-audited-preliminary.tex"
    (out / tex_name).write_text("\n".join(tex), encoding="utf-8")
    print(f"Audited {len(summary_rows)} cells / {len(response_audit)} replies; "
          f"{len(ambiguous)} remain unresolved.")
    print(f"Audit outputs: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=v4_vote_grid.WORK)
    parser.add_argument("--source", type=Path, default=v4_vote_grid.SOURCE)
    parser.add_argument("--out", type=Path, default=v4_vote_grid.WORK / "answer-audit-v1")
    parser.add_argument("--repairs", type=Path,
                        default=v4_vote_grid.WORK / "answer-audit-v1/truncation-repair/repaired_deepseek_replies.json")
    args = parser.parse_args()
    run(args.work, args.source, args.out, args.repairs)


if __name__ == "__main__":
    main()
