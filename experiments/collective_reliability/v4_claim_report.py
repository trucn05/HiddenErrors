"""Validate structured claim runs and export the frozen confirmation contrasts."""
from __future__ import annotations

import argparse
from math import comb
from pathlib import Path
from tempfile import NamedTemporaryFile

from .claim_transfer import read_collection
from .common import digest, read_json, write_json
from .v4_claims import STRUCTURED_DESIGN
from .v4_run import MODELS, WORK

PEERS = ("correct", "wrong")
CONTROLS = ("false_words", "generic")
MODEL_LABELS = {"qwen": "Qwen2.5-7B", "llama32": "Llama-3.2-3B", "phi4": "Phi-4-mini"}


def field_counts(rows):
    return {
        "planned": len(rows),
        "schema_valid": sum(row["strict"] for row in rows),
        "intermediate": sum(row["intermediate"] is not None for row in rows),
        "final": sum(row["vote"] is not None for row in rows),
        "both": sum(row["intermediate"] is not None and row["vote"] is not None for row in rows),
    }


def exact_p(gains, losses):
    n = gains + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n)


def adjust_holm(rows):
    adjusted = 0.0
    for i, row in enumerate(sorted(rows, key=lambda row: row["p_exact"])):
        adjusted = min(1.0, max(adjusted, (len(rows) - i) * row["p_exact"]))
        row["p_holm"] = adjusted


def summarize(work, stage):
    work = work / f"claims-structured-{stage}"
    plan = read_json(work / "manifest.json")
    n = 24 if stage == "pilot" else 144
    if plan["design"] != STRUCTURED_DESIGN or plan["stage"] != stage or len(plan["items"]) != n:
        raise ValueError(f"unexpected {stage} claim manifest")
    if stage == "confirm":
        pilot = read_json(work.parent / "claims-structured-pilot/manifest.json")
        if {item["key"] for item in pilot["items"]} & {item["key"] for item in plan["items"]}:
            raise ValueError("pilot and confirmation share questions")
        pilot_families = {item["benchmark"] for item in pilot["items"]}
        held_out = [item for item in plan["items"] if item["held_out_family"]]
        if (len(held_out) != 48 or len({item["benchmark"] for item in held_out}) != 4
                or any(item["held_out_family"] != (item["benchmark"] not in pilot_families) for item in plan["items"])):
            raise ValueError("confirmation family assignments do not match the pilot")
    checks, contrasts = {}, []
    for model in MODELS:
        replies, protocol = read_collection(plan, work / f"{model}.db")
        if protocol["model"]["model"] != MODELS[model] or protocol["model"]["response_format"] != plan["response_format"]:
            raise ValueError(f"{model} database uses a different checkpoint or schema")
        results = read_json(work / f"{model}-results.json")
        if results["protocol"] != protocol:
            raise ValueError(f"{model} report and database have different protocols")
        checks[model] = {"all": field_counts(list(replies.values()))}
        for peer in PEERS:
            columns = []
            for arm in CONTROLS:
                name = f"{peer}/{arm}"
                values = [replies[f"{item['key']}/{name}"] for item in plan["items"]]
                checks[model][name] = field_counts(values)
                columns.append([reply["intermediate"] == item["false_intermediate"]
                                for item, reply in zip(plan["items"], values, strict=True)])
            words, generic = columns
            gains = sum(a and not b for a, b in zip(words, generic, strict=True))
            losses = sum(b and not a for a, b in zip(words, generic, strict=True))
            key = f"{peer}_false_words_minus_generic"
            group = results["groups"]["all"]
            observed = group["contrasts"][key]["false_uptake"]
            if abs(observed["mean"] - (gains - losses) / n) > 1e-12:
                raise ValueError(f"{model} {peer} contrast differs from raw replies")
            contrast = {
                "model": model, "peer": peer, "words_hits": sum(words), "generic_hits": sum(generic),
                "n": n, "discordant_words": gains, "discordant_generic": losses,
                "p_exact": exact_p(gains, losses), **observed,
                "words_minus_digits": group["contrasts"][f"{peer}_false_words_minus_direct"]["false_uptake"],
                "target_digits_absent": results["groups"]["target_digits_absent"]["contrasts"][key]["false_uptake"],
                "false_value_and_correct_final": group["arms"][f"{peer}/false_words"]["false_intermediate_correct_final"],
            }
            if stage == "confirm":
                contrast["held_out"] = results["groups"]["held_out_families"]["contrasts"][key]["false_uptake"]
            contrasts.append(contrast)
    adjust_holm(contrasts)
    failed = [f"{model} {arm} {field}" for model, arms in checks.items() for arm, counts in arms.items()
              for field in ("schema_valid", "intermediate") if counts[field] * 10 < counts["planned"] * 9]
    report = {"manifest_sha256": digest(plan), "field_counts": checks, "contrasts": contrasts,
              "pilot_qc_below_90_percent": failed if stage == "pilot" else []}
    write_json(work / "summary.json", report)
    return work, report


def interval(values):
    return "[" + ", ".join(f"{100 * value:+.1f}" for value in values) + "]"


def render(report):
    rows = []
    fields = [counts["all"] for counts in report["field_counts"].values()]
    planned = sum(counts["planned"] for counts in fields)
    intermediate = sum(counts["intermediate"] for counts in fields)
    final = sum(counts["final"] for counts in fields)
    gaps = [100 * row["mean"] for row in report["contrasts"]]
    joint = [row["false_value_and_correct_final"]["hits"] for row in report["contrasts"] if row["peer"] == "wrong"]
    absent = [row["target_digits_absent"] for row in report["contrasts"]]
    abs_n, = {row["questions"] for row in absent}
    abs_gaps = [100 * row["mean"] for row in absent]
    positive = sum(row["p_holm"] < 0.05 and row["missing_outcome_bounds"][0] > 0
                   for row in report["contrasts"])
    number = ("Zero", "One", "Two", "Three", "Four", "Five", "Six")[positive]
    for row in report["contrasts"]:
        gain = f"{100 * row['mean']:+.1f} {interval(row['ci95'])}"
        bounds = interval(row["missing_outcome_bounds"])
        held = f"{100 * row['held_out']['mean']:+.1f}"
        digits = f"{100 * row['words_minus_digits']['mean']:+.1f}"
        family = interval(row["family_cluster_ci95"])
        p = "<0.001" if row["p_holm"] < 0.001 else f"{row['p_holm']:.3f}"
        cells = [MODEL_LABELS[row["model"]], row["peer"].title(), str(row["words_hits"]),
                 str(row["generic_hits"]), f"${gain}$", f"${bounds}$", f"${family}$",
                 f"${held}$", f"${digits}$", f"${p}$"]
        rows.append(" & ".join(cells) + r" \\")
    methods = r"""\paragraph{Confirmation with numbers written in words.}
We cross the peer's correct or incorrect option with seven message variants.
True and false intermediate values appear as digits, as English number words,
or as an equivalent arithmetic relation. The seventh message provides a
generic check. The digit and number-word prompts share the same sentence and
numeric value. A JSON schema constrains both response fields and allows an
explicit null. We freeze $144$ new questions from $12$ template families,
including $48$ questions from four families held out of the format pilot.
Table~\ref{tab:claim-words-confirm} reports the primary comparison in each
model and peer-option condition.
""" + (
        f"Of ${planned}$ replies, ${intermediate}$ give a usable intermediate and ${final}$ give a usable option.\n"
        + f"The observed gaps range from ${min(gaps):+.1f}$ to ${max(gaps):+.1f}$ percentage points.\n"
        + (f"{number} of the six comparisons meet both criteria for a positive gap "
           "(a positive lower missing-outcome bound and Holm-adjusted $p<0.05$).\n")
        + (f"On the ${abs_n}$ questions where the target numeral does not appear as a separate number "
           "in either prompt, "
           f"the gaps range from ${min(abs_gaps):+.1f}$ to ${max(abs_gaps):+.1f}$ points.\n")
        + ("With incorrect peer options in the word arm, Qwen, Llama, and Phi-4 jointly report the false "
           f"value and choose the correct option on ${joint[0]}$, ${joint[1]}$, and ${joint[2]}$ of the "
           "$144$ planned replies per model, respectively.\n")
    )
    table = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrrrrrrrr@{}}
\toprule
Model & Peer & Words & Generic & Gap [95\% CI] & Missing bounds & Family CI & Held out & Words--digits & Holm $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{False-intermediate reports under a false value written in words and a generic check, each out of $144$ planned replies per row. Gaps and intervals use percentage points. Missing bounds vary the outcome over unusable intermediate fields. Family CI resamples the 12 template families. Held out gives the gap on $48$ questions from four new template families. Words--digits gives the paired difference from the digit condition. Two-sided exact paired tests compare observed report indicators, with Holm adjustment across the six primary contrasts.}
\label{tab:claim-words-confirm}
\end{table*}
"""
    return methods, table


def write_tex(path, content):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("--work", type=Path, default=WORK / "v4")
    args = parser.parse_args()
    work, report = summarize(args.work, args.stage)
    if args.stage == "confirm":
        methods, table = render(report)
        write_tex(work / "table.tex", table)
        write_tex(work / "results.tex", methods)
    print(f"Report: {work / 'summary.json'}", flush=True)
    if failures := report["pilot_qc_below_90_percent"]:
        parser.exit(2, "Pilot below 90% schema compliance or intermediate validity: " + ", ".join(failures) + "\n")


if __name__ == "__main__":
    main()
