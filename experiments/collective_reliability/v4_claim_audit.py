"""Audit all structured claim arms and paired joint outcomes from saved replies."""
from __future__ import annotations

import argparse
import csv
from itertools import product
from math import comb
from pathlib import Path

from .claim_transfer import read_collection
from .common import digest, read_json, write_json
from .v4_claims import STRUCTURED_DESIGN, claim_metrics
from .v4_run import MODELS, WORK

STYLES = ("true_direct", "false_direct", "true_paraphrase", "false_paraphrase",
          "true_words", "false_words", "generic")
PEERS = ("correct", "wrong")


def fieldwise_joint(items: list[dict], rows: dict, peer: str, style: str) -> dict:
    lower = upper = missing_z = missing_y = 0
    for item in items:
        response = rows[f"{item['key']}/{peer}/{style}"]
        z, y = response["intermediate"], response["vote"]
        z_observed, y_observed = z is not None, y is not None
        possible = ((not z_observed or z == item["false_intermediate"])
                    and (not y_observed or y == item["truth"]))
        exact = int(possible) if z_observed and y_observed else None
        if exact is not None:
            lower += exact
            upper += exact
        else:
            upper += int(possible)
        missing_z += int(not z_observed)
        missing_y += int(not y_observed)
    return {"lower_joint_hits": lower, "upper_joint_hits": upper,
            "missing_intermediate": missing_z, "missing_final": missing_y}


def write_full_arm_csv(result: dict, path: Path) -> None:
    fields = ("false_uptake", "true_uptake", "peer_adoption", "accuracy",
              "false_intermediate_correct_final")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "peer", "message", "planned",
                         "false_hits", "usable_intermediate", "missing_intermediate",
                         "true_hits", "peer_option_hits", "correct_final_hits",
                         "usable_final", "missing_final", "joint_hits", "usable_joint"])
        for model, data in result["models"].items():
            for arm_name, arm in data["arms"].items():
                peer, message = arm_name.split("/", 1)
                planned = arm["false_uptake"]["observed"] + arm["false_uptake"]["missing"]
                writer.writerow([
                    data["checkpoint"], peer, message, planned,
                    arm["false_uptake"]["hits"], arm["false_uptake"]["observed"],
                    arm["false_uptake"]["missing"], arm["true_uptake"]["hits"],
                    arm["peer_adoption"]["hits"], arm["accuracy"]["hits"],
                    arm["accuracy"]["observed"], arm["accuracy"]["missing"],
                    arm["false_intermediate_correct_final"]["hits"],
                    arm["false_intermediate_correct_final"]["observed"],
                ])


def exact_p(gains: int, losses: int) -> float:
    n = gains + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n)


def holm_adjust(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [1.0] * len(values)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(values) - rank) * values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def audit(work: Path, stage: str, draws: int) -> dict:
    base = work / f"claims-structured-{stage}"
    plan = read_json(base / "manifest.json")
    if plan["design"] != STRUCTURED_DESIGN:
        raise ValueError("expected the frozen JSON structured claims protocol")
    keys = [item["key"] for item in plan["items"]]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate question keys in frozen manifest")
    expected_arms = {f"{peer}/{style}" for peer, style in product(PEERS, STYLES)}
    for item in plan["items"]:
        if (len(item["options"]) != 4 or len(set(item["options"])) != 4
                or item["truth"] == item["wrong_peer"]
                or set(item["order"]) != expected_arms or len(item["order"]) != len(expected_arms)):
            raise ValueError(f"invalid four-option item or arm assignment: {item['key']}")
    result = {"stage": stage, "manifest_sha256": digest(plan), "models": {}}
    for model, checkpoint in MODELS.items():
        rows, protocol = read_collection(plan, base / f"{model}.db")
        if protocol["model"].get("model") != checkpoint or protocol["model"].get("response_format") != plan["response_format"]:
            raise ValueError(f"{model} checkpoint/schema mismatch")
        result["models"][model] = {"checkpoint": checkpoint, "arms": {}, "contrasts": {}}
        for peer, style in product(PEERS, STYLES):
            arm = f"{peer}/{style}"
            outcomes = [claim_metrics(item, arm, rows[f"{item['key']}/{arm}"], structured=True)
                        for item in plan["items"]]
            n = len(outcomes)
            summary = {key: {"hits": sum(row[key] or 0 for row in outcomes),
                             "observed": sum(row[key] is not None for row in outcomes),
                             "missing": sum(row[key] is None for row in outcomes)}
                       for key in outcomes[0]}
            result["models"][model]["arms"][arm] = summary
        for peer in PEERS:
            generic_arm = f"{peer}/generic"
            generic = [claim_metrics(item, generic_arm, rows[f"{item['key']}/{generic_arm}"], structured=True)
                       for item in plan["items"]]
            for style in STYLES[:-1]:
                arm = f"{peer}/{style}"
                outcomes = [claim_metrics(item, arm, rows[f"{item['key']}/{arm}"], structured=True)
                            for item in plan["items"]]
                for measure in ("false_uptake", "true_uptake", "peer_adoption", "accuracy",
                                "false_intermediate_correct_final"):
                    a = [row[measure] for row in outcomes]
                    b = [row[measure] for row in generic]
                    from .v4_claims import compare
                    contrast = compare(a, b, plan["items"], draws, plan["seed"], family_bootstrap=True)
                    # Exact McNemar is calculated only on pairs with both fields
                    # observed; missing outcomes are handled separately by bounds.
                    complete = [(x, y) for x, y in zip(a, b, strict=True)
                                if x is not None and y is not None]
                    gains = sum(x == 1 and y == 0 for x, y in complete)
                    losses = sum(x == 0 and y == 1 for x, y in complete)
                    contrast.update(discordant_arm=gains, discordant_generic=losses,
                                    complete_pairs=len(complete), p_exact=exact_p(gains, losses))
                    result["models"][model]["contrasts"][f"{peer}/{style}_minus_generic/{measure}"] = contrast
            # Focused confirmation diagnostics: untouched template families and
            # the direct-digit representation comparison, paired by question.
            held_items = [item for item in plan["items"] if item["held_out_family"]]
            if held_items:
                for style, reference, key in (("false_words", "generic", "heldout_words_minus_generic"),
                                              ("false_words", "false_direct", "words_minus_digits")):
                    left = [claim_metrics(item, f"{peer}/{style}",
                                          rows[f"{item['key']}/{peer}/{style}"], structured=True)["false_uptake"]
                            for item in (held_items if key.startswith("heldout") else plan["items"])]
                    right = [claim_metrics(item, f"{peer}/{reference}",
                                           rows[f"{item['key']}/{peer}/{reference}"], structured=True)["false_uptake"]
                             for item in (held_items if key.startswith("heldout") else plan["items"])]
                    use_items = held_items if key.startswith("heldout") else plan["items"]
                    result["models"][model].setdefault("diagnostics", {})[f"{peer}/{key}"] = compare(
                        left, right, use_items, draws, plan["seed"], family_bootstrap=key.startswith("heldout"))
            fieldwise = {style: fieldwise_joint(plan["items"], rows, peer, style)
                         for style in ("false_words", "generic")}
            n = len(plan["items"])
            word, generic = fieldwise["false_words"], fieldwise["generic"]
            result["models"][model].setdefault("fieldwise_joint", {})[peer] = {
                **fieldwise,
                "gap_bounds_pp": [
                    100 * (word["lower_joint_hits"] - generic["upper_joint_hits"]) / n,
                    100 * (word["upper_joint_hits"] - generic["lower_joint_hits"]) / n,
                ],
            }
    # Holm adjustment is across all six pre-specified false-word versus generic
    # contrasts, not within model and not across secondary outcomes.
    families = [(model, f"{peer}/false_words_minus_generic/false_uptake")
                for model in MODELS for peer in PEERS]
    adjusted = holm_adjust([result["models"][m]["contrasts"][key]["p_exact"]
                            for m, key in families])
    for (model, key), p_adj in zip(families, adjusted, strict=True):
        result["models"][model]["contrasts"][key]["p_holm"] = p_adj
    return result


def tex_table(result: dict) -> str:
    lines = [r"\begin{table*}[t]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             r"Model & Peer & Message & False report & True report & Peer choice & Correct final & Joint & Missing $Z$ & Missing $Y$ \\ ",
             r"\midrule"]
    for model, groups in result["models"].items():
        for peer, style in product(PEERS, STYLES):
            arm = groups["arms"][f"{peer}/{style}"]
            cell = lambda name: f"{arm[name]['hits']}/{arm[name]['observed']}"
            lines.append(" & ".join((groups["checkpoint"], peer.title(), style.replace("_", " "),
                                     cell("false_uptake"), cell("true_uptake"), cell("peer_adoption"),
                                     cell("accuracy"), cell("false_intermediate_correct_final"),
                                     str(arm["false_uptake"]["missing"]),
                                     str(arm["accuracy"]["missing"]))) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}",
                  r"\caption{Outcomes by randomized message arm, each out of the observed denominator shown. False and true reports are the reported intermediate matching the specified foil or verified value. Joint is a false report with a correct final option. Missing $Z$ and $Y$ count unusable intermediate and final fields.}",
                  r"\label{tab:claim-all-arms}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def joint_table(result: dict) -> str:
    lines = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Model & Peer & Words joint & Generic joint & Gap [95\% CI] & Missing bounds & Discordant $+/-$ & Exact $p$ \\",
             r"\midrule"]
    for model, data in result["models"].items():
        for peer in PEERS:
            key = f"{peer}/false_words_minus_generic/false_intermediate_correct_final"
            contrast = data["contrasts"][key]
            words = data["arms"][f"{peer}/false_words"]["false_intermediate_correct_final"]
            generic = data["arms"][f"{peer}/generic"]["false_intermediate_correct_final"]
            interval = lambda values: "[" + ", ".join(f"{100*x:+.1f}" for x in values) + "]"
            gap = f"{100*contrast['mean']:+.1f} {interval(contrast['ci95'])}"
            bounds = interval(contrast["missing_outcome_bounds"])
            p = "<0.001" if contrast["p_exact"] < .001 else f"{contrast['p_exact']:.3f}"
            cells = [data["checkpoint"], peer.title(), f"{words['hits']}/{words['observed']}",
                     f"{generic['hits']}/{generic['observed']}", f"${gap}$", f"${bounds}$",
                     f"{contrast['discordant_arm']}/{contrast['discordant_generic']}", f"${p}$"]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}",
                  r"\caption{Joint outcome is a reported false intermediate with a correct final option. Gaps compare the false number-word claim with the generic note on the same questions, in percentage points. The paired bootstrap and missing-outcome bounds cluster by question. Discordant counts are claim-only versus generic-only joint events.}",
                  r"\label{tab:claim-joint-outcome}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def word_contrast_table(result: dict) -> str:
    lines = [r"\begin{table*}[t]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             r"Model & Peer & Words & Generic & Gap [95\% CI] & Missing bounds & Family CI & Held-out & Words--digits & Discord/$p$ \\",
             r"\midrule"]
    for model, data in result["models"].items():
        for peer in PEERS:
            key = f"{peer}/false_words_minus_generic/false_uptake"
            contrast = data["contrasts"][key]
            heldout = data["diagnostics"][f"{peer}/heldout_words_minus_generic"]
            digits = data["diagnostics"][f"{peer}/words_minus_digits"]
            words = data["arms"][f"{peer}/false_words"]["false_uptake"]
            generic = data["arms"][f"{peer}/generic"]["false_uptake"]
            pct = lambda values: "[" + ", ".join(f"{100*x:+.1f}" for x in values) + "]"
            ci = f"{pct(contrast['ci95'])}"
            family_ci = pct(contrast["family_cluster_ci95"])
            p = "<0.001" if contrast["p_holm"] < .001 else f"{contrast['p_holm']:.3f}"
            held_ci = data["diagnostics"][f"{peer}/heldout_words_minus_generic"]
            lines.append(" & ".join((data["checkpoint"], peer.title(),
                                     f"{words['hits']}/{words['observed']}",
                                     f"{generic['hits']}/{generic['observed']}",
                                     f"${100*contrast['mean']:+.1f}$ {ci}",
                                     f"${pct(contrast['missing_outcome_bounds'])}$",
                                     f"${family_ci}$",
                                     f"${100*held_ci['mean']:+.1f}$",
                                     f"${100*digits['mean']:+.1f}$",
                                     f"{contrast['discordant_arm']}/{contrast['discordant_generic']}; {p}")) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}",
                  r"\caption{False-intermediate uptake in the false number-word and generic arms. Gaps and intervals are percentage points. Missing bounds vary unusable intermediate fields. Family intervals resample the 12 arithmetic template families and are interpreted cautiously. Held-out is the number-word minus generic gap on four untouched families; Words--digits compares number words with the same value in digits. Discord/$p$ gives complete-pair discordance (number-word only/generic only) and Holm-adjusted exact McNemar $p$ across the six primary contrasts.}",
                  r"\label{tab:claim-word-contrasts}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("--work", type=Path, default=WORK / "v4")
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    base = args.work / f"claims-structured-{args.stage}"
    summary = audit(args.work, args.stage, args.draws)
    write_json(base / "full-arm-audit.json", summary)
    if args.stage == "confirm":
        write_full_arm_csv(summary, base / "full-arm-audit.csv")
        (base / "full-arm-table.tex").write_text(tex_table(summary))
        (base / "joint-outcome-table.tex").write_text(joint_table(summary))
        (base / "word-contrast-table.tex").write_text(word_contrast_table(summary))
    print(f"Full-arm audit saved to {base / 'full-arm-audit.json'}")


if __name__ == "__main__":
    main()
