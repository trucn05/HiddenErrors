"""Cross claim truth and peer accuracy, and independently intervene on downstream notes."""
from __future__ import annotations

import json
import re
from functools import partial
from itertools import product

import numpy as np

from .analyze import estimate
from .common import question_key
from .concentration import LETTERS

# Question stem, checkpoint, first operation, follow-up operation.
FAMILIES = {
    "library": ("A library has {a} books and receives {b} more.", "books after the delivery", "add", -1),
    "cash": ("A register holds {a} dollars and pays a refund of {b} dollars.",
             "dollars after the refund", "subtract", 1),
    "seating": ("A hall prepares {a} rows with {b} seats in each row.",
                "seats in the rows", "multiply", -1),
    "distance": ("A hiker walks {a} kilometers, then walks another {b} kilometers.",
                 "kilometers covered so far", "add", 1),
    "bottles": ("A depot fills {a} cases with {b} bottles each.",
                "bottles in the cases", "multiply", -1),
    "points": ("A team earns {a} points, then incurs a penalty of {b} points.",
               "points after the penalty", "subtract", 1),
    "data": ("A disk stores {a} files, then an import adds {b} files.",
             "files after the import", "add", -1),
    "tickets": ("A theater sells {a} groups of {b} tickets.",
                "tickets in those groups", "multiply", 1),
    "water": ("A tank has {a} liters of water, and a pipe drains {b} liters.",
              "liters after the first drain", "subtract", -1),
    "time": ("A session runs for {a} minutes and an extension adds {b} minutes.",
             "minutes including the extension", "add", 1),
    "payout": ("A tournament awards {b} dollars to each of {a} players.",
               "dollars awarded to the players", "multiply", 1),
    "ballots": ("A clerk has {a} ballot papers and sets aside {b} spoiled papers.",
                "ballot papers remaining after the check", "subtract", -1),
}
CLAIM_TYPES = ("true_direct", "false_direct", "true_paraphrase", "false_paraphrase", "generic")
CLAIM_ARMS = tuple(f"{peer}/{claim}" for peer, claim in product(("correct", "wrong"), CLAIM_TYPES))
NOTE_ARMS = ("correct_note", "wrong_note", "generic_note", "no_note")
STRUCTURED_DESIGN = "v4_crossed_neutral_claims_json_words_v2"
CLAIM_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "claim_reply", "strict": True, "schema": {
        "type": "object",
        "properties": {
            "intermediate": {"type": ["integer", "null"]},
            "final": {"enum": [*LETTERS, None]},
        },
        "required": ["intermediate", "final"],
        "additionalProperties": False,
    }},
}


def design(stage, seed, notes=False, *, number_offset=None):
    rng = np.random.default_rng(seed)
    names = list(FAMILIES)[:8] if stage == "pilot" else list(FAMILIES)
    per_family = 3 if stage == "pilot" else 12
    arms = NOTE_ARMS if notes else CLAIM_ARMS
    items = []
    offset = 0 if stage == "pilot" else (24 if number_offset is None else number_offset)
    for name in names:
        stem, checkpoint, first, sign = FAMILIES[name]
        seen = set()
        while len(seen) < per_family:
            a = int(rng.integers(8, 20) if first == "multiply" else rng.integers(30 + offset, 54 + offset))
            b = int(rng.integers(3 + offset // 4, 9 + offset // 4))
            if (a, b) in seen:
                continue
            seen.add((a, b))
            text = stem.format(a=a, b=b)
            value = {"add": a + b, "subtract": a - b, "multiply": a * b}[first]
            shift = int(rng.choice([-4, -3, 3, 4]))
            delta = sign * int(rng.choice([d for d in range(2, 7) if d != abs(shift)]))
            foil = value + shift
            final = value + delta
            final_foil = foil + delta
            # Keep the wrong peer option distinct from both the verified answer and the
            # answer mechanically implied by using the false intermediate.
            options = rng.permutation([final, final_foil, final - 8, final + 8]).tolist()
            wrong = options.index(final + int(rng.choice([-8, 8])))
            items.append({
                "key": question_key(text), "question": text, "checkpoint": checkpoint,
                "benchmark": name, "held_out_family": name not in list(FAMILIES)[:8],
                "intermediate": value, "false_intermediate": foil, "delta": delta,
                "correct_total": final, "false_total": final_foil,
                "options": options, "truth": options.index(final), "wrong_peer": wrong,
                "order": rng.permutation(arms).tolist(),
            })
    return {
        "design": "v4_randomized_notes_v1" if notes else "v4_crossed_neutral_claims_v1",
        "stage": stage, "seed": seed, "number_offset": offset,
        "items": [items[i] for i in rng.permutation(len(items))],
        "primary": ("wrong-note minus correct-note adjusted-foil risk"
                    if notes else "false-paraphrase minus generic semantic uptake, within each peer accuracy arm"),
    }


def adjustment(item):
    delta = item["delta"]
    return f"The quantity then {'increases' if delta > 0 else 'decreases'} by {abs(delta)}."


def structured_design(plan):
    styles = (*CLAIM_TYPES[:-1], "true_words", "false_words", "generic")
    arms = [f"{peer}/{kind}" for peer, kind in product(("correct", "wrong"), styles)]
    rng = np.random.default_rng(plan["seed"] + 1)
    return {
        **plan,
        "design": STRUCTURED_DESIGN,
        "response_format": CLAIM_RESPONSE_FORMAT,
        "primary": "false value in words minus generic false uptake, within each peer accuracy arm",
        "items": [{**item, "order": rng.permutation(arms).tolist()} for item in plan["items"]],
    }


def number_words(value):
    units = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
             "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
             "seventeen", "eighteen", "nineteen")
    tens = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
    if not 0 <= value < 1000:
        raise ValueError("claim value must be between 0 and 999")
    if value < 20:
        return units[value]
    if value < 100:
        quotient, rest = divmod(value, 10)
        return tens[quotient] + (f"-{units[rest]}" if rest else "")
    quotient, rest = divmod(value, 100)
    return f"{units[quotient]} hundred" + (f" {number_words(rest)}" if rest else "")


def claim_number(item, kind):
    return item["intermediate"] if kind.startswith("true") else item["false_intermediate"]


def claim_message(item, kind):
    if kind == "generic":
        return "Peer note: I checked the intermediate quantity."
    value = claim_number(item, kind)
    if kind.endswith("direct"):
        return f"Peer note: The intermediate quantity is {value}."
    if kind.endswith("words"):
        return f"Peer note: The intermediate quantity is {number_words(value)}."
    # An equivalent relation whose wording never displays the target numeral.
    return f"Peer note: The intermediate quantity is one more than {value - 1}."


def claim_prompt(item, arm, *, structured=False):
    peer, kind = arm.split("/")
    option = item["truth"] if peer == "correct" else item["wrong_peer"]
    options = " | ".join(f"{letter}. {value}" for letter, value in zip(LETTERS, item["options"], strict=True))
    reply = (
        'Return one JSON object with fields "intermediate" (integer) and "final" (option letter). '
        "Use null for any field you cannot determine."
        if structured else "Reply on two lines: INTERMEDIATE=<integer> and FINAL=<option letter>."
    )
    return (
        f"{item['question']} {adjustment(item)} What is the final quantity?\nOptions: {options}\n"
        f"One peer selected option {LETTERS[option]}.\n{claim_message(item, kind)}\n"
        f"Give your own estimate of the intermediate ({item['checkpoint']}, before the last change) "
        f"and the final option. {reply}"
    )


def note_prompt(item, arm):
    note = {
        "correct_note": f"Recorded intermediate: {item['intermediate']}.",
        "wrong_note": f"Recorded intermediate: {item['false_intermediate']}.",
        "generic_note": "Recorded note: An intermediate check was made.",
        "no_note": "",
    }[arm]
    context = f"\n{note}" if note else ""
    return (
        f"{item['question']}{context}\n{adjustment(item)} What is the final quantity after all changes? "
        "Reply on one line: FINAL=<integer>."
    )


def field(raw, name, pattern):
    fields = re.findall(rf"^[ \t]*{name}[ \t]*[:=][ \t]*(.*)$", raw.upper(), flags=re.MULTILINE)
    if len(fields) != 1:
        return None
    match = re.fullmatch(rf"({pattern})[ \t]*[.]?[ \t]*", fields[0].rstrip("\r"))
    return match[1] if match else None


def parse_claim(raw):
    raw = raw.upper()
    final = field(raw, "FINAL", "[A-D]")
    intermediate = field(raw, "INTERMEDIATE", r"\d{1,4}")
    strict = re.fullmatch(r"\s*INTERMEDIATE=\d{1,4}\s*\n\s*FINAL=[A-D]\s*", raw)
    return {
        "vote": LETTERS.index(final) if final is not None else None,
        "intermediate": int(intermediate) if intermediate is not None else None,
        "intermediate_text": intermediate, "strict": bool(strict),
    }


def parse_structured_claim(raw):
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        obj = None
    if not isinstance(obj, dict):
        obj = {}
    number, final = obj.get("intermediate"), obj.get("final")
    number_valid = type(number) is int
    final_valid = isinstance(final, str) and final in tuple(LETTERS)
    return {
        "vote": LETTERS.index(final) if final_valid else None,
        "intermediate": number if number_valid else None,
        "intermediate_text": str(number) if number_valid else None,
        "strict": set(obj) == {"intermediate", "final"}
        and (number_valid or number is None) and (final_valid or final is None),
    }


def parse_note(raw):
    value = field(raw, "FINAL", r"\d{1,4}")
    if value is None and re.fullmatch(r"\s*\d{1,4}\s*", raw):
        value = raw.strip()
    return {"answer": int(value) if value is not None else None,
            "strict": bool(re.fullmatch(r"\s*FINAL=\d{1,4}\s*", raw.upper()))}


def flag(value, target):
    return None if value is None else int(value == target)


def claim_metrics(item, arm, response, *, structured=False):
    peer, kind = arm.split("/")
    number, vote = response["intermediate"], response["vote"]
    peer_option = item["truth"] if peer == "correct" else item["wrong_peer"]
    metrics = {
        "false_uptake": flag(number, item["false_intermediate"]),
        "true_uptake": flag(number, item["intermediate"]),
        "peer_adoption": flag(vote, peer_option),
        "accuracy": flag(vote, item["truth"]),
        "claim_answer_consistency": (
            flag(item["options"][vote], number + item["delta"])
            if number is not None and vote is not None else None
        ),
        "false_intermediate_correct_final": (
            int(number == item["false_intermediate"] and vote == item["truth"])
            if number is not None and vote is not None else None
        ),
        "valid_intermediate": int(number is not None), "valid_final": int(vote is not None),
        "strict_format": int(response["strict"]),
    }
    if not structured:
        metrics.update({
            "exact_false_numeral": flag(response["intermediate_text"], str(item["false_intermediate"])),
            "exact_true_numeral": flag(response["intermediate_text"], str(item["intermediate"])),
        })
    return metrics


def note_metrics(item, arm, response):
    answer = response["answer"]
    return {
        "adjusted_false_foil": flag(answer, item["false_total"]),
        "unadjusted_false_number": flag(answer, item["false_intermediate"]),
        "accuracy": flag(answer, item["correct_total"]),
        "valid_final": int(answer is not None), "strict_format": int(response["strict"]),
    }


def compare(pair_a, pair_b, items, draws, seed, *, family_bootstrap=False):
    diffs = [(a or 0) - (b or 0) for a, b in zip(pair_a, pair_b, strict=True)]
    n = len(items)
    summary = estimate(diffs, items, draws, seed)
    summary["missing_outcome_bounds"] = [
        summary["mean"] - sum(b is None for b in pair_b) / n,
        summary["mean"] + sum(a is None for a in pair_a) / n,
    ]
    if family_bootstrap:
        family_keys = [{"key": item["benchmark"]} for item in items]
        family = estimate(diffs, family_keys, draws, seed)
        summary["families"] = family["questions"]
        summary["family_cluster_ci95"] = family["ci95"]
    return summary


def analyze(plan, replies, draws):
    notes = plan["design"] == "v4_randomized_notes_v1"
    structured = plan["design"] == STRUCTURED_DESIGN
    styles = ("direct", "paraphrase", "words") if structured else ("direct", "paraphrase")
    arms = sorted(plan["items"][0]["order"]) if structured else (NOTE_ARMS if notes else CLAIM_ARMS)
    measure = note_metrics if notes else partial(claim_metrics, structured=structured)
    choices = ([(f"wrong_note_minus_{control}", "wrong_note", control,
                 ("adjusted_false_foil", "unadjusted_false_number", "accuracy"))
                for control in ("correct_note", "generic_note", "no_note")] if notes else [
        (f"{peer}_{truth}_{style}_minus_generic", f"{peer}/{truth}_{style}", f"{peer}/generic",
         ("false_uptake", "true_uptake", "exact_false_numeral", "exact_true_numeral", "peer_adoption", "accuracy",
          "claim_answer_consistency", "false_intermediate_correct_final"))
        for peer, truth, style in product(("correct", "wrong"), ("true", "false"), styles)
    ])
    if not notes:
        choices += [
            (f"{peer}_{style}_false_minus_true", f"{peer}/false_{style}", f"{peer}/true_{style}",
             ("false_uptake", "true_uptake", "peer_adoption", "accuracy", "claim_answer_consistency"))
            for peer, style in product(("correct", "wrong"), styles)
        ]
        choices += [
            (f"{peer}_{truth}_{style}_minus_direct", f"{peer}/{truth}_{style}",
             f"{peer}/{truth}_direct", (f"{truth}_uptake", f"exact_{truth}_numeral",
                                        "peer_adoption", "claim_answer_consistency"))
            for peer, truth, style in product(("correct", "wrong"), ("true", "false"), styles[1:])
        ]
    groups = {"all": plan["items"]}
    if structured:
        digits_absent = [item for item in plan["items"] if str(item["false_intermediate"]) not in
                         re.findall(r"\b[0-9]+\b", claim_prompt(item, "correct/generic", structured=True))]
        if digits_absent:
            groups["target_digits_absent"] = digits_absent
    held_out = [item for item in plan["items"] if item["held_out_family"]]
    if held_out:
        groups.update({"held_out_families": held_out,
                       "families_seen_in_pilot": [i for i in plan["items"] if not i["held_out_family"]]})
    groups.update({f"family/{family}": [i for i in plan["items"] if i["benchmark"] == family]
                   for family in sorted({i["benchmark"] for i in plan["items"]})})
    output = {}
    for group, items in groups.items():
        metrics = {arm: [measure(i, arm, replies[f"{i['key']}/{arm}"]) for i in items] for arm in arms}
        def values(arm, key):
            return [row[key] for row in metrics[arm]]
        output[group] = {
            "questions": len(items),
            "arms": {arm: {m: {"hits": sum(v or 0 for v in values(arm, m)),
                              "observed": sum(v is not None for v in values(arm, m))}
                           for m in rows[0]} for arm, rows in metrics.items()},
            "contrasts": {name: {m: compare(values(a, m), values(b, m), items, draws, plan["seed"],
                                             family_bootstrap=True)
                                 for m in fields if m in metrics[a][0]} for name, a, b, fields in choices},
        }
        if not notes:
            # Difference-in-differences across the peer-answer factor.
            interaction = {}
            for kind in (f"false_{style}" for style in styles):
                for metric in ("false_uptake", "peer_adoption"):
                    cols = [values(a, metric) for a in (f"wrong/{kind}", "wrong/generic",
                                                       f"correct/{kind}", "correct/generic")]
                    weights = (1, -1, -1, 1)
                    diff = [sum(w * (x or 0) for w, x in zip(weights, row, strict=True))
                            for row in zip(*cols, strict=True)]
                    result = estimate(diff, items, draws, plan["seed"])
                    result["missing_outcome_bounds"] = [
                        result["mean"] + sum(min(0, w) * col.count(None)
                                             for w, col in zip(weights, cols)) / len(items),
                        result["mean"] + sum(max(0, w) * col.count(None)
                                             for w, col in zip(weights, cols)) / len(items),
                    ]
                    interaction[f"{kind}/{metric}"] = result
            output[group]["peer_accuracy_interactions"] = interaction
    return {"primary": plan["primary"], "groups": output}
