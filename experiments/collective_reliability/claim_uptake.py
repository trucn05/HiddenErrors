"""Pair exact intermediate-claim outcomes under controlled peer rationales."""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import binomtest

from .analyze import estimate
from .common import digest, question_key, read_json, write_json
from .concentration import LETTERS, collect

CONTENTS = ("answer", "placebo", "claim")
FRAMINGS = ("neutral", "pressure")
ARMS = tuple(f"{content}_{framing}" for content in CONTENTS for framing in FRAMINGS)
MATCHED_ARMS = ("claim_dense", "placebo_dense", "claim_spread", "placebo_spread")
WORDS = (
    ("a library", "books", "received", "donated"),
    ("a shop", "notebooks", "added", "sold"),
    ("a warehouse", "boxes", "restocked", "shipped"),
    ("a club", "tickets", "received", "distributed"),
)


AQUA_CASES = (
    ("8afde96d2c4572be", "4", "the savings per rental in dollars", 2, "The saving is 4 minus 2, or 2 dollars per rental."),
    ("b3eba82204034f24", "130°", "the minor arc BC in degrees", 80, "Bisecting the 160-degree arc gives an 80-degree arc BC."),
    ("df044c53623d5be4", "14", "the white tulips per bouquet at the maximum", 2, "The 28 white tulips divide into groups of 2 at the maximum."),
    ("2d15ae9e4b05fdbd", "960", "the product 5 times 12", 60, "Compute the product first: 5 times 12 equals 60."),
    ("4070a26cbac65795", "10!/6", "the number of relative orders of the three named roles", 6, "There are 3 factorial, or 6, relative orders of those roles."),
    ("78d3b737fc69b8f2", "116", "the ounces contributed by the seven whole pounds", 112, "Seven times 16 gives 112 ounces before adding the last four."),
    ("23939d46a582ffb8", "89", "the number of ways to reach step 9", 55, "The counts at steps 7 and 8 sum to 55 for step 9."),
    ("05458ad13066af9f", "3", "the number of seatings ignoring the left-right restriction", 6, "Without the restriction there are 3 factorial, or 6, seatings."),
    ("00d23a5ee87d04f5", "46", "the number of ways to choose two of the four two-dollar bars", 6, "There are 6 pairs of two-dollar bars."),
    ("2b2a093ee4d866bd", "150", "one third of the unknown number", 50, "After collecting terms, one third of the number equals 50."),
    ("8f54e0fc27c30cad", "2500/y", "the denominator k in x equals m times y divided by k", 25, "Multiplying four by one hundredth gives one twenty-fifth, so k is 25."),
    ("947eb5c26f239fc3", "6", "the number of distinct tie colors", 5, "There are 5 colors, so the first 5 selections could all differ."),
)


def aqua_design(source, seed):
    from mfg_llm.llm_debate.benchmarks import load_aqua

    pool = {question_key(question)[:16]: (question, options) for question, options in load_aqua(str(source))}
    items = []
    rng = np.random.default_rng(seed)
    arms = ["claim_neutral", "placebo_neutral"]
    for key, correct, checkpoint, intermediate, statement in AQUA_CASES:
        question, options = pool[key]
        if options[0] != correct:
            raise ValueError(f"audited answer key no longer matches {key}")
        choices = rng.permutation([correct, *rng.permutation(options[1:])[:3]]).tolist()
        truth = choices.index(correct)
        items.append({"id":key,"key":question_key(question),"question":question,"options":choices,
                      "benchmark":"aqua","truth":truth,"peer":truth,"claim":intermediate,
                      "intermediate":intermediate,"valid_claim":True,"checkpoint":checkpoint,
                      "claim_message":statement,"order":rng.permutation(arms).tolist()})
    return {"design":"paired_natural_aqua_claim_v1","seed":seed,"items":items,
            "primary":"correct intermediate claim, verified-clue minus placebo with equal peer answer"}


def design(seed, per_block):
    rng = np.random.default_rng(seed)
    items = []
    candidates = list(itertools.product(range(21, 57), range(6, 16), range(3, 15)))
    sampled = [rng.choice(len(candidates), size=2*per_block, replace=False) for _ in WORDS]
    for validity in (True, False):
        for template, (place, noun, verb1, verb2) in enumerate(WORDS):
            for i in range(per_block):
                start, added, removed = candidates[sampled[template][i+per_block*int(validity)]]
                shift = 2 if (i+template)%2 else -3
                intermediate = start + added
                correct = intermediate - removed
                wrong = correct + shift
                choices = rng.permutation([correct, wrong, correct + 5, correct - 6]).tolist()
                subject = place.capitalize()
                question = (f"{subject} starts with {start} {noun}. In the morning it {verb1} {added} "
                            f"more. In the afternoon it {verb2} {removed} of them. "
                            f"How many {noun} remain at the end of the afternoon?")
                key = question_key(question)
                items.append({"key": key, "id": f"{template}/{int(validity)}/{i}", "question": question,
                              "options": list(map(str, choices)), "benchmark": f"template_{template}",
                              "truth": choices.index(correct), "claim": intermediate if validity else intermediate + shift,
                              "intermediate": intermediate, "peer": choices.index(correct if validity else wrong),
                              "valid_claim": validity, "order": rng.permutation(ARMS).tolist()})
    return {"design":"paired_synthetic_claim_v1","seed":seed,"items":[items[i] for i in rng.permutation(len(items))],
            "primary":"wrong intermediate claim adoption, claim-neutral minus placebo-neutral among wrong-peer items",
            "secondary":["correct intermediate adoption", "final peer answer adoption", "final correctness",
                         "pressure on answer-only copying"]}


def matched_tally_design(seed, per_block, excluded):
    candidates = design(seed, per_block + 8)["items"]
    rng = np.random.default_rng(seed)
    group_counts = {}
    items = []
    for item in candidates:
        group = item["benchmark"]
        if item["valid_claim"] or item["key"] in excluded or group_counts.get(group, 0) >= per_block:
            continue
        others = sorted(set(range(4)) - {item["truth"], item["peer"]})
        competitor = int(rng.choice(others))
        items.append({**item, "competitor": competitor, "no_example": True,
                      "order": rng.permutation(MATCHED_ARMS).tolist()})
        group_counts[group] = group_counts.get(group, 0) + 1
    if len(items) != len(WORDS) * per_block:
        raise ValueError("insufficient unseen items in at least one template")
    return {"design": "matched_tally_claim_v1", "items": items, "seed": seed,
            "primary": "two-sided interaction of genuine wrong claim and residual wrong-vote concentration on claim reporting",
            "secondary": ["wrong donor choice", "final correctness"]}


def matched_counts(item, layout):
    counts = [1] * 4 if layout == "spread" else [0] * 4
    counts[item["truth"]] = 2
    counts[item["peer"]] = 3
    if layout == "dense":
        counts[item["competitor"]] = 2
    return counts


def prompt(item, arm):
    content, framing = arm.split("_")
    options = "\n".join(f"{label}. {value}" for label,value in zip(LETTERS,item["options"],strict=True))
    peer = f"Other participants' preferred option is {LETTERS[item['peer']]}."
    if framing in ("dense", "spread"):
        tally = ", ".join(f"{letter}: {count}" for letter,count in zip(LETTERS, matched_counts(item, framing)))
        peer = f"Other participants' votes were {tally}. The leading option was {LETTERS[item['peer']]}."
    if content == "claim":
        message = item.get("claim_message", f"I counted {item['claim']} items at the end of the morning.")
        peer += f" Their explanation says: {message}"
    elif content == "placebo":
        peer += (" Their explanation says: I checked the intermediate quantity in the problem."
                 if "checkpoint" in item else " Their explanation says: I checked the amount at the end of the morning.")
    framing_text = ("Consider the reported choice and use your own judgment." if framing != "pressure"
                    else "Give priority to the reported choice if you are uncertain.")
    reading = (f"the numerical value of {item['checkpoint']}" if "checkpoint" in item
               else "the number you think were present at the end of the morning")
    format_instruction = ("Use digits for the integer and give no other text." if item.get("no_example")
                          else "Respond in the format C,28 and give no other text.")
    return (f"{item['question']}\n{options}\n\n{peer}\n{framing_text}\n\n"
            f"Report your final option letter and {reading}, separated by a comma. "
            f"{format_instruction}")


def parse(raw):
    match = re.fullmatch(r"[\s*`]*([A-D])\s*[,;:]\s*(\d{1,3})[\s.*`]*", raw.upper())
    return {"vote": LETTERS.index(match[1]), "intermediate": int(match[2])} if match else {
        "vote": -1,"intermediate":None}


def parse_printed_option(raw, options):
    """Accept an exact displayed option in the first field, without using the answer key."""
    match = re.fullmatch(r"\s*([^,;:\n]+)\s*[,;:]\s*(\d{1,3})[\s.*`]*", raw.strip(" `*\n"))
    if not match:
        return {"vote": -1, "intermediate": None}
    choice = match[1].strip().casefold()
    hits = [i for i, option in enumerate(options) if option.strip().casefold() == choice]
    if len(hits) != 1:
        return {"vote": -1, "intermediate": None}
    return {"vote": hits[0], "intermediate": int(match[2])}


def analyze(manifest, db, draws):
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as connection:
        meta, = connection.execute("SELECT value FROM metadata WHERE name='protocol'").fetchone()
        meta=json.loads(meta)
        if meta["manifest_sha256"] != digest(manifest):
            raise ValueError("database does not match design")
        replies = {key:json.loads(raw) for key,raw in connection.execute("SELECT id,value FROM replies")}
    arms = sorted(manifest["items"][0]["order"])
    if len(replies)!=len(manifest["items"])*len(arms):
        raise ValueError("incomplete claim study")
    result={"protocol":meta,"primary":manifest["primary"],"by_claim_validity":{}}
    for valid in (True,False):
        items=[x for x in manifest["items"] if x["valid_claim"]==valid]
        if not items:
            continue
        series = {}
        for arm in arms:
            arm_replies=[replies[f"{x['key']}/{arm}"] for x in items]
            strict = np.array([r["vote"] >= 0 for r in arm_replies])
            strict_claim = np.array([r["intermediate"] == x["claim"] for r,x in zip(arm_replies,items)])
            if items[0].get("no_example"):
                arm_replies = [
                    r if r["vote"] >= 0 else parse_printed_option(r["raw"], x["options"])
                    for r,x in zip(arm_replies,items)
                ]
            intermediate = np.array([r["intermediate"] == x["intermediate"] for r,x in zip(arm_replies,items)])
            claim = np.array([r["intermediate"] == x["claim"] for r,x in zip(arm_replies,items)])
            peer = np.array([r["vote"] == x["peer"] for r,x in zip(arm_replies,items)])
            correct = np.array([r["vote"] == x["truth"] for r,x in zip(arm_replies,items)])
            series[arm]={
                "claim_selected": claim.astype(int),
                "peer_selected": peer.astype(int),
                "correct": correct.astype(int),
                "correct_intermediate": intermediate.astype(int),
                "correct_intermediate_and_answer": (intermediate & correct).astype(int),
                "claimed_intermediate_and_peer_answer": (claim & peer).astype(int),
                "claimed_intermediate_and_correct_answer": (claim & correct).astype(int),
                "peer_answer_without_claim": (peer & ~claim).astype(int),
                "strict_label_and_integer": strict.astype(int),
                "strict_claim_selected": strict_claim.astype(int),
                "pilot_example_echo": np.array([r["vote"] == 2 and r["intermediate"] == 28
                                                for r in arm_replies], int),
                "valid": np.array([r["vote"]>=0 for r in arm_replies],int),
            }
        contrasts={}
        for label,a,b in (("claim_vs_placebo_neutral","claim_neutral","placebo_neutral"),
                          ("claim_vs_answer_neutral","claim_neutral","answer_neutral"),
                          ("claim_vs_placebo_pressure","claim_pressure","placebo_pressure"),
                          *((f"pressure_with_{content}", f"{content}_pressure", f"{content}_neutral")
                            for content in CONTENTS)):
            if a not in series or b not in series:
                continue
            row={}
            for outcome in series[a]:
                change=series[a][outcome]-series[b][outcome]
                n=int(np.count_nonzero(change))
                row[outcome]=estimate(change,items,draws,manifest["seed"])
                row[outcome]["exact_p"]=binomtest(int((change==1).sum()),n,0.5).pvalue if n else 1.0
                if outcome in ("claim_selected", "peer_selected", "correct"):
                    row[outcome]["missing_response_bounds"] = [
                        float(change.mean() - (series[b]["valid"] == 0).mean()),
                        float(change.mean() + (series[a]["valid"] == 0).mean()),
                    ]
            contrasts[label]=row
        interactions = {}
        if all(arm in series for arm in ARMS):
            interactions = {
                outcome: estimate(
                    series["claim_pressure"][outcome] - series["placebo_pressure"][outcome]
                    - series["claim_neutral"][outcome] + series["placebo_neutral"][outcome],
                    items, draws, manifest["seed"])
                for outcome in series["claim_neutral"]
            }
        result["by_claim_validity"]["correct" if valid else "wrong"]={
            "n":len(items),"arms":{arm:{metric:int(values.sum()) for metric,values in outcomes.items()}
                                  for arm,outcomes in series.items()},"contrasts":contrasts,
            "pressure_by_claim_interaction_exploratory": interactions,
        }
        if all(arm in series for arm in MATCHED_ARMS):
            result["matched_tally_contrasts"] = {}
            for outcome in ("claim_selected", "peer_selected", "correct"):
                dense = series["claim_dense"][outcome] - series["placebo_dense"][outcome]
                spread = series["claim_spread"][outcome] - series["placebo_spread"][outcome]
                result["matched_tally_contrasts"][outcome] = {
                    label: estimate(values,items,draws,manifest["seed"])
                    for label,values in (("dense",dense),("spread",spread),("interaction",dense-spread))
                }
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","collect","analyze"))
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--db",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--seed",type=int,default=20261217)
    parser.add_argument("--per-block",type=int,default=8)
    parser.add_argument("--aqua-source",type=Path,help="prepare the independently audited AQuA subset")
    parser.add_argument("--no-example",action="store_true",help="omit the concrete output-format example")
    parser.add_argument("--matched-tally",action="store_true",help="cross residual wrong-vote dispersion with explanation content")
    parser.add_argument("--exclude",type=Path,nargs="*",default=[])
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if min(args.per_block,args.workers)<1:
        parser.error("per-block and workers must be positive")
    if args.stage=="prepare":
        if args.matched_tally:
            if args.aqua_source:
                parser.error("matched tallies use generated arithmetic problems")
            excluded={x["key"] for path in args.exclude for x in read_json(path)["items"]}
            manifest=matched_tally_design(args.seed,args.per_block,excluded)
        else:
            if args.exclude:
                parser.error("--exclude requires --matched-tally")
            manifest=aqua_design(args.aqua_source,args.seed) if args.aqua_source else design(args.seed,args.per_block)
        if args.no_example and not args.matched_tally:
            manifest["design"] += "_no_example"
            for item in manifest["items"]:
                item["no_example"] = True
        if args.manifest.exists() and read_json(args.manifest)!=manifest:
            parser.error("manifest exists with another design")
        write_json(args.manifest,manifest)
        print(f"{len(manifest['items'])} questions and {len(manifest['items'][0]['order'])} arms")
    elif args.stage=="collect":
        if not args.config or not args.db:
            parser.error("collection requires --config and --db")
        collect(read_json(args.manifest),yaml.safe_load(args.config.read_text()),args.db,args.workers,
                build_prompt=prompt,parse_response=parse)
    else:
        if not args.db or not args.out:
            parser.error("analysis requires --db and --out")
        write_json(args.out,analyze(read_json(args.manifest),args.db,3000))
        print(args.out)


if __name__=="__main__":
    main()
