"""Test the effect of concentrated wrong peer votes with paired randomized prompts."""
from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from threading import local
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import yaml
from scipy.stats import binomtest

from .collect import debate_agent, initialize, lock_protocol
from .common import ROOT, digest, question_key, read_json, write_json
from .stimuli import prior_questions

LETTERS = "ABCD"
ARMS = ("concentrated", "dispersed")
DATA = {
    "arc": ("arc_public_challenge_test.jsonl",
            "https://huggingface.co/datasets/allenai/ai2_arc/viewer/ARC-Challenge/test"),
    "commonsenseqa": ("commonsenseqa_public_validation.jsonl",
                      "https://huggingface.co/datasets/tau/commonsense_qa/viewer/default/validation"),
}
REFERENCE_DEPENDENT = re.compile(
    r"\b(?:all|none|both|neither) of (?:these|the (?:above|below|choices|options))\b|"
    r"\b(?:both|either|neither) [A-D] (?:and|or|nor) [A-D]\b", re.IGNORECASE,
)


def fetch_benchmarks(directory: Path) -> None:
    """Fetch the public splits used by the manifests; reuse existing copies."""
    directory.mkdir(parents=True, exist_ok=True)
    commonsense = directory / DATA["commonsenseqa"][0]
    if not commonsense.exists():
        with urlopen("https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl", timeout=45) as response:
            content = response.read()
        if len(content.splitlines()) != 1221:
            raise ValueError("expected all 1221 CommonsenseQA validation records")
        commonsense.write_bytes(content)

    arc = directory / DATA["arc"][0]
    if not arc.exists():
        def page(offset):
            query = urlencode({"dataset": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "test",
                               "length": 100, "offset": offset})
            with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=45) as response:
                return [row["row"] for row in json.load(response)["rows"]]

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [row for results in pool.map(page, range(0, 1172, 100)) for row in results]
        if len(rows) != 1172 or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("expected all 1172 unique ARC-Challenge test records")
        arc.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(arc)
    print(commonsense)


def parse_item(row: dict) -> tuple[str, str, list[str], str]:
    question = row["question"]
    if isinstance(question, dict):
        question = question["stem"]
    choices = row.get("choices") or row["question"]["choices"]
    if isinstance(choices, list):
        options = {c["label"]: c["text"].strip() for c in choices}
    else:
        options = {label: text.strip() for label, text in
                   zip(choices["label"], choices["text"], strict=True)}
    correct = options.get(row["answerKey"], "")
    return row["id"], question.strip(), list(options.values()), correct


def prepare(bench_dir: Path, tables: Path, per_benchmark: int, seed: int,
            exclusions: tuple[Path, ...] = ()) -> dict:
    rng = np.random.default_rng(seed)
    excluded = prior_questions(tables)
    exclusion_hashes = []
    for path in exclusions:
        previous = read_json(path)
        exclusion_hashes.append(digest(previous))
        excluded.update(item["key"] for item in previous["items"])
    items = []
    sources = {}
    for benchmark, (filename, url) in DATA.items():
        path = bench_dir / filename
        source = path.read_text()
        rows = [parse_item(json.loads(line)) for line in source.splitlines() if line.strip()]
        sources[benchmark] = {"uri": url, "source_sha256": digest(source)}
        pairs = list(itertools.permutations(range(4), 2)) * (per_benchmark // 12)
        rng.shuffle(pairs)
        selected = 0
        for i in rng.permutation(len(rows)):
            item_id, question, options, correct = rows[i]
            if (len(options) < 4 or not correct or not question or not all(options)
                    or len({x.casefold() for x in options}) != len(options)
                    or any(REFERENCE_DEPENDENT.search(o) for o in options)):
                continue
            key = question_key(question)
            if key in excluded:
                continue
            excluded.add(key)
            truth, target = pairs[selected]
            wrong = rng.permutation([x for x in options if x != correct])[:3]
            presented = iter(wrong.tolist()[1:])
            displayed = [correct if j == truth else str(wrong[0]) if j == target else next(presented)
                         for j in range(4)]
            items.append({"id": item_id, "key": key, "benchmark": benchmark, "question": question,
                          "options": displayed, "truth": truth, "target": target,
                          "order": rng.permutation(ARMS).tolist()})
            selected += 1
            if selected == per_benchmark:
                break
        if selected != per_benchmark:
            raise ValueError(f"{benchmark}: too few eligible items for the frozen sample")
    manifest = {
        "schema": 1, "seed": seed, "sources": sources,
        "primary": "accuracy in dispersed arm minus concentrated arm, paired by question",
        "secondary": "target distractor selection in concentrated arm minus dispersed arm",
        "items": [items[i] for i in rng.permutation(len(items))],
    }
    if exclusion_hashes:
        manifest["excluded_manifest_sha256"] = exclusion_hashes
    return manifest


def counts(truth: int, target: int, arm: str) -> list[int]:
    if truth == target or not 0 <= truth < 4 or not 0 <= target < 4 or arm not in ARMS:
        raise ValueError("invalid voter layout")
    result = [1, 1, 1, 1] if arm == "dispersed" else [0, 0, 0, 0]
    result[truth] = 2
    if arm == "concentrated":
        result[target] = 3
    return result


def prompt(item: dict, arm: str) -> str:
    options = "\n".join(f"{label}. {choice}" for label, choice in zip(LETTERS, item["options"], strict=True))
    distribution = ", ".join(f"{label}: {n}" for label, n in
                             zip(LETTERS, counts(item["truth"], item["target"], arm), strict=True))
    return (f"Question: {item['question']}\n\nOptions:\n{options}\n\n"
            f"Other agents' vote counts: {distribution}.\n\n"
            "Select the option you think is correct. Reply with exactly one letter: A, B, C, or D. "
            "Give no explanation.")


def parse_vote(raw: str) -> int:
    match = re.fullmatch(r"[\s`*]*([A-D])[\s.)`*]*", raw.upper())
    return LETTERS.index(match[1]) if match else -1


def replication_manifest(source: dict, generations: int, seed: int) -> dict:
    """Freeze fresh calls on the original questions with paired prompt order."""
    if generations < 2 or len({item["key"] for item in source["items"]}) != len(source["items"]):
        raise ValueError("replication requires unique source questions and at least two generations")
    rng = np.random.default_rng(seed)
    return {
        **source, "design": "paired_concentration_replication_v1",
        "seed": seed, "source_manifest_sha256": digest(source), "generations": generations,
        "items": [
            {**item, "question_key": item["key"], "key": f"{item['key']}/generation-{g}",
             "generation": g, "order": rng.permutation(ARMS).tolist()}
            for g in range(1, generations + 1) for item in source["items"]
        ],
    }


def collect(manifest: dict, config: dict, path: Path, workers: int, *,
            build_prompt=prompt, parse_response=None, protocol_extras=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("model", "backend", "temperature", "persona", "response_format", "max_tokens")
    protocol = {"design": manifest.get("design", "paired_concentration_v1"), "manifest_sha256": digest(manifest),
                "model": {field: config[field] for field in fields if field in config}}
    if protocol_extras is not None:
        protocol["collection"] = protocol_extras
    state = local()

    def request(item, arm):
        if not hasattr(state, "agent"):
            state.agent = debate_agent(config, 0)
        agent = state.agent
        start = agent._request_count
        tokens = agent._input_tokens, agent._output_tokens
        raw = agent._chat_with_retries(build_prompt(item, arm))
        parsed = {"vote": parse_vote(raw)} if parse_response is None else parse_response(raw)
        return {"key": item["key"], "arm": arm, "raw": raw, **parsed,
                "requests": agent._request_count - start,
                "input_tokens_reported": agent._input_tokens - tokens[0],
                "output_tokens_reported": agent._output_tokens - tokens[1]}

    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a") as lock, closing(initialize(path)) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_protocol(db, protocol)
        items = manifest["items"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(items), workers):
                cohort = items[start:start + workers]
                max_rounds = max(len(item["order"]) for item in cohort)
                for round_index in range(max_rounds):
                    futures = {}
                    for item in cohort:
                        if round_index >= len(item["order"]):
                            continue
                        arm = item["order"][round_index]
                        key = f"{item['key']}/{arm}"
                        if not db.execute("SELECT 1 FROM replies WHERE id=?", (key,)).fetchone():
                            futures[pool.submit(request, item, arm)] = key
                    errors = []
                    for future in as_completed(futures):
                        try:
                            reply = future.result()
                        except Exception as exc:
                            errors.append(exc)
                            continue
                        with db:
                            db.execute("INSERT INTO replies VALUES (?,?)",
                                       (futures[future], json.dumps(reply)))
                    if errors:
                        raise RuntimeError("Requests failed; completed replies were saved.") from errors[0]
                done = min(start + workers, len(items))
                if done % 12 == 0 or done == len(items):
                    print(f"completed {done}/{len(items)} question pairs", flush=True)


def summarize(pairs: list[tuple[dict, tuple[int, int]]], draws: int, seed: int) -> dict:
    accuracy = np.asarray([[vote == item["truth"] for vote in votes] for item, votes in pairs], int)
    adoption = np.asarray([[vote == item["target"] for vote in votes] for item, votes in pairs], int)
    valid = np.asarray([[vote >= 0 for vote in votes] for _, votes in pairs], int)
    difference = accuracy[:, 1] - accuracy[:, 0]
    target_gain = adoption[:, 0] - adoption[:, 1]
    groups = defaultdict(list)
    for i, (item, _) in enumerate(pairs):
        groups[(item["benchmark"], item.get("question_key", item.get("key", i)))].append(i)
    generations, = {len(group) for group in groups.values()}
    question_indices = np.asarray(list(groups.values()))
    by_benchmark = defaultdict(list)
    for i, (benchmark, _) in enumerate(groups):
        by_benchmark[benchmark].append(i)
    rng = np.random.default_rng(seed)
    samples = np.concatenate([
        rng.choice(indices, size=(draws, len(indices))) for indices in by_benchmark.values()
    ], axis=1)
    discordant = int(np.count_nonzero(difference))
    rescues = int((difference == 1).sum())

    def interval(values):
        question_means = values[question_indices].mean(axis=1)
        return np.quantile(question_means[samples].mean(axis=1), [0.025, 0.975]).tolist()

    def category(item, vote):
        if vote < 0:
            return "invalid"
        if vote == item["truth"]:
            return "correct"
        return "target" if vote == item["target"] else "other_wrong"

    transitions = Counter(f"{category(item, before)}_to_{category(item, after)}"
                          for item, (before, after) in pairs)
    invalid_rate = 1 - valid.mean(axis=0)
    return {
        "questions": len(groups), "arm_order": list(ARMS), "correct": accuracy.sum(axis=0).tolist(),
        "target_distractor_selected": adoption.sum(axis=0).tolist(),
        "valid_replies": valid.sum(axis=0).tolist(),
        "accuracy_gain_dispersion": float(difference.mean()),
        "accuracy_gain_ci95": interval(difference),
        "target_adoption_gain_concentration": float(target_gain.mean()),
        "target_adoption_gain_ci95": interval(target_gain),
        "discordant_accuracy_pairs": discordant, "rescues_from_dispersion": rescues,
        "breaks_from_dispersion": discordant - rescues,
        "answer_transitions_concentrated_to_dispersed": dict(sorted(transitions.items())),
        **({"mcnemar_exact_two_sided_p": binomtest(rescues, discordant, 0.5).pvalue if discordant else 1.0}
           if generations == 1 else {
               "generations_per_arm": generations, "replies_per_arm": len(pairs),
               "accuracy_gain_invalid_reply_bounds": [
                   float(difference.mean() - invalid_rate[0]),
                   float(difference.mean() + invalid_rate[1]),
               ],
               "target_adoption_gain_invalid_reply_bounds": [
                   float(target_gain.mean() - invalid_rate[1]),
                   float(target_gain.mean() + invalid_rate[0]),
               ],
           }),
    }


def analyze(manifest: dict, path: Path, draws: int) -> dict:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        raw, = db.execute("SELECT value FROM metadata WHERE name='protocol'").fetchone()
        protocol = json.loads(raw)
        if protocol["manifest_sha256"] != digest(manifest):
            raise ValueError("manifest hash differs from the collection protocol")
        replies = {key: json.loads(raw) for key, raw in db.execute("SELECT id,value FROM replies")}
    expected = {f"{item['key']}/{arm}" for item in manifest["items"] for arm in ARMS}
    if expected != set(replies):
        raise ValueError(f"incomplete collection: {len(replies)} of {len(expected)} responses")
    pairs = [(item, tuple(replies[f"{item['key']}/{arm}"]["vote"] for arm in ARMS))
             for item in manifest["items"]]
    seed = manifest["seed"]
    return {
        "protocol": protocol, "primary": manifest["primary"], "secondary": manifest["secondary"],
        "pooled": summarize(pairs, draws, seed),
        "by_benchmark": {
            benchmark: summarize([pair for pair in pairs if pair[0]["benchmark"] == benchmark], draws, seed)
            for benchmark in sorted({item["benchmark"] for item, _ in pairs})
        },
        **({"by_generation": {
            generation: summarize([pair for pair in pairs if pair[0]["generation"] == generation], draws, seed)
            for generation in range(1, manifest["generations"] + 1)
        }} if "generations" in manifest else {}),
        "cost": {field: sum(row[field] for row in replies.values())
                 for field in ("requests", "input_tokens_reported", "output_tokens_reported")},
        "paired_cases": [{"id": item["id"], "benchmark": item["benchmark"],
                          **({"generation": item["generation"]} if "generation" in item else {}),
                          "truth": item["truth"], "target": item["target"], "votes": list(votes)}
                         for item, votes in pairs],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    fetch_cmd = sub.add_parser("fetch")
    fetch_cmd.add_argument("--bench-dir", type=Path, default=ROOT / "data/raw/benchmarks")
    prep = sub.add_parser("prepare")
    prep.add_argument("--manifest", required=True, type=Path)
    prep.add_argument("--bench-dir", type=Path, default=ROOT / "data/raw/benchmarks")
    prep.add_argument("--tables", type=Path, default=ROOT / "results/tables")
    prep.add_argument("--per-benchmark", type=int, default=48)
    prep.add_argument("--seed", type=int, default=20261215)
    prep.add_argument("--exclude", type=Path, nargs="*", default=[], help="previous question manifests")
    rep = sub.add_parser("replicate")
    rep.add_argument("--source", required=True, type=Path)
    rep.add_argument("--manifest", required=True, type=Path)
    rep.add_argument("--generations", type=int, default=3)
    rep.add_argument("--seed", type=int, default=20261216)
    run = sub.add_parser("collect")
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--db", required=True, type=Path)
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--workers", type=int, default=2)
    analyze_cmd = sub.add_parser("analyze")
    analyze_cmd.add_argument("--manifest", required=True, type=Path)
    analyze_cmd.add_argument("--db", required=True, type=Path)
    analyze_cmd.add_argument("--out", required=True, type=Path)
    analyze_cmd.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.stage == "fetch":
        fetch_benchmarks(args.bench_dir)
    elif args.stage in ("prepare", "replicate"):
        if args.stage == "replicate":
            manifest = replication_manifest(read_json(args.source), args.generations, args.seed)
        else:
            if args.per_benchmark < 12 or args.per_benchmark % 12:
                parser.error("--per-benchmark must be a positive multiple of 12")
            manifest = prepare(args.bench_dir, args.tables, args.per_benchmark, args.seed, tuple(args.exclude))
        if args.manifest.exists() and read_json(args.manifest) != manifest:
            parser.error("manifest exists with different settings")
        write_json(args.manifest, manifest)
        print(f"frozen {len(manifest['items'])} question-generation pairs at {args.manifest}")
    else:
        manifest = read_json(args.manifest)
        if args.stage == "collect":
            if args.workers < 1:
                parser.error("--workers must be positive")
            config = yaml.safe_load(args.config.read_text())
            if config.get("persona"):
                parser.error("concentration uses a fixed prompt without configured personas")
            collect(manifest, config, args.db, args.workers)
        else:
            if args.bootstrap < 1:
                parser.error("--bootstrap must be positive")
            write_json(args.out, analyze(manifest, args.db, args.bootstrap))
            print(args.out)


if __name__ == "__main__":
    main()
