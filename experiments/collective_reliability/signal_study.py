"""Run a split-locked margin gate and paired evidence-by-peer experiment."""
from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from threading import local

import numpy as np
import yaml

from .analyze import estimate
from .collect import debate_agent, initialize, lock_protocol
from .common import ROOT, digest, directional, read_json, vote_summary, write_json
from .concentration import LETTERS, prepare
from .gate import evaluate, fit, weights_for_budget
from .scaling import describe, slopes

ASSIGNMENTS = ("shared", "separate")
ARMS = ("shared_sham", "shared_peer", "separate_sham", "separate_peer")
TOPOLOGY_ARMS = ("shared_ring", "shared_star")
SIZE_GRID = (3, 5, 7, 9)
REPAIR_FOR = {
    "shared_peer": ("repeat", "hide", "reassign", "both"),
    "shared_sham": ("repeat", "reassign"),
    "separate_peer": ("repeat", "hide"),
    "separate_sham": ("repeat",),
}


def prepare_plan(bench_dir: Path, tables: Path, exclusions: list[Path], seed: int) -> dict:
    design = prepare(bench_dir, tables, 72, seed, tuple(exclusions))
    rng = np.random.default_rng(seed)
    populations = {}
    for role, benchmark, quota, factorial_quota, model in (
        ("dev", "arc", 3, 1, "qwen2.5:7b"),
        ("external", "commonsenseqa", 6, 2, "llama3.2:3b"),
    ):
        seen = {}
        selected = []
        for question in (q for q in design["items"] if q["benchmark"] == benchmark):
            bucket = (question["truth"], question["target"])
            rank = seen.get(bucket, 0)
            seen[bucket] = rank + 1
            if rank < quota:
                selected.append(dict(question, factorial=rank < factorial_quota,
                                     repair=rank == 0))
        populations[role] = {
            "model": model,
            "items": [selected[i] for i in rng.permutation(len(selected))],
        }
    return {
        "version": 1, "seed": seed, "agents": 5, "primary_gate": "rank low margin at 25% budget",
        "secondary_gate": "threshold fitted on development, evaluated on external questions",
        "primary_mechanism": "paired peer versus sham difference in answer motion",
        "repair": "paired against a fresh repetition from the same state at equal call budget",
        "source_signal": "one simulated source recommendation, P(correct)=1/2",
        "sources": design["sources"], "exclusion_hashes": design["excluded_manifest_sha256"],
        "populations": populations,
    }


def instructions(question, signal, *, previous=None, peers=None, omit_example=False):
    options = "\n".join(f"{label}. {option}" for label, option in zip(LETTERS, question["options"], strict=True))
    evidence = f"One external source recommends option {LETTERS[signal]}. The source is fallible."
    context = "" if previous is None else f"\nYour prior selection was {LETTERS[previous] if previous >= 0 else 'unavailable'}."
    if peers is not None:
        tally = ", ".join(f"{label}: {count}" for label, count in zip(LETTERS, peers, strict=True))
        context += f"\nOther agents' previous vote counts: {tally}."
    example = "" if omit_example else ", for example A7"
    return (f"Question: {question['question']}\n{options}\n\n{evidence}{context}\n\n"
            "Choose the answer you think is correct. Reply with an option letter and one confidence digit "
            f"from 1 (low) to 9 (high){example}. Give no explanation.")


def parse_reply(text):
    match = re.fullmatch(r"[\s`*]*([A-D])(?:\s*[-,:]?\s*([1-9]))?[\s.)`*]*", text.upper())
    return (LETTERS.index(match[1]), int(match[2]) if match[2] else None) if match else (-1, None)


def recover_period_replies(rows):
    """Recover compact label-period-digit replies without reading any answer text."""
    def recover(reply):
        if reply["vote"] >= 0:
            return reply
        match = re.fullmatch(r"\s*([A-D])\.\s*([1-9])\s*", reply["raw"].upper())
        return dict(reply, vote=LETTERS.index(match[1]), confidence=int(match[2])) if match else reply

    return [dict(row, arms={arm: [recover(r) for r in votes] for arm, votes in row["arms"].items()})
            for row in rows]


def assignments(question, count, rng):
    t, w = question["truth"], question["target"]
    pool = [t] * 4 + [w] * 2 + [i for i in range(4) if i not in (t, w)]
    return {"shared": [int(rng.choice(pool))] * count,
            "separate": rng.choice(pool, size=count, replace=True).tolist()}


def layout(plan, item):
    rng = np.random.default_rng(int(digest([plan["seed"], item["key"]])[:16], 16))
    n = plan["agents"]
    first = assignments(item, n, rng)
    fresh = assignments(item, n, rng)
    return first, fresh, rng


def cell_key(item, arm, slot):
    return f"{item['key']}/{arm}/{slot}"


def load_arm(db, item, arm, n):
    rows = []
    for i in range(n):
        row = db.execute("SELECT value FROM replies WHERE id=?", (cell_key(item, arm, i),)).fetchone()
        if row is None:
            raise ValueError(f"missing {arm} slot {i} for {item['id']}")
        rows.append(json.loads(row[0]))
    return rows


def tally(prior, slot, topology="complete"):
    n = len(prior)
    if topology == "ring":
        neighbors = {(slot-1) % n, (slot+1) % n} - {slot}
    elif topology == "star":
        neighbors = set(range(1,n)) if slot == 0 else {0}
    else:
        neighbors = set(range(n)) - {slot}
    return np.bincount([r["vote"] for i, r in enumerate(prior)
                        if i in neighbors and r["vote"] >= 0], minlength=4).tolist()


def make_jobs(db, plan, item, stage):
    n = plan["agents"]
    first, fresh, rng = layout(plan, item)
    if stage == "gate":
        arms = [(name, first[name], None, None) for name in ASSIGNMENTS]
    elif stage == "format":
        arms = [(f"{name}_no_example", first[name], None, None) for name in ASSIGNMENTS]
    elif stage == "size":
        n = max(SIZE_GRID) - n
        extra_rng = np.random.default_rng(int(digest(["extra-votes", plan["seed"], item["key"]])[:16], 16))
        extra = assignments(item, n, extra_rng)
        extra["shared"] = [first["shared"][0]] * n
        arms = [(f"{name}_extra", extra[name], None, None) for name in ASSIGNMENTS]
    elif stage == "factorial":
        shared = load_arm(db, item, "shared", n)
        separate = load_arm(db, item, "separate", n)
        arms = [("shared_sham", first["shared"], shared, None),
                ("shared_peer", first["shared"], shared, shared),
                ("separate_sham", first["separate"], separate, None),
                ("separate_peer", first["separate"], separate, separate)]
    elif stage == "topology":
        shared = load_arm(db, item, "shared", n)
        arms = [(name, first["shared"], shared, shared) for name in TOPOLOGY_ARMS]
    else:
        arms = []
        for origin, actions in REPAIR_FOR.items():
            kind = origin.split("_")[0]
            prior = load_arm(db, item, origin, n)
            peer_source = load_arm(db, item, kind, n) if origin.endswith("_peer") else None
            for action in actions:
                chosen = "separate" if action in ("reassign", "both") else kind
                peer = None if action in ("hide", "both") else peer_source
                arms.append((f"{origin}.{action}", fresh[chosen], prior, peer))
    jobs = []
    for arm, evidence, prior, peer_source in arms:
        for slot in range(n):
            key = cell_key(item, arm, slot)
            context = instructions(item, evidence[slot],
                                   previous=None if prior is None else prior[slot]["vote"],
                                   peers=None if peer_source is None else tally(peer_source, slot, arm.split("_")[-1]),
                                   omit_example=stage == "format")
            jobs.append((key, context))
    return [jobs[i] for i in rng.permutation(len(jobs))]


def stage_items(population, stage):
    if stage in ("gate", "size", "format"):
        return population["items"]
    selection = "repair" if stage == "topology" else stage
    return [item for item in population["items"] if item[selection]]


def population(plan, role):
    if role == "mirror":
        return {"model": plan["populations"]["dev"]["model"],
                "items": stage_items(plan["populations"]["external"], "repair")}
    return plan["populations"][role]


def collect(plan, role, stage, config, db_path, workers):
    pop = population(plan, role)
    if config["model"] != pop["model"] or config.get("persona"):
        raise ValueError("configuration differs from the frozen model")
    model = {k: config[k] for k in ("model", "backend", "temperature") if k in config}
    state = local()

    def request(prompt):
        if not hasattr(state, "agent"):
            state.agent = debate_agent(config, 0)
        agent = state.agent
        before = agent._request_count, agent._input_tokens, agent._output_tokens
        response = agent._chat_with_retries(prompt)
        vote, confidence = parse_reply(response)
        now = agent._request_count, agent._input_tokens, agent._output_tokens
        return {"raw": response, "vote": vote, "confidence": confidence,
                **{k: b-a for k, a, b in zip(("requests", "input_tokens", "output_tokens"), before, now)}}

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.with_suffix(db_path.suffix + ".lock").open("a") as lock, closing(initialize(db_path)) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_protocol(db, {"plan": digest(plan), "role": role, "model": model})
        items = stage_items(pop, stage)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(items), 4):
                jobs = list(itertools.chain.from_iterable(make_jobs(db, plan, item, stage)
                                                           for item in items[start:start + 4]))
                futures = {pool.submit(request, prompt): key for key, prompt in jobs
                           if not db.execute("SELECT 1 FROM replies WHERE id=?", (key,)).fetchone()}
                errors = []
                for future in as_completed(futures):
                    try:
                        result = future.result()
                    except Exception as exc:
                        errors.append(exc)
                        continue
                    with db:
                        db.execute("INSERT INTO replies VALUES (?,?)", (futures[future], json.dumps(result)))
                if errors:
                    raise RuntimeError("collection paused; completed calls are cached") from errors[0]
                print(f"{role}/{stage}: {min(start+4, len(items))}/{len(items)}", flush=True)


def get_rows(db, plan, role, stage):
    n = plan["agents"]
    result = []
    for item in stage_items(population(plan, role), stage):
        names = ASSIGNMENTS + (() if stage in ("gate", "size", "format") else ARMS)
        if stage == "repair":
            names += tuple(f"{origin}.{action}" for origin, actions in REPAIR_FOR.items() for action in actions)
        if stage == "topology":
            names += TOPOLOGY_ARMS
        arms = {name: load_arm(db, item, f"{name}_no_example" if stage == "format" else name, n)
                for name in names}
        if stage == "size":
            for name in ASSIGNMENTS:
                arms[name] += load_arm(db, item, f"{name}_extra", max(SIZE_GRID) - n)
        summary = {name: vote_summary(np.array([r["vote"] for r in arm]), 4, item["truth"])
                   for name, arm in arms.items()}
        result.append(dict(item, arms=arms, summary=summary))
    return result


def ranked_gate(rows, draws, seed, fraction=0.25):
    gain = np.array([r["gain"] for r in rows])
    keep = np.array([r["keep"] for r in rows])
    features = {
        "margin": np.array([-r["margin"] if r["margin"] is not None else np.nan for r in rows]),
        "entropy": np.array([r["entropy"] or 0 for r in rows]),
        "disagreement": np.array([1-r["agreement"] if r["agreement"] is not None else -1 for r in rows]),
        "confidence": np.array([-r["score_gap"] for r in rows]),
        "oracle": gain,
    }

    def weights_at(indices):
        eligible = np.isfinite(features["margin"][indices])
        n = len(indices)
        k = int(round(fraction * eligible.sum()))
        weights = {"keep": np.zeros(n), "rerun_all": np.ones(n), "random": np.zeros(n)}
        if eligible.any():
            weights["random"][eligible] = k / eligible.sum()
        for name, values in features.items():
            weights[name] = np.zeros(n)
            weights[name][eligible] = weights_for_budget(values[indices][eligible], k)
        return weights, k

    weights, k = weights_at(np.arange(len(rows)))
    rng = np.random.default_rng(seed)
    bootstrap = {name: np.empty(draws) for name in weights}
    for b in range(draws):
        draw = rng.integers(len(rows), size=len(rows))
        sampled, _ = weights_at(draw)
        for name, selection in sampled.items():
            bootstrap[name][b] = np.mean((sampled["margin"]-selection)*gain[draw])
    result = {}
    for name, w in weights.items():
        net_correct = float(w @ gain)
        result[name] = {
            "accuracy": float(np.mean(keep+w*gain)),
            "gated": float(w.sum()), "extra_calls": float(w @ np.array([r["calls"] for r in rows])),
            "expected_rescues": float(w @ (gain==1)), "expected_breaks": float(w @ (gain==-1)),
            "calls_per_net_correction": float(w @ np.array([r["calls"] for r in rows])) / net_correct if net_correct>0 else None,
            "margin_minus_policy": {"mean": float(np.mean((weights["margin"]-w)*gain)),
                                    "ci95": np.quantile(bootstrap[name], [0.025,0.975]).tolist() if draws else []},
        }
    return {"questions": len(rows), "fraction": fraction, "budget": k, "policies": result}


def gate_episodes(rows, role, n=None, *, drop_example=False):
    episodes = []
    for row in rows:
        ballots = {}
        for arm in ASSIGNMENTS:
            ballots[arm] = [r for r in row["arms"][arm][:n]
                            if not (drop_example and (r["vote"], r["confidence"]) == (0, 7))]
        base, rerun = [vote_summary(np.array([r["vote"] for r in ballots[arm]], dtype=int), 4, row["truth"])
                       for arm in ASSIGNMENTS]
        confidence = [r["confidence"] for r in ballots["shared"] if r["confidence"] is not None]
        a, b = (int(x["winner"] == row["truth"]) for x in (base, rerun))
        episodes.append({**base, "keep": a, "gain": b-a, "change": base["winner"] != rerun["winner"],
                         "pair": role,
                         "question": row["key"], "score_gap": float(np.mean(confidence)) if confidence else 10.0,
                         "confidence_votes": len(confidence), "rerun_valid_votes": rerun["valid_votes"],
                         "calls": len(row["arms"]["separate"][:n]),
                         "input_tokens": sum(r["input_tokens"] for r in row["arms"]["separate"][:n]),
                         "output_tokens": sum(r["output_tokens"] for r in row["arms"]["separate"][:n])})
    return episodes


def contrasts(rows, pairs, draws, seed):
    result = {}
    for label, before, after in pairs:
        parts = [directional(r["summary"][before]["winner"], r["summary"][after]["winner"], r["truth"])
                 for r in rows]
        result[label] = {key: estimate([p[key] for p in parts], rows, draws, seed) for key in parts[0]}
    return result


def analyze(plan, stage, db_paths, out, draws, fit_path=None):
    collected, original = {}, {}
    for path in db_paths:
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            metadata, = db.execute("SELECT value FROM metadata WHERE name='protocol'").fetchone()
            meta = json.loads(metadata)
            if meta["plan"] != digest(plan):
                raise ValueError("database does not match plan")
            role = meta["role"]
            if role in collected:
                raise ValueError("multiple databases for one role")
            collected[role] = get_rows(db, plan, role, "gate" if stage == "mixed" else stage)
            if stage == "format":
                original[role] = get_rows(db, plan, role, "gate")
    seed = plan["seed"]
    result = {"plan_sha256": digest(plan), "stage": stage}
    if stage == "gate":
        dev = gate_episodes(collected["dev"], "dev")
        grid = sorted({i/j for j in range(1, plan["agents"]+1) for i in range(j+1)})
        dev_fit = {**fit(dev, grid), "plan_sha256": digest(plan),
                   "dev_questions": sorted(r["question"] for r in dev)}
        if "external" not in collected:
            if out.exists() and read_json(out) != dev_fit:
                raise ValueError("a different threshold is already frozen")
            write_json(out, dev_fit)
            print(out)
            return
        if fit_path is None or read_json(fit_path) != dev_fit:
            raise ValueError("external analysis requires the identical frozen development fit")
        ext = gate_episodes(collected["external"], "external")
        if {r["question"] for r in dev} & {r["question"] for r in ext}:
            raise ValueError("development/test overlap")
        result.update(dev_fit=dev_fit,
                      external_frozen_threshold=evaluate(ext, dev_fit["threshold"], draws, seed),
                      external_fixed_budget=ranked_gate(ext, draws, seed),
                      external_exploratory_budgets=[
                          ranked_gate(ext, 0, seed, fraction)
                          for fraction in (0.125, 0.5, 0.75)
                      ],
                      external_dropping_example=ranked_gate(
                          gate_episodes(collected["external"], "external", drop_example=True), draws, seed
                      ),
                      example_echoes_by_role={
                          role: {arm: sum((r["vote"], r["confidence"]) == (0, 7)
                                         for row in rows for r in row["arms"][arm])
                                 for arm in ASSIGNMENTS}
                          for role, rows in collected.items()
                      },
                      external_nested_three_voters=ranked_gate(gate_episodes(collected["external"], "external", 3), draws, seed),
                      validity={role: {field: sum(r[field] for r in rows)
                                       for field in ("valid_votes", "rerun_valid_votes", "confidence_votes")}
                                for role, rows in (("dev",dev), ("external",ext))})
    elif stage == "format":
        result["by_role"] = {}
        for role, rows in collected.items():
            strict = gate_episodes(rows, role)
            recovered = recover_period_replies(rows)
            replay = gate_episodes(recovered, role)
            original_replay = gate_episodes(recover_period_replies(original[role]), role)
            result["by_role"][role] = {
                "gate": ranked_gate(replay, draws, seed),
                "strict_gate": ranked_gate(strict, draws, seed),
                "original_recoded_gate": ranked_gate(original_replay, draws, seed),
                "valid_votes": {
                    "strict": [sum(e[field] for e in strict) for field in ("valid_votes", "rerun_valid_votes")],
                    "recovered": [sum(e[field] for e in replay) for field in ("valid_votes", "rerun_valid_votes")],
                    "original_recoded": [
                        sum(e[field] for e in original_replay) for field in ("valid_votes", "rerun_valid_votes")
                    ],
                },
                "example_echoes": {
                    arm: sum((r["vote"], r["confidence"]) == (0, 7)
                             for row in recovered for r in row["arms"][arm])
                    for arm in ASSIGNMENTS
                },
            }
    elif stage == "factorial":
        result["by_role"] = {role: contrasts(rows, [
            ("peer_shared", "shared_sham", "shared_peer"),
            ("peer_separate", "separate_sham", "separate_peer"),
            ("evidence_without_peer", "separate_sham", "shared_sham"),
            ("evidence_with_peer", "separate_peer", "shared_peer"),
        ], draws, seed) for role, rows in collected.items()}
        result["excess_peer_motion_by_role"] = {
            role: {kind: estimate([
                int(r["summary"][f"{kind}_peer"]["winner"] != r["summary"][kind]["winner"])
                - int(r["summary"][f"{kind}_sham"]["winner"] != r["summary"][kind]["winner"])
                for r in rows], rows, draws, seed) for kind in ASSIGNMENTS}
            for role, rows in collected.items()
        }
        result["interaction_accuracy_by_role"] = {
            role: estimate([
                sum(weight * int(r["summary"][arm]["winner"] == r["truth"]) for arm, weight in
                    (("shared_peer", 1), ("shared_sham", -1), ("separate_peer", -1), ("separate_sham", 1)))
                for r in rows], rows, draws, seed)
            for role, rows in collected.items()
        }
    elif stage == "topology":
        result["by_role"] = {role: contrasts(rows, [
            ("ring_vs_complete", "shared_peer", "shared_ring"),
            ("star_vs_complete", "shared_peer", "shared_star"),
        ], draws, seed) for role, rows in collected.items()}
    elif stage == "size":
        result["by_role"] = {}
        for role, rows in collected.items():
            panels = {}
            samples = np.random.default_rng(seed).integers(len(rows), size=(draws, len(rows)))
            for n in SIZE_GRID:
                episodes = gate_episodes(rows, role, n)
                x, y, z = (np.asarray([np.nan if e[field] is None else e[field] for e in episodes], float)
                           for field in ("margin", "change", "gain"))
                point = slopes(x, y, z)
                sampled = np.array([slopes(x[i], y[i], z[i]) for i in samples]).reshape(-1, 3)
                if n == SIZE_GRID[0]:
                    baseline, sampled_baseline = point, sampled
                panels[n] = {
                    "gate": ranked_gate(episodes, draws, seed),
                    "margin_slopes": describe(point, sampled),
                    "slope_contrast_vs_three": describe(point-baseline, sampled-sampled_baseline),
                }
            result["by_role"][role] = panels
    elif stage == "mixed":
        mirror = {r["key"]: r for r in collected["mirror"]}
        rows = []
        for row in collected["external"]:
            if row["key"] not in mirror:
                continue
            qwen = mirror[row["key"]]
            summary = {}
            for arm in ASSIGNMENTS:
                for profile, votes in (("qwen", qwen["arms"][arm]),("llama",row["arms"][arm]),
                                       ("mixed",qwen["arms"][arm][:2]+row["arms"][arm][2:])):
                    summary[f"{profile}_{arm}"] = vote_summary(np.array([i["vote"] for i in votes]),4,row["truth"])
            rows.append(dict(row,summary=summary))
        result["matched_questions"] = len(rows)
        result["contrasts"] = contrasts(rows, [
            (f"{arm}_mixed_vs_llama",f"llama_{arm}",f"mixed_{arm}") for arm in ASSIGNMENTS
        ]+[(f"{arm}_mixed_vs_qwen",f"qwen_{arm}",f"mixed_{arm}") for arm in ASSIGNMENTS],draws,seed)
    else:
        result["by_role"] = {role: contrasts(rows, [
            (f"{origin}/{action}", f"{origin}.repeat", f"{origin}.{action}")
            for origin, choices in REPAIR_FOR.items() for action in choices if action != "repeat"
        ], draws, seed) for role, rows in collected.items()}
    write_json(out, result)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--plan", required=True, type=Path)
    prep.add_argument("--bench-dir", type=Path, default=ROOT/"data/raw/benchmarks")
    prep.add_argument("--tables", type=Path, default=ROOT/"results/tables")
    prep.add_argument("--exclude", required=True, nargs="+", type=Path)
    prep.add_argument("--seed", type=int, default=20261217)
    run = sub.add_parser("collect")
    run.add_argument("--plan", required=True, type=Path)
    run.add_argument("--db", required=True, type=Path)
    run.add_argument("--role", choices=("dev","external","mirror"), required=True)
    run.add_argument("--stage", choices=("gate","factorial","repair","topology","size","format"), required=True)
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--workers", type=int, default=2)
    calc = sub.add_parser("analyze")
    calc.add_argument("--plan", required=True, type=Path)
    calc.add_argument("--db", required=True, nargs="+", type=Path)
    calc.add_argument("--stage", choices=("gate","factorial","repair","topology","mixed","size","format"), required=True)
    calc.add_argument("--out", required=True, type=Path)
    calc.add_argument("--bootstrap", type=int, default=3000)
    calc.add_argument("--fit", type=Path, help="frozen development fit for external gate analysis")
    args = parser.parse_args()
    if args.command == "prepare":
        plan = prepare_plan(args.bench_dir, args.tables, args.exclude, args.seed)
        if args.plan.exists() and read_json(args.plan) != plan:
            parser.error("plan exists with a different question selection")
        write_json(args.plan, plan)
        print({role: len(pop["items"]) for role,pop in plan["populations"].items()})
    elif args.command == "collect":
        if args.workers < 1:
            parser.error("workers must be positive")
        collect(read_json(args.plan), args.role,args.stage,yaml.safe_load(args.config.read_text()),args.db,args.workers)
    else:
        analyze(read_json(args.plan),args.stage,args.db,args.out,args.bootstrap,args.fit)


if __name__ == "__main__":
    main()
