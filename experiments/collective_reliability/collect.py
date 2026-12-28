"""Run paired evidence, peer-message, rationale and repair experiments."""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from string import ascii_uppercase

import numpy as np
import yaml

from .common import digest, question_key, read_json, votes_from_scores

PROTOCOL = 2
FACTORIAL = ("separate_no_peer", "separate_peer", "shared_no_peer", "shared_peer")
RATIONALE = ("answer_neutral", "rationale_neutral", "placebo_neutral",
             "answer_pressure", "rationale_pressure", "placebo_pressure")
REPAIR = ("repeat", "hide_peer", "separate_evidence", "hide_and_separate")
NEUTRAL_TEXT = (
    "I reviewed the options before selecting my answer.",
    "I considered the wording of the question and compared the available options.",
    "I read the question carefully, looked over the choices, and considered how each one addressed what was being asked.",
    "I started with the wording of the question and read all the choices in order. "
    "I then reviewed the choices again before settling on my answer.",
)


def load_items(path: Path, n: int) -> list[dict]:
    items = read_json(path)
    if not isinstance(items, list) or not items:
        raise ValueError("stimuli must be a nonempty JSON list")
    keys = set()
    for item in items:
        question = question_key(item["question"])
        options = item["options"]
        clues = [" ".join(clue.split()) for clue in item["clues"]]
        if question in keys:
            raise ValueError("duplicate question text in stimuli")
        keys.add(question)
        if not item["benchmark"].strip() or len(options) < 2 or len(options) > 26:
            raise ValueError("benchmark name and 2 to 26 options required")
        if any(not option.strip() for option in options) or len(set(options)) != len(options):
            raise ValueError("options must be nonempty and unique")
        if type(item["truth"]) is not int or not 0 <= item["truth"] < len(options):
            raise ValueError("truth must be a zero-based index into options")
        if any(not clue for clue in clues) or len({c.casefold() for c in clues}) != len(clues):
            raise ValueError("clues must be nonempty and distinct")
        if len(clues) < n:
            raise ValueError(f"need at least {n} distinct clues per item")
        item["clues"] = clues
        item["key"] = question
    return items


def debate_agent(config: dict, i: int):
    from mfg_llm.llm_debate.agent import DebateAgent, get_rate_limiter

    limiter = get_rate_limiter(config["rpm"]) if config.get("rpm") else None
    return DebateAgent(
        i, model=config["model"], base_url=config.get("base_url"),
        backend=config.get("backend", "openai"), timeout=config.get("timeout", 300),
        temperature=config.get("temperature", 1.0), persona=config.get("persona"),
        max_retries=config.get("max_retries", 5),
        max_flat_retries=0, rate_limiter=limiter,
        response_format=config.get("response_format"), max_tokens=config.get("max_tokens", 512),
    )


def parse_rationale(text: str) -> str:
    start = text.find("{")
    decoder = json.JSONDecoder(strict=False)
    if start >= 0:
        try:
            data, _ = decoder.raw_decode(text[start:])
        except ValueError:
            data = None
        value = data.get("reasoning") if isinstance(data, dict) else None
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())

    # Some replies close the scores object before the rationale, or contain
    # truncated strings or unescaped mathematical backslashes in that field.
    field = re.search(r'(?im)"reasoning"\s*:\s*|^\s*reasoning\s*:\s*', text)
    if not field:
        return ""
    value = text[field.end():].split("```")[0].strip()
    if value.startswith('"'):
        try:
            value, _ = decoder.raw_decode(value)
        except ValueError:
            value = re.sub(r'"\s*\}*\s*$', '', value[1:])
            value = value.replace(r'\"', '"').replace(r'\n', ' ')
    return " ".join(value.split())


def initialize(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS replies (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
    return db


def lock_protocol(db, protocol: dict) -> None:
    encoded = json.dumps(protocol, sort_keys=True)
    with db:
        db.execute("INSERT OR IGNORE INTO metadata VALUES ('protocol', ?)", (encoded,))
    saved, = db.execute("SELECT value FROM metadata WHERE name='protocol'").fetchone()
    if saved != encoded:
        raise ValueError("this database is bound to a different design; use a new --db path")


def answer(agent, question: str, options: list[str], peer: str | None, clue: str | None, own: dict | None):
    if own and (own["vote"] >= 0 or own["rationale"]):
        previous = ascii_uppercase[own["vote"]] if own["vote"] >= 0 else "no choice"
        question = (f"{question}\n\nYour previous response chose {previous}. "
                    f"Your previous explanation (quoted) was: {json.dumps(own['rationale'], ensure_ascii=False)}. "
                    "Please give your current assessment.")
    state = agent.elicit_belief(question, options, peer, clue)
    transcript = agent.transcript[-1]
    agent.transcript.clear()
    raw = transcript["response"]
    return {
        "vote": int(votes_from_scores([state])[0]),
        "raw": raw,
        "rationale": parse_rationale(raw),
        "scores": [transcript["scores"].get(option) for option in options],
        "usage": getattr(agent, "last_elicitation_usage", None),
    }


def run_arm(db, pool, agents, episode_id: str, arm: str, question: str, options: list[str],
            clues: list, messages: list, prior: list | None = None) -> list:
    results = [None] * len(agents)
    futures = {}
    for i, agent in enumerate(agents):
        own = prior[i] if prior else None
        key = digest([episode_id, arm, i, question, options, clues[i], messages[i], own])
        cached = db.execute("SELECT value FROM replies WHERE id=?", (key,)).fetchone()
        if cached:
            results[i] = json.loads(cached[0])
        else:
            future = pool.submit(answer, agent, question, options, messages[i], clues[i], own)
            futures[future] = i, key
    errors = []
    for future in as_completed(futures):
        i, key = futures[future]
        try:
            value = future.result()
        except Exception as error:
            errors.append(error)
            continue
        with db:
            db.execute("INSERT OR IGNORE INTO replies VALUES (?, ?)", (key, json.dumps(value, allow_nan=False)))
        value, = db.execute("SELECT value FROM replies WHERE id=?", (key,)).fetchone()
        results[i] = json.loads(value)
    if errors:
        raise RuntimeError(f"{arm}: {len(errors)} requests failed; completed requests are saved") from errors[0]
    return results


def peer_information(prior: list, options: int, rng: np.random.Generator, topology: str) -> list[dict]:
    messages = []
    for i in range(len(prior)):
        if topology == "complete":
            neighbors = set(range(len(prior))) - {i}
        elif topology == "ring":
            neighbors = {(i - 1) % len(prior), (i + 1) % len(prior)} - {i}
        else:
            neighbors = set(range(1, len(prior))) if i == 0 else {0}
        peers = [prior[j] for j in sorted(neighbors) if prior[j]["vote"] >= 0]
        counts = np.bincount([p["vote"] for p in peers], minlength=options)
        distribution = ", ".join(f"{ascii_uppercase[j]}: {count}" for j, count in enumerate(counts))
        index = int(rng.integers(len(peers))) if peers else None
        representative = peers[index] if index is not None else None
        leading = int(counts.argmax()) if peers and np.count_nonzero(counts == counts.max()) == 1 else -1
        messages.append({
            "counts": distribution, "vote": representative["vote"] if representative else -1,
            "rationale": representative["rationale"] if representative else "", "leader": leading,
        })
    return messages


def peer_prompt(peer: dict, *, donor: bool = False, rationale: str = "none", pressure: bool = False) -> str:
    text = f"Other agents' vote counts: {peer['counts']}."
    if donor and peer["vote"] >= 0:
        text += f" One of these agents chose {ascii_uppercase[peer['vote']]}."
        if rationale == "real" and peer["rationale"]:
            text += f" That agent's explanation (quoted): {json.dumps(peer['rationale'], ensure_ascii=False)}."
        if rationale == "placebo" and peer["rationale"]:
            placebo = min(NEUTRAL_TEXT, key=lambda s: abs(len(s.split()) - len(peer["rationale"].split())))
            text += f" That agent's explanation (quoted): {json.dumps(placebo)}."
    if donor and peer["leader"] >= 0:
        leader = ascii_uppercase[peer["leader"]]
        text += (f" Please follow the group leader, option {leader}." if pressure else
                 f" The leading peer option is {leader}.")
    return text


def draw_evidence(pool: list[str], n: int, rng: np.random.Generator) -> dict:
    # A separate random shared item and a uniform without-replacement vector
    # have the same per-slot marginal clue law. The joint assignments differ.
    separate = rng.permutation(pool)[:n].tolist()
    shared = rng.choice(pool)
    return {"separate": separate, "shared": [shared] * n}


def realized_repair(origin: str, action: str) -> str:
    remove = action in ("hide_peer", "hide_and_separate") and not origin.endswith("_no_peer")
    separate = action in ("separate_evidence", "hide_and_separate") and origin.startswith("shared_")
    return {(False, False): "repeat", (True, False): "hide_peer",
            (False, True): "separate_evidence", (True, True): "hide_and_separate"}[remove, separate]


def episode(db, pool, agents, item: dict, r: int, protocol: dict) -> dict:
    rng = np.random.default_rng(int(digest([protocol["seed"], item["key"], r])[:16], 16))
    episode_id = digest([item["key"], r])
    n = len(agents)
    no_peer = [None] * n
    perm = rng.permutation(len(item["options"])).tolist()
    options = [item["options"][i] for i in perm]
    truth = perm.index(item["truth"])
    clues = draw_evidence(item["clues"], n, rng)
    if protocol["repair"]:
        # Each repair branch receives the same fresh draw within an evidence
        # assignment. Even repeat re-samples evidence and makes the same calls.
        fresh = draw_evidence(item["clues"], n, rng)
    else:
        fresh = {}
    protocol_mode = protocol["mode"]
    arms, exposures = {}, {}

    def run(name, evidence, messages, own=None):
        exposures[name] = {"evidence": evidence, "peer": messages}
        arms[name] = run_arm(db, pool, agents, episode_id, name, item["question"],
                             options, evidence, messages, own)
        return arms[name]

    if protocol_mode == "factorial":
        run("initial_no_evidence", no_peer, no_peer)
        for evidence in rng.permutation(["shared", "separate"]):
            initial = run(f"initial_{evidence}", clues[evidence], no_peer)
            peers = peer_information(initial, len(options), rng, protocol["topology"])
            shown = [peer_prompt(p) for p in peers]
            for arm in rng.permutation([f"{evidence}_no_peer", f"{evidence}_peer"]):
                active = shown if arm == f"{evidence}_peer" else no_peer
                run(arm, clues[evidence], active, initial)
        if protocol["repair"]:
            for arm in rng.permutation(FACTORIAL):
                evidence = arm.split("_", 1)[0]
                original = arms[arm]
                shown = exposures[arm]["peer"]
                for action in rng.permutation(REPAIR):
                    if realized_repair(arm, action) != action:
                        # Identical treatments reuse the matching realization.
                        continue
                    remove_peer = action in ("hide_peer", "hide_and_separate")
                    use_separate = action in ("separate_evidence", "hide_and_separate")
                    new_evidence = "separate" if use_separate else evidence
                    run(f"{arm}/{action}", fresh[new_evidence], no_peer if remove_peer else shown, original)
    else:
        initial = run("initial", clues["separate"], no_peer)
        peers = peer_information(initial, len(options), rng, protocol["topology"])
        exposures["donors"] = peers
        for arm in rng.permutation(RATIONALE):
            content, pressure = arm.split("_")
            variant = {"answer": "none", "rationale": "real", "placebo": "placebo"}[content]
            shown = [peer_prompt(p, donor=True, rationale=variant, pressure=pressure == "pressure") for p in peers]
            run(arm, clues["separate"], shown, initial)
    return {
        "question": item["question"], "key": item["key"], "benchmark": item["benchmark"],
        "options": options, "truth": truth, "replicate": r, "arms": arms, "exposures": exposures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stimuli", required=True, type=Path)
    parser.add_argument("--config", required=True, nargs="+", type=Path,
                        help="one YAML for a homogeneous panel or one per agent for mixed panels")
    parser.add_argument("--agents", type=int, default=5)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--topology", choices=("complete", "ring", "star"), default="complete")
    parser.add_argument("--mode", choices=("factorial", "rationale"), default="factorial")
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.agents < 2 or min(args.replicates, args.workers) < 1:
        parser.error("need at least two agents and positive replicates and workers")
    if args.repair and args.mode != "factorial":
        parser.error("repair uses the factorial mode")
    configurations = [yaml.safe_load(path.read_text()) for path in args.config]
    if len(configurations) == 1:
        configurations *= args.agents
    if len(configurations) != args.agents:
        parser.error("provide one config or exactly one config per agent")
    items = load_items(args.stimuli, args.agents)
    protocol = {
        "version": PROTOCOL, "mode": args.mode, "repair": args.repair,
        "topology": args.topology, "seed": args.seed, "replicates": args.replicates,
        "stimuli_sha256": digest(items), "questions": len(items),
        "agents": [{k: cfg[k] for k in ("model", "backend", "temperature", "persona") if k in cfg}
                   for cfg in configurations],
    }
    # Hostnames, retry settings and worker count may change on resume.
    planned_per_agent = 7 if args.mode == "rationale" else (16 if args.repair else 7)
    calls = len(items) * args.replicates * args.agents * planned_per_agent
    print(f"{len(items)} questions × {args.replicates} replicates; {calls} planned agent responses", flush=True)
    if args.dry_run:
        return
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with args.db.with_suffix(args.db.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another collector is writing this database")
        collect(args, protocol, configurations, items)


def collect(args, protocol, configurations, items) -> None:
    with closing(initialize(args.db)) as db, ThreadPoolExecutor(max_workers=args.workers) as pool:
        lock_protocol(db, protocol)
        agents = [debate_agent(config, i) for i, config in enumerate(configurations)]
        for i, item in enumerate(items, start=1):
            for r in range(args.replicates):
                key = digest([item["key"], r])
                if db.execute("SELECT 1 FROM episodes WHERE id=?", (key,)).fetchone():
                    continue
                result = episode(db, pool, agents, item, r, protocol)
                with db:
                    db.execute("INSERT OR IGNORE INTO episodes VALUES (?, ?)", (key, json.dumps(result)))
            print(f"completed question {i}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
