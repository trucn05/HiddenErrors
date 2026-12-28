"""Re-query only DeepSeek vote-grid outputs censored at the 512-token cap.

Raw original databases are read-only and never edited. Repaired replies are
stored in a separate audit directory and can be overlaid by the offline scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
from collections import defaultdict
from pathlib import Path

from . import concentration, v4_vote_grid
from .claim_transfer import read_collection
from .common import digest, read_json, write_json


def censor_metadata(reply: dict) -> dict:
    raw = reply.get("raw", "")
    return {
        "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "output_tokens_reported": reply.get("output_tokens_reported"),
        "requests": reply.get("requests"),
    }


def prepare_retry_plan(plan: dict, replies: dict, max_tokens: int) -> dict:
    retry_arms = defaultdict(list)
    originals = {}
    for item in plan["items"]:
        for arm in item["order"]:
            key = f"{item['key']}/{arm}"
            reply = replies[key]
            raw = reply.get("raw", "")
            if not raw.strip() and int(reply.get("output_tokens_reported") or 0) >= 512:
                retry_arms[item["key"]].append(arm)
                originals[key] = censor_metadata(reply)
    items = []
    for item in plan["items"]:
        arms = retry_arms.get(item["key"])
        if arms:
            items.append({**item, "order": [arm for arm in v4_vote_grid.SCALES if arm in arms]})
    retry_plan = {
        **plan,
        "design": "v4_votes_grid_truncated_retry_v1",
        "parent_revision_manifest_sha256": digest(plan),
        "max_tokens": max_tokens,
        "retry_trigger": "empty assistant content in a prior attempt; retry at the configured higher output-token cap",
        "items": items,
    }
    return retry_plan, originals


def run(work: Path, out: Path, base_url: str, workers: int, max_tokens: int,
        timeout: int, max_retries: int):
    model = "deepseek"
    overlay_path = out / "repaired_deepseek_replies.json"
    all_replacements = read_json(overlay_path) if overlay_path.exists() else {}
    records = []
    for benchmark in v4_vote_grid.BENCHMARKS:
        cell = work / benchmark
        original_plan = read_json(cell / f"{model}-revision-manifest.json")
        original_replies, _ = read_collection(original_plan, cell / f"{model}.db")
        retry_plan_path = out / benchmark / f"deepseek-retry-{max_tokens}-manifest.json"
        if retry_plan_path.exists():
            retry_plan = read_json(retry_plan_path)
            if (retry_plan.get("parent_revision_manifest_sha256") != digest(original_plan)
                    or retry_plan.get("max_tokens") != max_tokens):
                raise ValueError(f"retry manifest does not match this source/protocol: {retry_plan_path}")
            originals = {
                f"{item['key']}/{arm}": censor_metadata(original_replies[f"{item['key']}/{arm}"])
                for item in retry_plan["items"] for arm in item["order"]
            }
        else:
            effective_replies = {**original_replies, **all_replacements}
            retry_plan, originals = prepare_retry_plan(original_plan, effective_replies, max_tokens)
            if not retry_plan["items"]:
                print(f"{benchmark}: no token-censored empty replies")
                continue
            v4_vote_grid.v4_run.freeze(retry_plan_path, retry_plan)
        retry_db = retry_plan_path.with_name(f"deepseek-retry-{max_tokens}.db")
        config = {
            "model": v4_vote_grid.MODELS[model], "backend": "openai", "base_url": base_url,
            "temperature": 1.0, "timeout": timeout, "max_tokens": max_tokens,
            "max_retries": max_retries,
        }
        extras = {
            "endpoint_sha256": digest(base_url), "repair_parent_manifest_sha256": digest(original_plan),
            "retry_trigger": retry_plan["retry_trigger"], "max_tokens": max_tokens,
            "prompt_template_sha256": digest(inspect.getsource(v4_vote_grid.v4_run.vote_prompt)),
            "parser_sha256": digest(inspect.getsource(concentration.parse_vote)),
        }
        concentration.collect(
            retry_plan, config, retry_db, workers,
            build_prompt=v4_vote_grid.v4_run.vote_prompt, protocol_extras=extras,
        )
        replacements, _ = read_collection(retry_plan, retry_db)
        for key, reply in replacements.items():
            original = originals[key]
            record = {
                "model": v4_vote_grid.MODELS[model], "benchmark": benchmark, "reply_id": key,
                **original,
                "replacement_raw_sha256": hashlib.sha256(reply.get("raw", "").encode("utf-8")).hexdigest(),
                "replacement_nonempty": bool(reply.get("raw", "").strip()),
                "replacement_output_tokens": reply.get("output_tokens_reported"),
                "retry_db": str(retry_db),
            }
            records.append(record)
            if reply.get("raw", "").strip():
                all_replacements[key] = reply
        print(f"{benchmark}: retried {len(replacements)} censored replies; "
              f"usable text {sum(bool(r.get('raw', '').strip()) for r in replacements.values())}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    write_json(overlay_path, all_replacements)
    write_json(out / "deepseek_retry_audit.json", {
        "design": "v4_votes_grid_truncated_retry_v1", "max_tokens": max_tokens,
        "retried": len(records), "nonempty_replacements": len(all_replacements),
        "replies": records,
    })
    print(f"Saved {len(all_replacements)} nonempty replacement replies to {overlay_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=v4_vote_grid.WORK)
    parser.add_argument("--out", type=Path, default=v4_vote_grid.WORK / "answer-audit-v1/truncation-repair")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=900,
                        help="per-request HTTP timeout in seconds (DeepSeek reasoning can be slow)")
    parser.add_argument("--max-retries", type=int, default=2,
                        help="retries per timed-out request; completed replies are checkpointed")
    args = parser.parse_args()
    if args.workers < 1 or args.max_tokens < 513 or args.timeout < 1 or args.max_retries < 1:
        parser.error("workers, timeout, and retries must be positive; max-tokens must exceed 512")
    run(args.work, args.out, args.base_url, args.workers, args.max_tokens,
        args.timeout, args.max_retries)


if __name__ == "__main__":
    main()
