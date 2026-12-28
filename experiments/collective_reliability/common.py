"""Shared scoring and provenance for the new collective-reliability experiments."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def digest(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def question_key(question: str) -> str:
    """Conservative content identity shared across models, options and benchmarks."""
    normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    if not normalized:
        raise ValueError("empty question")
    return digest(normalized)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text())


def votes_from_scores(scores) -> np.ndarray:
    state = np.asarray(scores, dtype=float)
    if state.ndim != 2 or state.shape[1] < 2 or not len(state) or not np.isfinite(state).all():
        raise ValueError("expected a nonempty finite agent-by-option matrix")
    return np.where(np.ptp(state, axis=1) > 0, state.argmax(axis=1), -1)


def vote_summary(votes: np.ndarray, options: int, truth: int = 0) -> dict:
    counts = np.bincount(votes[votes >= 0], minlength=options)
    n = int(counts.sum())
    best, next_best = sorted(counts)[-2:][::-1]
    winner = int(counts.argmax()) if best > next_best else -1
    wrong = counts.copy()
    wrong[truth] = 0
    wrong_n = int(wrong.sum())
    majority = bool(2 * counts[truth] > n)
    nonzero = counts[counts > 0] / n if n else []
    return {
        "winner": winner,
        "valid_votes": n,
        "correct_votes": int(counts[truth]),
        "correct_majority": int(majority),
        "plurality_dispersion_win": int(winner == truth and not majority),
        "margin": float((best - next_best) / n) if n else None,
        "agreement": float((counts * (counts - 1)).sum() / (n * (n - 1))) if n > 1 else None,
        "entropy": float(-sum(x * np.log(x) for x in nonzero) / np.log(options)) if n else None,
        "wrong_collision": (
            float((wrong * (wrong - 1)).sum() / (wrong_n * (wrong_n - 1)))
            if wrong_n > 1 else None
        ),
        "truth_gap": int(counts[truth] - wrong.max()),
    }


def directional(before: int, after: int, truth: int = 0) -> dict:
    return {
        "change": int(before != after),
        "break": int(before == truth and after != truth),
        "rescue": int(before != truth and after == truth),
        "churn": int(before != truth and after != truth and before != after),
        "gain": int(after == truth) - int(before == truth),
    }


def paired_bootstrap(values: np.ndarray, clusters, draws: int, seed: int) -> list[float]:
    """Resample a whole question including every repeat and model on that question."""
    _, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=values)
    sizes = np.bincount(index)
    if len(sums) < 2 or not draws:
        return []
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 256):
        selection = rng.integers(len(sums), size=(min(256, draws - start), len(sums)))
        samples.extend(sums[selection].sum(axis=1) / sizes[selection].sum(axis=1))
    return np.quantile(samples, [0.025, 0.975]).tolist()
