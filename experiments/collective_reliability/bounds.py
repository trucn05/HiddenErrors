"""Sharp accuracy intervals from first/second correctness moments."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .common import read_json


def win_envelopes(correct: np.ndarray, voters: int, options: int) -> tuple[np.ndarray, np.ndarray]:
    """Guaranteed and possible correct plurality, with ties scored as non-answers."""
    if voters < 1 or options < 2:
        raise ValueError("need at least one voter and two options")
    return 2 * correct > voters, (correct > 0) & (voters - correct <= (options - 1) * (correct - 1))


def extremal_interval(matrix: np.ndarray, moments: np.ndarray, lower, upper) -> dict:
    if not np.isfinite(moments).all():
        raise ValueError("moments must be finite")
    lo = linprog(lower.astype(float), A_eq=matrix, b_eq=moments, method="highs")
    hi = linprog(-upper.astype(float), A_eq=matrix, b_eq=moments, method="highs")
    if not lo.success or not hi.success:
        raise ValueError(f"moment constraints could not be solved: {lo.message}; {hi.message}")
    return {"lower": lo.fun, "upper": -hi.fun, "lower_law": lo.x.tolist(), "upper_law": hi.x.tolist()}


def exchangeable(voters: int, p: float, rho: float, options: int) -> dict:
    """The law returned is over correct-vote counts in ascending count order."""
    if not (0 <= p <= 1 and -1 <= rho <= 1):
        raise ValueError("p or rho out of range")
    correct = np.arange(voters + 1)
    lower, upper = win_envelopes(correct, voters, options)
    matrix = np.stack([np.ones(voters + 1), correct, correct * (correct - 1)])
    moments = np.array([1, voters * p, voters * (voters - 1) * (p * p + rho * p * (1 - p))])
    return extremal_interval(matrix, moments, lower, upper)


def heterogeneous(p: list[float], joint: list[list[float]], options: int) -> dict:
    """Use all pairwise joint correctness probabilities (not correlations)."""
    n = len(p)
    if not 1 <= n <= 12:
        raise ValueError("the exact heterogeneous LP supports 1 to 12 agents")
    jmat = np.asarray(joint, float)
    if jmat.shape != (n, n) or not np.allclose(jmat, jmat.T) or not np.allclose(np.diag(jmat), p):
        raise ValueError("joint must be symmetric with diagonal equal to p")
    patterns = np.array(list(itertools.product((0, 1), repeat=n)))
    pairs = list(itertools.combinations(range(n), 2))
    matrix = np.stack([np.ones(len(patterns)), *patterns.T,
                       *(patterns[:, i] * patterns[:, j] for i, j in pairs)])
    moments = np.array([1, *p, *(jmat[i, j] for i, j in pairs)])
    lower, upper = win_envelopes(patterns.sum(axis=1), n, options)
    return extremal_interval(matrix, moments, lower, upper)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, default=3)
    parser.add_argument("--options", type=int, default=2)
    parser.add_argument("--p", type=float, default=0.6)
    parser.add_argument("--rho", type=float, default=0)
    parser.add_argument("--heterogeneous", type=Path, help="JSON object with p and joint")
    args = parser.parse_args()
    result = (heterogeneous(**read_json(args.heterogeneous), options=args.options)
              if args.heterogeneous else exchangeable(args.agents, args.p, args.rho, args.options))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
