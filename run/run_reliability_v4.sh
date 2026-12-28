#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${RELIABILITY_PYTHON:-python3}
if [[ -z "${RELIABILITY_PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then
    python_bin=.venv/bin/python
  elif [[ -x ../.venv/bin/python ]]; then
    python_bin=../.venv/bin/python
  fi
fi

if [[ "${1:-}" == offline ]]; then
  shift
  exec "$python_bin" -m experiments.collective_reliability.v4_collectives \
    --out data/processed/reliability/v4/collectives "$@"
fi
if [[ "${1:-}" == vote-grid ]]; then
  shift
  exec "$python_bin" -m experiments.collective_reliability.v4_vote_grid "$@"
fi
if [[ "${1:-}" == vote-grid-repair ]]; then
  shift
  exec "$python_bin" -m experiments.collective_reliability.repair_vote_grid_truncated "$@"
fi
if [[ "${1:-}" == vote-grid-audit ]]; then
  shift
  exec "$python_bin" -m experiments.collective_reliability.vote_grid_answer_audit "$@"
fi
if [[ "${1:-}" == vote19 || "${1:-}" == balanced-claims ]]; then
  exec "$python_bin" -m experiments.collective_reliability.v5_followups "$@"
fi
if [[ "${1:-}" == claim-controls ]]; then
  shift
  exec "$python_bin" -m experiments.collective_reliability.v4_claim_controls "$@"
fi
if [[ "${1:-}" == claim-relay ]]; then
  shift
  exec "$python_bin" -m experiments.collective_reliability.v4_claim_relay "$@"
fi
if [[ "${1:-}" == verify-pilot ]]; then
  shift
  exec "$python_bin" -m experiments.collective_reliability.verify_pilot "$@"
fi
exec "$python_bin" -m experiments.collective_reliability.v4_run "$@"
