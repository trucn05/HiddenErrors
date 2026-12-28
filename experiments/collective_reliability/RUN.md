# Reproducing the manuscript

Run commands from the repository root in the Python environment described in the [README](../../README.md). Set `RELIABILITY_PYTHON` to choose a specific Python interpreter.

## Theory checks

These commands need no model server or saved responses.

    PYTHONPATH=src python -m experiments.collective_reliability.bounds --agents 9 --options 4
    PYTHONPATH=src python -m experiments.collective_reliability.categorical_counterexample

## Reanalyze saved runs

Restore the frozen manifests and SQLite response databases under `data/processed/reliability/`. The 19-vote and rank-balanced reports write JSON summaries alongside the databases. The repository ignores local response databases and benchmark caches.

    bash run/run_reliability_v4.sh vote19 report --models qwen llama32
    bash run/run_reliability_v4.sh balanced-claims report --models qwen llama32 phi4
    bash run/run_reliability_v4.sh claim-controls report
    bash run/run_reliability_v4.sh vote-grid report

The cross-model table uses original replies at a shared output budget. To reproduce transcript extraction for this table, pass an absent repair path and use a separate output directory. The [transcript extraction guide](VOTE_GRID_ANSWER_AUDIT.md) describes the higher-budget sensitivity.

    bash run/run_reliability_v4.sh vote-grid-audit \
      --out /tmp/llm-collectives-original \
      --repairs /tmp/llm-collectives-no-repairs.json

## Collect fresh responses

Start Ollama with `ollama serve`. The default endpoint is `http://localhost:11434/v1`. Install the checkpoint tags for the studies you intend to run.

| Study | Ollama tags |
| --- | --- |
| Main vote comparisons | `qwen2.5:7b`, `llama3.2:3b` |
| Arithmetic claims | `qwen2.5:7b`, `llama3.2:3b`, `phi4-mini:latest` |
| Vote grid | `qwen2.5:7b`, `llama3.1:8b`, `gemma2:9b`, `mistral:7b`, `phi4-mini:latest`, `deepseek-r1:7b` |

### Five-vote and 19-vote comparisons

Use the frozen confirmation manifest at `data/processed/reliability/concentration-holdout-design.json`. The five-vote collector takes a YAML configuration with `model` set to the checkpoint tag, `backend: openai`, `base_url: http://localhost:11434/v1`, and `temperature: 1.0`.

    export PYTHONPATH=src
    work=data/processed/reliability
    manifest="$work/concentration-replication-design.json"
    python -m experiments.collective_reliability.concentration replicate \
      --source "$work/concentration-holdout-design.json" --manifest "$manifest"
    for model in qwen llama32; do
      python -m experiments.collective_reliability.concentration collect \
        --manifest "$manifest" --config "$work/local-$model.yaml" \
        --db "$work/concentration-replication-$model.db"
      python -m experiments.collective_reliability.concentration analyze \
        --manifest "$manifest" --db "$work/concentration-replication-$model.db" \
        --out "$work/concentration-replication-$model.json" --bootstrap 20000
    done

For the one-draw comparison, use the original confirmation manifest and separate databases. The reconsideration run prepares the default source manifest for the 19-vote study.

    bash run/run_reliability_v4.sh votes --models qwen llama32
    bash run/run_reliability_v4.sh vote19 collect --models qwen llama32

### Vote grid and fixed-winner pilot

The grid crosses six models with five eligible benchmarks. Binary StrategyQA has no vote-allocation contrast. Grid preparation uses the frozen reconsideration manifest and public benchmark inputs.

    bash run/run_reliability_v4.sh vote-grid fetch
    bash run/run_reliability_v4.sh vote-grid prepare
    bash run/run_reliability_v4.sh vote-grid collect
    bash run/run_reliability_v4.sh matched --models qwen llama32

### Arithmetic claims

    bash run/run_reliability_v4.sh claims --structured --stage confirm --models qwen llama32 phi4
    PYTHONPATH=src python -m experiments.collective_reliability.v4_claim_audit confirm
    bash run/run_reliability_v4.sh claim-controls collect --models qwen llama32 phi4
    bash run/run_reliability_v4.sh balanced-claims collect --models qwen llama32 phi4
    bash run/run_reliability_v4.sh notes --models qwen llama32 phi4

The collectors resume from saved replies when rerun with the same manifest and protocol. Use a new output location for changes to the prompt or decoding settings.

## Figures

The first two scripts render the introductory example and the design schematic. The results scripts use saved manifests, responses, and summaries. The README preview is a PNG export of Figure 2.

    export PYTHONPATH=.:src
    python scripts/figures/make_f1_intro_example.py
    python scripts/figures/make_f2_framework.py
    python scripts/figures/make_vote_results.py
    python scripts/figures/make_numeric_results.py
