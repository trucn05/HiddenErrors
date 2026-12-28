# Vote-grid transcript extraction

Strict parsing accepts a standalone option letter from A to D. Transcript extraction also considers explicit answer markers and unambiguous option text. The extractor uses the displayed options and never consults the answer key or the target label. Both methods score unresolved replies as no observed correct answer and report missing-outcome bounds.

The cross-model comparison uses the original replies and the common 512-token cap. Follow the [reproduction guide](RUN.md#reanalyze-saved-runs) for the original-reply analysis.

## Higher-budget sensitivity

The original DeepSeek collection contains 312 replies with empty visible text at the token cap. With Ollama running, the retry collector can request higher caps for those question-arm pairs. It saves replies in separate databases and resumes from those databases. The original response files stay intact.

    bash run/run_reliability_v4.sh vote-grid-repair \
      --max-tokens 2048 --workers 2 --timeout 900 --max-retries 2
    bash run/run_reliability_v4.sh vote-grid-audit

Use 4096 or 8192 tokens for a subsequent pass. The retry collector selects remaining replies without usable replacement text and writes a separate database for each cap.

Outputs include `cell_comparison.csv`, `pooled_model_summary.csv`, `response_audit.csv`, and `unresolved_responses.csv`. Use distinct output directories to retain both the original-reply and higher-budget summaries.
