# The Hidden Structure of Errors in LLM Collectives

Two groups of LLM agents can have the same number of correct votes and still choose different winners. A recipient can also repeat a false claim from a peer while answering the question correctly. This project studies what voting statistics and final-answer scores leave out.

[Manuscript](coli.tex) · [Reproduction guide](experiments/collective_reliability/RUN.md) · [Figure 2 (PDF)](figures/f2_framework.pdf)

![Figure 2. Paired interventions that change the allocation of incorrect votes or the numerical claim accompanying a fixed peer answer.](figures/f2_framework.png)

## Main findings

- **Plurality accuracy can be unidentified.** We derive sharp accuracy bounds from individual and pairwise correctness probabilities. With four options, identical pairwise choice distributions can admit every accuracy from 0% to 100%. Complete ambiguity is possible with as few as 10 voters when ties count as failures and 19 when winners must be unique.
- **The allocation of incorrect votes changes recipient decisions.** Across 336 ARC-Challenge and CommonsenseQA questions, Qwen2.5-7B is 7.94 percentage points more accurate under the truth-leading 19-vote profile than under the distractor-leading profile (95% CI [5.75, 10.32] pp). The two profile distributions match pairwise choice probabilities after randomization.
- **Final accuracy can conceal false intermediate reports.** In the free-response arithmetic study, writing a false intermediate value in words increases reports of that value by 9.03 to 46.53 percentage points relative to a generic note across six model and peer-answer conditions. In 45 pairs, the intermediate changes from the true value to the supplied error while both final answers remain correct.

## Getting started

Use Python 3.10 or later. From the repository root:

    python -m pip install -e '.[dev]'
    python -m pytest tests/test_collective_reliability.py tests/test_reliability_v4.py

The [reproduction guide](experiments/collective_reliability/RUN.md) lists experiment inputs, model tags, and commands for collection and analysis. Analyses of saved responses run offline. Fresh collection uses Ollama.

| Path | Contents |
| --- | --- |
| [coli.tex](coli.tex) | Manuscript, proofs, and experimental tables |
| [experiments/collective_reliability](experiments/collective_reliability/) | Bounds, prompts, experiment drivers, and analysis |
| [run/run_reliability_v4.sh](run/run_reliability_v4.sh) | Command-line entry point for vote and claim studies |
| [figures](figures/) and [scripts/figures](scripts/figures/) | Manuscript figures and the scripts that generate them |

## License

Released under the [MIT License](LICENSE).

