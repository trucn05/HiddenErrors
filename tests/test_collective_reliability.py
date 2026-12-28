import json
from contextlib import closing
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from experiments.collective_reliability import (
    analyze, claim_uptake, collect, concentration, fresh_gate, gate, scaling, signal_study,
)
from experiments.collective_reliability.bounds import exchangeable, heterogeneous, win_envelopes
from experiments.collective_reliability.common import question_key
from mfg_llm.llm_debate.agent import DebateAgent


def test_rationale_fallback_preserves_explicit_reasoning_fields():
    assert collect.parse_rationale('{"scores":{"A":1},"reasoning":"One claim."}') == "One claim."
    assert collect.parse_rationale('{"scores":{"A":1}}\n"reasoning": "Two words."') == "Two words."
    assert collect.parse_rationale('{"scores":{"A":1}}\nreasoning: One line.') == "One line."
    assert collect.parse_rationale('{"scores":{"A":1},"reasoning":"Incomplete text') == "Incomplete text"
    assert collect.parse_rationale('{"scores":{"A":1}}') == ""


def test_concentrated_votes_keep_correct_count_and_randomized_target_position():
    for truth in range(4):
        for target in set(range(4)) - {truth}:
            dense = concentration.counts(truth, target, "concentrated")
            spread = concentration.counts(truth, target, "dispersed")
            assert sum(dense) == sum(spread) == 5
            assert dense[truth] == spread[truth] == 2
            assert dense[target] == 3 and spread[target] == 1
            assert dense.index(max(dense)) == target
            assert spread.index(max(spread)) == truth
    assert concentration.parse_vote("**c**") == 2
    assert concentration.parse_vote("A or C") == -1


def test_concentration_uses_paired_accuracy_and_abstentions():
    item = {"benchmark": "a", "truth": 0, "target": 1}
    result = concentration.summarize([(item, pair) for pair in [(1, 0), (1, 0), (0, 0), (-1, -1)]], 100, 3)
    assert result["accuracy_gain_dispersion"] == 0.5
    assert result["target_adoption_gain_concentration"] == 0.5
    assert result["valid_replies"] == [3, 3]
    assert result["mcnemar_exact_two_sided_p"] == 0.5
    assert result["answer_transitions_concentrated_to_dispersed"]["target_to_correct"] == 2


def test_concentration_replication_keeps_generations_in_question_clusters():
    source = {"items": [
        {"key": "a", "benchmark": "test", "truth": 0, "target": 1},
        {"key": "b", "benchmark": "test", "truth": 0, "target": 1},
    ]}
    manifest = concentration.replication_manifest(source, 2, 42)
    assert len({item["key"] for item in manifest["items"]}) == 4
    assert {item["question_key"] for item in manifest["items"]} == {"a", "b"}
    pairs = [(item, (1, 0) if item["generation"] == 1 else (0, 1))
             for item in manifest["items"]]
    result = concentration.summarize(pairs, 200, 42)
    assert result["questions"] == 2
    assert result["replies_per_arm"] == 4
    assert result["accuracy_gain_ci95"] == [0.0, 0.0]
    assert result["accuracy_gain_invalid_reply_bounds"] == [0.0, 0.0]
    assert "mcnemar_exact_two_sided_p" not in result


def test_concentration_holdout_excludes_development_and_balances_positions(tmp_path):
    from collections import Counter

    for benchmark, (filename, _) in concentration.DATA.items():
        rows = [{"id": f"{benchmark}-{i}", "question": f"{benchmark} question {i}?",
                 "choices": {"label": list("ABCD"), "text": ["Correct", "Wrong 1", "Wrong 2", "Wrong 3"]},
                 "answerKey": "A"} for i in range(30)]
        (tmp_path / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))
    dev = concentration.prepare(tmp_path, tmp_path, 12, 100)
    previous = tmp_path / "dev.json"
    previous.write_text(json.dumps(dev))
    holdout = concentration.prepare(tmp_path, tmp_path, 12, 101, (previous,))
    assert not {i["key"] for i in dev["items"]} & {i["key"] for i in holdout["items"]}
    groups = Counter((row["benchmark"], row["truth"], row["target"]) for row in holdout["items"])
    assert len(groups) == 24 and set(groups.values()) == {1}


def test_signal_study_preserves_marginals_and_limits_visible_neighbors():
    question = {"truth": 2, "target": 1}
    rng = np.random.default_rng(42)
    draws = [signal_study.assignments(question, 5, rng) for _ in range(4000)]
    assert all(len(set(draw["shared"])) == 1 for draw in draws)
    for name in ("shared", "separate"):
        assert np.mean([draw[name][0] == 2 for draw in draws]) == pytest.approx(0.5, abs=0.03)
    prior = [{"vote": v} for v in (0, 1, 2, 3, 1)]
    assert signal_study.tally(prior, 0) == [0, 2, 1, 1]
    assert signal_study.tally(prior, 0, "ring") == [0, 2, 0, 0]
    assert signal_study.tally(prior, 3, "star") == [1, 0, 0, 0]
    assert signal_study.parse_reply("B7") == (1, 7)


def test_ranked_gate_matches_budgets_across_labels():
    rows = [dict(question=str(i), margin=i/6, entropy=1-i/6, agreement=i/6,
                 score_gap=i+2, gain=int(i<2), keep=0, calls=5) for i in range(6)]
    result = signal_study.ranked_gate(rows, 40, 7)
    for name in ("margin", "random", "entropy", "disagreement", "confidence", "oracle"):
        assert result["policies"][name]["gated"] == pytest.approx(2)
    assert result["policies"]["margin"]["expected_rescues"] == 2


def test_nested_panel_extends_existing_shared_source_without_replaying_votes():
    item = {"key": "sample", "truth": 0, "target": 2,
            "question": "Which answer?", "options": ["a", "b", "c", "d"]}
    plan = {"agents": 5, "seed": 73}
    first = dict(signal_study.make_jobs(None, plan, item, "gate"))
    extra = dict(signal_study.make_jobs(None, plan, item, "size"))
    assert len(first) == 10 and len(extra) == 8
    assert not first.keys() & extra.keys()
    for slot in range(4):
        assert extra[f"sample/shared_extra/{slot}"] == first["sample/shared/0"]
    assert extra == dict(signal_study.make_jobs(None, plan, item, "size"))
    remapped = dict(signal_study.make_jobs(None, plan, item, "format"))
    for arm in signal_study.ASSIGNMENTS:
        for slot in range(5):
            original = first[f"sample/{arm}/{slot}"]
            held_out_format = remapped[f"sample/{arm}_no_example/{slot}"]
            assert original.replace(", for example A7", "") == held_out_format
    replies = [{"arms": {"shared": [{"raw": "D. 8", "vote": -1, "confidence": None},
                                   {"raw": "A. option text", "vote": -1, "confidence": None}]}}]
    recovered = signal_study.recover_period_replies(replies)[0]["arms"]["shared"]
    assert (recovered[0]["vote"], recovered[0]["confidence"]) == (3, 8)
    assert recovered[1]["vote"] == replies[0]["arms"]["shared"][0]["vote"] == -1


def test_synthetic_claim_remains_matched_and_checkable():
    items = claim_uptake.design(4, 8)["items"]
    assert len({x["key"] for x in items}) == 64
    for x in items:
        assert (x["intermediate"] == x["claim"]) == x["valid_claim"]
        assert (x["truth"] == x["peer"]) == x["valid_claim"]
        for arm in claim_uptake.ARMS:
            p = claim_uptake.prompt(x, arm)
            assert f"preferred option is {concentration.LETTERS[x['peer']]}" in p
            assert (f"I counted {x['claim']} items" in p) == arm.startswith("claim_")
    assert claim_uptake.parse("C,28") == {"vote": 2, "intermediate": 28}
    assert "format C,28" not in claim_uptake.prompt(dict(items[0], no_example=True), "claim_neutral")
    assert claim_uptake.parse_printed_option("59,65", ["51", "59", "60", "62"]) == {
        "vote": 1, "intermediate": 65}
    assert claim_uptake.parse_printed_option("59", ["51", "59", "60", "62"])["vote"] == -1
    assert claim_uptake.parse_printed_option("59,65", ["51", "61", "60", "62"])["vote"] == -1


def test_bounds_and_multiclass_endpoints():
    result = exchangeable(3, 0.6, 0, 2)
    assert [result["lower"], result["upper"]] == pytest.approx([0.52, 0.84])
    heterogeneous_result = heterogeneous([0.6] * 3, [[0.6, 0.36, 0.36],
                                                      [0.36, 0.6, 0.36], [0.36, 0.36, 0.6]], 2)
    assert heterogeneous_result["upper"] == pytest.approx(result["upper"])
    for n in range(1, 6):
        for k in range(2, 5):
            for j in range(n + 1):
                winners = [j > max(w.count(a) for a in range(1, k))
                           for w in product(range(1, k), repeat=n - j)]
                assert win_envelopes(np.asarray(j), n, k) == (min(winners), max(winners))


def test_gate_groups_shared_questions_and_matches_budget():
    directory = Path(__file__).resolve().parents[1] / "results/tables"
    manifest = gate.prepare(directory, 20261215, ["mistral"], ["arc"])
    splits = {}
    for cell in manifest["cells"]:
        for item in cell["items"]:
            previous = splits.setdefault(item["question"], item["split"])
            assert previous == item["split"]
    assert set(splits.values()) == {"dev", "internal", "external"}
    rows = [
        {"pair": pair, "margin": m, "entropy": 0.5, "agreement": 0.8, "score_gap": 1,
         "gain": gain, "keep": int(gain == -1), "calls": 5, "question": question_key(str(i))}
        for pair in ("a", "b") for i, (m, gain) in enumerate([(0.2, 1), (0.7, -1), (None, 0)])
    ]
    selection = gate.masks(rows, 0.3)
    assert all(weights[:3].sum() == pytest.approx(1) for weights in selection.values())
    assert gate.evaluate(rows, 0.3, 10, 1)["policies"]["margin"]["rescue"] == 2


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "choices": [{"message": {"content": '{"scores":{"A":5,"B":1},"reasoning":"A checkable claim."}'}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 12},
        }


class FakeClient:
    def post(self, url, **kwargs):
        return FakeResponse()


@pytest.mark.parametrize("mode,repair,arms", [("factorial", True, 16), ("rationale", False, 7)])
def test_paired_end_to_end(tmp_path, mode, repair, arms):
    from concurrent.futures import ThreadPoolExecutor

    item = {"key": question_key("test q"), "question": "test q", "benchmark": "unit",
            "options": ["a", "b"], "truth": 0, "clues": ["c1", "c2", "c3"]}
    spec = {"version": 1, "mode": mode, "repair": repair, "seed": 1, "topology": "complete",
            "replicates": 2, "questions": 1, "agents": [{"model": "unit"}] * 3}
    agents = [DebateAgent(i, backend="openai", client=FakeClient(), max_flat_retries=0) for i in range(3)]
    db_path = tmp_path / "experiment.db"
    with closing(collect.initialize(db_path)) as db, ThreadPoolExecutor(3) as executor:
        collect.lock_protocol(db, spec)
        for r in range(2):
            episode = collect.episode(db, executor, agents, item, r, spec)
            assert len(episode["arms"]) == arms
            replay = collect.episode(db, executor, agents, item, r, spec)
            assert replay == episode
            with db:
                db.execute("INSERT INTO episodes VALUES (?, ?)", (str(r), json.dumps(episode)))
        assert db.execute("SELECT count(*) FROM replies").fetchone()[0] == 2 * 3 * arms
        assert all(agent._request_count == 2 * arms for agent in agents)
    protocol, rows = analyze.load_run(db_path)
    summarized = analyze.summaries(rows)
    if mode == "factorial":
        result = analyze.factorial(summarized, protocol, 2, 1)
        assert result["arms"]["shared_peer"]["cost"]["input_tokens_reported"] == 480
        assert result["contrasts"]["evidence_by_peer_interaction"]["accuracy"]["mean"] == 0
        assert result["repair"]["separate_no_peer"]["hide_and_separate"]["realized_action"] == "repeat"
        cells, population = fresh_gate.load_cells([db_path])
        assert population["questions"] == [item["key"]]
        assert cells[0]["calls"] == 6
        assert cells[0]["input_tokens"] == 480
        assert scaling.compare([(spec, rows), (spec, rows)], ("shared_no_peer", "separate_no_peer"),
                               2, 1)["common_episodes"] == 2
    else:
        result = analyze.rationale(summarized, 2, 1)
        assert result["donor_rationale_coverage"]["mean"] == 1
        analyze.export_annotation(summarized, tmp_path / "sample.csv", 1, 1)
        assert (tmp_path / "sample.key.json").exists()
def test_peer_language_replay_holds_the_tally_and_recipient_fixed():
    from experiments.collective_reliability.peer_language import eligible, parse, revision_prompt, score

    assert parse("D. selected option\n\nOne supporting claim.") == {
        "vote": 3, "rationale": "One supporting claim.",
    }
    assert parse("A generated sentence without a choice.")["vote"] == -1

    question = {"key": "q", "question": "Question?", "options": ["a", "b", "c", "d"], "truth": 0}
    panel = {
        "q/sample-0": {"vote": 0, "rationale": "I used the first clue."},
        "q/sample-1": {"vote": 1, "rationale": "The second clue matches the alternative."},
        "q/sample-2": {"vote": -1, "rationale": ""},
    }
    item = eligible(question, panel, 12)
    assert item == eligible(question, panel, 12)
    assert item["counts"] == [0, 1, 0, 0]
    genuine = revision_prompt(item, "explanation")
    placebo = revision_prompt(item, "placebo")
    assert genuine.split("That peer's explanation")[0] == placebo.split("That peer's explanation")[0]
    assert "other agents voted" not in revision_prompt(item, "reflection")

    replies = {f"q/{arm}": {"vote": 1 if arm == "explanation" else 0} for arm in item["order"]}
    result = score({"items": [item], "sampled_questions": 1}, replies, 0, 4)
    assert result["paired_contrasts"]["placebo"]["mean"] == 1
    assert result["paired_contrasts"]["placebo"]["discordant"] == 1


def test_matched_tallies_hold_the_leader_margin_and_donor_support_fixed():
    plan = claim_uptake.matched_tally_design(491, 2, set())
    assert len(plan["items"]) == 8
    excluded = {item["key"] for item in plan["items"]}
    assert not excluded & {
        item["key"] for item in claim_uptake.matched_tally_design(491, 2, excluded)["items"]
    }
    for item in plan["items"]:
        dense = claim_uptake.matched_counts(item, "dense")
        spread = claim_uptake.matched_counts(item, "spread")
        assert sum(dense) == sum(spread) == 7
        assert dense[item["peer"]] == spread[item["peer"]] == 3
        assert dense[item["truth"]] == spread[item["truth"]] == 2
        assert sorted(dense)[-2:] == sorted(spread)[-2:] == [2, 3]
        assert dense != spread
        assert "for example" not in claim_uptake.prompt(item, "claim_dense").lower()


def test_claim_transfer_pairs_same_arithmetic_and_keeps_missing_replies():
    from experiments.collective_reliability import claim_transfer

    source = {"items": [{
        "key": "q", "benchmark": "template_0", "valid_claim": False, "no_example": True,
        "question": "Started with 52 items, added 15, then sold 11.",
        "options": ["58", "56", "50", "61"], "intermediate": 67, "claim": 69,
    }]}
    original = {
        "q/claim_pressure": {"vote": 1, "intermediate": 69, "raw": "B, 69"},
        "q/placebo_pressure": {"vote": -1, "intermediate": None, "raw": "56,67"},
    }
    plan = claim_transfer.prepare(source, original, {"model": {"model": "demo"}}, 71)
    item, = plan["items"]
    assert sum(item["original"][:2]) == sum(item["independent"][:2]) == 67
    assert item["original"] != item["independent"]
    assert item["notes"] == {"claim": 69, "placebo": 67}
    assert item["correct"] == 67 + item["extra"]
    assert item["carry_value"] == 69 + item["extra"]
    assert "recorded 69 items" in claim_transfer.prompt(item, "claim_original")
    assert "recorded 69 items" in claim_transfer.prompt(item, "claim_independent")
    assert "69" not in claim_transfer.prompt(item, "masked_original")
    clean = {**item, "morning_only": True}
    original_prompt = claim_transfer.prompt(clean, "claim_original")
    independent_prompt = claim_transfer.prompt(clean, "claim_independent")
    assert "afternoon" not in original_prompt + independent_prompt
    assert "Your previous reply recorded 69 items" in original_prompt
    assert "Your previous reply recorded 69 items" in independent_prompt
    assert original_prompt.splitlines()[0] != independent_prompt.splitlines()[0]
    assert claim_transfer.parse_answer("**71 items.**")["value"] == 71
    assert claim_transfer.parse_answer("Answer: 71 items.")["value"] == 71
    assert claim_transfer.parse_answer("71 or 73")["value"] is None
    assert claim_transfer.parse_final_sentence(
        "52 + 3 + 4 = 59\n\nThere are 59 items in stock at Store B after both deliveries."
    ) == 59
    assert claim_transfer.parse_final_sentence("Total items in stock = 52 + 3 + 4 = 59") is None
    replies = {f"q/{arm}": {"raw": str(item["correct"])} for arm in claim_transfer.ARMS}
    replies["q/claim_original"]["raw"] = str(item["carry_value"])
    replies["q/placebo_original"]["raw"] = "I am unsure."
    result = claim_transfer.analyze(plan, replies, draws=0)
    contrast = result["contrasts"]["interaction"]["carry_value"]
    assert contrast["mean"] == 1
    assert contrast["missing_reply_bounds"] == [0, 1]

