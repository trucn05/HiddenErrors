from collections import Counter

import numpy as np

from experiments.collective_reliability import concentration, v4_claim_report, v4_claims, v4_collectives, v4_run
from experiments.collective_reliability.claim_transfer import read_collection
from experiments.collective_reliability.common import write_json


def test_archived_wrong_votes_use_informative_count_and_strict_ties(tmp_path):
    spread = np.eye(4)[[0, 0, 1, 2, 3]].tolist() + [[0, 0, 0, 0]] * 6
    dense = np.eye(4)[[0, 0, 1, 1, 1]].tolist() + [[0, 0, 0, 0]] * 6
    tie = np.eye(4)[[0, 0, 1, 1, 3]].tolist()
    assert v4_collectives.allocation(tie)["strict_failure"] == 1
    assert v4_collectives.allocation(np.eye(4)[[0, 0]])["wrong_entropy_nats"] is None
    conditions = v4_collectives.CONDITIONS
    write_json(tmp_path / "exp6c_raw_easy_scaleup_qwen_arc_N11.json", {
        "regime": "easy", "N": 11, "R": 5,
        "raw": {c: [[dense if c == v4_collectives.SHARED else spread] * 5] for c in conditions},
    })
    write_json(tmp_path / "exp6c_boundary_easy_scaleup_qwen_arc_N11.json", {
        "model_tag": "scaleup_qwen_arc", "N": 11, "R": 5,
        "per_q": [{"qi": 0, "question": "Test?", "n_options": 4}],
    })
    rows, inputs = v4_collectives.archived_rows(tmp_path, tmp_path)
    assert len(inputs) == 1 and len(rows) == 3
    shared = next(r for r in rows if r["condition"] == v4_collectives.SHARED)
    assert (shared["N"], shared["J"], shared["W"]) == (5, 2, 3)
    result = v4_collectives.summarize(rows, 10, 3)
    assert result["shared_minus_separate_at_same_K_N_J_descriptive"]["strict_failure"]["mean"] == 1


def test_vote_controls_share_initial_response_and_match_plurality(monkeypatch, tmp_path):
    item = {"key": "one", "benchmark": "arc", "truth": 0, "target": 1, "second_distractor": 2,
            "question": "An item", "options": ["a", "b", "c", "d"], "order": list(v4_run.VOTE_ARMS["votes"])}
    old = {"design": "test-votes", "items": [item], "seed": 7, "primary": "test"}
    prompts = []

    class MockAgent:
        _request_count = _input_tokens = _output_tokens = 0

        def _chat_with_retries(self, prompt):
            prompts.append(prompt)
            return "B" if "A: 2, B: 3" in prompt else "A"

    monkeypatch.setattr(concentration, "debate_agent", lambda *args: MockAgent())
    first = v4_run.initial_plan(old)
    first_db, followup_db = tmp_path / "initial.db", tmp_path / "followup.db"
    concentration.collect(first, {}, first_db, 1, build_prompt=v4_run.vote_prompt)
    initial, _ = read_collection(first, first_db)
    followup = v4_run.revision_plan(old, initial)
    for _ in range(2):
        concentration.collect(followup, {}, followup_db, 1, build_prompt=v4_run.vote_prompt)
    replies, _ = read_collection(followup, followup_db)
    assert len(prompts) == 4
    assert all("Your initial answer was A." in p for p in prompts[1:])
    assert sum("No peer votes are shown." in p for p in prompts[1:]) == 1
    results = v4_run.vote_analysis(followup, replies, "votes", 10)["groups"]["all"]
    assert results["contrasts"]["concentrated_minus_no_peer"]["directional"]["break"]["mean"] == 1
    for arm in v4_run.VOTE_ARMS["matched"]:
        tally = v4_run.tally(item, arm)
        top = sorted(tally, reverse=True)
        assert sum(tally) == 7 and tally[:2] == [2, 3] and top[0] - top[1] == 1


def test_claim_factors_and_note_foils_are_separate():
    pilot = v4_claims.design("pilot", 5)
    confirm = v4_claims.design("confirm", 5)
    assert len(pilot["items"]) == 24 and len(confirm["items"]) == 144
    assert len({i["key"] for i in pilot["items"] + confirm["items"]}) == 168
    assert Counter(i["held_out_family"] for i in confirm["items"]) == {True: 48, False: 96}
    for item in confirm["items"]:
        assert set(item["order"]) == set(v4_claims.CLAIM_ARMS)
        assert item["options"][item["wrong_peer"]] not in {item["correct_total"], item["false_total"]}
        assert len({item["correct_total"], item["false_total"], item["false_intermediate"]}) == 3
        msg = v4_claims.claim_message(item, "false_paraphrase")
        assert str(item["false_intermediate"]) not in msg.split()
    response = v4_claims.parse_claim("INTERMEDIATE=45\nFINAL=A\nFINAL=B")
    assert response["intermediate"] == 45 and response["vote"] is None
    notes = v4_claims.design("pilot", 5, notes=True)
    item = notes["items"][0]
    assert "Recorded" not in v4_claims.note_prompt(item, "no_note")
    scores = v4_claims.note_metrics(item, "wrong_note", {"answer": item["false_total"], "strict": True})
    assert scores["adjusted_false_foil"] == 1 and scores["unadjusted_false_number"] == 0
    assert v4_claims.compare([1, None], [None, 0], notes["items"][:2], 10, 3)["missing_outcome_bounds"] == [0.0, 1.0]


def test_structured_claims_keep_items_and_measure_number_in_words():
    pilot = v4_claims.design("pilot", 5)
    plan = v4_claims.structured_design(pilot)
    assert [i["key"] for i in plan["items"]] == [i["key"] for i in pilot["items"]]
    assert all(len(item["order"]) == 14 for item in plan["items"])
    assert all(len(item["order"]) == 10 for item in pilot["items"])
    item = {**plan["items"][0], "false_intermediate": 42}
    assert v4_claims.claim_message(item, "false_words") == "Peer note: The intermediate quantity is forty-two."
    assert '"intermediate"' in v4_claims.claim_prompt(item, "correct/false_words", structured=True)
    assert "INTERMEDIATE=" in v4_claims.claim_prompt(item, "correct/false_direct")

    parse = v4_claims.parse_structured_claim
    assert parse('{"intermediate": 42, "final": "B"}') == {
        "vote": 1, "intermediate": 42, "intermediate_text": "42", "strict": True,
    }
    assert parse('{"intermediate": null, "final": null}')["strict"]
    invalid = parse('{"intermediate": true, "final": "AB"}')
    assert invalid["intermediate"] is None and invalid["vote"] is None and not invalid["strict"]

    replies = {}
    for question in plan["items"]:
        for arm in question["order"]:
            field = "false_intermediate" if arm.endswith("false_words") else "intermediate"
            replies[f"{question['key']}/{arm}"] = parse(
                '{"final": "A", "intermediate": %d}' % question[field]
            )
    result = v4_claims.analyze(plan, replies, 10)["groups"]["all"]
    assert "exact_false_numeral" not in result["arms"]["correct/false_words"]
    assert result["contrasts"]["correct_false_words_minus_generic"]["false_uptake"]["mean"] == 1
    assert result["contrasts"]["correct_false_words_minus_direct"]["false_uptake"]["mean"] == 1


def test_structured_confirmation_report_keeps_pairs_and_held_out_families(monkeypatch, tmp_path):
    class MockAgent:
        _request_count = _input_tokens = _output_tokens = 0

        def _chat_with_retries(self, prompt):
            return '{"intermediate": 42, "final": "B"}' if "false_words" in prompt else '{"intermediate": 0, "final": "A"}'

    monkeypatch.setattr(concentration, "debate_agent", lambda *args: MockAgent())
    pilot = v4_claims.structured_design(v4_claims.design("pilot", 5))
    plan = v4_claims.structured_design(v4_claims.design("confirm", 5))
    for item in plan["items"]:
        item["false_intermediate"] = 42
    work = tmp_path / "claims-structured-confirm"
    write_json(tmp_path / "claims-structured-pilot/manifest.json", pilot)
    write_json(work / "manifest.json", plan)
    for model, checkpoint in v4_run.MODELS.items():
        db = work / f"{model}.db"
        concentration.collect(plan, {"model": checkpoint, "response_format": plan["response_format"]}, db, 4,
                              build_prompt=lambda item, arm: arm, parse_response=v4_claims.parse_structured_claim)
        replies, protocol = read_collection(plan, db)
        write_json(work / f"{model}-results.json", {**v4_claims.analyze(plan, replies, 5), "protocol": protocol})
    _, report = v4_claim_report.summarize(tmp_path, "confirm")
    assert len(report["contrasts"]) == 6
    for row in report["contrasts"]:
        assert (row["discordant_words"], row["discordant_generic"]) == (144, 0)
        assert row["held_out"]["questions"] == 48
        assert row["missing_outcome_bounds"] == [1.0, 1.0]
        assert row["p_holm"] == 6 * row["p_exact"]
    methods, table = v4_claim_report.render(report)
    assert "Six of the six comparisons" in methods
    assert table.count(" & $<0.001$") == 6
