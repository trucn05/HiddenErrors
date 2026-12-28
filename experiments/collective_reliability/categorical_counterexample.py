"""Verify a pairwise-categorical non-identifiability construction."""
from __future__ import annotations

from collections import Counter
from itertools import combinations


PROFILES = {
    "correct_plurality": (7, 6, 6, 0),
    "wrong_plurality": (7, 8, 2, 2),
}


def pair_counts(profile):
    counts = Counter()
    voters = [option for option, number in enumerate(profile) for _ in range(number)]
    for left, right in combinations(voters, 2):
        counts[tuple(sorted((left, right)))] += 1
    return counts


def symmetric_categorical_summary(profile):
    correct, *wrong = profile
    wrong_pairs_same = sum(value * (value - 1) // 2 for value in wrong)
    wrong_pairs_different = sum(wrong[i] * wrong[j] for i in range(3) for j in range(i + 1, 3))
    return {
        "voters": sum(profile),
        "correct_votes": correct,
        "wrong_votes": sum(wrong),
        "correct_correct_pairs": correct * (correct - 1) // 2,
        "per_distractor_same_pairs_after_label_permutation": wrong_pairs_same // 3,
        "correct_distractor_pairs": correct * sum(wrong) // 3,
        "per_distinct_distractor_pair": wrong_pairs_different // 3,
        "wrong_same_option_agreement": wrong_pairs_same,
        "margin": sorted(profile, reverse=True)[0] - sorted(profile, reverse=True)[1],
        "plurality_correct": profile.index(max(profile)) == 0,
    }


def verify():
    summaries = {name: symmetric_categorical_summary(profile)
                 for name, profile in PROFILES.items()}
    categorical_fields = (
        "voters", "correct_votes", "wrong_votes", "correct_correct_pairs",
        "per_distractor_same_pairs_after_label_permutation", "correct_distractor_pairs",
        "per_distinct_distractor_pair",
    )
    for field in categorical_fields:
        assert summaries["correct_plurality"][field] == summaries["wrong_plurality"][field], field
    assert summaries["correct_plurality"]["wrong_same_option_agreement"] == 30
    assert summaries["wrong_plurality"]["wrong_same_option_agreement"] == 30
    assert summaries["correct_plurality"]["margin"] == summaries["wrong_plurality"]["margin"] == 1
    assert summaries["correct_plurality"]["plurality_correct"]
    assert not summaries["wrong_plurality"]["plurality_correct"]
    assert pair_counts(PROFILES["correct_plurality"]) != pair_counts(PROFILES["wrong_plurality"])
    return summaries


if __name__ == "__main__":
    for label, summary in verify().items():
        print(label, summary)
