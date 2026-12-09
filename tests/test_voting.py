"""Tests for plan voting in core/voting.py."""

import os
import sys

# Add the parent directory to the path so we can import core
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.voting import plan_vote_and_update


class RecordingSelector:
    """Fake selector recording every update call."""

    def __init__(self):
        self.calls = []

    def update(self, x, reward):
        self.calls.append((list(x), reward))


class KeywordOnlySelector:
    """Fake selector that only accepts keyword-argument updates."""

    def __init__(self):
        self.calls = []

    def update(self, *args, **kwargs):
        if args:
            raise TypeError("positional update not supported")
        self.calls.append((kwargs["x"], kwargs["reward"]))


def test_no_weights_falls_back_to_plurality():
    """Issue #4 repro: three runs, no plan_weight, majority answer wins."""
    result = plan_vote_and_update(
        plan_runs=[
            {"final_text": "42"},
            {"final_text": "17"},
            {"final_text": "17"},
        ],
        selector=None,
        policy_name="linucb",
    )
    assert result["win_key"] == "17"
    assert result["score"] == {"42": 1.0, "17": 2.0}


def test_explicit_zero_weights_fall_back_to_plurality():
    """Explicit plan_weight 0.0 is the same as no opinion: plurality."""
    result = plan_vote_and_update(
        plan_runs=[
            {"final_text": "42", "plan_weight": 0.0},
            {"final_text": "17", "plan_weight": 0.0},
            {"final_text": "17", "plan_weight": 0.0},
        ],
        selector=None,
        policy_name="linucb",
    )
    assert result["win_key"] == "17"


def test_weighted_vote_still_wins_when_weights_supplied():
    """A positive weight keeps the weighted vote: 3.0 beats 1.0 + 1.0."""
    result = plan_vote_and_update(
        plan_runs=[
            {"final_text": "42", "plan_weight": 3.0},
            {"final_text": "17", "plan_weight": 1.0},
            {"final_text": "17", "plan_weight": 1.0},
        ],
        selector=None,
        policy_name="linucb",
    )
    assert result["win_key"] == "42"
    assert result["score"] == {"42": 3.0, "17": 2.0}


def test_tie_goes_to_earliest_plan():
    """Ties break deterministically in favour of the earliest plan run."""
    result = plan_vote_and_update(
        plan_runs=[{"final_text": "a"}, {"final_text": "b"}],
        selector=None,
        policy_name="linucb",
    )
    assert result["win_key"] == "a"
    weighted = plan_vote_and_update(
        plan_runs=[
            {"final_text": "b", "plan_weight": 1.0},
            {"final_text": "a", "plan_weight": 1.0},
        ],
        selector=None,
        policy_name="linucb",
    )
    assert weighted["win_key"] == "b"


def test_empty_plan_runs():
    """No runs means no winner."""
    result = plan_vote_and_update(
        plan_runs=[], selector=None, policy_name="linucb"
    )
    assert result["win_key"] == ""
    assert result["score"] == {}


def test_winner_bonus_goes_to_winner_only():
    """Only the winning plan's step records earn the selector bonus."""
    selector = RecordingSelector()
    plan_vote_and_update(
        plan_runs=[
            {"final_text": "42", "step_records": [{"x": [1.0, 0.0]}]},
            {"final_text": "17", "step_records": [{"x": [0.0, 1.0]}]},
            {"final_text": "17", "step_records": [{"x": [0.0, 2.0]}]},
        ],
        selector=selector,
        policy_name="linucb",
        win_bonus=0.5,
    )
    assert selector.calls == [([0.0, 1.0], 0.5), ([0.0, 2.0], 0.5)]


def test_typeerror_fallback_uses_keyword_call():
    """A selector that rejects positional updates still gets its bonus."""
    selector = KeywordOnlySelector()
    plan_vote_and_update(
        plan_runs=[
            {"final_text": "17", "step_records": [{"x": [1.0]}]},
        ],
        selector=selector,
        policy_name="linucb",
        win_bonus=0.5,
    )
    assert selector.calls == [([1.0], 0.5)]
