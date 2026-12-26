import numpy as np
import pandas as pd
import pytest

from melaka import baselines, ingest, remap
from melaka.config import load_yaml

BLOCS = ["BN", "PH", "PN", "OTHER"]
GROUPS = ["MALAY", "CHINESE", "INDIAN"]
SEATS = ["N.01", "N.02"]


def _frame(rows, index=SEATS, columns=BLOCS):
    return pd.DataFrame(rows, index=pd.Index(index, name="dun_code"), columns=columns)


@pytest.fixture
def base():
    return _frame([[0.50, 0.40, 0.10, 0.00], [0.30, 0.60, 0.00, 0.10]])


@pytest.fixture
def weights():
    return pd.Series([1000, 3000], index=SEATS)


@pytest.fixture
def swing():
    return pd.Series({"BN": 0.0, "PH": -0.10, "PN": 0.10, "OTHER": 0.0})


def _close(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected, rtol=0, atol=1e-9)


# ---------- statewide shares ----------

def test_statewide_is_the_vote_weighted_mean(base, weights):
    # BN (500 + 900) / 4000, PH (400 + 1800) / 4000, PN 100 / 4000, OTHER 300 / 4000
    _close(baselines.statewide(base, weights)[BLOCS], [0.35, 0.55, 0.025, 0.075])


# ---------- rung 0 ----------

def test_previous_winner_holds_keeps_the_base_shares_and_winner(base):
    pred = baselines.previous_winner_holds(base)
    _close(pred, base.to_numpy())
    assert baselines.winners(pred).to_dict() == {"N.01": "BN", "N.02": "PH"}


# ---------- rung 1 ----------

def test_uniform_swing_adds_the_same_points_in_every_seat(base, swing):
    pred = baselines.uniform_swing(base, swing)
    _close(pred, [[0.50, 0.30, 0.20, 0.00], [0.30, 0.50, 0.10, 0.10]])


def test_uniform_swing_clips_at_zero_and_rescales():
    base = _frame([[0.9, 0.1, 0.0, 0.0]], index=["N.01"])
    swing = pd.Series({"BN": 0.0, "PH": -0.2, "PN": 0.2, "OTHER": 0.0})
    # 0.9, -0.1 -> 0, 0.2, 0 sums to 1.1
    _close(baselines.uniform_swing(base, swing), [[9 / 11, 0.0, 2 / 11, 0.0]])


# ---------- rung 2 ----------

def test_proportional_swing_scales_each_bloc_by_the_statewide_ratio(base, swing, weights):
    # statewide target 0.35, 0.45, 0.125, 0.075 -> ratios 1, 9/11, 5, 1
    pred = baselines.proportional_swing(base, swing, weights)
    _close(pred.loc["N.01"], [5.5 / 14.6, 3.6 / 14.6, 5.5 / 14.6, 0.0])
    _close(pred.loc["N.02"], [3.3 / 9.8, 5.4 / 9.8, 0.0, 1.1 / 9.8])  # PN cannot grow from zero


def test_proportional_swing_refuses_to_grow_a_bloc_with_no_base_anywhere(weights):
    base = _frame([[0.6, 0.4, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]])
    swing = pd.Series({"BN": 0.0, "PH": -0.1, "PN": 0.1, "OTHER": 0.0})
    with pytest.raises(ValueError, match="PN"):
        baselines.proportional_swing(base, swing, weights)


# ---------- rung 3 ----------

def test_group_swing_puts_the_statewide_swing_on_the_named_groups(swing):
    w_bar = pd.Series({"MALAY": 0.70, "CHINESE": 0.25, "INDIAN": 0.05})
    delta = baselines.group_swing(swing, w_bar, pd.Series({"MALAY": 1.0, "CHINESE": 0.0, "INDIAN": 0.0}))
    assert list(delta.index) == GROUPS and list(delta.columns) == BLOCS
    _close(delta.loc["MALAY"], [0.0, -0.10 / 0.70, 0.10 / 0.70, 0.0])
    _close(delta.loc[["CHINESE", "INDIAN"]], np.zeros((2, 4)))
    _close(delta.mul(w_bar, axis=0).sum()[BLOCS], swing[BLOCS].to_numpy())  # adds back up statewide


def test_group_swing_can_be_split_between_groups(swing):
    w_bar = pd.Series({"MALAY": 0.70, "CHINESE": 0.25, "INDIAN": 0.05})
    delta = baselines.group_swing(swing, w_bar, pd.Series({"MALAY": 0.5, "CHINESE": 0.5, "INDIAN": 0.0}))
    assert delta.loc["MALAY", "PH"] == pytest.approx(-0.05 / 0.70, abs=1e-12)
    assert delta.loc["CHINESE", "PH"] == pytest.approx(-0.20, abs=1e-12)


def test_group_swing_rejects_a_swing_that_does_not_sum_to_zero():
    w_bar = pd.Series({"MALAY": 0.70, "CHINESE": 0.25, "INDIAN": 0.05})
    bad = pd.Series({"BN": 0.0, "PH": -0.10, "PN": 0.05, "OTHER": 0.0})
    with pytest.raises(ValueError, match="sum to zero"):
        baselines.group_swing(bad, w_bar, pd.Series({"MALAY": 1.0, "CHINESE": 0.0, "INDIAN": 0.0}))


def test_group_swing_rejects_group_shares_that_do_not_sum_to_one(swing):
    w_bar = pd.Series({"MALAY": 0.70, "CHINESE": 0.25, "INDIAN": 0.05})
    with pytest.raises(ValueError, match="sum to 1"):
        baselines.group_swing(swing, w_bar, pd.Series({"MALAY": 0.5, "CHINESE": 0.0, "INDIAN": 0.0}))


def test_cap_group_swing_shrinks_a_swing_larger_than_the_groups_support():
    delta = pd.DataFrame([[0.0, -0.2, 0.2, 0.0], [0.0, -0.1, 0.1, 0.0]], index=["MALAY", "CHINESE"], columns=BLOCS)
    S = pd.DataFrame([[0.5, 0.1, 0.3, 0.1], [0.2, 0.7, 0.1, 0.0]], index=["MALAY", "CHINESE"], columns=BLOCS)
    capped = baselines.cap_group_swing(delta, S)
    _close(capped.loc["MALAY"], [0.0, -0.1, 0.1, 0.0])    # only 10 points of PH support to lose
    _close(capped.loc["CHINESE"], [0.0, -0.1, 0.1, 0.0])  # feasible, unchanged


def test_ethnic_swing_moves_each_seat_by_its_group_mix(base):
    W = pd.DataFrame([[0.9, 0.1, 0.0], [0.5, 0.4, 0.1]], index=SEATS, columns=GROUPS)
    delta = pd.DataFrame(0.0, index=GROUPS, columns=BLOCS)
    delta.loc["MALAY", ["PH", "PN"]] = [-0.2, 0.2]
    pred = baselines.ethnic_swing(base, W, delta)
    _close(pred, [[0.50, 0.22, 0.28, 0.00], [0.30, 0.50, 0.10, 0.10]])


def test_ethnic_swing_needs_W_for_every_seat(base):
    W = pd.DataFrame([[0.9, 0.1, 0.0]], index=["N.01"], columns=GROUPS)
    with pytest.raises(ValueError, match="N.02"):
        baselines.ethnic_swing(base, W, pd.DataFrame(0.0, index=GROUPS, columns=BLOCS))


def test_nnls_recovers_group_support_when_seats_are_exact_mixtures():
    W = pd.DataFrame([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.8, 0.2]],
                     index=["N.01", "N.02", "N.03", "N.04"], columns=["MALAY", "CHINESE"])
    S_true = np.array([[0.6, 0.3, 0.1], [0.1, 0.7, 0.2]])
    Y = pd.DataFrame(W.to_numpy() @ S_true, index=W.index, columns=["BN", "PH", "PN"])
    S = baselines.group_support_nnls(W, Y)
    assert list(S.index) == ["MALAY", "CHINESE"] and list(S.columns) == ["BN", "PH", "PN"]
    np.testing.assert_allclose(S.to_numpy(), S_true, rtol=0, atol=1e-8)


def test_nnls_group_support_is_non_negative_with_rows_summing_to_1():
    # Unconstrained least squares would give CHINESE a negative BN share here.
    W = pd.DataFrame([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7]], index=["N.01", "N.02", "N.03"],
                     columns=["MALAY", "CHINESE"])
    Y = pd.DataFrame([[0.80, 0.20], [0.50, 0.50], [0.10, 0.90]], index=W.index, columns=["BN", "PH"])
    S = baselines.group_support_nnls(W, Y)
    assert (S.to_numpy() >= 0).all()
    _close(S.sum(axis=1), [1.0, 1.0])


# ---------- absent blocs ----------

def test_absent_bloc_gets_zero_and_the_rest_are_rescaled():
    shares = _frame([[0.5, 0.3, 0.1, 0.1]], index=["N.01"])
    presence = _frame([[True, True, True, False]], index=["N.01"])
    _close(baselines.apply_presence(shares, presence), [[0.5 / 0.9, 0.3 / 0.9, 0.1 / 0.9, 0.0]])


def test_seat_with_no_share_left_on_standing_blocs_is_an_error():
    shares = _frame([[0.0, 0.0, 0.0, 1.0]], index=["N.01"])
    presence = _frame([[True, True, True, False]], index=["N.01"])
    with pytest.raises(ValueError, match="N.01"):
        baselines.apply_presence(shares, presence)


# ---------- win probabilities ----------

def test_no_noise_gives_certainty_for_the_leader(base):
    P = baselines.win_probabilities(base, sigma=0.0, draws=50, seed=1)
    _close(P, [[1, 0, 0, 0], [0, 1, 0, 0]])


def test_win_probability_matches_the_normal_formula():
    # Two blocs 10 points apart with sigma 0.05 each: Phi(0.10 / (0.05 * sqrt(2))) = 0.9214
    shares = _frame([[0.55, 0.45, 0.0, 0.0]], index=["N.01"])
    presence = _frame([[True, True, False, False]], index=["N.01"])
    P = baselines.win_probabilities(shares, sigma=0.05, draws=40000, seed=7, presence=presence)
    assert P.loc["N.01", "BN"] == pytest.approx(0.9214, abs=0.006)
    assert P.loc["N.01", "PH"] == pytest.approx(1 - 0.9214, abs=0.006)


def test_absent_bloc_never_wins_even_with_huge_noise():
    shares = _frame([[0.34, 0.33, 0.33, 0.0]], index=["N.01"])
    presence = _frame([[True, True, True, False]], index=["N.01"])
    P = baselines.win_probabilities(shares, sigma=1.0, draws=2000, seed=3, presence=presence)
    assert P.loc["N.01", "OTHER"] == 0.0
    assert P.loc["N.01"].sum() == pytest.approx(1.0, abs=1e-12)


def test_same_seed_gives_identical_probabilities_and_another_seed_does_not(base):
    a = baselines.win_probabilities(base, sigma=0.1, draws=500, seed=11)
    b = baselines.win_probabilities(base, sigma=0.1, draws=500, seed=11)
    c = baselines.win_probabilities(base, sigma=0.1, draws=500, seed=12)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


# ---------- who stood in a past election ----------

def test_bloc_presence_marks_blocs_with_a_candidate():
    ballots = pd.DataFrame(
        {
            "election": ["SE-15"] * 5,
            "dun_code": ["N.01", "N.01", "N.02", "N.02", "N.02"],
            "coalition": ["BN", "PH", "BN", "PN", "ALONE"],
        }
    )
    presence = remap.bloc_presence(ballots, "SE-15")
    assert list(presence.columns) == BLOCS
    assert presence.loc["N.01"].tolist() == [True, True, False, False]
    assert presence.loc["N.02"].tolist() == [True, False, True, True]


def test_2021_nominations_had_the_three_coalitions_everywhere():
    presence = remap.bloc_presence(ingest.load_ballots(), "SE-15")
    assert presence.sum().to_dict() == {"BN": 28, "PH": 28, "PN": 28, "OTHER": 17}


# ---------- the pre-registered backtest assumptions ----------

@pytest.fixture(scope="module")
def cfg():
    return load_yaml("backtest.yaml")


def test_registered_swing_is_bersatus_2018_vote_share(cfg):
    b = ingest.load_ballots()
    b18 = b[b.election == "SE-14"]
    bersatu = b18.loc[b18.party == "BERSATU", "votes"].sum() / b18.votes.sum()
    swing = cfg["backtests"]["SE-14_to_SE-15"]["statewide_swing"]
    assert swing["PN"] == pytest.approx(bersatu, abs=5e-5)
    assert swing["PH"] == pytest.approx(-bersatu, abs=5e-5)
    assert sum(swing.values()) == pytest.approx(0.0, abs=1e-12)


def test_swing_seat_codes_are_the_seats_named_in_the_plan(cfg):
    s = ingest.load_stats()
    names = s[s.election == "SE-16"].set_index("dun_code").dun_name
    assert names.loc[cfg["swing_seats"]].tolist() == [
        "Rembia", "Gadek", "Machap Jaya", "Durian Tunggal", "Paya Rumput",
        "Kelebang", "Pengkalan Batu", "Duyong", "Telok Mas", "Bemban",
    ]


# ---------- a missing swing key must fail loudly (Day 2 review) ----------

def test_uniform_swing_rejects_a_swing_missing_a_bloc(base):
    swing = pd.Series({"BN": 0.0, "PH": -0.10, "PN": 0.10})  # OTHER left out
    with pytest.raises(ValueError, match="OTHER"):
        baselines.uniform_swing(base, swing)


def test_proportional_swing_rejects_a_swing_missing_a_bloc(base, weights):
    swing = pd.Series({"BN": 0.0, "PH": -0.10, "PN": 0.10})
    with pytest.raises(ValueError, match="OTHER"):
        baselines.proportional_swing(base, swing, weights)


def test_win_probabilities_rejects_nan_shares(base):
    bad = base.copy()
    bad.loc["N.02", "OTHER"] = np.nan
    with pytest.raises(ValueError, match="N.02"):
        baselines.win_probabilities(bad, sigma=0.05, draws=10, seed=1)


# ---------- T9 readiness (Day 2 review) ----------

def test_cap_group_swing_rejects_a_bloc_missing_from_group_support():
    delta = pd.DataFrame([[0.0, -0.2, 0.2, 0.0]], index=["MALAY"], columns=BLOCS)
    S = pd.DataFrame([[0.5, 0.1, 0.4]], index=["MALAY"], columns=["BN", "PH", "PN"])  # no OTHER
    with pytest.raises(ValueError, match="OTHER"):
        baselines.cap_group_swing(delta, S)


def test_nnls_rejects_a_group_with_no_estimated_support():
    W = pd.DataFrame([[1.0, 0.0], [1.0, 0.0]], index=["N.01", "N.02"], columns=["MALAY", "CHINESE"])
    Y = pd.DataFrame([[0.6, 0.4], [0.5, 0.5]], index=W.index, columns=["BN", "PH"])
    with pytest.raises(ValueError, match="CHINESE"):
        baselines.group_support_nnls(W, Y)


def test_win_probabilities_do_not_depend_on_row_order():
    shares = _frame([[0.40, 0.35, 0.25, 0.0], [0.30, 0.36, 0.34, 0.0], [0.5, 0.45, 0.05, 0.0]],
                    index=["N.01", "N.02", "N.03"])
    a = baselines.win_probabilities(shares, sigma=0.05, draws=500, seed=9)
    b = baselines.win_probabilities(shares.iloc[[2, 0, 1]], sigma=0.05, draws=500, seed=9)
    assert list(b.index) == ["N.03", "N.01", "N.02"]   # keeps the caller's order
    pd.testing.assert_frame_equal(a, b.loc[a.index])


def test_win_probabilities_rejects_a_nan_sigma(base):
    with pytest.raises(ValueError, match="sigma"):
        baselines.win_probabilities(base, sigma=float("nan"), draws=10, seed=1)
