import numpy as np
import pandas as pd
import pytest

from melaka import simulate

BLOCS = ["BN", "PH", "PN", "OTHER"]
GROUPS = ["MALAY", "CHINESE", "INDIAN"]


def _close(actual, expected, atol=1e-9):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected, rtol=0, atol=atol)


@pytest.fixture
def S():
    return pd.DataFrame([[0.54, 0.30, 0.14, 0.02],
                         [0.01, 0.80, 0.04, 0.15],
                         [0.06, 0.87, 0.05, 0.02]],
                        index=GROUPS, columns=BLOCS)


@pytest.fixture
def W():
    return pd.DataFrame([[0.70, 0.20, 0.10], [0.40, 0.50, 0.10], [0.20, 0.70, 0.10]],
                        index=pd.Index(["N.01", "N.02", "N.03"], name="dun_code"),
                        columns=GROUPS)


@pytest.fixture
def weights():
    return pd.Series([1000.0, 2000.0, 3000.0], index=["N.01", "N.02", "N.03"])


# ---------- the group-driven change (PLAN T11 step 4, the T10 gate mechanism) ----------

def test_no_swing_leaves_the_group_support_where_it_was(S):
    _close(simulate.new_group_support(S, np.zeros_like(S.to_numpy())), S.to_numpy())


def test_a_positive_swing_to_a_bloc_raises_its_support_and_rows_still_sum_to_one(S):
    delta = np.zeros_like(S.to_numpy())
    delta[:, BLOCS.index("BN")] = 0.5
    new = simulate.new_group_support(S, delta)
    assert (new[:, BLOCS.index("BN")] > S.to_numpy()[:, BLOCS.index("BN")]).all()
    _close(new.sum(axis=1), np.ones(len(GROUPS)))


def test_new_group_support_rejects_a_swing_on_the_reference_bloc(S):
    delta = np.zeros_like(S.to_numpy())
    delta[:, BLOCS.index(simulate.REFERENCE)] = 0.1
    with pytest.raises(ValueError, match=simulate.REFERENCE):
        simulate.new_group_support(S, delta)


def test_group_driven_change_is_zero_without_a_swing(S, W):
    _close(simulate.group_driven_change(S, W, np.zeros_like(S.to_numpy())), 0.0)


def test_group_driven_change_is_the_expected_share_before_and_after(S, W):
    delta = np.zeros_like(S.to_numpy())
    delta[GROUPS.index("MALAY"), BLOCS.index("BN")] = 0.4
    change = simulate.group_driven_change(S, W, delta)
    new = simulate.new_group_support(S, delta)
    _close(change, W.to_numpy() @ new - W.to_numpy() @ S.to_numpy())


# ---------- turning the registered statewide swing into a group swing ----------

def _w_bar(W, weights):
    return (W.to_numpy() * weights.to_numpy()[:, None]).sum(axis=0) / weights.sum()


def test_a_zero_statewide_swing_needs_no_group_swing(S, W, weights):
    target = pd.Series({"BN": 0.0, "PH": 0.0, "PN": 0.0, "OTHER": 0.0})
    delta = simulate.solve_group_swing(S, target, pd.Series(_w_bar(W, weights), index=GROUPS))
    _close(delta, 0.0, atol=1e-7)


def test_the_solved_group_swing_reproduces_the_registered_statewide_swing(S, W, weights):
    target = pd.Series({"BN": 0.0, "PH": -0.0777, "PN": 0.0777, "OTHER": 0.0})
    w_bar = pd.Series(_w_bar(W, weights), index=GROUPS)
    delta = simulate.solve_group_swing(S, target, w_bar)
    new = simulate.new_group_support(S, delta)
    achieved = pd.Series(w_bar.to_numpy() @ (new - S.to_numpy()), index=BLOCS)
    for bloc in ("BN", "PN", "OTHER"):
        _close(achieved[bloc], target[bloc], atol=1e-7)
    assert abs(float(achieved["PH"]) - target["PH"]) < 1e-7     # follows from the others summing to 1


def test_the_solved_swing_never_moves_the_reference_bloc(S, W, weights):
    target = pd.Series({"BN": 0.0, "PH": -0.0777, "PN": 0.0777, "OTHER": 0.0})
    delta = simulate.solve_group_swing(S, target, pd.Series(_w_bar(W, weights), index=GROUPS))
    _close(delta[:, BLOCS.index(simulate.REFERENCE)], 0.0)


def test_the_solved_swing_leaves_groups_that_carry_no_swing_alone(S, W, weights):
    target = pd.Series({"BN": 0.0, "PH": -0.0777, "PN": 0.0777, "OTHER": 0.0})
    delta = simulate.solve_group_swing(S, target, pd.Series(_w_bar(W, weights), index=GROUPS),
                                       groups=["MALAY"])
    _close(delta[GROUPS.index("CHINESE")], 0.0)
    _close(delta[GROUPS.index("INDIAN")], 0.0)


def test_solve_group_swing_rejects_a_swing_that_does_not_sum_to_zero(S, W, weights):
    target = pd.Series({"BN": 0.1, "PH": 0.0, "PN": 0.0, "OTHER": 0.0})
    with pytest.raises(ValueError, match="sum to zero"):
        simulate.solve_group_swing(S, target, pd.Series(_w_bar(W, weights), index=GROUPS))

# ---------- one rung through the gate mechanism ----------

def test_no_swing_and_no_noise_reproduces_the_base_shares(W):
    base = pd.DataFrame([[0.4, 0.3, 0.2, 0.1], [0.2, 0.5, 0.2, 0.1], [0.1, 0.7, 0.1, 0.1]],
                        index=W.index, columns=BLOCS)
    presence = pd.DataFrame(True, index=W.index, columns=BLOCS)
    S = pd.DataFrame([[0.5, 0.3, 0.15, 0.05]] * 3, index=GROUPS, columns=BLOCS)
    shares = simulate.rung_shares(base, W, presence, S, np.zeros_like(S.to_numpy()),
                                  sigma=0.0, draws=3, seed=1)
    assert shares.shape == (3, len(W), len(BLOCS))
    for d in range(3):
        _close(shares[d], base.to_numpy(), atol=1e-9)


def test_a_bloc_that_did_not_stand_gets_exactly_zero(W):
    base = pd.DataFrame([[0.4, 0.3, 0.2, 0.1]] * 3, index=W.index, columns=BLOCS)
    presence = pd.DataFrame([[True, True, True, False]] * 3, index=W.index, columns=BLOCS)
    S = pd.DataFrame([[0.5, 0.3, 0.15, 0.05]] * 3, index=GROUPS, columns=BLOCS)
    shares = simulate.rung_shares(base, W, presence, S, np.zeros_like(S.to_numpy()),
                                  sigma=0.02, draws=10, seed=3)
    _close(shares[:, :, BLOCS.index("OTHER")], 0.0)
    _close(shares.sum(axis=2), 1.0)


def test_rung_shares_is_reproducible_from_its_seed(W):
    base = pd.DataFrame([[0.4, 0.3, 0.2, 0.1]] * 3, index=W.index, columns=BLOCS)
    presence = pd.DataFrame(True, index=W.index, columns=BLOCS)
    S = pd.DataFrame([[0.5, 0.3, 0.15, 0.05]] * 3, index=GROUPS, columns=BLOCS)
    delta = np.zeros_like(S.to_numpy())
    first = simulate.rung_shares(base, W, presence, S, delta, 0.05, 5, 2026)
    again = simulate.rung_shares(base, W, presence, S, delta, 0.05, 5, 2026)
    _close(first, again)


def test_without_a_swing_the_posterior_draw_cannot_move_a_seat(W):
    base = pd.DataFrame([[0.4, 0.3, 0.2, 0.1]] * 3, index=W.index, columns=BLOCS)
    presence = pd.DataFrame(True, index=W.index, columns=BLOCS)
    low = np.array([[0.1, 0.8, 0.05, 0.05]] * 3)
    high = np.array([[0.8, 0.1, 0.05, 0.05]] * 3)
    shares = simulate.rung_shares(base, W, presence, np.stack([low, high]),
                                  np.zeros((len(GROUPS), len(BLOCS))),
                                  sigma=0.0, draws=50, seed=2026)
    _close(shares, np.broadcast_to(base.to_numpy(), shares.shape).copy())


def test_a_swing_moves_the_seats_that_the_group_mix_exposes(W):
    base = pd.DataFrame([[0.4, 0.3, 0.2, 0.1]] * 3, index=W.index, columns=BLOCS)
    presence = pd.DataFrame(True, index=W.index, columns=BLOCS)
    S = pd.DataFrame([[0.5, 0.3, 0.15, 0.05]] * 3, index=GROUPS, columns=BLOCS)
    delta = np.zeros((len(GROUPS), len(BLOCS)))
    delta[:, BLOCS.index("BN")] = 0.4
    shares = simulate.rung_shares(base, W, presence, S, delta, sigma=0.0, draws=2, seed=1)
    mean_bn = shares[:, :, BLOCS.index("BN")].mean(axis=0)
    assert (mean_bn > base["BN"].to_numpy() + 1e-6).all()


def test_win_fractions_is_the_share_of_draws_each_bloc_leads(W):
    shares = np.array([
        [[0.5, 0.3, 0.2, 0.0], [0.1, 0.6, 0.3, 0.0]],
        [[0.2, 0.4, 0.4, 0.0], [0.1, 0.3, 0.6, 0.0]],
        [[0.5, 0.3, 0.2, 0.0], [0.1, 0.5, 0.4, 0.0]],
    ])
    P = simulate.win_fractions(shares)
    assert list(P.columns) == BLOCS
    _close(P.iloc[0], [2 / 3, 1 / 3, 0.0, 0.0])
    _close(P.iloc[1], [0.0, 2 / 3, 1 / 3, 0.0])


def test_win_fractions_labels_the_seats_it_is_given():
    shares = np.array([[[0.5, 0.5, 0.0, 0.0]], [[0.2, 0.8, 0.0, 0.0]]])
    default = simulate.win_fractions(shares)
    assert list(default.index) == [0]
    labelled = simulate.win_fractions(shares, index=pd.Index(["N.07"], name="dun_code"))
    assert list(labelled.index) == ["N.07"]
    _close(labelled.iloc[0], default.iloc[0])
