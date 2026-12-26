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

# ---------- T11: the forecast simulator ----------

CAMPS = ["MUAFAKAT", "PH", "BERSATU", "BERSAMA", "OTHER"]
SEATS3 = ["N.01", "N.02", "N.03"]


def _sim_inputs():
    W = pd.DataFrame([[0.70, 0.20, 0.10], [0.40, 0.50, 0.10], [0.20, 0.70, 0.10]],
                     index=pd.Index(SEATS3, name="dun_code"), columns=GROUPS)
    y21 = pd.DataFrame([[0.45, 0.30, 0.22, 0.03], [0.30, 0.50, 0.15, 0.05],
                        [0.20, 0.60, 0.15, 0.05]],
                       index=pd.Index(SEATS3, name="dun_code"), columns=BLOCS)
    presence = pd.DataFrame([[True, True, True, False, True]] * 3,
                            index=pd.Index(SEATS3, name="dun_code"), columns=CAMPS)
    S = pd.DataFrame([[0.50, 0.20, 0.25, 0.05], [0.05, 0.90, 0.03, 0.02],
                      [0.15, 0.70, 0.10, 0.05]], index=GROUPS, columns=BLOCS)
    return W, y21, presence, S


def _params(draws=1, lam=1.0, delta=None, turnout=1.0, boost=1.0, bshare=0.0, bfrom=0.0,
            defection=0.0, error=0.0):
    d = np.zeros((draws, len(GROUPS), len(CAMPS))) if delta is None else np.asarray(delta, float)
    t = np.full((draws, len(GROUPS)), turnout, dtype=float)
    return {"lambda": np.full(draws, lam), "delta": d, "turnout": t,
            "transfer_umno_to_pn": np.full(draws, boost), "bersama_share": np.full(draws, bshare),
            "bersama_from_ph": np.full(draws, bfrom), "bn_defection": np.full(draws, defection),
            "statewide_error": np.full(draws, error)}


def test_seat_shares_sum_to_one_and_absent_camps_are_exactly_zero():
    W, y21, presence, S = _sim_inputs()
    share = simulate.seat_shares(S.to_numpy(), _params(), 0, W.to_numpy(), presence.to_numpy(),
                                 y21.to_numpy(), [], sigma=0.0, rng=np.random.default_rng(1))
    _close(share.sum(axis=1), np.ones(len(SEATS3)))
    _close(share[:, CAMPS.index("BERSAMA")], 0.0)


def test_null_swing_reproduces_the_remapped_2021_shares():
    from melaka import remap

    W, y21, presence, S = _sim_inputs()
    presence = presence.copy()
    presence["BERSATU"] = True          # everything stands, so no transfer disturbs the base
    share = simulate.seat_shares(S.to_numpy(), _params(), 0, W.to_numpy(), presence.to_numpy(),
                                 y21.to_numpy(), [], sigma=0.0, rng=np.random.default_rng(2))
    expected = remap.remap_to_2026(y21, 1.0).to_numpy()
    _close(share, expected, atol=5e-6)   # the log-ratio guard moves zero-support camps by ~1e-6
    assert (share.argmax(axis=1) == expected.argmax(axis=1)).all()


def test_transfer_absent_moves_a_missing_bersatu_share_by_the_config_rule():
    share = np.array([[0.5, 0.3, 0.2, 0.0, 0.0]])
    presence = np.array([[True, True, False, False, True]])
    out = simulate.transfer_absent(share, presence, simulate.scenario_config()["transfers"])
    _close(out[0, CAMPS.index("BERSATU")], 0.0)
    _close(out[0, CAMPS.index("MUAFAKAT")], 0.5 + 0.5 * 0.2)
    _close(out[0, CAMPS.index("PH")], 0.3 + 0.2 * 0.2)
    assert out.sum() < 1.0 + 1e-12          # 30% abstained


def test_bersama_layer_takes_its_share_from_ph_first():
    share = np.array([[0.5, 0.4, 0.1, 0.0, 0.0]])
    presence = np.array([[True, True, True, True, True]])
    out = simulate.bersama_layer(share, presence, bersama_share=0.05, bersama_from_ph=1.0)
    _close(out[0, CAMPS.index("BERSAMA")], 0.05)
    _close(out[0, CAMPS.index("PH")], 0.35)
    _close(out[0, CAMPS.index("MUAFAKAT")], 0.5)
    _close(out.sum(axis=1), [1.0])


def test_majority_probabilities_counts_each_seat_once():
    camps = CAMPS
    counts = np.array([[15, 10, 3, 0, 0], [14, 14, 0, 0, 0], [10, 18, 0, 0, 0]])
    out = simulate.majority_probabilities(counts, line=15)
    assert out["n_seats"] == 28
    _close(out["P_MUAFAKAT>=15"], 1 / 3)
    _close(out["P_PH>=15"], 1 / 3)
    _close(out["P_no_camp>=15"], 1 / 3)
    _close(out["P_PH+BERSATU>=15"], 1 / 3)


def test_scenario_config_rejects_mixture_weights_that_do_not_sum_to_one():
    cfg = simulate.scenario_config()
    bad = {**cfg, "mixture_weights": {k: 0.3 for k in cfg["mixture_weights"]}}
    with pytest.raises(ValueError, match="sum to 1"):
        simulate.scenario_config(bad)


def test_scenario_config_rejects_an_unknown_camp_order():
    cfg = simulate.scenario_config()
    bad = {**cfg, "camps": ["BN", "PH", "PN", "OTHER", "BERSAMA"]}
    with pytest.raises(ValueError, match="camps"):
        simulate.scenario_config(bad)


def test_simulate_forecast_is_reproducible_from_its_seed():
    W, y21, presence, S = _sim_inputs()
    S_draws = np.stack([S.to_numpy(), S.to_numpy() * 0.9 + 0.025])
    kwargs = dict(W=W.to_numpy(), presence=presence.to_numpy(), y21=y21.to_numpy(),
                  boost_seats=[], sigma=0.02, draws=8, seed=2026)
    first = simulate.simulate_forecast(S_draws, **kwargs)
    again = simulate.simulate_forecast(S_draws, **kwargs)
    pd.testing.assert_frame_equal(first["P_win"], again["P_win"])
    _close(first["shares"], again["shares"])

# ---------- T12: report ----------

def test_rating_follows_the_plan_scale():
    from melaka import report

    assert report.rating(0.99) == "Safe"
    assert report.rating(0.95) == "Safe"
    assert report.rating(0.94) == "Likely"
    assert report.rating(0.80) == "Likely"
    assert report.rating(0.79) == "Lean"
    assert report.rating(0.60) == "Lean"
    assert report.rating(0.59) == "Toss-up"
    with pytest.raises(ValueError):
        report.rating(1.2)


def test_seat_table_reports_the_leader_and_its_rating():
    from melaka import report

    seats = ["N.01", "N.02"]
    camps = ["MUAFAKAT", "PH", "BERSATU", "BERSAMA", "OTHER"]
    P = pd.DataFrame([[0.97, 0.01, 0.01, 0.01, 0.0], [0.02, 0.96, 0.01, 0.01, 0.0]],
                     index=pd.Index(seats, name="dun_code"), columns=camps)
    shares = pd.DataFrame([[0.6, 0.3, 0.05, 0.04, 0.01], [0.2, 0.7, 0.05, 0.04, 0.01]],
                          index=P.index, columns=camps)
    presence = pd.DataFrame(True, index=P.index, columns=camps)
    table = report.seat_table(P, shares, shares * 0.8, shares * 1.1, presence)
    assert table.loc["N.01", "likely"] == "MUAFAKAT"
    assert table.loc["N.01", "rating"] == "Safe"
    assert table.loc["N.02", "likely"] == "PH"
    assert table.loc["N.01", "stands"] == "MUAFAKAT PH BERSATU BERSAMA OTHER"


def test_seat_table_rejects_misaligned_inputs():
    from melaka import report

    camps = ["MUAFAKAT", "PH", "BERSATU", "BERSAMA", "OTHER"]
    seats = ["N.01", "N.02"]
    P = pd.DataFrame(0.2, index=pd.Index(seats, name="dun_code"), columns=camps)
    presence = pd.DataFrame(True, index=pd.Index(seats, name="dun_code"), columns=camps)
    with pytest.raises(ValueError, match="same seats"):
        report.seat_table(P, P.iloc[:1], P.iloc[:1], P.iloc[:1], presence)


def test_parameter_quantiles_are_ordered_and_cover_every_parameter():
    from melaka import report

    cfg = simulate.scenario_config()
    table = report.parameter_quantiles(cfg["scenarios"]["base"], draws=500)
    assert {"lambda", "delta_malay", "turnout_chinese", "bersama_share"} <= set(table.index)
    assert (table["p10"] <= table["p50"]).all() and (table["p50"] <= table["p90"]).all()


# ---------- Day 4 review follow-ups ----------

def test_safe_dap_seats_are_ph_in_the_committed_forecast():
    """PLAN T11's sanity gate, as a regression test on the committed artifact."""
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "outputs/forecast/scenario_base_P_win.csv"
    if not path.exists():
        pytest.skip("the forecast has not been generated")
    base = pd.read_csv(path, index_col=0)
    for seat in ("N.19", "N.20", "N.22", "N.16"):
        assert base.at[seat, "PH"] > 0.8, f"{seat} should be a safe DAP seat, got {base.at[seat, 'PH']}"


def test_transfer_rule_sending_share_to_an_absent_camp_raises():
    share = np.array([[0.5, 0.2, 0.3, 0.0, 0.0]])
    presence = np.array([[True, False, False, False, True]])   # BERSATU and PH both absent
    with pytest.raises(ValueError, match="does not stand"):
        simulate.transfer_absent(share, presence, simulate.scenario_config()["transfers"])


def test_scenario_config_rejects_transfer_fractions_that_do_not_sum_to_one():
    cfg = simulate.scenario_config()
    bad = {**cfg, "transfers": {**cfg["transfers"],
                                "BERSATU": {"MUAFAKAT": 0.9, "PH": 1.0, "abstain": 0.0}}}
    with pytest.raises(ValueError, match="sum to 1"):
        simulate.scenario_config(bad)


def test_check_mode_writes_no_seat_output(tmp_path):
    import importlib.util

    import pathlib

    script = pathlib.Path(__file__).resolve().parents[1] / "scripts/04_simulate.py"
    spec = importlib.util.spec_from_file_location("sim04", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--check", "--samples", "3", "--out", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "scenario_check_preview.csv", "scenario_check_preview.json"}


def test_transfer_absent_spreads_other_proportionally():
    share = np.array([[0.5, 0.2, 0.1, 0.0, 0.2]])
    presence = np.array([[True, True, True, False, False]])
    out = simulate.transfer_absent(share, presence, simulate.scenario_config()["transfers"])
    _close(out[0, CAMPS.index("OTHER")], 0.0)
    _close(out.sum(axis=1), [1.0])
    _close(out[0, CAMPS.index("MUAFAKAT")], 0.5 / 0.8)
    _close(out[0, CAMPS.index("PH")], 0.2 / 0.8)


def test_bersama_layer_works_where_ph_does_not_stand():
    share = np.array([[0.6, 0.0, 0.3, 0.0, 0.1]])
    presence = np.array([[True, False, True, True, True]])
    out = simulate.bersama_layer(share, presence, bersama_share=0.05, bersama_from_ph=1.0)
    _close(out[0, CAMPS.index("BERSAMA")], 0.05)
    _close(out.sum(axis=1), [1.0])


def test_simulators_reject_a_missing_or_negative_sigma():
    W, y21, presence, S = _sim_inputs()
    kwargs = dict(W=W.to_numpy(), presence=presence.to_numpy(), y21=y21.to_numpy(),
                  boost_seats=[], draws=4, seed=2026)
    for bad in (float("nan"), -0.1):
        with pytest.raises(ValueError, match="sigma"):
            simulate.simulate_forecast(np.stack([S.to_numpy()]), sigma=bad, **kwargs)


# ---------- 2026-11-11: BN defection and the shared statewide error ----------

SPLIT = {"PH": 0.4, "BERSATU": 0.3, "abstain": 0.3}


def _all_standing_share(params, boost_seats=(), presence=None):
    W, y21, pres, S = _sim_inputs()
    if presence is None:
        pres = pres.copy()
        pres["BERSATU"] = True
        presence = pres
    return simulate.seat_shares(S.to_numpy(), params, 0, W.to_numpy(), presence.to_numpy(),
                                y21.to_numpy(), list(boost_seats), sigma=0.0,
                                rng=np.random.default_rng(3), defection_split=SPLIT), y21


def test_bn_defection_moves_that_fraction_of_the_2021_bn_vote_by_the_split():
    from melaka import remap

    share, y21 = _all_standing_share(_params(defection=0.2))
    base = remap.remap_to_2026(y21, 1.0).to_numpy()
    lost = 0.2 * y21["BN"].to_numpy()
    expected = base.copy()
    expected[:, CAMPS.index("MUAFAKAT")] -= lost
    expected[:, CAMPS.index("PH")] += 0.4 * lost
    expected[:, CAMPS.index("BERSATU")] += 0.3 * lost
    expected /= expected.sum(axis=1, keepdims=True)      # the abstaining 30% leaves the seat
    _close(share, expected, atol=5e-6)


def test_bn_defection_skips_the_seats_already_covered_by_the_transfer_multiplier():
    with_defection, _ = _all_standing_share(_params(defection=0.3), boost_seats=[0])
    without, _ = _all_standing_share(_params(defection=0.0), boost_seats=[0])
    _close(with_defection[0], without[0], atol=1e-12)
    assert with_defection[1, CAMPS.index("MUAFAKAT")] < without[1, CAMPS.index("MUAFAKAT")]


def test_bn_defection_to_a_camp_that_does_not_stand_abstains():
    W, y21, presence, S = _sim_inputs()       # BERSATU stands, BERSAMA does not
    presence = presence.copy()
    presence["BERSATU"] = False
    share, _ = _all_standing_share(_params(defection=0.3), presence=presence)
    _close(share[:, CAMPS.index("BERSATU")], 0.0)
    _close(share.sum(axis=1), np.ones(len(SEATS3)))


def test_statewide_error_moves_the_same_amount_from_muafakat_to_ph_in_every_seat():
    moved, _ = _all_standing_share(_params(error=0.05))
    still, _ = _all_standing_share(_params(error=0.0))
    _close(moved[:, CAMPS.index("PH")] - still[:, CAMPS.index("PH")], 0.05, atol=1e-6)   # renormalising the 1e-6 log-ratio guard
    _close(still[:, CAMPS.index("MUAFAKAT")] - moved[:, CAMPS.index("MUAFAKAT")], 0.05, atol=1e-6)   # renormalising the 1e-6 log-ratio guard


def test_a_negative_statewide_error_moves_share_towards_muafakat():
    moved, _ = _all_standing_share(_params(error=-0.05))
    still, _ = _all_standing_share(_params(error=0.0))
    _close(moved[:, CAMPS.index("MUAFAKAT")] - still[:, CAMPS.index("MUAFAKAT")], 0.05, atol=1e-6)   # renormalising the 1e-6 log-ratio guard


def test_a_huge_statewide_error_cannot_push_a_share_below_zero():
    share, _ = _all_standing_share(_params(error=0.95))
    assert (share >= 0).all()
    _close(share[:, CAMPS.index("MUAFAKAT")], 0.0)
    _close(share.sum(axis=1), np.ones(len(SEATS3)))


def test_seat_shares_refuses_params_without_the_new_keys():
    params = _params()
    del params["statewide_error"]
    with pytest.raises(KeyError):
        _all_standing_share(params)


def test_scenario_config_requires_bn_defection_and_statewide_error():
    import copy

    cfg = simulate.scenario_config()
    for key in ("bn_defection", "statewide_error"):
        bad = copy.deepcopy(cfg)
        del bad["scenarios"]["base"][key]
        with pytest.raises(ValueError, match=key):
            simulate.scenario_config(bad)


def test_bn_defection_split_must_sum_to_one_and_name_known_camps():
    import copy

    cfg = simulate.scenario_config()
    bad = copy.deepcopy(cfg)
    bad["bn_defection_split"] = {"PH": 0.5, "BERSATU": 0.3, "abstain": 0.3}
    with pytest.raises(ValueError, match="sum to 1"):
        simulate.scenario_config(bad)
    bad = copy.deepcopy(cfg)
    bad["bn_defection_split"] = {"PH": 0.7, "NOBODY": 0.3}
    with pytest.raises(ValueError, match="unknown"):
        simulate.scenario_config(bad)
    bad = copy.deepcopy(cfg)
    bad["bn_defection_split"] = {"MUAFAKAT": 0.5, "PH": 0.5}
    with pytest.raises(ValueError, match="MUAFAKAT"):
        simulate.scenario_config(bad)


def test_statewide_error_is_drawn_from_a_normal_with_the_configured_scale():
    cfg = simulate.scenario_config()
    spec = cfg["scenarios"]["base"]["statewide_error"]
    params = simulate.draw_scenario_params(cfg["scenarios"]["base"], 40000, np.random.default_rng(5))
    assert abs(params["statewide_error"].mean()) < 0.003
    assert abs(params["statewide_error"].std() - float(spec["sigma"])) < 0.003
    assert ((params["bn_defection"] >= 0) & (params["bn_defection"] <= 1)).all()


def test_report_params_from_carries_the_new_parameters():
    from melaka import report

    cfg = simulate.scenario_config()
    q = report.parameter_quantiles(cfg["scenarios"]["base"], draws=500)
    assert {"bn_defection", "statewide_error"} <= set(q.index)
    params = report.params_from({name: q.at[name, "p50"] for name in q.index}, draws=2)
    assert params["bn_defection"].shape == (2,) and params["statewide_error"].shape == (2,)
