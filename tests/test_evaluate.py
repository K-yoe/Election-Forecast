import numpy as np
import pandas as pd
import pytest

from melaka import baselines, evaluate, ingest

SEATS = ["N.01", "N.02"]
K3 = ["BN", "PH", "PN"]


def _frame(rows, columns=K3, index=SEATS):
    return pd.DataFrame(rows, index=pd.Index(index, name="dun_code"), columns=columns)


# ---------- the three scoring rules from PLAN T7 ----------

def test_brier_is_the_mean_squared_distance_from_the_outcome():
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    # seat 1: 0.09 + 0.04 + 0.01 = 0.14; seat 2: 0.01 + 0.04 + 0.01 = 0.06
    assert evaluate.brier_multiclass(P, np.array([0, 1])) == pytest.approx(0.10, abs=1e-12)


def test_brier_is_0_when_certain_and_right_and_2_when_certain_and_wrong():
    P = np.array([[1.0, 0.0, 0.0]])
    assert evaluate.brier_multiclass(P, np.array([0])) == 0.0
    assert evaluate.brier_multiclass(P, np.array([1])) == 2.0


def test_log_loss_is_the_mean_negative_log_probability_of_the_winner():
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    expected = -(np.log(0.7) + np.log(0.8)) / 2
    assert evaluate.log_loss(P, np.array([0, 1])) == pytest.approx(expected, abs=1e-12)
    assert evaluate.log_loss(P, np.array([0, 1])) == pytest.approx(0.2899, abs=1e-4)


def test_log_loss_is_capped_when_the_winner_was_given_no_chance():
    P = np.array([[1.0, 0.0, 0.0]])
    assert evaluate.log_loss(P, np.array([1])) == pytest.approx(-np.log(1e-3), abs=1e-12)


def test_seat_error_compares_expected_and_actual_seat_counts():
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    expected, actual, err = evaluate.seat_error(P, np.array([0, 1]), 3)
    np.testing.assert_allclose(expected, [0.8, 1.0, 0.2], atol=1e-12)
    assert actual.tolist() == [1, 1, 0]
    np.testing.assert_allclose(err, [0.2, 0.0, 0.2], atol=1e-12)


def test_share_mae_is_the_mean_absolute_share_error():
    pred = _frame([[0.5, 0.5], [0.2, 0.8]], columns=["BN", "PH"])
    actual = _frame([[0.6, 0.4], [0.2, 0.8]], columns=["BN", "PH"])
    assert evaluate.share_mae(pred, actual) == pytest.approx(0.05, abs=1e-12)


# ---------- scoring a forecast against results ----------

@pytest.fixture
def forecast():
    P = _frame([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    pred = _frame([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]])
    actual = _frame([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]])   # winners: BN, then PN
    return P, pred, actual


def test_score_reports_every_measure(forecast):
    P, pred, actual = forecast
    s = evaluate.score(P, pred, actual)
    assert s["n_seats"] == 2
    assert s["seats_called"] == 1                       # N.01 right, N.02 called PH but PN won
    # seat 1: 0.09 + 0.04 + 0.01 = 0.14; seat 2: 0.01 + 0.64 + 0.81 = 1.46
    assert s["brier"] == pytest.approx(0.80, abs=1e-12)
    assert s["log_loss"] == pytest.approx(-(np.log(0.7) + np.log(0.1)) / 2, abs=1e-12)
    # expected seats 0.8, 1.0, 0.2 against actual 1, 0, 1
    assert s["seat_error"] == pytest.approx(0.2 + 1.0 + 0.8, abs=1e-12)
    # |errors|: 0.1, 0, 0.1 and 0, 0.2, 0.2 over 6 cells
    assert s["share_mae"] == pytest.approx(0.6 / 6, abs=1e-12)


def test_score_can_be_limited_to_some_seats(forecast):
    P, pred, actual = forecast
    s = evaluate.score(P, pred, actual, seats=["N.01"])
    assert s["n_seats"] == 1 and s["seats_called"] == 1
    assert s["brier"] == pytest.approx(0.14, abs=1e-12)


def test_score_does_not_depend_on_seat_order(forecast):
    P, pred, actual = forecast
    assert evaluate.score(P.iloc[::-1], pred, actual.iloc[::-1]) == evaluate.score(P, pred, actual)


def test_score_rejects_forecasts_that_do_not_cover_the_same_seats(forecast):
    P, pred, actual = forecast
    with pytest.raises(ValueError, match="N.02"):
        evaluate.score(P.loc[["N.01"]], pred, actual)


def test_score_table_has_one_row_per_model_and_a_column_set_per_subset(forecast):
    P, pred, actual = forecast
    table = evaluate.score_table({"model A": (P, pred)}, actual, subsets={"swing": ["N.02"]})
    assert table.index.tolist() == ["model A"]
    assert table.loc["model A", "brier"] == pytest.approx(0.80, abs=1e-12)
    assert table.loc["model A", "brier_swing"] == pytest.approx(1.46, abs=1e-12)
    assert table.loc["model A", "n_seats_swing"] == 1
    assert table.loc["model A", "exp_seats_BN"] == pytest.approx(0.8, abs=1e-12)
    assert table.loc["model A", "actual_seats_PN"] == 1


# ---------- assembling the four rungs ----------

def test_run_rungs_returns_the_four_baselines_with_absent_blocs_removed():
    blocs = ["BN", "PH", "PN", "OTHER"]
    base = _frame([[0.50, 0.40, 0.10, 0.00], [0.30, 0.60, 0.00, 0.10]], columns=blocs)
    W = pd.DataFrame([[0.9, 0.1, 0.0], [0.5, 0.4, 0.1]], index=SEATS, columns=["MALAY", "CHINESE", "INDIAN"])
    presence = _frame([[True, True, True, False], [True, True, True, False]], columns=blocs)
    out = baselines.run_rungs(
        base, W, weights=pd.Series([1000, 3000], index=SEATS),
        swing=pd.Series({"BN": 0.0, "PH": -0.10, "PN": 0.10, "OTHER": 0.0}),
        from_groups=pd.Series({"MALAY": 1.0, "CHINESE": 0.0, "INDIAN": 0.0}), presence=presence,
    )
    assert list(out["shares"]) == [
        "0 previous winner holds", "1 uniform swing", "2 proportional swing", "3 ethnic swing",
    ]
    rung0 = out["shares"]["0 previous winner holds"]
    np.testing.assert_allclose(rung0.loc["N.02"], [0.3 / 0.9, 0.6 / 0.9, 0.0, 0.0], atol=1e-12)
    rung1 = out["shares"]["1 uniform swing"]
    np.testing.assert_allclose(rung1.loc["N.01"], [0.50, 0.30, 0.20, 0.00], atol=1e-12)
    # N.02 uniform: 0.3, 0.5, 0.1, 0.1 -> OTHER absent -> rescale over 0.9
    np.testing.assert_allclose(rung1.loc["N.02"], [0.3 / 0.9, 0.5 / 0.9, 0.1 / 0.9, 0.0], atol=1e-12)
    assert out["group_support"].shape == (3, 4) and out["group_swing"].shape == (3, 4)


# ---------- the 2018 -> 2021 baseline backtest on real data ----------

@pytest.fixture(scope="module")
def data():
    return evaluate.load_backtest("SE-14_to_SE-15")


@pytest.fixture(scope="module")
def result(data):
    return evaluate.baseline_backtest(data)


def test_backtest_inputs_cover_28_seats_and_use_base_election_weights(data):
    assert data["base"].shape == (28, 4) and data["actual"].shape == (28, 4)
    assert data["W"].shape == (28, 3) and data["presence"].shape == (28, 4)
    # weights are the 2018 valid votes, never 2021 turnout
    stats = ingest.load_stats().set_index(["election", "dun_code"]).votes_valid
    assert data["weights"].sort_index().tolist() == stats.loc["SE-14"].sort_index().tolist()
    assert data["actual"].idxmax(axis=1).value_counts().to_dict() == {"BN": 21, "PH": 5, "PN": 2}


def test_backtest_scores_four_rungs_on_all_seats_and_swing_seats(result):
    table = result["table"]
    assert table.index.tolist() == [
        "0 previous winner holds", "1 uniform swing", "2 proportional swing", "3 ethnic swing",
    ]
    for col in ("brier", "log_loss", "seat_error", "share_mae", "seats_called",
                "brier_swing", "log_loss_swing", "share_mae_swing", "seats_called_swing"):
        assert col in table.columns and table[col].notna().all()
    assert (table.n_seats == 28).all() and (table.n_seats_swing == 10).all()
    assert table[["actual_seats_BN", "actual_seats_PH", "actual_seats_PN"]].iloc[0].tolist() == [21, 5, 2]


def test_backtest_seat_table_has_a_row_per_model_seat_and_bloc(result):
    seats = result["seats"]
    assert len(seats) == 4 * 28 * 4
    assert {"model", "dun_code", "bloc", "pred_share", "p_win", "actual_share", "won"} <= set(seats.columns)
    sums = seats.groupby(["model", "dun_code"])[["pred_share", "p_win"]].sum()
    np.testing.assert_allclose(sums.to_numpy(), 1.0, rtol=0, atol=1e-9)


def test_predictions_do_not_change_when_the_target_results_do(data, result):
    tampered = dict(data)
    tampered["actual"] = data["actual"].iloc[:, ::-1].set_axis(data["actual"].columns, axis=1)
    other = evaluate.baseline_backtest(tampered)
    cols = ["model", "dun_code", "bloc", "pred_share", "p_win"]
    pd.testing.assert_frame_equal(other["seats"][cols], result["seats"][cols])
    assert not other["table"].brier.equals(result["table"].brier)   # only the scores move


def test_backtest_is_reproducible(data, result):
    again = evaluate.baseline_backtest(data)
    pd.testing.assert_frame_equal(again["table"], result["table"])


# ---------- backtest config must name every bloc and only known groups (Day 2 review) ----------

def _bt(**over):
    bt = {"statewide_swing": {"BN": 0.0, "PH": -0.1, "PN": 0.1, "OTHER": 0.0},
          "swing_from_groups": {"MALAY": 1.0, "CHINESE": 0.0, "INDIAN": 0.0}}
    bt.update(over)
    return bt


def test_backtest_config_accepts_a_complete_swing():
    evaluate.check_backtest_config(_bt())


def test_backtest_config_rejects_a_swing_missing_a_bloc():
    with pytest.raises(ValueError, match="OTHER"):
        evaluate.check_backtest_config(_bt(statewide_swing={"BN": 0.0, "PH": -0.1, "PN": 0.1}))


def test_backtest_config_rejects_an_unknown_bloc():
    with pytest.raises(ValueError, match="PNN"):
        evaluate.check_backtest_config(
            _bt(statewide_swing={"BN": 0.0, "PH": -0.1, "PNN": 0.1, "OTHER": 0.0}))


def test_backtest_config_rejects_an_unknown_group():
    with pytest.raises(ValueError, match="MALAYS"):
        evaluate.check_backtest_config(_bt(swing_from_groups={"MALAYS": 1.0}))


# ---------- T9 readiness and a loader-level leakage test (Day 2 review) ----------

def test_score_rejects_probabilities_with_different_blocs(forecast):
    P, pred, actual = forecast
    P5 = P.assign(BERSAMA=0.0)
    with pytest.raises(ValueError, match="BERSAMA"):
        evaluate.score(P5, pred, actual)


def test_backtest_returns_the_models_so_another_rung_can_join_the_table(data, result):
    models = result["models"]
    assert list(models) == list(result["table"].index)
    P, pred = models["3 ethnic swing"]
    assert P.shape == pred.shape == (28, 4)
    rebuilt = evaluate.score_table(models, data["actual"], subsets={"swing": data["swing_seats"]})
    pd.testing.assert_frame_equal(rebuilt, result["table"])


def test_scrambling_2021_votes_and_turnout_does_not_change_predictions(monkeypatch, result):
    real_ballots, real_stats = ingest.load_ballots, ingest.load_stats
    rng = np.random.default_rng(0)

    def ballots():
        b = real_ballots()
        se15 = b.election == "SE-15"
        b.loc[se15, "votes"] = rng.permutation(b.loc[se15, "votes"].to_numpy())  # nominations kept
        b.loc[se15, "result"] = "lost"
        return b

    def stats():
        s = real_stats()
        se15 = s.election == "SE-15"
        for col in ("ballots_issued", "votes_valid", "voters_total"):
            s.loc[se15, col] = rng.permutation(s.loc[se15, col].to_numpy())
        s.loc[se15, "voter_turnout"] = 99.0
        return s

    monkeypatch.setattr(ingest, "load_ballots", ballots)
    monkeypatch.setattr(ingest, "load_stats", stats)
    inputs = evaluate.prediction_inputs("SE-14_to_SE-15")   # must not need any 2021 result
    assert "actual" not in inputs
    rungs = baselines.run_rungs(inputs["base"], inputs["W"], inputs["weights"], inputs["swing"],
                                inputs["from_groups"], inputs["presence"])
    for name, pred in rungs["shares"].items():
        pd.testing.assert_frame_equal(pred, result["models"][name][1])


# ---------- the T10 gate verdict (PLAN T10 condition 3) ----------

def _gate_table(r3_brier, r4_brier, r3_rel, r4_rel):
    return pd.DataFrame(
        {"brier": [r3_brier, r4_brier], "reliability": [r3_rel, r4_rel]},
        index=["3 ethnic swing (NNLS)", "4 bayes, common sigma"],
    )


def test_gate_verdict_passes_when_rung4_has_the_lower_brier():
    verdict = evaluate.gate_verdict(_gate_table(0.44, 0.43, 0.30, 0.40))
    assert verdict["condition3"] is True


def test_gate_verdict_passes_within_the_margin_only_with_better_calibration():
    verdict = evaluate.gate_verdict(_gate_table(0.430, 0.435, 0.30, 0.25))
    assert verdict["within_0.01"] is True
    assert verdict["condition3"] is True


def test_gate_verdict_fails_within_the_margin_with_worse_calibration():
    verdict = evaluate.gate_verdict(_gate_table(0.430, 0.435, 0.25, 0.30))
    assert verdict["condition3"] is False


def test_gate_verdict_fails_outside_the_margin_even_with_better_calibration():
    verdict = evaluate.gate_verdict(_gate_table(0.430, 0.445, 0.30, 0.10))
    assert verdict["condition3"] is False


def test_score_rejects_missing_win_probabilities():
    P = pd.DataFrame([[np.nan, 0.5]], index=["N.01"], columns=["BN", "PH"])
    pred = pd.DataFrame([[0.5, 0.5]], index=["N.01"], columns=["BN", "PH"])
    actual = pd.DataFrame([[0.0, 1.0]], index=["N.01"], columns=["BN", "PH"])
    with pytest.raises(ValueError, match="missing"):
        evaluate.score(P, pred, actual)


def test_calibration_rejects_missing_win_probabilities():
    with pytest.raises(ValueError, match="missing"):
        evaluate.calibration(np.array([[np.nan, 0.5]]), np.array([1]))


def test_score_rejects_probabilities_that_do_not_sum_to_one():
    P = pd.DataFrame([[0.9, 0.9]], index=["N.01"], columns=["BN", "PH"])
    pred = pd.DataFrame([[0.5, 0.5]], index=["N.01"], columns=["BN", "PH"])
    actual = pd.DataFrame([[0.0, 1.0]], index=["N.01"], columns=["BN", "PH"])
    with pytest.raises(ValueError, match="sum to 1"):
        evaluate.score(P, pred, actual)


def test_backtest_config_rejects_a_swing_that_does_not_sum_to_zero():
    bt = {"statewide_swing": {"BN": 0.1, "PH": 0.0, "PN": 0.0, "OTHER": 0.0},
          "swing_from_groups": {"MALAY": 1.0}}
    with pytest.raises(ValueError, match="sum to zero"):
        evaluate.check_backtest_config(bt)
