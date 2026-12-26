import numpy as np
import pandas as pd
import pytest

from melaka import evaluate


def _close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected, rtol=0, atol=atol)


# ---------- the calibration measure pre-registered for the T10 gate ----------

def test_perfectly_calibrated_predictions_have_zero_reliability():
    P = np.array([[0.5, 0.5], [0.5, 0.5]])
    scores = evaluate.calibration(P, np.array([0, 0]), bins=10)
    _close(scores["reliability"], 0.0)
    _close(scores["n_cells"], 4)


def test_reliability_is_the_binned_gap_between_forecast_and_frequency():
    # Every seat forecasts bloc 0 at 0.9, and bloc 1 always wins.
    P = np.array([[0.9, 0.1], [0.9, 0.1]])
    scores = evaluate.calibration(P, np.array([1, 1]), bins=10)
    _close(scores["reliability"], 0.81)          # (0.9-0)^2 and (0.1-1)^2, half the cells each
    _close(scores["expected_calibration_error"], 0.9)


def test_reliability_minus_resolution_plus_uncertainty_is_the_mean_squared_error_per_cell():
    # The Murphy decomposition is exact when the forecasts are constant inside a bin,
    # which is the case for a small set of distinct forecast values.
    rng = np.random.default_rng(7)
    P = np.tile([0.25, 0.45, 0.65], (40, 1))     # one distinct value per bin, off the edges
    winner = rng.integers(0, 3, size=40)
    scores = evaluate.calibration(P, winner, bins=10)
    observed = np.zeros_like(P)
    observed[np.arange(len(P)), winner] = 1
    cell_mse = float(((P - observed) ** 2).mean())
    _close(scores["reliability"] - scores["resolution"] + scores["uncertainty"], cell_mse)


def test_calibration_can_be_restricted_to_the_cells_that_stood():
    P = np.array([[0.9, 0.1, 0.0], [0.9, 0.1, 0.0]])
    winner = np.array([1, 1])
    standing = np.array([[True, True, False], [True, True, False]])
    all_cells = evaluate.calibration(P, winner, bins=10)
    standing_only = evaluate.calibration(P, winner, standing=standing, bins=10)
    assert all_cells["n_cells"] == 6
    assert standing_only["n_cells"] == 4
    _close(standing_only["reliability"], 0.81)


def test_calibration_rejects_probabilities_outside_the_unit_interval():
    with pytest.raises(ValueError, match="probabilit"):
        evaluate.calibration(np.array([[1.2, -0.2]]), np.array([0]), bins=10)


def test_calibration_rejects_a_mismatched_standing_mask():
    with pytest.raises(ValueError, match="standing"):
        evaluate.calibration(np.array([[0.5, 0.5]]), np.array([0]),
                             standing=np.array([[True, True, True]]), bins=10)
