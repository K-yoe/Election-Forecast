import numpy as np
import pandas as pd
import pytest

from melaka import bayes, demographics, ingest, remap
from melaka.config import load_yaml

BLOCS = ["BN", "PH", "PN", "OTHER"]
GROUPS = ["MALAY", "CHINESE", "INDIAN"]
SEATS = ["N.01", "N.02", "N.03"]


def _frame(rows, index=SEATS, columns=BLOCS):
    return pd.DataFrame(rows, index=pd.Index(index, name="dun_code"), columns=columns)


def _close(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), expected, rtol=0, atol=1e-9)


@pytest.fixture
def W():
    return _frame([[0.70, 0.20, 0.10], [0.40, 0.50, 0.10], [0.20, 0.70, 0.10]],
                  columns=GROUPS)


@pytest.fixture
def Y():
    """Zero-adjusted shares: no exact zeros anywhere, including blocs that stood."""
    return _frame([
        [0.40, 0.35, 0.23, 0.02],
        [0.30, 0.45, 0.20, 0.05],
        [0.10, 0.70, 0.15, 0.05],
    ])


@pytest.fixture
def presence():
    """N.02 has no OTHER candidate, so its OTHER cell is an absence, not a vote."""
    return pd.DataFrame(
        [[True, True, True, True], [True, True, True, False], [True, True, True, True]],
        index=pd.Index(SEATS, name="dun_code"), columns=BLOCS,
    )


# ---------- priors from config ----------

def test_prior_alpha_is_the_config_matrix_in_group_and_bloc_order():
    alpha = bayes.prior_alpha()
    cfg = load_yaml("priors.yaml")["alpha"]
    assert alpha.shape == (len(GROUPS), len(BLOCS))
    for i, group in enumerate(GROUPS):
        _close(alpha[i], cfg[group])


def test_prior_alpha_rejects_a_config_that_omits_a_group():
    with pytest.raises(ValueError, match="MALAY"):
        bayes.prior_alpha({group: [1.0, 1.0, 1.0, 1.0] for group in ("CHINESE", "INDIAN")})


def test_kappa_prior_is_the_config_gamma():
    assert bayes.kappa_prior() == (2.0, 0.02)


# ---------- standing-bloc likelihood patterns ----------

def test_patterns_group_seats_by_the_blocs_that_stood(W, Y, presence):
    patterns = bayes.likelihood_patterns(W, Y, presence)
    assert [(p.blocs, p.seats) for p in patterns] == [
        (("BN", "PH", "PN"), ("N.02",)),
        (("BN", "PH", "PN", "OTHER"), ("N.01", "N.03")),
    ]


def test_pattern_observations_are_renormalised_over_the_standing_blocs(W, Y, presence):
    patterns = {p.blocs: p for p in bayes.likelihood_patterns(W, Y, presence)}
    absent_other = patterns[("BN", "PH", "PN")]
    # N.02 as observed: 0.30 / 0.45 / 0.20 over the three blocs that stood.
    _close(absent_other.y, [[0.30 / 0.95, 0.45 / 0.95, 0.20 / 0.95]])
    _close(absent_other.y.sum(axis=1), [1.0])


def test_pattern_group_shares_are_the_W_rows_of_the_pattern_seats(W, Y, presence):
    patterns = {p.blocs: p for p in bayes.likelihood_patterns(W, Y, presence)}
    _close(patterns[("BN", "PH", "PN")].w, W.loc[["N.02"]].to_numpy())
    _close(patterns[("BN", "PH", "PN", "OTHER")].w, W.loc[["N.01", "N.03"]].to_numpy())


def test_patterns_realign_Y_and_presence_to_the_W_index(W, Y, presence):
    shuffled = Y.loc[["N.03", "N.01", "N.02"]]
    aligned = {p.blocs: p for p in bayes.likelihood_patterns(W, shuffled, presence)}
    _close(aligned[("BN", "PH", "PN")].y, [[0.30 / 0.95, 0.45 / 0.95, 0.20 / 0.95]])


def test_patterns_reject_a_seat_with_no_standing_bloc(W, Y, presence):
    empty = presence.copy()
    empty.loc["N.03"] = False
    with pytest.raises(ValueError, match="N.03"):
        bayes.likelihood_patterns(W, Y, empty)


def test_patterns_reject_a_zero_observation_among_the_standing_blocs(W, presence):
    # Rows still sum to 1, so this can only fail on the zero among the standing blocs.
    Y = _frame([[0.40, 0.35, 0.23, 0.02], [0.30, 0.45, 0.20, 0.05], [0.10, 0.70, 0.0, 0.20]])
    with pytest.raises(ValueError, match="zero or negative observed share over the standing blocs"):
        bayes.likelihood_patterns(W, Y, presence)


# ---------- model ----------

def test_model_has_one_dirichlet_likelihood_per_presence_pattern(W, Y, presence):
    model = bayes.build_model(W, Y, presence)
    observed = model.observed_RVs
    assert len(observed) == 2
    shapes = [model.rvs_to_values[rv].type.shape for rv in observed]
    assert sorted(shape[-1] for shape in shapes) == [3, 4]


def test_model_draws_group_support_as_groups_by_blocs(W, Y, presence):
    model = bayes.build_model(W, Y, presence)
    assert tuple(model.named_vars["S"].type.shape) == (len(GROUPS), len(BLOCS))
    assert tuple(model.named_vars["mu"].type.shape) == (len(SEATS), len(BLOCS))


def test_expected_seat_shares_is_the_group_mix_times_group_support(W, Y, presence):
    S = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.8, 0.05, 0.05], [0.2, 0.6, 0.1, 0.1]])
    mu = bayes.expected_seat_shares(W, S)
    _close(mu, W.to_numpy() @ S)
    _close(mu.sum(axis=1), np.ones(len(SEATS)))


# ---------- prior predictive check ----------

def test_prior_statewide_draws_a_share_vector_per_draw(W):
    weights = pd.Series([1000.0, 2000.0, 3000.0], index=SEATS)
    draws = bayes.prior_statewide_draws(W, weights, draws=50, seed=1)
    assert draws.shape == (50, len(BLOCS))
    _close(draws.sum(axis=1), np.ones(50))


def test_prior_predictive_check_covers_the_2021_statewide_result():
    """The T8 prior predictive check, run on the real 2021 electorate."""
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    W = demographics.electorate_shares(demographics.load_demographics())
    valid = stats[stats.election == "SE-15"].set_index("dun_code").votes_valid
    draws = bayes.prior_statewide_draws(W, valid, draws=2000, seed=2026)
    actual = remap.bloc_shares(ballots, stats, "SE-15")
    statewide = actual.mul(valid.reindex(actual.index), axis=0).sum() / valid.sum()
    low, high = np.percentile(draws, [5, 95], axis=0)
    for i, bloc in enumerate(BLOCS):
        assert low[i] <= statewide[bloc] <= high[i], bloc
        assert high[i] - low[i] < 0.5, f"{bloc} prior predictive interval is absurdly wide"


# ---------- diagnostics helpers ----------

def test_seat_residual_sigma_is_computed_over_standing_cells_and_floored(W, Y, presence):
    mu = Y.to_numpy().copy()
    mu[0, 0] += 0.10
    mu[0, 1] -= 0.10
    sigma = bayes.seat_residual_sigma(Y, pd.DataFrame(mu, index=W.index, columns=BLOCS), presence)
    n_standing = int(presence.to_numpy().sum())
    expected = np.sqrt(0.02 / (n_standing - 1))   # sample SD of residual +0.10, -0.10, then zeros
    np.testing.assert_allclose(sigma, expected, rtol=1e-12)


def test_seat_residual_sigma_applies_the_config_floor(W, presence):
    Y = _frame([[0.40, 0.35, 0.23, 0.02], [0.30, 0.45, 0.20, 0.05], [0.10, 0.70, 0.15, 0.05]])
    sigma = bayes.seat_residual_sigma(Y, Y, presence)
    assert sigma == load_yaml("priors.yaml")["diagnostics"]["sigma_floor"]


def test_posterior_mean_support_returns_groups_by_blocs():
    import arviz as az
    import xarray as xr

    S = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.8, 0.05, 0.05], [0.2, 0.6, 0.1, 0.1]])
    draws = np.stack([S, S * 0.8 + 0.2 / 4])          # two draws
    draws = np.broadcast_to(draws, (1, 2, len(GROUPS), len(BLOCS)))
    idata = az.InferenceData(posterior=xr.Dataset(
        {"S": (("chain", "draw", "group", "bloc"), draws)},
        coords={"group": GROUPS, "bloc": BLOCS},
    ))
    mean = bayes.posterior_mean_support(idata)
    assert list(mean.index) == GROUPS and list(mean.columns) == BLOCS
    _close(mean.sum(axis=1), np.ones(len(GROUPS)))

# ---------- sampling configuration ----------

def test_sampling_kwargs_passes_only_what_pm_sample_accepts():
    kwargs = bayes.sampling_kwargs()
    assert "reason" not in kwargs
    assert kwargs["draws"] == load_yaml("priors.yaml")["sampling"]["draws"]
    assert kwargs["chains"] == load_yaml("priors.yaml")["sampling"]["chains"]
    assert kwargs["target_accept"] == load_yaml("priors.yaml")["sampling"]["target_accept"]
    assert set(kwargs) <= {"draws", "tune", "chains", "cores", "target_accept"}


def test_build_model_refuses_a_likelihood_rule_it_does_not_implement(W, Y, presence):
    cfg = dict(load_yaml("priors.yaml"))
    cfg["likelihood"] = {**cfg["likelihood"], "absent_bloc": "full"}
    with pytest.raises(ValueError, match="absent_bloc"):
        bayes.build_model(W, Y, presence, cfg=cfg)
