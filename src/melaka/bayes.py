"""PyMC group-support model, rung 4 (T8).

What it estimates: for each voter group g in demographics.GROUPS the share
supporting each bloc k in remap.BLOCS. Call that matrix S (groups x blocs); each
row sums to 1. A seat's expected bloc shares are mu_i = sum_g W_ig * S[g, :], and
the observed 2021 (or 2018) shares are modelled as Y_i ~ Dirichlet(kappa * mu_i).

Priors, the absent-bloc rule and the diagnostics thresholds come from
config/priors.yaml; nothing here hard-codes an assumption.

Absent blocs (config/priors.yaml `likelihood.absent_bloc`): the likelihood is
fitted only over the blocs that stood in each seat, with Y and mu both restricted
and renormalised over them. Seats are grouped by presence pattern, one Dirichlet
per pattern. A bloc that did not stand is a nomination fact, not a near-zero share,
so it must not enter the likelihood as evidence that a group gives it no support.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from melaka.config import load_yaml
from melaka.demographics import GROUPS
from melaka.remap import BLOCS

ROW_SUM_TOL = 1e-6


@dataclass(frozen=True)
class Pattern:
    """One presence pattern: the seats that share the same set of standing blocs."""

    blocs: tuple[str, ...]
    seats: tuple[str, ...]
    y: np.ndarray        # (n_seats_in_pattern, n_standing_blocs), rows sum to 1
    w: np.ndarray        # (n_seats_in_pattern, n_groups), rows sum to 1


def _priors(cfg: dict | None) -> dict:
    return cfg if cfg is not None else load_yaml("priors.yaml")


def prior_alpha(alpha_cfg: dict | None = None) -> np.ndarray:
    """Dirichlet concentrations on S: (n_groups, n_blocs), config order."""
    cfg = alpha_cfg if alpha_cfg is not None else _priors(None)["alpha"]
    groups, blocs = list(GROUPS), list(BLOCS)
    missing = [g for g in groups if g not in cfg]
    unknown = [g for g in cfg if g not in groups]
    if missing or unknown:
        raise ValueError(f"priors alpha must name exactly the groups {groups}: "
                         f"missing {missing}, unknown {unknown}")
    alpha = np.array([cfg[g] for g in groups], dtype=float)
    if alpha.shape != (len(groups), len(blocs)):
        raise ValueError(f"each group's alpha must have {len(blocs)} values {blocs}, "
                         f"got shape {alpha.shape}")
    if not (alpha > 0).all():
        raise ValueError("every Dirichlet concentration must be positive")
    return alpha


def kappa_prior(cfg: dict | None = None) -> tuple[float, float]:
    """(alpha, beta) of the Gamma prior on the Dirichlet concentration kappa."""
    c = _priors(cfg)["kappa_prior"]
    if c.get("dist") != "gamma":
        raise ValueError(f"unsupported kappa prior distribution {c.get('dist')!r}; only 'gamma'")
    return float(c["alpha"]), float(c["beta"])


def _checked_frame(frame: pd.DataFrame, columns: list[str], name: str) -> pd.DataFrame:
    if list(frame.columns) != columns:
        raise ValueError(f"{name} columns must be {columns} in that order, got {list(frame.columns)}")
    if frame.isna().any().any():
        bad = frame.index[frame.isna().any(axis=1)].tolist()
        raise ValueError(f"{name} has missing values in seats {bad}")
    return frame


def likelihood_patterns(W: pd.DataFrame, Y: pd.DataFrame, presence: pd.DataFrame,
                        cfg: dict | None = None) -> list[Pattern]:
    """Split the seats into groups that share the same standing blocs.

    Y is the zero-adjusted observed share matrix (no exact zeros, so that a bloc
    that stood but polled almost nothing still has a finite Dirichlet density).
    Y and presence are realigned to W's index first, because W is sorted by
    dun_code and the callers' frames need not be.
    """
    _checked_frame(W, list(GROUPS), "W")
    _checked_frame(Y, list(BLOCS), "Y")
    _checked_frame(presence, list(BLOCS), "presence")
    if set(Y.index) != set(W.index):
        raise ValueError("Y and W cover different seats: "
                         f"{sorted(set(Y.index) ^ set(W.index))}")
    if set(presence.index) != set(W.index):
        raise ValueError("presence and W cover different seats: "
                         f"{sorted(set(presence.index) ^ set(W.index))}")
    Y = Y.reindex(W.index)
    presence = presence.reindex(W.index).astype(bool)

    off = (Y.sum(axis=1) - 1).abs() > ROW_SUM_TOL
    if off.any():
        raise ValueError(f"observed shares do not sum to 1 in seats {Y.index[off].tolist()}; "
                         f"pass the zero-adjusted shares, not raw votes")

    require_positive = bool(_priors(cfg)["likelihood"]["require_positive_observations"])
    buckets: dict[tuple[str, ...], list[str]] = {}
    for seat in W.index:
        standing = tuple(b for b in BLOCS if bool(presence.at[seat, b]))
        if not standing:
            raise ValueError(f"seat {seat} has no standing bloc; check the presence matrix")
        buckets.setdefault(standing, []).append(seat)

    patterns = []
    for standing in sorted(buckets):
        seats = tuple(sorted(buckets[standing]))
        y = Y.loc[list(seats), list(standing)].to_numpy(dtype=float)
        if require_positive and (y <= 0).any():
            bad = [seat for seat, off in zip(seats, (y <= 0).any(axis=1)) if off]
            raise ValueError(f"zero or negative observed share over the standing blocs "
                             f"{list(standing)} in seats {list(bad)}; the Dirichlet needs "
                             f"positive observations")
        y = y / y.sum(axis=1, keepdims=True)
        patterns.append(Pattern(blocs=standing, seats=seats, y=y,
                                w=W.loc[list(seats)].to_numpy(dtype=float)))
    return patterns


def expected_seat_shares(W, S) -> np.ndarray:
    """mu_i = sum_g W_ig * S[g, :]: (n_seats, n_blocs)."""
    W = np.asarray(W, dtype=float)
    S = np.asarray(S, dtype=float)
    if W.ndim != 2 or S.ndim != 2:
        raise ValueError(f"W and S must be 2-D, got {W.shape} and {S.shape}")
    if W.shape[1] != S.shape[0]:
        raise ValueError(f"W has {W.shape[1]} groups but S has {S.shape[0]} rows")
    return W @ S


def build_model(W: pd.DataFrame, Y: pd.DataFrame, presence: pd.DataFrame, *,
                alpha: np.ndarray | None = None, kappa: tuple[float, float] | None = None,
                cfg: dict | None = None):
    """The T8 PyMC model. Returns the model; sample it with `fit_group_support`."""
    import pymc as pm

    rule = _priors(cfg)["likelihood"]["absent_bloc"]
    if rule != "standing_only":
        raise ValueError(f"unsupported likelihood.absent_bloc {rule!r}: this code implements "
                         f"'standing_only' only. Change the code, not just the config.")
    a = prior_alpha() if alpha is None else np.asarray(alpha, dtype=float)
    if a.shape != (len(GROUPS), len(BLOCS)):
        raise ValueError(f"alpha must be {len(GROUPS)} x {len(BLOCS)}, got {a.shape}")
    kappa_a, kappa_b = kappa_prior(cfg) if kappa is None else kappa
    patterns = likelihood_patterns(W, Y, presence, cfg=cfg)

    coords = {"group": list(GROUPS), "bloc": list(BLOCS), "seat": list(W.index)}
    for pattern in patterns:
        tag = "_".join(pattern.blocs)
        coords[f"seat_{tag}"] = list(pattern.seats)
        coords[f"bloc_{tag}"] = list(pattern.blocs)

    with pm.Model(coords=coords) as model:
        S = pm.Dirichlet("S", a=a, shape=(len(GROUPS), len(BLOCS)))
        pm.Deterministic("mu", pm.math.dot(W.to_numpy(dtype=float), S), dims=("seat", "bloc"))
        kappa_v = pm.Gamma("kappa", alpha=kappa_a, beta=kappa_b)
        for pattern in patterns:
            tag = "_".join(pattern.blocs)
            mu_p = pm.math.dot(W.loc[list(pattern.seats)].to_numpy(dtype=float), S)
            columns = np.array([BLOCS.index(b) for b in pattern.blocs])
            mu_p = mu_p[:, columns]
            mu_p = mu_p / mu_p.sum(axis=-1, keepdims=True)
            pm.Dirichlet(f"Y_{tag}", a=kappa_v * mu_p, observed=pattern.y,
                         dims=(f"seat_{tag}", f"bloc_{tag}"))
    return model


def sampling_kwargs(cfg: dict | None = None) -> dict:
    """The config/priors.yaml `sampling` block, reduced to what pm.sample accepts.

    The config block also carries `seed` and a `reason`, which are not sampler
    arguments; passing them straight through would fail at sample time.
    """
    sampling = _priors(cfg)["sampling"]
    allowed = ("draws", "tune", "chains", "cores")
    kwargs = {key: int(sampling[key]) for key in allowed if key in sampling}
    kwargs["target_accept"] = float(sampling["target_accept"])
    return kwargs


def fit_group_support(W: pd.DataFrame, Y: pd.DataFrame, presence: pd.DataFrame, *,
                      cfg: dict | None = None, **sample_kwargs):
    """Build and sample the model. Returns (model, idata) with the log likelihood."""
    import pymc as pm

    kwargs = sampling_kwargs(cfg)
    kwargs.update(sample_kwargs)
    seed = int(_priors(cfg)["sampling"]["seed"])
    model = build_model(W, Y, presence, cfg=cfg)
    with model:
        idata = pm.sample(target_accept=kwargs.pop("target_accept"), random_seed=seed,
                          idata_kwargs={"log_likelihood": True}, **kwargs)
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=seed)
    return model, idata


def posterior_mean_support(idata) -> pd.DataFrame:
    """Posterior mean of S as a groups x blocs DataFrame."""
    S = idata.posterior["S"]
    dims = [d for d in ("chain", "draw") if d in S.dims]
    mean = S.mean(dim=dims)
    groups = list(mean["group"].values) if "group" in mean.dims else list(GROUPS)
    blocs = list(mean["bloc"].values) if "bloc" in mean.dims else list(BLOCS)
    frame = pd.DataFrame(mean.values, index=groups, columns=blocs)
    return frame.loc[list(GROUPS), list(BLOCS)]


def prior_statewide_draws(W: pd.DataFrame, weights: pd.Series, draws: int = 2000,
                          seed: int = 2026, cfg: dict | None = None) -> np.ndarray:
    """Prior predictive statewide bloc shares, one row per draw.

    Draws S from the priors and averages each group's support by that group's share
    of the electorate, weighted by valid votes. This is the T8 prior predictive
    check: it must cover the real result without being absurdly wide.
    """
    alpha = prior_alpha(_priors(cfg)["alpha"])
    w = weights.reindex(W.index)
    if w.isna().any():
        raise ValueError(f"no electorate weight for seats {w.index[w.isna()].tolist()}")
    w_bar = (W.to_numpy(dtype=float) * w.to_numpy(dtype=float)[:, None]).sum(axis=0) / w.sum()
    rng = np.random.default_rng(seed)
    S = np.stack([rng.dirichlet(alpha[g], size=draws) for g in range(len(GROUPS))], axis=1)
    return np.einsum("dgk,g->dk", S, w_bar)


def seat_residual_sigma(Y: pd.DataFrame, mu: pd.DataFrame, presence: pd.DataFrame,
                        cfg: dict | None = None) -> float:
    """sd(Y - E[mu]) over the standing cells, floored at the configured sigma.

    The simulator (T11) adds this much seat-level noise. Residuals are taken in the
    same renormalised standing-bloc space as the likelihood, so a seat's residual is
    not inflated by blocs it did not contest.
    """
    _checked_frame(Y, list(BLOCS), "Y")
    _checked_frame(mu, list(BLOCS), "mu")
    _checked_frame(presence, list(BLOCS), "presence")
    Y, mu = Y.reindex(mu.index), mu.reindex(mu.index)
    presence = presence.reindex(mu.index).astype(bool)
    residuals = []
    for seat in mu.index:
        standing = presence.loc[seat].to_numpy(dtype=bool)
        if not standing.any():
            raise ValueError(f"seat {seat} has no standing bloc; check the presence matrix")
        y = Y.loc[seat].to_numpy(dtype=float)[standing]
        m = mu.loc[seat].to_numpy(dtype=float)[standing]
        residuals.append((y / y.sum()) - (m / m.sum()))
    values = np.concatenate(residuals)
    sigma = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    floor = float(_priors(cfg)["diagnostics"]["sigma_floor"])
    return max(sigma, floor)
