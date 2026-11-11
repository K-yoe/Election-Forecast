import numpy as np
import pandas as pd
import pytest

from melaka import ingest, remap
from melaka.lineup import CAMPS

TOL = 1e-9


def assert_rows_sum_to_1(x, axis=1):
    np.testing.assert_allclose(np.asarray(x).sum(axis=axis), 1.0, rtol=0, atol=TOL)


def test_sum_check_is_strict():
    assert_rows_sum_to_1(np.array([[0.5, 0.5 + 1e-10]]))
    with pytest.raises(AssertionError):
        assert_rows_sum_to_1(np.array([[0.5, 0.5 + 9e-8]]))


@pytest.fixture(scope="module")
def data():
    return ingest.load_ballots(), ingest.load_stats()


@pytest.fixture(scope="module")
def shares(data):
    b, s = data
    return {
        (e, adj): remap.bloc_shares(b, s, e, zero_adjust=adj)
        for e in ("SE-14", "SE-15")
        for adj in (False, True)
    }


# ---------- bloc assignment ----------

def test_bloc_order_comes_from_config():
    assert remap.BLOCS == ("BN", "PH", "PN", "OTHER")


def test_2021_blocs():
    df = pd.DataFrame({"coalition": ["BN", "PH", "PN", "ALONE", "ALONE"]})
    assert remap.assign_bloc(df, "SE-15").tolist() == ["BN", "PH", "PN", "OTHER", "OTHER"]


def test_2018_blocs_put_bersatu_in_ph_and_pas_in_pn():
    df = pd.DataFrame(
        {"coalition": ["BN", "PH", "GS", "ALONE"], "party": ["UMNO", "BERSATU", "PAS", "BEBAS"]}
    )
    assert remap.assign_bloc(df, "SE-14").tolist() == ["BN", "PH", "PN", "OTHER"]


def test_unknown_election_raises():
    with pytest.raises(KeyError):
        remap.assign_bloc(pd.DataFrame({"coalition": ["BN"]}), "SE-13")


# ---------- shares ----------

@pytest.mark.parametrize("election", ["SE-14", "SE-15"])
@pytest.mark.parametrize("adj", [False, True])
def test_shares_are_28_by_4_and_sum_to_1(shares, election, adj):
    sh = shares[(election, adj)]
    assert sh.shape == (28, 4)
    assert list(sh.columns) == list(remap.BLOCS)
    assert list(sh.index) == [f"N.{i:02d}" for i in range(1, 29)]
    assert_rows_sum_to_1(sh)
    assert (sh >= 0).all().all()


@pytest.mark.parametrize("election", ["SE-14", "SE-15"])
def test_zero_adjusted_shares_have_no_zeros_and_barely_move(shares, election):
    raw, adj = shares[(election, False)], shares[(election, True)]
    assert (raw == 0).any().any(), "expected some absent blocs in the raw shares"
    assert (adj > 0).all().all()
    assert (adj - raw).abs().max().max() < 1e-3


def test_zero_adjust_formula():
    votes = pd.DataFrame({"BN": [6], "PH": [3], "PN": [1], "OTHER": [0]}, index=["N.01"])
    valid = pd.Series([10], index=["N.01"])
    adj = remap.shares_from_votes(votes, valid, zero_adjust=True)
    np.testing.assert_allclose(adj.loc["N.01"].to_numpy(), np.array([6.5, 3.5, 1.5, 0.5]) / 12)


def test_2021_statewide_shares_match_published_result(data):
    b, s = data
    votes = remap.bloc_votes(b, "SE-15")
    statewide = votes.sum() / votes.to_numpy().sum()
    np.testing.assert_allclose(
        statewide[["BN", "PH", "PN"]].to_numpy(), [0.384, 0.358, 0.243], atol=0.0015
    )


@pytest.mark.parametrize(
    "election, expected", [("SE-15", {"BN": 21, "PH": 5, "PN": 2}), ("SE-14", {"PH": 15, "BN": 13})]
)
def test_largest_share_is_the_winner(shares, data, election, expected):
    b, _ = data
    sh = shares[(election, False)]
    assert sh.idxmax(axis=1).value_counts().to_dict() == expected
    won = b[(b.election == election) & (b.result == "won")].copy()
    won["bloc"] = remap.assign_bloc(won, election)
    assert (sh.idxmax(axis=1) == won.set_index("dun_code").bloc.sort_index()).all()


def test_votes_not_adding_up_to_valid_raises():
    votes = pd.DataFrame({"BN": [6], "PH": [3], "PN": [1], "OTHER": [0]}, index=["N.01"])
    with pytest.raises(ValueError, match="votes_valid"):
        remap.shares_from_votes(votes, pd.Series([11], index=["N.01"]))


# ---------- remap 2021 blocs -> 2026 camps ----------

@pytest.fixture
def toy():
    return pd.DataFrame(
        {"BN": [0.5, 0.2], "PH": [0.3, 0.6], "PN": [0.2, 0.1], "OTHER": [0.0, 0.1]},
        index=pd.Index(["N.01", "N.02"], name="dun_code"),
    )


def test_remap_lambda_1_gives_no_bersatu(shares):
    out = remap.remap_to_2026(shares[("SE-15", False)], lam=1.0)
    assert list(out.columns) == list(CAMPS)
    assert (out.BERSATU == 0).all()
    assert_rows_sum_to_1(out)


def test_remap_formula(toy):
    out = remap.remap_to_2026(toy, lam=0.7)
    np.testing.assert_allclose(out.MUAFAKAT, toy.BN + 0.7 * toy.PN)
    np.testing.assert_allclose(out.BERSATU, 0.3 * toy.PN)
    np.testing.assert_allclose(out.PH, toy.PH)
    np.testing.assert_allclose(out.OTHER, toy.OTHER)
    assert (out.BERSAMA == 0).all()
    pd.testing.assert_index_equal(out.index, toy.index)


def test_remap_lambda_0_keeps_pn_as_bersatu(toy):
    out = remap.remap_to_2026(toy, lam=0.0)
    np.testing.assert_allclose(out.MUAFAKAT, toy.BN)
    np.testing.assert_allclose(out.BERSATU, toy.PN)


@pytest.mark.parametrize("lam", [-0.1, 1.1, np.nan])
def test_remap_rejects_lambda_outside_0_1(toy, lam):
    with pytest.raises(ValueError):
        remap.remap_to_2026(toy, lam=lam)


def test_remap_broadcasts_lambda_per_draw(toy):
    lams = np.array([0.0, 0.5, 1.0])
    arr = np.broadcast_to(toy.to_numpy(), (3, 2, 4))  # draws x seats x blocs
    out = remap.remap_to_2026(arr, lam=lams[:, None])
    assert out.shape == (3, 2, 5)
    for d, lam in enumerate(lams):
        np.testing.assert_allclose(out[d], remap.remap_to_2026(toy, lam=lam).to_numpy())
    assert_rows_sum_to_1(out, axis=-1)


def test_remap_rejects_wrong_bloc_count():
    with pytest.raises(ValueError):
        remap.remap_to_2026(np.ones((2, 3)) / 3, lam=0.5)


def test_bloc_rule_mapping_to_unknown_bloc_raises():
    import copy
    from melaka.config import bloc_map
    cfg = copy.deepcopy(bloc_map()["blocs"])
    cfg["by_election"]["SE-15"]["coalition"]["BN"] = "BNN"
    with pytest.raises(ValueError, match="BNN"):
        remap.assign_bloc(pd.DataFrame({"coalition": ["BN"]}), "SE-15", blocs_cfg=cfg)


def test_zero_valid_votes_raises():
    votes = pd.DataFrame({"BN": [0], "PH": [0], "PN": [0], "OTHER": [0]}, index=["N.01"])
    with pytest.raises(ValueError, match="votes_valid"):
        remap.shares_from_votes(votes, pd.Series([0], index=["N.01"]))

# ---------- guard the lambda shape (Day 4 open item) ----------

def test_remap_rejects_one_lambda_per_seat():
    shares = pd.DataFrame([[0.5, 0.4, 0.1, 0.0]] * 3,
                          index=["N.01", "N.02", "N.03"], columns=["BN", "PH", "PN", "OTHER"])
    with pytest.raises(ValueError, match="per seat"):
        remap.remap_to_2026(shares, np.array([0.1, 0.2, 0.3]))


def test_remap_accepts_one_lambda_per_draw():
    shares = np.broadcast_to(np.array([[0.5, 0.4, 0.1, 0.0]] * 3), (2, 3, 4)).copy()
    out = remap.remap_to_2026(shares, np.array([0.3, 0.7]))
    assert out.shape == (2, 3, 5)
    np.testing.assert_allclose(out[..., 0], np.broadcast_to(0.5 + np.array([0.3, 0.7])[:, None] * 0.1, (2, 3)))
