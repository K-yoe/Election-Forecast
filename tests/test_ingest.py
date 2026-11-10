import pandas as pd
import pytest

from melaka import ingest


@pytest.fixture(scope="module")
def ballots():
    return ingest.load_ballots()


@pytest.fixture(scope="module")
def stats():
    return ingest.load_stats()


def test_seat_code_takes_first_token():
    seats = pd.Series(["N.01 Kuala Linggi", "N.28 Kesidang", "N.10 Sungai Udang Lama"])
    assert ingest.seat_code(seats).tolist() == ["N.01", "N.28", "N.10"]


def test_seat_name_keeps_the_rest():
    seats = pd.Series(["N.01 Kuala Linggi", "N.10 Sungai Udang Lama"])
    assert ingest.seat_name(seats).tolist() == ["Kuala Linggi", "Sungai Udang Lama"]


def test_only_melaka_and_target_elections(ballots, stats):
    for df in (ballots, stats):
        assert set(df.state) == {"Melaka"}
        assert set(df.election) == set(ingest.ELECTIONS)


@pytest.mark.parametrize("election", ["SE-14", "SE-15", "SE-16"])
def test_28_seats_per_election(ballots, stats, election):
    assert ballots.loc[ballots.election == election, "dun_code"].nunique() == 28
    assert stats.loc[stats.election == election, "dun_code"].nunique() == 28


def test_se15_winners(ballots):
    winners = ballots[(ballots.election == "SE-15") & (ballots.result == "won")]
    assert len(winners) == 28
    assert winners.coalition.value_counts().to_dict() == {"BN": 21, "PH": 5, "PN": 2}


def test_se16_is_79_pending_rows(ballots):
    se16 = ballots[ballots.election == "SE-16"]
    assert len(se16) == 79
    assert (se16.result == "pending").all()
    assert (se16.votes == 0).all()


def test_se16_voters_total_positive(stats):
    se16 = stats[stats.election == "SE-16"]
    assert len(se16) == 28
    assert (se16.voters_total > 0).all()


@pytest.mark.parametrize("election", ["SE-14", "SE-15"])
def test_candidate_votes_add_up_to_valid_votes(ballots, stats, election):
    votes = ballots[ballots.election == election].groupby("dun_code").votes.sum()
    valid = stats[stats.election == election].set_index("dun_code").votes_valid
    pd.testing.assert_series_equal(
        votes.sort_index(), valid.sort_index(), check_names=False, check_index_type=False
    )


def test_counts_are_integers(ballots, stats):
    assert pd.api.types.is_integer_dtype(ballots.votes)
    assert pd.api.types.is_integer_dtype(stats.voters_total)
    assert pd.api.types.is_integer_dtype(stats.votes_valid)


def test_win_results_include_uncontested():
    assert set(ingest.WIN_RESULTS) == {"won", "won_uncontested"}


def test_meco_clone_is_at_the_pinned_commit():
    pinned = (ingest.ROOT / "data" / "raw" / "meco_commit.txt").read_text().strip()
    assert ingest.check_meco_pin() == pinned


def test_meco_pin_mismatch_raises(tmp_path):
    wrong = tmp_path / "meco_commit.txt"
    wrong.write_text("0" * 40 + "\n")
    with pytest.raises(ValueError, match="meco_commit"):
        ingest.check_meco_pin(pin_file=wrong)
