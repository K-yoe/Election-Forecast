import numpy as np
import pandas as pd
import pytest

from melaka import demographics, ingest

CODES = ["N.01", "N.02"]


def _rows(**overrides):
    rows = [
        dict(dun_code="N.01", dun_name="A", pct_malay=60.0, pct_chinese=30.0, pct_indian=8.0,
             pct_other=2.0, source="test", is_roll=False, as_of=2020, notes=""),
        dict(dun_code="N.02", dun_name="B", pct_malay=20.0, pct_chinese=70.0, pct_indian=9.5,
             pct_other=0.5, source="test", is_roll=True, as_of=2024, notes=""),
    ]
    for key, value in overrides.items():
        rows[0][key] = value
    return pd.DataFrame(rows)


def _csv(tmp_path, df):
    path = tmp_path / "demographics.csv"
    df.to_csv(path, index=False)
    return path


# ---------- W: seats x groups ----------

def test_other_is_left_out_and_columns_follow_group_order():
    W = demographics.electorate_shares(_rows())
    assert list(W.columns) == ["MALAY", "CHINESE", "INDIAN"]
    # N.01 is 60 / 30 / 8 with 2 "other": the three groups are rescaled over 98.
    np.testing.assert_allclose(W.loc["N.01"].to_numpy(), np.array([60.0, 30.0, 8.0]) / 98.0,
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(W.loc["N.02"].to_numpy(), np.array([20.0, 70.0, 9.5]) / 99.5,
                               rtol=0, atol=1e-12)


def test_rows_sum_to_1_even_when_source_percentages_are_rounded():
    W = demographics.electorate_shares(_rows(pct_malay=60.1))  # row sums to 100.1
    np.testing.assert_allclose(W.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(W.loc["N.01"].to_numpy(), np.array([60.1, 30.0, 8.0]) / 98.1,
                               rtol=0, atol=1e-12)


def test_every_percentage_column_must_be_mapped_or_explicitly_dropped():
    cfg = {"order": ["MALAY", "CHINESE", "INDIAN"],
           "from_columns": {"pct_malay": "MALAY", "pct_chinese": "CHINESE"},  # pct_indian forgotten
           "dropped_columns": ["pct_other"]}
    with pytest.raises(ValueError, match="pct_indian"):
        demographics.electorate_shares(_rows(), groups_cfg=cfg)


def test_seats_come_out_in_code_order():
    W = demographics.electorate_shares(_rows().iloc[::-1])
    assert list(W.index) == ["N.01", "N.02"]


# ---------- loading and validation ----------

def test_load_returns_the_rows_with_boolean_is_roll(tmp_path):
    demo = demographics.load_demographics(_csv(tmp_path, _rows()), expected_codes=CODES)
    assert list(demo.dun_code) == CODES
    assert demo.is_roll.tolist() == [False, True]


def test_row_far_from_100_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="N.01"):
        demographics.load_demographics(_csv(tmp_path, _rows(pct_malay=57.0)), expected_codes=CODES)


def test_row_within_rounding_tolerance_is_accepted(tmp_path):
    demographics.load_demographics(_csv(tmp_path, _rows(pct_malay=61.4)), expected_codes=CODES)


def test_missing_seat_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="N.03"):
        demographics.load_demographics(_csv(tmp_path, _rows()), expected_codes=CODES + ["N.03"])


def test_unexpected_seat_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="N.02"):
        demographics.load_demographics(_csv(tmp_path, _rows()), expected_codes=["N.01"])


def test_duplicate_seat_is_rejected(tmp_path):
    df = pd.concat([_rows(), _rows().iloc[[0]]])
    with pytest.raises(ValueError, match="N.01"):
        demographics.load_demographics(_csv(tmp_path, df), expected_codes=CODES)


def test_missing_column_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="pct_indian"):
        demographics.load_demographics(_csv(tmp_path, _rows().drop(columns="pct_indian")),
                                       expected_codes=CODES)


@pytest.mark.parametrize("bad", [-1.0, np.nan])
def test_negative_or_missing_percentage_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="N.01"):
        demographics.load_demographics(_csv(tmp_path, _rows(pct_indian=bad)), expected_codes=CODES)


# ---------- statewide check ----------

def test_statewide_shares_are_weighted_by_electorate():
    W = pd.DataFrame([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], index=CODES,
                     columns=["MALAY", "CHINESE", "INDIAN"])
    weights = pd.Series([3, 1], index=CODES)
    assert demographics.statewide_shares(W, weights).to_dict() == {
        "MALAY": 0.75, "CHINESE": 0.25, "INDIAN": 0.0,
    }


def test_statewide_check_rejects_shares_far_from_the_state_figures():
    W = pd.DataFrame([[0.5, 0.4, 0.1]] * 2, index=CODES, columns=["MALAY", "CHINESE", "INDIAN"])
    with pytest.raises(ValueError, match="MALAY"):
        demographics.check_statewide(W, pd.Series([1, 1], index=CODES))


def test_statewide_check_needs_a_weight_for_every_seat():
    W = pd.DataFrame([[0.74, 0.21, 0.05]] * 2, index=CODES, columns=["MALAY", "CHINESE", "INDIAN"])
    with pytest.raises(ValueError, match="N.02"):
        demographics.check_statewide(W, pd.Series([1], index=["N.01"]))


# ---------- drafting the CSV from the DOSM census table ----------

def test_draft_from_census_keeps_one_state_and_splits_the_seat_label():
    census = pd.DataFrame(
        {
            "state": ["Melaka", "Johor", "Melaka"],
            "dun": ["N.02 Tanjung Bidara", "N.01 Buloh Kasap", "N.01 Kuala Linggi"],
            "year": [2020, 2020, 2020],
            "ethnicity_proportion_bumi": [91.2, 50.0, 92.6],
            "ethnicity_proportion_chinese": [6.4, 40.0, 6.3],
            "ethnicity_proportion_indian": [2.0, 9.0, 0.9],
            "ethnicity_proportion_other": [0.4, 1.0, 0.3],
        }
    )
    draft = demographics.draft_from_census(census, source="census test")
    assert list(draft.columns) == demographics.COLUMNS
    assert draft.dun_code.tolist() == ["N.01", "N.02"]
    assert draft.dun_name.tolist() == ["Kuala Linggi", "Tanjung Bidara"]
    first = draft.iloc[0]
    assert (first.pct_malay, first.pct_chinese, first.pct_indian, first.pct_other) == (92.6, 6.3, 0.9, 0.3)
    assert draft.is_roll.tolist() == [False, False]
    assert draft.as_of.tolist() == [2020, 2020]
    assert draft.source.tolist() == ["census test", "census test"]


# ---------- the real file ----------

@pytest.fixture(scope="module")
def stats16():
    s = ingest.load_stats()
    return s[s.election == "SE-16"].set_index("dun_code")


@pytest.fixture(scope="module")
def demo():
    return demographics.load_demographics()


def test_real_file_covers_the_28_seats(demo, stats16):
    assert len(demo) == 28
    assert sorted(demo.dun_code) == sorted(stats16.index)


def test_real_file_seat_names_match_meco(demo, stats16):
    names = demo.set_index("dun_code").dun_name
    assert names.to_dict() == stats16.dun_name.to_dict()


def test_real_W_is_28_by_3_with_rows_summing_to_1(demo):
    W = demographics.electorate_shares(demo)
    assert W.shape == (28, 3)
    np.testing.assert_allclose(W.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-9)
    assert (W >= 0).all().all()


def test_real_statewide_shares_are_close_to_the_state_figures(demo, stats16):
    W = demographics.electorate_shares(demo)
    demographics.check_statewide(W, stats16.voters_total)  # raises if off by more than 5 points


def test_real_file_keeps_the_hand_entered_roll_figures(demo):
    # Re-running the census draft with --force would silently wipe these.
    roll = demo[demo.is_roll].set_index("dun_code")
    assert {"N.14", "N.15", "N.16"} <= set(roll.index)
    assert roll.loc[["N.14", "N.15", "N.16"], "pct_malay"].tolist() == [69.0, 65.0, 42.4]
    assert roll.loc["N.16", "pct_chinese"] == 47.6
    assert (roll.loc[["N.14", "N.15", "N.16"], "notes"].str.len() > 0).all()


# ---------- review follow-ups: silent data-integrity failures ----------

def test_electorate_shares_rejects_a_group_with_no_mapped_column():
    demo = demographics.load_demographics()
    cfg = {"order": ["MALAY", "CHINESE", "INDIAN"],
           "from_columns": {"pct_malay": "MALAY", "pct_chinese": "CHINESE"},
           "dropped_columns": ["pct_other", "pct_indian"]}
    with pytest.raises(ValueError, match="INDIAN"):
        demographics.electorate_shares(demo, cfg)


def test_electorate_shares_rejects_a_seat_with_no_positive_group_total():
    demo = demographics.load_demographics().copy()
    seat = demo.loc[demo.index[0], "dun_code"]
    demo.loc[demo.index[0], ["pct_malay", "pct_chinese", "pct_indian"]] = 0.0
    demo.loc[demo.index[0], "pct_other"] = 100.0
    with pytest.raises(ValueError, match=seat):
        demographics.electorate_shares(demo)


def test_is_roll_rejects_an_unreadable_flag(tmp_path):
    demo = demographics.load_demographics()
    demo["is_roll"] = demo["is_roll"].astype(object)
    demo.loc[demo.index[0], "is_roll"] = "maybe"
    path = tmp_path / "demographics.csv"
    demo.to_csv(path, index=False)
    with pytest.raises(ValueError, match="is_roll"):
        demographics.load_demographics(path)


def test_is_roll_reads_exactly_the_three_roll_seats():
    demo = demographics.load_demographics()
    assert set(demo.loc[demo.is_roll, "dun_code"]) == {"N.14", "N.15", "N.16"}
    assert int(demo.is_roll.sum()) == 3


def test_load_demographics_names_the_seat_for_a_hand_typed_percentage(tmp_path):
    demo = demographics.load_demographics()
    demo["pct_malay"] = demo["pct_malay"].astype(object)
    demo.loc[demo.index[0], "pct_malay"] = "69%"
    path = tmp_path / "demographics.csv"
    demo.to_csv(path, index=False)
    with pytest.raises(ValueError, match=demo.loc[demo.index[0], "dun_code"]):
        demographics.load_demographics(path)
