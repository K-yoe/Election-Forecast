import pandas as pd
import pytest

from melaka import ingest, lineup


# ---------- unit tests on small synthetic frames ----------

def test_camp_rules():
    df = pd.DataFrame(
        {
            "coalition": ["BN", "PN", "PN", "PH", "ALONE", "ALONE", "ALONE", "ALONE"],
            "party": ["UMNO", "PAS", "WAWASAN", "DAP", "BERSATU", "BERSAMA", "PUTRA", "BEBAS"],
        }
    )
    assert lineup.assign_camp(df).tolist() == [
        "MUAFAKAT", "MUAFAKAT", "MUAFAKAT", "PH", "BERSATU", "BERSAMA", "OTHER", "OTHER",
    ]


def test_first_matching_rule_wins():
    # A Bersatu candidate inside PN would belong to the pact, not the BERSATU camp.
    df = pd.DataFrame({"coalition": ["PN"], "party": ["BERSATU"]})
    assert lineup.assign_camp(df).tolist() == ["MUAFAKAT"]


def test_camp_order_comes_from_config():
    assert lineup.CAMPS == ("MUAFAKAT", "PH", "BERSATU", "BERSAMA", "OTHER")


def _ballots(rows):
    cols = ["election", "dun_code", "dun_name", "candidate_uid", "coalition", "party", "result"]
    return pd.DataFrame(rows, columns=cols)


def test_incumbent_must_have_won_the_same_seat():
    b = _ballots(
        [
            ("SE-15", "N.01", "A", "u1", "BN", "UMNO", "won"),
            ("SE-15", "N.02", "B", "u2", "PH", "DAP", "won"),
            ("SE-15", "N.02", "B", "u3", "PN", "PAS", "lost"),
            ("SE-16", "N.01", "A", "u1", "BN", "UMNO", "pending"),  # won here in 2021
            ("SE-16", "N.01", "A", "u2", "PH", "DAP", "pending"),  # won a different seat
            ("SE-16", "N.02", "B", "u3", "PN", "PAS", "pending"),  # lost here in 2021
        ]
    )
    lu = lineup.build_lineup(b)
    assert lu.set_index("candidate_uid").is_incumbent.to_dict() == {
        "u1": True, "u2": False, "u3": False,
    }


def test_clash_flag_marks_seats_with_ph_and_bersatu():
    b = _ballots(
        [
            ("SE-16", "N.01", "A", "a", "PH", "PKR", "pending"),
            ("SE-16", "N.01", "A", "b", "ALONE", "BERSATU", "pending"),
            ("SE-16", "N.02", "B", "c", "PH", "PKR", "pending"),
            ("SE-16", "N.02", "B", "d", "BN", "UMNO", "pending"),
        ]
    )
    lu = lineup.build_lineup(b)
    assert lu.groupby("dun_code").clash_flag.first().to_dict() == {"N.01": True, "N.02": False}


def test_presence_matrix_shape_and_values():
    lu = pd.DataFrame({"dun_code": ["N.02", "N.01", "N.01"], "camp": ["PH", "MUAFAKAT", "OTHER"]})
    pm = lineup.presence_matrix(lu)
    assert list(pm.columns) == list(lineup.CAMPS)
    assert list(pm.index) == ["N.01", "N.02"]
    assert pm.dtypes.eq(bool).all()
    assert pm.loc["N.01"].tolist() == [True, False, False, False, True]
    assert pm.loc["N.02"].tolist() == [False, True, False, False, False]


# ---------- checks on the real MECo 2026 line-up ----------

@pytest.fixture(scope="module")
def lu():
    return lineup.build_lineup(ingest.load_ballots())


def test_79_candidates_in_28_seats(lu):
    assert len(lu) == 79
    assert lu.dun_code.nunique() == 28


def test_camp_counts(lu):
    assert lu.camp.value_counts().to_dict() == {
        "MUAFAKAT": 28, "PH": 24, "BERSAMA": 16, "BERSATU": 7, "OTHER": 4,
    }


def test_muafakat_stands_everywhere(lu):
    assert lineup.presence_matrix(lu).MUAFAKAT.all()


def test_no_seat_has_two_candidates_from_one_camp(lu):
    assert lineup.camp_duplicates(lu).empty


def test_seats_without_ph(lu):
    pm = lineup.presence_matrix(lu)
    no_ph = pm.index[~pm.PH].tolist()
    assert no_ph == ["N.04", "N.11", "N.12", "N.24"]
    assert pm.loc[no_ph, "BERSATU"].all()


def test_ph_bersatu_clash_seats(lu):
    clash = sorted(lu.loc[lu.clash_flag, "dun_code"].unique())
    assert clash == ["N.14", "N.15", "N.16"]
    assert "N.07" not in clash  # Gadek: reported as a clash in the press, not in MECo


def test_presence_matrix_matches_camp_counts(lu):
    pm = lineup.presence_matrix(lu)
    assert pm.shape == (28, 5)
    assert pm.sum().to_dict() == lu.camp.value_counts().reindex(lineup.CAMPS).to_dict()


# ---------- config mistakes must fail loudly ----------

def _camps_cfg(**overrides):
    import copy
    from melaka.config import bloc_map
    cfg = copy.deepcopy(bloc_map()["camps"])
    cfg.update(overrides)
    return cfg


_ONE_ROW = pd.DataFrame({"coalition": ["ALONE"], "party": ["BERSATU"]})


def test_unknown_rule_key_raises():
    cfg = _camps_cfg()
    cfg["rules"][2] = {"camp": "BERSATU", "coalition": ["ALONE"], "partyy": ["BERSATU"]}
    with pytest.raises(ValueError, match="partyy"):
        lineup.assign_camp(_ONE_ROW, cfg)


def test_default_camp_not_in_order_raises():
    with pytest.raises(ValueError, match="OTHERS"):
        lineup.assign_camp(_ONE_ROW, _camps_cfg(default="OTHERS"))


def test_presence_matrix_rejects_unknown_camp():
    lu = pd.DataFrame({"dun_code": ["N.01", "N.01"], "camp": ["PH", "OTHERS"]})
    with pytest.raises(ValueError, match="OTHERS"):
        lineup.presence_matrix(lu)


def test_check_lineup_requires_every_camp_to_stand_somewhere(lu):
    lineup.check_lineup(lu)  # the real line-up passes
    no_bersatu = lu.assign(camp=lu.camp.replace({"BERSATU": "OTHER"}))  # e.g. party typo BERSATUU
    with pytest.raises(ValueError, match="BERSATU"):
        lineup.check_lineup(no_bersatu)


def test_uncontested_winner_counts_as_incumbent():
    b = _ballots(
        [
            ("SE-15", "N.01", "A", "u1", "BN", "UMNO", "won_uncontested"),
            ("SE-16", "N.01", "A", "u1", "BN", "UMNO", "pending"),
        ]
    )
    assert lineup.build_lineup(b).is_incumbent.tolist() == [True]
