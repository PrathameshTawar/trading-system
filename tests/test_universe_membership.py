import pandas as pd

from signalforge.universe import (
    POINT_IN_TIME_TAG,
    SURVIVORSHIP_BIASED_TAG,
    MembershipRecord,
    PointInTimeMembership,
    validate_membership_table,
)


def test_membership_from_records_and_csv(tmp_path):
    records = [
        MembershipRecord(symbol="RELIANCE", effective_date=pd.Timestamp("2020-01-01")),
        MembershipRecord(
            symbol="YESBANK",
            effective_date=pd.Timestamp("2018-01-01"),
            exit_date=pd.Timestamp("2020-03-18"),
        ),
    ]
    mem = PointInTimeMembership.from_records(records)
    assert mem.is_member("YESBANK", "2020-03-18") is True
    assert mem.is_member("YESBANK", "2020-03-19") is False
    assert mem.is_member("RELIANCE", "2020-03-19") is True

    csv_path = tmp_path / "membership.csv"
    mem.dataframe.to_csv(csv_path, index=False)
    mem_reloaded = PointInTimeMembership.from_csv(str(csv_path))
    assert mem_reloaded.get_members("2020-03-01") == ["RELIANCE", "YESBANK"]
    assert mem_reloaded.get_members("2020-04-01") == ["RELIANCE"]


def test_validate_membership_table_checks():
    empty_rep = validate_membership_table(pd.DataFrame())
    assert empty_rep.is_valid is False
    assert empty_rep.readiness_level == "C"
    assert empty_rep.readiness_tag == SURVIVORSHIP_BIASED_TAG

    bad_dates = pd.DataFrame({
        "symbol": ["ABC"],
        "effective_date": ["2024-05-01"],
        "exit_date": ["2024-01-01"],
    })
    bad_rep = validate_membership_table(bad_dates)
    assert bad_rep.is_valid is False
    assert any("exit_date < effective_date" in e for e in bad_rep.errors)

    overlap = pd.DataFrame({
        "symbol": ["ABC", "ABC"],
        "effective_date": ["2022-01-01", "2023-01-01"],
        "exit_date": ["2023-06-01", "2024-01-01"],
    })
    ov_rep = validate_membership_table(overlap)
    assert ov_rep.is_valid is False
    assert any("Overlapping" in e for e in ov_rep.errors)

    valid_df = pd.DataFrame({
        "symbol": ["ABC"],
        "effective_date": ["2022-01-01"],
        "available_date": ["2022-01-05"],
        "exit_date": [pd.NaT],
    })
    ok_rep = validate_membership_table(valid_df)
    assert ok_rep.is_valid is True
    assert ok_rep.readiness_level == "A"
    assert ok_rep.readiness_tag == POINT_IN_TIME_TAG
    assert len(ok_rep.warnings) == 1
