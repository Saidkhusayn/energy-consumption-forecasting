from pathlib import Path

import pandas as pd

from energy_analysis.io import (
    load_account_balances,
    load_daily_weather,
    load_meter_readings,
    normalize_columns,
)


def test_normalize_columns_strips_headers_and_coalesces_duplicates() -> None:
    frame = pd.DataFrame(
        [[1, None, "2024-01-01"], [None, 2, "2024-01-02"]],
        columns=[" consumer_id ", "consumer_id", " reading_date"],
    )

    result = normalize_columns(frame)

    assert list(result.columns) == ["consumer_id", "reading_date"]
    assert result["consumer_id"].tolist() == [1, 2]


def test_load_meter_readings_handles_padded_source_headers(tmp_path: Path) -> None:
    path = tmp_path / "meter_readings_example.csv"
    path.write_text(
        "consumer_id         , reading_date, reading\n"
        "-10, 2024-01-01  ,  1517000\n",
        encoding="utf-8",
    )

    result = load_meter_readings(tmp_path)

    assert list(result.columns) == ["consumer_id", "reading_date", "reading", "source_file"]
    assert result.loc[0, "consumer_id"] == -10
    assert result.loc[0, "reading"] == 1_517_000
    assert result.loc[0, "reading_date"] == pd.Timestamp("2024-01-01")


def test_load_balances_normalizes_legacy_period_typo(tmp_path: Path) -> None:
    path = tmp_path / "account_balances_example.csv"
    path.write_text(
        "consumer_id,pLoadingeriod,balance_in,balance_out\n"
        "42,2024-02-01,-190000,-190000\n",
        encoding="utf-8",
    )

    result = load_account_balances(tmp_path)

    assert "period" in result.columns
    assert "ploadingeriod" not in result.columns
    assert result.loc[0, "period"] == pd.Timestamp("2024-02-01")


def test_load_weather_removes_utf8_bom_from_date_header(tmp_path: Path) -> None:
    path = tmp_path / "weather_daily_example.csv"
    path.write_text(
        "\ufeffdate,tavg,tmin,tmax,prcp,wspd,pres\n"
        "2024-01-01,5,1,9,0,7.3,1019.1\n",
        encoding="utf-8",
    )

    result = load_daily_weather(tmp_path)

    assert "date" in result.columns
    assert result.loc[0, "date"] == pd.Timestamp("2024-01-01")
    assert result.loc[0, "tavg"] == 5
