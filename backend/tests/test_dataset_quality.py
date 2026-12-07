import pandas as pd

from backend.app.data.quality import build_dataset_quality_report


def sample_frame() -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=30, freq="5min", tz="UTC")
    close = [100.0 + index * 0.01 for index in range(30)]
    return pd.DataFrame({
        "timestamp": timestamps,
        "asset_id": "BTCUSDT",
        "open": close,
        "high": [value + 0.1 for value in close],
        "low": [value - 0.1 for value in close],
        "close": close,
        "volume": 10.0,
    })


def test_quality_report_counts_valid_rows_without_mutating_input():
    frame = sample_frame()
    original = frame.copy(deep=True)

    report = build_dataset_quality_report(frame, "5min")

    assert report["valid_rows"] == 30
    assert report["invalid_rows"] == 0
    assert report["validity_percentage"] == 100.0
    pd.testing.assert_frame_equal(frame, original)


def test_quality_report_flags_duplicates_and_ohlc_errors():
    frame = sample_frame()
    duplicate = frame.iloc[[0]].copy()
    broken = frame.iloc[[1]].copy()
    broken.loc[:, "timestamp"] = frame["timestamp"].max() + pd.Timedelta(minutes=5)
    broken.loc[:, "high"] = 1.0
    frame = pd.concat([frame, duplicate, broken], ignore_index=True)

    report = build_dataset_quality_report(frame, "5min")

    assert report["duplicate_rows"] == 2
    assert report["ohlc_invalid_rows"] >= 1
    assert report["status"] == "failed"


def test_quality_report_does_not_claim_gaps_for_unknown_frequency():
    report = build_dataset_quality_report(sample_frame(), "intraday")

    assert report["time_coverage"]["status"] == "not_assessed"
    assert "not modeled" in report["time_coverage"]["note"]


def test_quality_report_flags_price_jumps_without_removing_rows():
    frame = sample_frame()
    frame.loc[25:, "close"] = frame.loc[25:, "close"] * 1.8
    before = len(frame)

    report = build_dataset_quality_report(frame, "5min")

    assert len(frame) == before
    assert "suspicious_price_movements" in report
    assert "Genuine market jumps must be retained." in report["suspicious_price_movements"]["note"]
