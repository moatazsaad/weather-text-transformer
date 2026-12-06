"""Checks on the prepared dataset and the baseline scoring helpers.

The data tests guard against leakage: the split must be chronological, every
input must be exactly 24 hours, and every target must be the next day.
"""

import csv
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import baselines  # noqa: E402

SPLITS = ("train", "val", "test")


def load(split):
    with (ROOT / "data" / "processed" / f"{split}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def data():
    return {s: load(s) for s in SPLITS}


def d(text):
    return date.fromisoformat(text)


def test_split_sizes(data):
    assert [len(data[s]) for s in SPLITS] == [1311, 164, 164]


def test_split_is_chronological_with_no_overlap(data):
    assert d(data["train"][-1]["date"]) < d(data["val"][0]["date"])
    assert d(data["val"][-1]["date"]) < d(data["test"][0]["date"])
    all_dates = [r["date"] for s in SPLITS for r in data[s]]
    assert len(all_dates) == len(set(all_dates))


def test_each_split_is_in_date_order(data):
    for s in SPLITS:
        dates = [d(r["date"]) for r in data[s]]
        assert dates == sorted(dates), s


def test_target_is_always_the_next_day(data):
    for s in SPLITS:
        for r in data[s]:
            assert d(r["target_date"]) == d(r["date"]) + timedelta(days=1), (s, r["date"])


def test_every_input_has_exactly_24_hours(data):
    for s in SPLITS:
        for r in data[s]:
            hours = re.findall(r"hour (\d+):", r["input_text"])
            assert hours == [str(h) for h in range(24)], (s, r["date"])


def test_every_target_names_a_rain_and_cloud_category(data):
    for s in SPLITS:
        for r in data[s]:
            rain, cloud = baselines.categories(r["target_text"])
            assert rain is not None and cloud is not None, (s, r["date"])


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Tomorrow will be mostly clear with no rain. High temperature 5 c", ("no rain", "mostly clear")),
        ("tomorrow will be cloudy with moderate rain high temperature 3 c", ("moderate rain", "cloudy")),
        ("tomorrow will be partly cloudy with heavy rain", ("heavy rain", "partly cloudy")),
        ("garbled output", (None, None)),
    ],
)
def test_categories(text, expected):
    assert baselines.categories(text) == expected


def test_temperature_parses_negative_values():
    text = "High temperature 5 c, low temperature -7 c."
    assert baselines.temperature(text, "high") == 5
    assert baselines.temperature(text, "low") == -7
    assert baselines.temperature("no numbers here", "high") is None


def test_accuracy_and_mae():
    assert baselines.accuracy([("a", "a"), ("a", "b")]) == 0.5
    # Pairs with a missing value are skipped, not counted as zero error.
    assert baselines.mae([(1, 3), (None, 5), (-2, -2)]) == 1.0


def test_readme_baseline_numbers_match_saved_predictions():
    rows = list(csv.DictReader(baselines.PREDICTIONS.open(encoding="utf-8")))
    today, tomorrow = rows[:-1], rows[1:]
    acc = baselines.accuracy
    assert acc((r["target_rain"], r["predicted_rain"]) for r in rows) == pytest.approx(0.726, abs=5e-4)
    assert acc((r["target_rain"], "no rain") for r in rows) == pytest.approx(0.720, abs=5e-4)
    assert acc((r["target_cloud"], r["predicted_cloud"]) for r in rows) == pytest.approx(0.482, abs=5e-4)
    assert acc((r["target_cloud"], "partly cloudy") for r in rows) == pytest.approx(0.378, abs=5e-4)
    assert acc((b["target_rain"], a["target_rain"]) for a, b in zip(today, tomorrow)) == pytest.approx(0.613, abs=5e-4)
    assert acc((b["target_cloud"], a["target_cloud"]) for a, b in zip(today, tomorrow)) == pytest.approx(0.442, abs=5e-4)
    for which, model_mae, persist_mae in (("high", 5.55, 4.31), ("low", 5.17, 3.42)):
        m = baselines.mae((baselines.temperature(b["predicted_text"], which), baselines.temperature(b["target_text"], which)) for b in tomorrow)
        p = baselines.mae((baselines.temperature(a["target_text"], which), baselines.temperature(b["target_text"], which)) for a, b in zip(today, tomorrow))
        assert m == pytest.approx(model_mae, abs=5e-3)
        assert p == pytest.approx(persist_mae, abs=5e-3)
