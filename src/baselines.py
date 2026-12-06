"""Compare the model with two naive baselines on the test set.

A model is only useful if it beats simple rules. This script reads the model's
saved test predictions (outputs/results/all_predictions.csv) and scores:

- majority:    always predict the most common rain / cloud category in train.csv
- persistence: tomorrow's weather = today's weather (yesterday's target row)

Persistence needs the previous day, so its comparison skips the first test day.

    uv run python src/baselines.py
"""

import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "outputs" / "results" / "all_predictions.csv"
TRAIN = ROOT / "data" / "processed" / "train.csv"


def categories(text: str):
    t = text.lower()
    rain = re.search(r"with (no rain|light rain|moderate rain|heavy rain)", t)
    cloud = re.search(r"will be (mostly clear|partly cloudy|cloudy|clear|overcast)", t)
    return (rain.group(1) if rain else None, cloud.group(1) if cloud else None)


def temperature(text: str, which: str):
    m = re.search(which + r" temperature (-?\d+)", text.lower())
    return int(m.group(1)) if m else None


def accuracy(pairs):
    pairs = list(pairs)
    return sum(a == b for a, b in pairs) / len(pairs)


def mae(pairs):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    return sum(abs(a - b) for a, b in pairs) / len(pairs)


def main():
    rows = list(csv.DictReader(PREDICTIONS.open(encoding="utf-8")))
    train = list(csv.DictReader(TRAIN.open(encoding="utf-8")))
    majority_rain = Counter(categories(r["target_text"])[0] for r in train).most_common(1)[0][0]
    majority_cloud = Counter(categories(r["target_text"])[1] for r in train).most_common(1)[0][0]

    print(f"Test days: {len(rows)}  (majority class: rain='{majority_rain}', cloud='{majority_cloud}')\n")
    print(f"{'':28}{'model':>8}{'majority':>10}")
    print(f"{'rain category accuracy':28}{accuracy((r['target_rain'], r['predicted_rain']) for r in rows):>8.1%}"
          f"{accuracy((r['target_rain'], majority_rain) for r in rows):>10.1%}")
    print(f"{'cloud category accuracy':28}{accuracy((r['target_cloud'], r['predicted_cloud']) for r in rows):>8.1%}"
          f"{accuracy((r['target_cloud'], majority_cloud) for r in rows):>10.1%}")

    today, tomorrow = rows[:-1], rows[1:]
    assert all(a["target_date"] == b["date"] for a, b in zip(today, tomorrow)), "test days must be consecutive"
    print(f"\n{'(days 2..n)':28}{'model':>8}{'persist.':>10}")
    print(f"{'rain category accuracy':28}{accuracy((b['target_rain'], b['predicted_rain']) for b in tomorrow):>8.1%}"
          f"{accuracy((b['target_rain'], a['target_rain']) for a, b in zip(today, tomorrow)):>10.1%}")
    print(f"{'cloud category accuracy':28}{accuracy((b['target_cloud'], b['predicted_cloud']) for b in tomorrow):>8.1%}"
          f"{accuracy((b['target_cloud'], a['target_cloud']) for a, b in zip(today, tomorrow)):>10.1%}")
    for which in ("high", "low"):
        model = mae((temperature(b["predicted_text"], which), temperature(b["target_text"], which)) for b in tomorrow)
        persist = mae((temperature(a["target_text"], which), temperature(b["target_text"], which)) for a, b in zip(today, tomorrow))
        print(f"{which + ' temperature MAE (°C)':28}{model:>8.2f}{persist:>10.2f}")


if __name__ == "__main__":
    main()
