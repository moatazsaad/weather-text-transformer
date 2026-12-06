<h1 align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="Weather Text Transformer: a Transformer encoder-decoder reads 24 hours of hourly weather and writes tomorrow's forecast as a sentence. Real test example, 18 January 2026, College Park MD: the model wrote mostly clear, no rain, high 2 °C, low 2 °C; the actual was mostly clear, no rain, high 5 °C, low −7 °C.">
</h1>

<p align="center"><a href="https://github.com/moatazsaad/weather-text-transformer/actions/workflows/tests.yml"><img src="https://github.com/moatazsaad/weather-text-transformer/actions/workflows/tests.yml/badge.svg" alt="tests"></a></p>

A sequence-to-sequence Transformer that turns one day of hourly weather readings into a one-sentence forecast for the next day. It was built to understand attention models end to end: data windows, tokenization, encoder-decoder training, decoding and evaluation. It is honestly compared with naive baselines.

## Example outputs (real test days)

| Day | Model wrote | Actually happened |
|---|---|---|
| 18 → 19 Jan 2026 | mostly clear, **no rain**, high 2 °C, low 2 °C | mostly clear, **no rain**, high 5 °C, low −7 °C |
| 15 → 16 Jan 2026 | mostly clear, **no rain**, high 2 °C, low 2 °C | partly cloudy, **no rain**, high 2 °C, low −5 °C |
| 17 → 18 Jan 2026 | **cloudy**, no rain, high 11 °C, low 1 °C | **cloudy**, moderate rain, high 3 °C, low −2 °C |

All 164 test predictions are in [`outputs/results/all_predictions.csv`](outputs/results/all_predictions.csv).

## Results, including what it can't do

Test set: 164 consecutive days, after the training period (chronological split, no shuffling).

| Metric | Model | Always the most common category | "Tomorrow = today" |
|---|:-:|:-:|:-:|
| Rain category accuracy | 72.6% | 72.0% | 61.3% |
| Cloud category accuracy | **48.2%** | 37.8% | 44.2% |
| High temperature error (MAE) | 5.6 °C | – | **4.3 °C** |
| Low temperature error (MAE) | 5.2 °C | – | **3.4 °C** |
| ROUGE-L (text overlap with actual) | 0.81 | | |
| Test token accuracy | 88.7% | | |

**What this means:**
- **Clouds:** the model has learned real signal. It beats both baselines by 4–10 points.
- **Rain:** 118 of 164 test days had no rain, so "always predict no rain" scores 72.0%. The model's 72.6% is **no better than that**.
- **Temperatures:** the model is **worse than copying today's values**.
- **ROUGE-L and token accuracy look high** because most of each sentence is fixed template ("Tomorrow will be … Average wind speed …"). They measure fluency, not forecasting skill. That's why the category and MAE metrics above matter more.

Reproduce: `uv run python src/baselines.py`.

## How it works

```mermaid
flowchart LR
    A[Open-Meteo hourly data<br/>College Park, MD · 2022–2026] --> B[Day D: 24 hourly records<br/>serialized as text]
    A --> C[Day D+1: rule-based<br/>target sentence]
    B --> E[Transformer encoder<br/>self-attention]
    E --> F[Transformer decoder<br/>masked self-attention +<br/>cross-attention]
    C -. teacher forcing .-> F
    F --> G[Greedy decoding →<br/>forecast sentence]
```

- **Data:** 1,639 day pairs from Open-Meteo, split chronologically into 1,311 train / 164 validation / 164 test.
- **Input:** temperature, humidity, rain, cloud, pressure, wind, wind direction and weather code for all 24 hours, written as text and vectorized to 500 tokens.
- **Target:** a templated sentence built by rules from day D+1: cloud and rain category, high and low temperature, mean humidity and wind.
- **Model:** encoder-decoder with positional embeddings. Embedding 64, 2 attention heads, feed-forward 128, early stopping on validation loss (patience 3, best weights restored).
- **Attribution:** the encoder-decoder layers are adapted from the Keras sequence-to-sequence Transformer example (English→Spanish translation) and modified for this task.

## What I'd do differently

The baselines point to the main design flaw. **The model reads numbers as words.** "7.1C" is a token, not a quantity, so the model can't reason about magnitude, and that plausibly explains why temperatures are worse than persistence.

Next steps:
1. Encode the 24 hours as a numeric time series (one vector per hour) and keep text only for the output.
2. Predict the numeric fields with regression heads, and generate only the categorical words.
3. Weight rare rain classes in the loss so the model can't win by always saying "no rain".
4. Add more locations and years: 1,311 training days is small for a Transformer.

## Run it

```bash
uv sync
uv run python src/prepare_dataset.py     # build train/val/test windows
uv run python src/train_model.py         # train + test
uv run python src/evaluate_model.py      # generate predictions + metrics
uv run python src/baselines.py           # compare with naive baselines
uv run python src/demo.py                # one test example end to end
```

A trained model is included in `outputs/models/weather_transformer.keras`.

## Tests

```bash
uv run pytest -q          # or: pip install pytest && pytest -q tests
```

13 tests, no TensorFlow needed:
- **Leakage guards:** the split is chronological with no overlapping days, every input is exactly 24 hours, and every target is the next day.
- **Baseline helpers:** category and temperature parsing.
- **README numbers:** the baseline table above is recomputed from the saved predictions, so it can't drift.

## Project files

| File | Purpose |
|---|---|
| `src/prepare_dataset.py` | Raw Open-Meteo CSV (included) → daily windows → train/val/test |
| `src/model.py` | Positional embedding, encoder and decoder layers |
| `src/train_model.py` | Training with early stopping, test evaluation |
| `src/evaluate_model.py` | Decoding, ROUGE-L, rain and cloud accuracy |
| `src/baselines.py` | Majority and persistence baselines |
| `src/plot_results.py` | Loss curves (`outputs/results/loss_plot.png`) |
| `tests/` | Data-leakage checks, baseline helpers, README numbers |

**Stack:** Python · TensorFlow/Keras · pandas · rouge-score · uv
