# Weather Text Transformer

This project builds a Transformer model that uses hourly weather data from one day to predict the next day's weather and generate a short text summary.

## Project Goal

The input is 24 hourly weather records.

The output is a next-day summary with:
- cloud condition
- rain condition
- high temperature
- low temperature
- humidity
- wind speed

## Data

Data source: Open-Meteo historical weather data  
Location: College Park, Maryland  
Date range: January 1, 2022 to June 28, 2026

Dataset size:
- Train: 1,311 samples
- Validation: 164 samples
- Test: 164 samples
- Total: 1,639 samples

## Model

- Model type: Transformer encoder-decoder
- Framework: TensorFlow/Keras
- Input sequence length: 500
- Target sequence length: 40
- Embedding dimension: 64
- Attention heads: 2
- Feed-forward dimension: 128
- Batch size: 16
- Max epochs: 10
- Early stopping patience: 3

## Results

- Best validation loss: 0.3529
- Test loss: 0.3718
- Test accuracy: 0.8872
- ROUGE-L: 0.8068
- Rain condition accuracy: 0.7256
- Cloud condition accuracy: 0.4817

## Files

- `src/prepare_dataset.py` prepares the dataset
- `src/model.py` defines the Transformer model
- `src/train_model.py` trains, validates, and tests the model
- `src/evaluate_model.py` generates predictions and evaluation metrics
- `src/plot_results.py` creates the loss plot

## How to Run

Run these commands from the project folder:

`uv sync`

`uv run src/prepare_dataset.py`

`uv run src/train_model.py`

`uv run src/evaluate_model.py`

`uv run src/plot_results.py`