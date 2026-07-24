# Weather Text Transformer

This project builds a small Transformer model that uses hourly weather data from one day to generate a short weather summary for the following day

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

Data source: Open-Meteo Historical Forecast API  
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
- Input sequence length: 350
- Target sequence length: 40
- Embedding dimension: 64
- Attention heads: 2
- Feed-forward dimension: 128
- Batch size: 16
- Epochs: 10

## Results

- Final training accuracy: 0.95
- Final validation accuracy: 0.89
- Best validation loss: 0.37
- Test loss: 0.49
- Test accuracy: 0.89

## Files

- `src/prepare_dataset.py` prepares the dataset
- `src/model.py` defines the Transformer model
- `src/train_model.py` trains and evaluates the model
- `src/evaluate_model.py` generates sample predictions
- `src/plot_results.py` creates the loss plot

## How to Run

Run these commands from the project folder:

`uv sync`

`uv run python src/prepare_dataset.py`

`uv run python src/train_model.py`

`uv run python src/evaluate_model.py`

`uv run python src/plot_results.py`

