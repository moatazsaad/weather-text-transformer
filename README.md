````markdown
# Weather Text Transformer

This project builds a Transformer model that uses hourly weather data from one day to predict the next day's weather and generate a short text summary.

## Project Goal

The input is 24 hourly weather records from Day D.

The output is a generated weather summary for Day D+1 containing:

- Cloud condition
- Rain condition
- High temperature
- Low temperature
- Average humidity
- Average wind speed

## Data

**Data source:** Open-Meteo historical weather data  
**Location:** College Park, Maryland  
**Date range:** January 1, 2022 to June 28, 2026  
**Raw data file:** `data/raw/open_meteo_college_park.csv`

### Dataset Size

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
- Restore best weights: Yes

## Architecture

The model uses:

- Positional embeddings
- Transformer encoder with multi-head self-attention
- Transformer decoder with masked self-attention and cross-attention
- Feed-forward networks
- Residual connections
- Layer normalization
- Final Dense layer with Softmax for next-token prediction

The encoder-decoder architecture was adapted from the Keras sequence-to-sequence Transformer example for English-to-Spanish translation and modified for next-day weather text generation.

## Results

- Best validation loss: 0.3529
- Test loss: 0.3718
- Test token accuracy: 0.8872
- Average ROUGE-L: 0.8068
- Rain condition accuracy: 0.7256
- Cloud condition accuracy: 0.4817

## Files

- `src/prepare_dataset.py` prepares the weather dataset
- `src/model.py` defines the Transformer architecture
- `src/train_model.py` trains, validates, and tests the model
- `src/evaluate_model.py` generates predictions and evaluation metrics
- `src/plot_results.py` creates the training and validation loss plot
- `src/demo.py` runs one test example for a quick live demonstration

## How to Run

Run the following commands from the project root folder.

### Install Dependencies

```bash
uv sync
````

### Prepare the Dataset

```bash
uv run python src/prepare_dataset.py
```

### Train and Test the Model

```bash
uv run python src/train_model.py
```

### Generate Evaluation Results

```bash
uv run python src/evaluate_model.py
```

### Generate the Loss Plot

```bash
uv run python src/plot_results.py
```

### Run the Quick Demo

```bash
uv run python src/demo.py
```

## Evaluation Metrics

The project uses several evaluation metrics:

* **Test token accuracy** measures how often the model predicts the correct target token during test evaluation.
* **ROUGE-L** measures similarity between the generated summary and the actual target summary.
* **Rain condition accuracy** measures whether the generated rain category matches the actual rain category.
* **Cloud condition accuracy** measures whether the generated cloud category matches the actual cloud category.

## Limitations

* The dataset contains weather data from only one location.
* The dataset is relatively small for a Transformer model.
* Weather summary targets are generated using predefined rules and thresholds.
* The model can struggle with exact numerical values such as temperature and humidity.
* Cloud condition prediction is less accurate than rain condition prediction.
* Validation results indicate some overfitting after the best validation epoch.

## Future Work

Possible improvements include:

* Training with more years of weather data
* Including multiple geographic locations
* Tuning the embedding size, number of attention heads, and feed-forward dimension


