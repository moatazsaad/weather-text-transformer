import os
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from rouge_score import rouge_scorer
from model import PositionalEmbedding, TransformerEncoder, TransformerDecoder


TRAIN_FILE = "data/processed/train.csv"
TEST_FILE = "data/processed/test.csv"
MODEL_FILE = "outputs/models/weather_transformer.keras"
RESULTS_DIR = "outputs/results"

os.makedirs(RESULTS_DIR, exist_ok=True)

MAX_INPUT_TOKENS = 4000
MAX_TARGET_TOKENS = 1000
INPUT_SEQ_LEN = 500 
TARGET_SEQ_LEN = 40

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

RAIN_LABELS = ["no rain", "light rain", "moderate rain", "heavy rain"]
CLOUD_LABELS = ["mostly clear", "partly cloudy", "cloudy"]


def extract_label(text, labels):
    text = str(text).lower()
    for label in labels:
        if label in text:
            return label
    return "unknown"

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

train_inputs = train_df["input_text"].astype(str).values

train_targets_in = ("startseq " + train_df["target_text"].astype(str)).values
train_targets_out = (train_df["target_text"].astype(str) + " endseq").values

input_vectorizer = layers.TextVectorization(
    max_tokens=MAX_INPUT_TOKENS,
    output_mode="int",
    output_sequence_length=INPUT_SEQ_LEN
)

target_vectorizer = layers.TextVectorization(
    max_tokens=MAX_TARGET_TOKENS,
    output_mode="int",
    output_sequence_length=TARGET_SEQ_LEN
)

input_vectorizer.adapt(train_inputs)
target_vectorizer.adapt(list(train_targets_in) + list(train_targets_out))

# load trained model 
model = keras.models.load_model(
    MODEL_FILE,
    custom_objects={
        "PositionalEmbedding": PositionalEmbedding,
        "TransformerEncoder": TransformerEncoder,
        "TransformerDecoder": TransformerDecoder,
    }
)

target_vocab = target_vectorizer.get_vocabulary()
target_index_lookup = dict(enumerate(target_vocab))

# function to generate one predicted weather summary
def decode_sequence(input_text):

    input_tokens = input_vectorizer([input_text])
    decoded_sentence = "startseq"
    for _ in range(TARGET_SEQ_LEN):
        decoder_input = target_vectorizer([decoded_sentence])
        predictions = model.predict([input_tokens, decoder_input], verbose=0)
        token_position = len(decoded_sentence.split()) - 1
        sampled_token_index = predictions[0, token_position].argmax()
        sampled_token = target_index_lookup[sampled_token_index]
        if sampled_token == "endseq":
            break
        decoded_sentence += " " + sampled_token
    return decoded_sentence.replace("startseq", "").strip()


prediction_rows = []
sample_rows = []

for i in range(len(test_df)):

    input_text = test_df.iloc[i]["input_text"]
    target_text = test_df.iloc[i]["target_text"]
    predicted_text = decode_sequence(input_text)

    rouge_l = scorer.score(target_text, predicted_text)["rougeL"].fmeasure

    target_rain = extract_label(target_text, RAIN_LABELS)
    predicted_rain = extract_label(predicted_text, RAIN_LABELS)

    target_cloud = extract_label(target_text, CLOUD_LABELS)
    predicted_cloud = extract_label(predicted_text, CLOUD_LABELS)

    rain_correct = target_rain == predicted_rain
    cloud_correct = target_cloud == predicted_cloud

    row = {
        "date": test_df.iloc[i]["date"],
        "target_date": test_df.iloc[i]["target_date"],
        "target_text": target_text,
        "predicted_text": predicted_text,
        "rouge_l": rouge_l,
        "target_rain": target_rain,
        "predicted_rain": predicted_rain,
        "rain_correct": rain_correct,
        "target_cloud": target_cloud,
        "predicted_cloud": predicted_cloud,
        "cloud_correct": cloud_correct
    }

    prediction_rows.append(row)

    if i < 5:
        sample_rows.append(row)


all_predictions = pd.DataFrame(prediction_rows)
all_predictions.to_csv(f"{RESULTS_DIR}/all_predictions.csv", index=False)

sample_predictions = pd.DataFrame(sample_rows)
sample_predictions.to_csv(f"{RESULTS_DIR}/sample_predictions.csv", index=False)

generation_metrics = pd.DataFrame([{
    "average_rouge_l": all_predictions["rouge_l"].mean(),
    "rain_condition_accuracy": all_predictions["rain_correct"].mean(),
    "cloud_condition_accuracy": all_predictions["cloud_correct"].mean()
}])

generation_metrics.to_csv(f"{RESULTS_DIR}/generation_metrics.csv", index=False)

print("Sample predictions saved to outputs/results/sample_predictions.csv")
print("All predictions saved to outputs/results/all_predictions.csv")
print("Generation metrics saved to outputs/results/generation_metrics.csv")
print(generation_metrics)