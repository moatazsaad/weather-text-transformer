import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from rouge_score import rouge_scorer

from model import PositionalEmbedding, TransformerEncoder, TransformerDecoder


TRAIN_FILE = "data/processed/train.csv"
TEST_FILE = "data/processed/test.csv"
MODEL_FILE = "outputs/models/weather_transformer.keras"

MAX_INPUT_TOKENS = 4000
MAX_TARGET_TOKENS = 1000
INPUT_SEQ_LEN = 500
TARGET_SEQ_LEN = 40


train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

train_inputs = train_df["input_text"].astype(str).values

train_targets_in = ("startseq " + train_df["target_text"].astype(str)).values

train_targets_out = (train_df["target_text"].astype(str) + " endseq").values


input_vectorizer = layers.TextVectorization(max_tokens=MAX_INPUT_TOKENS, output_mode="int", output_sequence_length=INPUT_SEQ_LEN)

target_vectorizer = layers.TextVectorization(max_tokens=MAX_TARGET_TOKENS, output_mode="int", output_sequence_length=TARGET_SEQ_LEN)

input_vectorizer.adapt(train_inputs)

target_vectorizer.adapt(list(train_targets_in) + list(train_targets_out))

model = keras.models.load_model(MODEL_FILE,custom_objects={
        "PositionalEmbedding": PositionalEmbedding,
        "TransformerEncoder": TransformerEncoder,
        "TransformerDecoder": TransformerDecoder,
    }
)

target_vocab = target_vectorizer.get_vocabulary()
target_index_lookup = dict(enumerate(target_vocab))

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


sample = test_df.iloc[6]

input_text = sample["input_text"]
target_text = sample["target_text"]

prediction = decode_sequence(input_text)

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

rouge = scorer.score(target_text, prediction)["rougeL"].fmeasure


print("\n WEATHER TRANSFORMER DEMO")

print("\nInput Date:")
print(sample["date"])

print("\nPredicting Weather For:")
print(sample["target_date"])

print("\nActual Target:")
print(target_text)

print("\nModel Prediction:")
print(prediction)

print("\nROUGE-L:")
print(round(rouge, 4))
