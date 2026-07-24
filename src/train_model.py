import os
import pandas as pd
import numpy as np
import random
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from model import build_transformer_model

# set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)
keras.utils.set_random_seed(42)

tf.config.experimental.enable_op_determinism()

TRAIN_FILE = "data/processed/train.csv"
VAL_FILE = "data/processed/val.csv"
TEST_FILE = "data/processed/test.csv"
OUT_DIR = "outputs/models"
RESULTS_DIR = "outputs/results"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)
train_inputs = train_df["input_text"].astype(str).values

# add start token to target text 
train_targets_in = ("startseq " + train_df["target_text"].astype(str)).values

# add end token to target text 
train_targets_out = (train_df["target_text"].astype(str) + " endseq").values


val_inputs = val_df["input_text"].astype(str).values
val_targets_in = ("startseq " + val_df["target_text"].astype(str)).values
val_targets_out = (val_df["target_text"].astype(str) + " endseq").values


MAX_INPUT_TOKENS = 4000
MAX_TARGET_TOKENS = 1000
INPUT_SEQ_LEN = 350
TARGET_SEQ_LEN = 40
EMBED_DIM = 64
NUM_HEADS = 2
FF_DIM = 128
BATCH_SIZE = 16
EPOCHS = 10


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

x_train = input_vectorizer(train_inputs)
decoder_train = target_vectorizer(train_targets_in)

y_train = target_vectorizer(train_targets_out)

x_val = input_vectorizer(val_inputs)

decoder_val = target_vectorizer(val_targets_in)
y_val = target_vectorizer(val_targets_out)

input_vocab_size = len(input_vectorizer.get_vocabulary())
target_vocab_size = len(target_vectorizer.get_vocabulary())

# build transformer model
model = build_transformer_model(
    input_seq_len=INPUT_SEQ_LEN,
    target_seq_len=TARGET_SEQ_LEN,
    input_vocab_size=input_vocab_size,
    target_vocab_size=target_vocab_size,
    embed_dim=EMBED_DIM,
    ff_dim=FF_DIM,
    num_heads=NUM_HEADS
)


# compile the model 
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# train model
history = model.fit(
    [x_train, decoder_train],
    y_train,
    validation_data=([x_val, decoder_val], y_val),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    shuffle=False
)


model.save(f"{OUT_DIR}/weather_transformer.keras")
print("Model saved to outputs/models/weather_transformer.keras")

history_df = pd.DataFrame(history.history)
history_df["epoch"] = range(1, len(history_df) + 1)
history_df.to_csv(f"{RESULTS_DIR}/training_history.csv", index=False)

test_df = pd.read_csv(TEST_FILE)


# get model input text from test data
test_inputs = test_df["input_text"].astype(str).values

test_targets_in = ("startseq " + test_df["target_text"].astype(str)).values
test_targets_out = (test_df["target_text"].astype(str) + " endseq").values


x_test = input_vectorizer(test_inputs)
decoder_test = target_vectorizer(test_targets_in)

y_test = target_vectorizer(test_targets_out)

# evaluate the model 
test_loss, test_accuracy = model.evaluate(
    [x_test, decoder_test],
    y_test
)


test_results = pd.DataFrame([{
    "test_loss": test_loss,
    "test_accuracy": test_accuracy
}])

test_results.to_csv(f"{RESULTS_DIR}/test_results.csv", index=False)
print("Test loss:", test_loss)
print("Test accuracy:", test_accuracy)
print("Results saved to outputs/results/")

