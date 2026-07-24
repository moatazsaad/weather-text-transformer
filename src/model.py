import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# create layer to add token embeddings and position embeddings
class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)

        self.sequence_length = sequence_length
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.token_embedding = layers.Embedding(vocab_size, embed_dim)
        self.position_embedding = layers.Embedding(sequence_length, embed_dim)

    # define what happens when the layer is called
    def call(self, inputs):

        # create position numbers from 0 to sequence_length - 1
        positions = tf.range(start=0, limit=self.sequence_length, delta=1)

        embedded_tokens = self.token_embedding(inputs)

        embedded_positions = self.position_embedding(positions)

        return embedded_tokens + embedded_positions

    # allow Keras to save and reload this custom layer
    def get_config(self):

        config = super().get_config()

        config.update({
            "sequence_length": self.sequence_length,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
        })

        return config


# create the transformer encoder layer
class TransformerEncoder(layers.Layer):

    def __init__(self, embed_dim, ff_dim, num_heads, **kwargs):
        super().__init__(**kwargs)

        self.embed_dim = embed_dim
        self.ff_dim = ff_dim
        self.num_heads = num_heads
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])

        self.layernorm1 = layers.LayerNormalization()
        self.layernorm2 = layers.LayerNormalization()

    # define how the encoder processes input
    def call(self, inputs):

        attention_output = self.attention(inputs, inputs)
        out1 = self.layernorm1(inputs + attention_output)
        ffn_output = self.ffn(out1)

        return self.layernorm2(out1 + ffn_output)

    def get_config(self):

        config = super().get_config()

        config.update({
            "embed_dim": self.embed_dim,
            "ff_dim": self.ff_dim,
            "num_heads": self.num_heads,
        })

        return config


# create the transformer decoder layer
class TransformerDecoder(layers.Layer):

    def __init__(self, embed_dim, ff_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        
        self.embed_dim = embed_dim
        self.ff_dim = ff_dim
        self.num_heads = num_heads
        self.attention1 = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.attention2 = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])

        self.layernorm1 = layers.LayerNormalization()

        self.layernorm2 = layers.LayerNormalization()

        self.layernorm3 = layers.LayerNormalization()

    # define how the decoder processes input
    def call(self, inputs, encoder_outputs):

        # apply masked self-attention so decoder cannot see future words
        attention_output1 = self.attention1(inputs, inputs, use_causal_mask=True)

        out1 = self.layernorm1(inputs + attention_output1)
        attention_output2 = self.attention2(out1, encoder_outputs)
        out2 = self.layernorm2(out1 + attention_output2)
        ffn_output = self.ffn(out2)

        return self.layernorm3(out2 + ffn_output)

    def get_config(self):

        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "ff_dim": self.ff_dim,
            "num_heads": self.num_heads,
        })

        return config


# create function that builds the full transformer model
def build_transformer_model(
    input_seq_len,
    target_seq_len,
    input_vocab_size,
    target_vocab_size,
    embed_dim,
    ff_dim,
    num_heads
):

    encoder_inputs = keras.Input(shape=(input_seq_len,), dtype="int64", name="encoder_inputs")
    decoder_inputs = keras.Input(shape=(target_seq_len,), dtype="int64", name="decoder_inputs")

    encoder_embedding = PositionalEmbedding(
        input_seq_len,
        input_vocab_size,
        embed_dim
    )(encoder_inputs)

    encoder_outputs = TransformerEncoder(
        embed_dim,
        ff_dim,
        num_heads
    )(encoder_embedding)

    decoder_embedding = PositionalEmbedding(
        target_seq_len,
        target_vocab_size,
        embed_dim
    )(decoder_inputs)

    decoder_outputs = TransformerDecoder(
        embed_dim,
        ff_dim,
        num_heads
    )(decoder_embedding, encoder_outputs)

    outputs = layers.Dense(target_vocab_size, activation="softmax")(decoder_outputs)

    # create the full encoder-decoder transformer model
    model = keras.Model([encoder_inputs, decoder_inputs], outputs)

    return model