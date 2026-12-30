"""ViT-style transformer for SEED DE features.

Input shape is ``(bands, time, electrodes)`` = ``(5, 25, 62)``.

The previous version pooled with ``GlobalAveragePooling1D(channels_first)``
twice, which averaged over the 62 electrodes first and then over the MLP
dimension, leaving only 5 scalars (one per band) for the classifier.  The
electrode spatial pattern -- the main signal in SEED -- was destroyed before
classification, which is why accuracy stayed near chance (~33%).

This version keeps the ViT idea but tokenises properly:

* each ``(band, time)`` slice is one token, so there are ``5 * 25 = 125``
  tokens and every token still carries the full 62-electrode vector;
* tokens are linearly projected to ``embed_dim`` and given a learned
  positional embedding (band/time identity is preserved);
* standard pre-norm transformer blocks attend over tokens;
* pooling is over tokens only, never over electrodes.
"""

import keras
from keras import layers

n_classes = 3


@keras.saving.register_keras_serializable(package="vitemonet")
class PatchEmbedding(layers.Layer):
    """(bands, time, electrodes) -> (bands*time, embed_dim) tokens."""

    def __init__(self, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.projection = layers.Dense(embed_dim)

    def build(self, input_shape):
        _, bands, time, _ = input_shape
        self.num_tokens = bands * time
        self.position_embedding = layers.Embedding(
            input_dim=self.num_tokens, output_dim=self.embed_dim
        )
        super().build(input_shape)

    def call(self, inputs):
        shape = keras.ops.shape(inputs)
        x = keras.ops.reshape(inputs, (shape[0], self.num_tokens, shape[3]))
        x = self.projection(x)
        positions = keras.ops.arange(self.num_tokens)
        return x + self.position_embedding(positions)

    def get_config(self):
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim})
        return config


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    """Pre-norm transformer block over tokens: (batch, tokens, embed_dim)."""
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(x, x)
    x = layers.Dropout(dropout)(x)
    res = x + inputs

    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Dense(ff_dim, activation="gelu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(inputs.shape[-1])(x)
    x = layers.Dropout(dropout)(x)
    return x + res


def build_transformer(
    input_shape,
    head_size=32,
    num_heads=4,
    ff_dim=128,
    num_transformer_blocks=4,
    mlp_units=(128,),
    dropout=0.1,
    mlp_dropout=0.2,
    embed_dim=128,
):
    inputs = keras.Input(shape=input_shape)
    x = PatchEmbedding(embed_dim)(inputs)
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    # Pool over tokens only; electrode information lives inside each token.
    x = layers.GlobalAveragePooling1D()(x)
    for dim in mlp_units:
        x = layers.Dense(dim, activation="gelu")(x)
        x = layers.Dropout(mlp_dropout)(x)

    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)
