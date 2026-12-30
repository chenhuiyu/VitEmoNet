from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import (
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    LayerNormalization,
    MultiHeadAttention,
    TimeDistributed,
)

n_classes = 3


@keras.utils.register_keras_serializable(package="VitEmoNet")
class BandTimeEmbedding(layers.Layer):
    """Separate learned coordinates preserve band and frame identity before pooling."""

    def build(self, input_shape):
        _, bands, frames, channels = input_shape
        self.band = self.add_weight(
            name="band", shape=(bands, 1, channels), initializer="random_normal"
        )
        self.time = self.add_weight(
            name="time", shape=(1, frames, channels), initializer="random_normal"
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.band + self.time


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Attention and Normalization
    x = MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(
        inputs, inputs
    )
    x = TimeDistributed(Dropout(dropout))(x)
    x = TimeDistributed(LayerNormalization(epsilon=1e-6))(x)
    res = layers.Add()([x, inputs])

    # Feed Forward Part
    x = TimeDistributed(Conv1D(filters=ff_dim, kernel_size=1, activation="relu"))(res)
    x = TimeDistributed(Dropout(dropout))(x)
    x = TimeDistributed(Conv1D(filters=inputs.shape[-1], kernel_size=1))(x)
    x = TimeDistributed(LayerNormalization(epsilon=1e-6))(x)
    return layers.Add()([x, res])


def build_transformer(
    input_shape,
    head_size,
    num_heads,
    ff_dim,
    num_transformer_blocks,
    mlp_units,
    dropout=0,
    mlp_dropout=0,
    positions=True,
    legacy_pooling=False,
):
    inputs = keras.Input(shape=input_shape)
    x = BandTimeEmbedding()(inputs) if positions else inputs
    pooling = "channels_first" if legacy_pooling else "channels_last"
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = TimeDistributed(GlobalAveragePooling1D(data_format=pooling))(x)
    for dim in mlp_units:
        x = TimeDistributed(Dense(dim, activation="relu"))(x)
        x = TimeDistributed(Dropout(mlp_dropout))(x)

    x = GlobalAveragePooling1D(data_format=pooling)(x)
    outputs = Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)
