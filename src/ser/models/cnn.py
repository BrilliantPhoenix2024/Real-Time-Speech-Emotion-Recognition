"""Small mask-aware 2D CNN and training-only band normalization."""

import os

os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import keras
import numpy as np
import tensorflow as tf

from ser.data.splits import require
from ser.models.grouped_cv import weights


def runtime():
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_op_determinism()


def normalization(rows):
    require(
        rows and all(r["partition"] == "train" for r in rows), "Training-only normalization"
    )
    totals = np.zeros(64)
    squares = np.zeros(64)
    mass = 0.0
    for r, w in zip(rows, weights(rows), strict=True):
        mask = r["valid"].astype("float64") / 400 * w
        x = r["x"][..., 0].astype("float64")
        totals += x @ mask
        squares += (x * x) @ mask
        mass += mask.sum()
    require(mass > 0, "No valid fitting frames")
    mean = totals / mass
    sd = np.sqrt(np.maximum(squares / mass - mean**2, 1e-8))
    return mean.astype("float32"), sd.astype("float32")


@keras.saving.register_keras_serializable(package="ser")
class NormalizePool(keras.layers.Layer):
    def __init__(self, mean, sd, **kwargs):
        super().__init__(**kwargs)
        self.mean_values = list(mean)
        self.sd_values = list(sd)
        self.mean = self.add_weight(
            name="mean",
            shape=(64,),
            trainable=False,
            initializer=keras.initializers.Constant(mean),
        )
        self.sd = self.add_weight(
            name="sd", shape=(64,), trainable=False, initializer=keras.initializers.Constant(sd)
        )

    def call(self, inputs):
        x, valid = inputs
        mask = tf.reshape(tf.cast(valid, x.dtype) / 400, (-1, 1, 399, 1))
        x = (x - self.mean[None, :, None, None]) / self.sd[None, :, None, None]
        x = tf.where(mask > 0, x, 0.0)
        x = tf.pad(x * mask, [[0, 0], [0, 0], [0, 1], [0, 0]])
        mask = tf.pad(mask, [[0, 0], [0, 0], [0, 1], [0, 0]])
        denominator = tf.nn.avg_pool2d(mask, (1, 4), (1, 4), "VALID")
        y = tf.math.divide_no_nan(tf.nn.avg_pool2d(x, (4, 4), (4, 4), "VALID"), denominator)
        return y, tf.cast(denominator > 0, y.dtype)

    def get_config(self):
        return dict(super().get_config(), mean=self.mean_values, sd=self.sd_values)


@keras.saving.register_keras_serializable(package="ser")
class MaskedBlock(keras.layers.Layer):
    def __init__(self, filters, l2=0.0001, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.l2 = l2
        self.conv = keras.layers.Conv2D(
            filters,
            3,
            padding="same",
            activation="relu",
            kernel_regularizer=keras.regularizers.L2(l2),
        )

    def build(self, input_shape):
        self.conv.build(input_shape[0])
        super().build(input_shape)

    def call(self, inputs):
        x, mask = inputs
        x = self.conv(x * mask) * mask
        return tf.nn.max_pool2d(x, 2, 2, "SAME"), tf.nn.max_pool2d(mask, (1, 2), (1, 2), "SAME")

    def get_config(self):
        return dict(super().get_config(), filters=self.filters, l2=self.l2)


@keras.saving.register_keras_serializable(package="ser")
class MaskedMean(keras.layers.Layer):
    def call(self, inputs):
        x, mask = inputs
        return tf.math.divide_no_nan(
            tf.reduce_sum(x * mask, axis=(1, 2)),
            tf.reduce_sum(mask, axis=(1, 2)) * tf.cast(tf.shape(x)[1], x.dtype),
        )


def build_model(mean, sd, seed=42, dropout=0.3, l2=0.0001, lr=0.001):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    spec = keras.Input((64, 399, 1), name="logmel")
    valid = keras.Input((399,), name="valid_frames")
    x, mask = NormalizePool(mean.tolist(), sd.tolist(), name="normalize_pool")([spec, valid])
    for n in (16, 32, 64):
        x, mask = MaskedBlock(n, l2, name=f"block_{n}")([x, mask])
    x = MaskedMean(name="masked_mean")([x, mask])
    x = keras.layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.L2(l2))(
        x
    )
    x = keras.layers.Dropout(dropout, seed=seed)(x)
    logits = keras.layers.Dense(4, name="logits")(x)
    model = keras.Model([spec, valid], logits)
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    return model
