"""Gen11: a causal 32-token Transformer with Gen10 INT8 history."""
import tensorflow as tf
from tensorflow import keras

from gen10.runner import GROUP, K, V, WINDOW, context
from libs.features.gen4 import RATIO6_SCALE

WIDTH = 256
HEADS = 8
FFN = 1024
BLOCKS = 2
GROUPS = K // GROUP
META = 2 * WINDOW + K + 4 * GROUPS
RECORD_BYTES = META + 8


def recent_ids(tokens, lengths, bos, positions):
    # Oldest first. No labels or positions from the preceding article.
    d = tf.range(WINDOW, 0, -1)
    ids = tf.gather(tokens, tf.maximum(positions[:, None] - d, 0))
    return tf.where(d <= tf.gather(lengths, positions)[:, None], ids, bos)


def quantize(values):
    # Same 128-column groups as Gen10; K is an exact multiple of GROUP.
    x = tf.reshape(tf.cast(values, tf.float32), [-1, GROUPS, GROUP])
    scales = tf.reduce_max(tf.abs(x), axis=2) / 127.
    codes = tf.clip_by_value(tf.round(tf.math.divide_no_nan(x, scales[:, :, None])), -127., 127.)
    return tf.cast(tf.reshape(codes, [-1, K]), tf.int8), scales


def features(tokens, lengths, bos, positions, basis):
    past = context(tokens, lengths, bos, positions, True)
    projected = tf.cast(past, tf.float16) @ basis
    codes, scales = quantize(tf.debugging.check_numerics(projected, 'past projection'))
    return dict(recent=recent_ids(tokens, lengths, bos, positions),
                codes=codes, scales=scales, length=tf.gather(lengths, positions)[:, None])


def generation_features(history, bos, basis):
    n = tf.shape(history)[1]
    positions = tf.range(tf.shape(history)[0]) * (n + 1) + n
    tokens = tf.reshape(tf.pad(history, [[0, 0], [0, 1]], constant_values=bos), [-1])
    return features(tokens, tf.fill(tf.shape(tokens), n), bos, positions, basis)


def pack(inputs, labels):
    ids = tf.cast(inputs['recent'], tf.uint16)
    meta = tf.concat([inputs['length'], labels[:, None]], 1)
    def raw(x):
        return tf.reshape(tf.bitcast(x, tf.int8), [tf.shape(labels)[0], -1])
    return tf.concat([raw(ids), inputs['codes'], raw(inputs['scales']), raw(meta)], 1)


def decode(records):
    def read(offset, width, dtype):
        data = tf.io.decode_raw(tf.strings.substr(records, offset, width), dtype)
        return tf.ensure_shape(data, [None, width // dtype.size])
    meta = read(META, 8, tf.int32)
    return dict(recent=tf.cast(read(0, 2*WINDOW, tf.uint16), tf.int32),
                codes=read(2*WINDOW, K, tf.int8),
                scales=read(2*WINDOW+K, GROUPS*4, tf.float32),
                length=meta[:, :1]), meta[:, 1]


@keras.utils.register_keras_serializable(package='gen11')
class PastRatio(keras.layers.Layer):
    def __init__(self, **kwargs):
        kwargs['autocast'] = False
        super().__init__(**kwargs)

    def call(self, inputs):
        codes, scales, length = inputs
        groups = tf.reshape(tf.cast(codes, tf.float32), [-1, GROUPS, GROUP])
        past = tf.reshape(groups * scales[:, :, None], [-1, K])
        ratio = tf.minimum(tf.cast(length, tf.float32) * RATIO6_SCALE, .25)
        return tf.cast(tf.concat([past, ratio], 1), tf.float16)


@keras.utils.register_keras_serializable(package='gen11')
class Positions(keras.layers.Layer):
    def build(self, shape):
        self.table = self.add_weight(name='position', shape=shape[1:], initializer='uniform')

    def call(self, x):
        return x + self.table


def build(vocab=V):
    inputs = {name: keras.Input((width,), dtype=dtype, name=name)
              for name, width, dtype in [('recent', WINDOW, 'int32'), ('codes', K, 'int8'),
                                         ('scales', GROUPS, 'float32'), ('length', 1, 'int32')]}
    x = keras.layers.Embedding(vocab, WIDTH, name='token_embedding')(inputs['recent'])
    x = Positions()(x)
    for _ in range(BLOCKS):
        y = keras.layers.LayerNormalization(epsilon=1e-5)(x)
        y = keras.layers.MultiHeadAttention(HEADS, WIDTH // HEADS)(y, y, use_causal_mask=True)
        x = keras.layers.Add()([x, y])
        y = keras.layers.LayerNormalization(epsilon=1e-5)(x)
        y = keras.layers.Dense(FFN, activation='gelu')(y)
        x = keras.layers.Add()([x, keras.layers.Dense(WIDTH)(y)])
    last = keras.layers.LayerNormalization(epsilon=1e-5, name='recent_state')(x[:, -1, :])
    past = PastRatio()([inputs['codes'], inputs['scales'], inputs['length']])
    x = keras.layers.Concatenate(name='combined')([last, past])
    for seed in (42, 43):
        x = keras.layers.Dense(1024, activation='relu',
                               kernel_initializer=keras.initializers.GlorotUniform(seed))(x)
    logits = keras.layers.Dense(vocab, kernel_initializer=keras.initializers.GlorotUniform(44))(x)
    return keras.Model(inputs, keras.layers.Activation('linear', dtype='float32')(logits))
