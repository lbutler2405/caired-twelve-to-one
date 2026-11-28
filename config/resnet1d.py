"""
resnet1d.py. 1D ResNet-50 v2 for ECG classification.

A standard pre-activation ResNet-50 (bottleneck blocks, stage depths [3,4,6,3]),
adapted to 1D for ECG. It is parameterised only by the number of input leads, so the
12-lead and Lead I models are the same architecture and differ only in input channels.
This keeps the comparison fair.

Input:  (time=2500, leads)   e.g. 12-lead -> (2500, 12); Lead I -> (2500, 1)
Output: single sigmoid unit (probability of CAD/CHD)
"""
from __future__ import annotations

# Fixed input rescaling, identical for both models: inputs are in mV, and
# one model unit = 0.2 mV. Not per-record normalisation - amplitudes stay comparable across
# patients and leads. Without it, the single-channel (Lead I) stem output variance at
# initialisation (~4e-4) falls below BatchNorm epsilon (1e-3), shrinking Lead I's first BN output
# relative to the 12-lead model's - an asymmetry beyond the input channels.
INPUT_SCALE_PER_MV = 5.0


def build_resnet1d(n_leads: int, length: int = 2500, base_filters: int = 64,
                   stage_blocks=(3, 4, 6, 3), stem_kernel: int = 15,
                   block_kernel: int = 7, dropout: float = 0.0, name: str = "resnet1d_50v2"):
    """Return an uncompiled Keras model. Imports Keras lazily so this module can be
    inspected without TensorFlow installed."""
    from tensorflow import keras
    from tensorflow.keras import layers

    def preact(x, prefix):
        x = layers.BatchNormalization(name=prefix + "_bn")(x)
        x = layers.Activation("relu", name=prefix + "_relu")(x)
        return x

    def bottleneck(x, filters, stride, first, prefix):
        # Pre-activation: BN-ReLU shared with the projection shortcut on the first block.
        pa = preact(x, prefix + "_preact")
        if first:
            shortcut = layers.Conv1D(4 * filters, 1, strides=stride, padding="same",
                                     use_bias=False, name=prefix + "_proj")(pa)
        else:
            shortcut = layers.MaxPooling1D(1, strides=stride, name=prefix + "_idpool")(x) if stride > 1 else x
        y = layers.Conv1D(filters, 1, use_bias=False, padding="same", name=prefix + "_c1")(pa)
        y = preact(y, prefix + "_b2")
        y = layers.Conv1D(filters, block_kernel, strides=stride, use_bias=False,
                          padding="same", name=prefix + "_c2")(y)
        y = preact(y, prefix + "_b3")
        y = layers.Conv1D(4 * filters, 1, use_bias=False, padding="same", name=prefix + "_c3")(y)
        return layers.Add(name=prefix + "_add")([shortcut, y])

    inp = keras.Input(shape=(length, n_leads), name="ecg")
    x = layers.Rescaling(INPUT_SCALE_PER_MV, name="input_scale")(inp)
    x = layers.Conv1D(base_filters, stem_kernel, strides=2, padding="same",
                      use_bias=False, name="stem_conv")(x)
    x = layers.MaxPooling1D(3, strides=2, padding="same", name="stem_pool")(x)
    for s, nblocks in enumerate(stage_blocks):
        filters = base_filters * (2 ** s)
        for b in range(nblocks):
            stride = 2 if (b == 0 and s > 0) else 1
            x = bottleneck(x, filters, stride, first=(b == 0), prefix=f"s{s+1}_b{b+1}")
    x = preact(x, "post")
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    if dropout > 0:
        x = layers.Dropout(dropout, name="drop")(x)
    out = layers.Dense(1, activation="sigmoid", name="cad_chd")(x)
    return keras.Model(inp, out, name=f"{name}_{n_leads}lead")


# S2 candidate (b): decoupled weight decay (AdamW). Keras 3 AdamW by default decays every trainable
# variable, including BatchNorm gamma/beta and biases, and applies the decay as
# w <- w - lr * weight_decay * w (so the effective decay follows the learning rate, including
# ReduceLROnPlateau reductions). We exclude BatchNorm gamma/beta and biases (the conventional choice:
# they are not the weights whose magnitude regularisation targets). Only conv/dense kernels decay.
WEIGHT_DECAY_EXCLUDE = ["gamma", "beta", "bias"]   # matched against variable.name by Keras


def make_optimizer(lr: float = 1e-3, weight_decay: float = 0.0):
    """Adam(lr) exactly as before when weight_decay == 0, otherwise AdamW(lr, weight_decay)."""
    from tensorflow import keras
    if weight_decay < 0:
        raise ValueError("weight_decay must be >= 0")
    if weight_decay == 0:
        return keras.optimizers.Adam(lr)
    opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay)
    opt.exclude_from_weight_decay(var_names=WEIGHT_DECAY_EXCLUDE)
    return opt


def compile_model(model, lr: float = 1e-3, weight_decay: float = 0.0):
    from tensorflow import keras
    model.compile(
        optimizer=make_optimizer(lr, weight_decay),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.AUC(name="ap", curve="PR")],
    )
    return model
