"""
cnn1d.py. Small 1D CNN for the post hoc architecture-robustness analysis (run cnn1).

This is a secondary robustness analysis. The 1D ResNet-50 (config/resnet1d.py) remains the primary model.

The layers follow the authors' earlier single-lead CNN (build_cnn). The SHA-256 of that source file is kept in
SOURCE_SHA256 and recorded in the run settings.
Conv1D 32 (k7) -> BN -> ReLU -> MaxPool2; Conv1D 64 (k5) -> BN -> ReLU -> MaxPool2 -> SpatialDropout 0.1;
Conv1D 128 (k5) -> BN -> ReLU -> MaxPool2 -> SpatialDropout 0.1; Conv1D 256 (k3) -> BN -> ReLU;
GlobalAveragePooling; Dense 128 -> ReLU; Dropout 0.3; Dense 1 sigmoid. All convolutions padding "same", with bias
(the Keras default, as in the source). Layer order, widths, kernels, pooling and dropout rates are unchanged.

Two deliberate differences from the source, both disclosed.
(1) Input rescaling (fixed before any CNN fold was trained). The CNN gets the ResNet's fixed x5 input rescaling,
layers.Rescaling(resnet1d.INPUT_SCALE_PER_MV), as its first layer, identical for 12-lead and Lead I, so both
architectures see exactly the same model input. Without it the first BatchNorm would shrink the Lead I activations
more than the 12-lead ones (epsilon 1e-3 against a small first-layer variance), an asymmetry beyond the input
channels.
(2) ReLU for MaxReLU. The source writes the hidden Dense layer as Dense(128) followed by its MaxReLU layer
(keras.ops.maximum(x, 0)). That was a workaround for a tensorflow-metal (Mac GPU) bug that dropped the ReLU after
MatMul -> BiasAdd in graph mode. The source's original was Dense(128, activation="relu"). MaxReLU has no weights and
computes exactly max(x, 0), so it is mathematically identical to ReLU. On Linux/CUDA the bug does not exist, so here
the Dense layer is followed by a plain layers.ReLU(). This avoids a custom serialisable class (fold models load with
plain tf.keras.models.load_model, as train.py's resume path does) and keeps the weight layout identical.

Differences in how the model is used (not in its layers), chosen so only the architecture differs from rebuild1:
  - compiled by compile_model below, which is config/resnet1d.compile_model itself (Adam(lr) with the lr from
    train.py --lr, binary cross-entropy, metrics AUC "auc" (monitored by early stopping) and PR-AUC "ap"), not the
    source's Adam(1e-4) + accuracy.

Same architecture for 12-lead and Lead I. Only the number of input channels differs.
"""
from __future__ import annotations
import os
import resnet1d   # light: no TensorFlow at import. Used for INPUT_SCALE_PER_MV and compile_model

# Source of the earlier CNN (not part of this repository). Read only by checks/2026-11-23_step31_cnn/test_cnn1d.py.
SOURCE_FILE = os.environ.get("CAIRED_CNN_SOURCE", "watchlvh/models.py")
SOURCE_SHA256 = "0d9b53849e2d26719e0858fd53aac0d567163766e4314bdace6cfa8817bf5b85"

# Recorded in the run settings (train.py --arch cnn), so the fingerprint pins exactly this architecture.
ARCH_PARAMS = {"name": "cnn1d_watchlvh", "source_sha256": SOURCE_SHA256,
               "conv": [[32, 7], [64, 5], [128, 5], [256, 3]], "pool": 2, "spatial_dropout": 0.1,
               "dense": 128, "dense_activation": "relu", "head_dropout": 0.3,
               "input_rescaling": resnet1d.INPUT_SCALE_PER_MV}   # 5.0, same as the ResNet


def build_cnn1d(n_leads: int, length: int = 2500, name: str = "cnn1d"):
    """Return an uncompiled Keras model, input (length, n_leads), one sigmoid output. Keras imported lazily."""
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = keras.Input(shape=(length, n_leads), name="ecg")
    x = layers.Rescaling(ARCH_PARAMS["input_rescaling"], name="input_scale")(inp)   # same x5 input scale as the ResNet
    for i, (filters, k) in enumerate(ARCH_PARAMS["conv"], start=1):
        x = layers.Conv1D(filters, kernel_size=k, padding="same", name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        if i < 4:                                   # no pooling / dropout after the last convolution
            x = layers.MaxPooling1D(pool_size=ARCH_PARAMS["pool"], name=f"pool{i}")(x)
        if i in (2, 3):
            x = layers.SpatialDropout1D(ARCH_PARAMS["spatial_dropout"], name=f"sdrop{i}")(x)
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dense(ARCH_PARAMS["dense"], name="dense1")(x)
    x = layers.ReLU(name="dense1_relu")(x)          # source: MaxReLU (Mac Metal workaround), identical maths
    x = layers.Dropout(ARCH_PARAMS["head_dropout"], name="drop1")(x)
    out = layers.Dense(1, activation="sigmoid", name="cad_chd")(x)
    return keras.Model(inp, out, name=f"{name}_{n_leads}lead")


def compile_model(model, lr: float = 1e-3, weight_decay: float = 0.0):
    """Exactly the ResNet's compile (config/resnet1d.compile_model): same optimiser, loss and metrics."""
    return resnet1d.compile_model(model, lr=lr, weight_decay=weight_decay)
