#!/usr/bin/env python3
"""Tests of config/cnn1d.py (CPU). Usage:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python checks/2026-11-23_step31_cnn/test_cnn1d.py
1. The source file's sha256 equals the one recorded in cnn1d.py.
2. Layer-by-layer comparison with watchlvh.models.build_cnn (built from the source file itself): layer types,
   output shapes, per-layer parameter counts and layer config (filters, kernel, padding, pool, rates, activation),
   for 12 and 1 input leads. Only two differences are allowed. There is one extra leading layer,
   Rescaling(5.0) (= resnet1d.INPUT_SCALE_PER_MV, no weights), and the source's MaxReLU after Dense(128) is a ReLU here.
3. Weight-transfer equivalence: with the source model's weights copied into ours, ours(x) == source(5 x)
   (inference mode), i.e. the x5 rescale is the only functional difference and MaxReLU and ReLU compute the same.
4. Forward pass on random input (12 and 1 leads): output shape (n, 1), finite, in (0, 1).
5. Compile: optimiser Adam with lr 1e-3, loss binary cross-entropy, metrics auc and ap (same as resnet1d.compile_model).
6. Exactly one Rescaling layer (first, scale 5.0, offset 0). Save/load round trip with plain tf.keras.models.load_model (as train.py's resume path).
"""
import hashlib, importlib.util, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "config"))
import cnn1d, resnet1d   # noqa: E402
import tensorflow as tf  # noqa: E402

src = Path(cnn1d.SOURCE_FILE)
if not src.exists():
    print("skipped: the source file of the earlier single-lead CNN is not part of this repository")
    sys.exit(0)
assert hashlib.sha256(src.read_bytes()).hexdigest() == cnn1d.SOURCE_SHA256, "source file changed since copied"
print("1. source sha256 matches", cnn1d.SOURCE_SHA256[:16])
spec = importlib.util.spec_from_file_location("watchlvh_models", src)
wl = importlib.util.module_from_spec(spec); spec.loader.exec_module(wl)

CFG_KEYS = ("filters", "kernel_size", "padding", "strides", "use_bias", "pool_size", "rate", "units", "activation",
            "axis", "momentum", "epsilon", "center", "scale", "negative_slope", "max_value", "threshold")


def desc(layer):
    c = layer.get_config()
    return (type(layer).__name__, tuple(layer.output.shape), layer.count_params(),
            {k: c[k] for k in CFG_KEYS if k in c})


for n_leads in (12, 1):
    ref = wl.build_cnn((2500, n_leads))
    ours = cnn1d.build_cnn1d(n_leads)
    lr_ = [desc(l) for l in ref.layers]
    lo_all = [l for l in ours.layers if not isinstance(l, tf.keras.layers.InputLayer)]
    resc = lo_all[0]
    assert isinstance(resc, tf.keras.layers.Rescaling) and resc.scale == resnet1d.INPUT_SCALE_PER_MV == 5.0 \
        and resc.offset == 0.0 and resc.count_params() == 0 and cnn1d.ARCH_PARAMS["input_rescaling"] == 5.0
    assert sum(isinstance(l, tf.keras.layers.Rescaling) for l in ours.layers) == 1
    lo_ = [desc(l) for l in lo_all[1:]]                  # compare everything after the leading Rescaling
    assert len(lr_) == len(lo_), (len(lr_), len(lo_))
    n_diff = 0
    for i, (a, b) in enumerate(zip(lr_, lo_)):
        if a == b:
            continue
        # the one allowed difference
        assert a[0] == "MaxReLU" and b[0] == "ReLU" and a[1:3] == b[1:3] and lr_[i - 1][0] == "Dense", (i, a, b)
        assert b[3].get("max_value") is None and b[3].get("negative_slope", 0.0) == 0.0 and b[3].get("threshold", 0.0) == 0.0
        n_diff += 1
    assert n_diff == 1
    assert ref.count_params() == ours.count_params()
    print(f"2. {n_leads:2d} leads: leading Rescaling(5.0) + {len(lo_)} layers identical in type/shape/params/config "
          f"except MaxReLU->ReLU after Dense(128); params {ours.count_params():,} (source {ref.count_params():,})")
    for l in ours.layers:
        if not isinstance(l, tf.keras.layers.InputLayer):
            print(f"     {l.name:12s} {type(l).__name__:24s} {str(tuple(l.output.shape)):18s} {l.count_params():>8,}")

    # 3. same weights -> same function
    ours.set_weights(ref.get_weights())
    x = np.random.default_rng(0).normal(0, 0.3, size=(16, 2500, n_leads)).astype("float32")
    pr, po = ref.predict(5.0 * x, verbose=0), ours.predict(x, verbose=0)
    md = float(np.max(np.abs(pr - po)))
    assert md < 1e-6, md
    print(f"3. {n_leads:2d} leads: source weights in our model: max |ours(x) - source(5x)| {md:.1e}")

    # 4. forward pass of a fresh model
    m = cnn1d.compile_model(cnn1d.build_cnn1d(n_leads), lr=1e-3)
    p = m.predict(x, verbose=0)
    assert p.shape == (16, 1) and np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    print(f"4. {n_leads:2d} leads: forward pass {x.shape} -> {p.shape}, range {p.min():.3f}-{p.max():.3f}")

    # 5. compile identical to the ResNet's
    r = resnet1d.compile_model(resnet1d.build_resnet1d(n_leads), lr=1e-3)
    for mm in (m, r):
        assert type(mm.optimizer).__name__ == "Adam" and abs(float(mm.optimizer.learning_rate.numpy()) - 1e-3) < 1e-9
        assert mm.loss == "binary_crossentropy"
    m.evaluate(x, (np.arange(16) % 2).astype("float32"), verbose=0); r.evaluate(x, (np.arange(16) % 2).astype("float32"), verbose=0)
    names_m = sorted(m.get_metrics_result().keys()); names_r = sorted(r.get_metrics_result().keys())
    assert names_m == names_r and "auc" in names_m and "ap" in names_m, (names_m, names_r)
    print(f"5. {n_leads:2d} leads: compile Adam lr 1e-3, binary_crossentropy, metrics {names_m} (ResNet: {names_r})")

    # 6. save/load round trip
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.keras"; m.save(f)
        m2 = tf.keras.models.load_model(f)
        assert np.allclose(m2.predict(x, verbose=0), p, atol=1e-6)
    print(f"6. {n_leads:2d} leads: one leading Rescaling(5.0); save/load round trip gives identical predictions")
print("ALL CNN TESTS PASSED")
