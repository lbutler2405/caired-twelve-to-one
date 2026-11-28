#!/usr/bin/env python3
"""
train.py. Train the 12-lead or Lead I model on the rebuilt labels.

Run it from a terminal so long GPU jobs can sit in tmux. It trains the 5 cross-validation fold models for one input type, saving each
fold's best weights, its out-of-fold (OOF) validation predictions (used later to choose
the operating threshold), and its predictions on the held-out test set (ensembled later).

Examples.
  python train.py --which 12lead --run-id rebuild1
  python train.py --which lead1  --run-id rebuild1
  python train.py --which 12lead --run-id rebuild1 --smoke  # -> runs/rebuild1_smoke/, sanity only
  python train.py --which 12lead --run-id s2aug --folds 0 --augment                        # S2 (a)
  python train.py --which 12lead --run-id s2small --folds 0 --base-filters 32 --weight-decay 1e-4  # S2 (b)
  python train.py --which 12lead --run-id cnn1 --arch cnn   # post hoc architecture robustness (small 1D CNN)

Reads the rebuilt splits/labels, the QC manifest and the preprocessed cache under --data
(default <root>/data). Only recordings that pass QC at the current cap are used. Writes to
<root>/runs/<run-id>/<which>/ (smoke runs always to <run-id>_smoke, never the real folder).
Resumable. A fold with fold{f}_complete.json and both prediction files is skipped. A model
file without the completion marker (crash mid-fold) is set aside and the fold retrained.
"""
from __future__ import annotations
import argparse, hashlib, json, logging, os, random, sys, time
from pathlib import Path
import numpy as np


def get_args():
    p = argparse.ArgumentParser(description="Train CAIRED CAD/CHD model (rebuilt labels).")
    p.add_argument("--which", choices=["12lead", "lead1"], required=True)
    p.add_argument("--run-id", default="rebuild1")
    p.add_argument("--root", default=None,
                   help="repo root; defaults to the folder containing train.py")
    p.add_argument("--data", default=None, help="defaults to <root>/data")
    p.add_argument("--folds", default="0,1,2,3,4", help="comma list of folds to train")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--base-filters", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--augment", action="store_true",
                   help="S2 candidate (a): training-time augmentation (config/augment.py); validation and "
                        "holdout predictions are never augmented. Default off.")
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="S2 candidate (b): decoupled weight decay with AdamW (config/resnet1d.make_optimizer); "
                        "0 (default) = plain Adam exactly as before")
    p.add_argument("--train-ecgs", choices=["index", "all"], default="index",
                   help="training data: the index ECG per patient (primary) or, for S1, one random "
                        "QC-passing ECG per development patient per epoch from all their adult ECGs. "
                        "Validation and holdout always use the index ECG.")
    p.add_argument("--allecg-manifest", default=None, help="override the S1 all-ECG manifest (testing)")
    p.add_argument("--class-weights", choices=["none", "balanced"], default="none",
                   help="loss weighting by class; 'none' (default) keeps the "
                        "predicted probabilities on the natural ~22%% prevalence scale")
    p.add_argument("--seed", type=int, default=20261116)
    p.add_argument("--arch", choices=["resnet", "cnn"], default="resnet",
                   help="network: 'resnet' (default, primary: config/resnet1d.py) or 'cnn' (post hoc architecture "
                        "robustness, config/cnn1d.py). The CNN is run only "
                        "with the rebuild1 recipe (no --augment/--weight-decay/--base-filters/--dropout/--leads/"
                        "--train-ecgs all)")
    p.add_argument("--leads", default=None,
                   help="lead-subset study: a subset name from config/lead_subsets.py (requires --which 12lead "
                        "and --train-ecgs index); output goes to runs/<run-id>/leads_<name>/")
    p.add_argument("--exclude-subjects", default=None,
                   help="POST HOC: CSV with a subject_id column; these patients are removed from the index "
                        "(training, validation and holdout) before anything else. Default off, which leaves every "
                        "existing run unchanged. See checks/2026-11-26_step56_nomi_training/")
    p.add_argument("--smoke", action="store_true",
                   help="tiny fast run to validate the pipeline; always writes to runs/<run-id>_smoke/")
    p.add_argument("--cache-dir", default=None, help="override the preprocessing cache (testing)")
    p.add_argument("--manifest", default=None, help="override the QC manifest (testing)")
    return p.parse_args()


def _atomic_write_text(path, text):
    """Write via a temp file + rename, so a kill mid-write never leaves a truncated file."""
    path = Path(path); tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text); os.replace(tmp, path)


def build_settings(args, max_abs_cap_mv, cache_params, input_scale_per_mv, loader_workers, CH=None,
                   lead_names=None, train_pool_sha256=None, augment_params=None, weight_decay_exclude=None,
                   arch_params=None):
    """The settings part of the run fingerprint. Optional keys are added only when non-default, so the
    fingerprints of existing runs (rebuild1, leads1, allecg1, ...) are unchanged."""
    settings = {"which": args.which, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                "patience": args.patience, "base_filters": args.base_filters, "dropout": args.dropout,
                "seed": args.seed, "class_weights": args.class_weights,
                "input_scale_per_mv": input_scale_per_mv, "loader_workers": loader_workers,
                "max_abs_cap_mv": max_abs_cap_mv, "cache_params": cache_params}
    if CH is not None:
        # added only for lead-subset runs, so existing runs keep their original fingerprints
        settings["leads"] = {"subset": args.leads, "channels": CH, "names": lead_names}
    if args.train_ecgs == "all":
        # added only for all-ECG runs, so index-ECG runs (rebuild1) keep their original fingerprint
        settings["train_ecgs"] = "all"
        settings["train_pool_sha256"] = train_pool_sha256
    if args.augment:            # S2 (a): added only when on
        settings["augment"] = augment_params
    if args.weight_decay:       # S2 (b): added only when > 0
        settings["weight_decay"] = args.weight_decay
        settings["optimizer"] = "AdamW"
        settings["weight_decay_exclude"] = weight_decay_exclude
    if getattr(args, "arch", "resnet") != "resnet":   # architecture: added only when not the default ResNet
        settings["arch"] = args.arch
        settings["arch_params"] = arch_params
    return settings


def build_model(args, n_leads, dropout=None):
    """Compiled model for --arch. The ResNet calls are exactly the pre-CNN ones (the startup smoke model was, and
    is, built without dropout, so pass dropout=0.0). Both architectures are compiled by resnet1d.compile_model."""
    if args.arch == "cnn":
        import cnn1d
        return cnn1d.compile_model(cnn1d.build_cnn1d(n_leads), lr=args.lr, weight_decay=args.weight_decay)
    import resnet1d
    return resnet1d.compile_model(
        resnet1d.build_resnet1d(n_leads, base_filters=args.base_filters,
                                dropout=args.dropout if dropout is None else dropout),
        lr=args.lr, weight_decay=args.weight_decay)


def run_fingerprint(cohort_csv: bytes, settings: dict) -> str:
    return hashlib.sha256(cohort_csv + json.dumps(settings, sort_keys=True).encode()).hexdigest()


def set_seeds(seed):
    random.seed(seed); np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)


def main():
    args = get_args()
    root = Path(args.root).resolve() if args.root else \
        Path(os.environ.get("CAIRED_ROOT", Path(__file__).resolve().parent)).resolve()
    data = Path(args.data).resolve() if args.data else root / "data"
    sys.path.insert(0, str(root / "config"))
    # A smoke run must never share a folder with a real run: its 1-epoch fold models would
    # otherwise be picked up by the resume logic and silently reported as the real models.
    run_id = args.run_id
    if args.smoke and not run_id.endswith("_smoke"):
        run_id = run_id + "_smoke"
    if not args.smoke and run_id.endswith("_smoke"):
        sys.exit(f"run-id {run_id!r} is reserved for smoke runs; choose another for a real run.")
    if args.leads is not None:
        sys.path.insert(0, str(root / "config"))
        import lead_subsets
        if args.leads not in lead_subsets.SUBSETS:
            sys.exit(f"unknown lead subset {args.leads!r}; choose from {sorted(lead_subsets.SUBSETS)}")
        if args.which != "12lead" or args.train_ecgs != "index":
            sys.exit("--leads requires --which 12lead and --train-ecgs index")
        CH = lead_subsets.channels(args.leads)
    else:
        CH = None
    if args.augment and args.train_ecgs != "index":
        sys.exit("--augment is implemented for --train-ecgs index only (S2 is on the index-ECG setup)")
    if args.weight_decay < 0:
        sys.exit("--weight-decay must be >= 0")
    if args.arch == "cnn":
        # everything except the architecture identical to rebuild1. Untested combinations are refused
        bad = [n for n, v in (("--augment", args.augment), ("--weight-decay", args.weight_decay != 0),
                              ("--base-filters", args.base_filters != 64), ("--dropout", args.dropout != 0),
                              ("--leads", args.leads is not None), ("--train-ecgs all", args.train_ecgs != "index"))
               if v]
        if bad:
            sys.exit(f"--arch cnn is run with the rebuild1 recipe only; refusing {bad}")
    out = root / "runs" / run_id / (args.which if args.leads is None else f"leads_{args.leads}")
    prev_cfg = out / "run_config.json"
    if not args.smoke and prev_cfg.exists() and json.loads(prev_cfg.read_text()).get("smoke"):
        sys.exit(f"{out} contains a SMOKE run; refusing to resume a real run there.")
    out.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(out / "train.log"), logging.StreamHandler()],
    )
    log = logging.getLogger("train")
    log.info("root=%s data=%s out=%s which=%s", root, data, out, args.which)

    set_seeds(args.seed)
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try: tf.config.experimental.set_memory_growth(g, True)
        except Exception: pass
    log.info("TF %s | GPUs: %s", tf.__version__, tf.config.list_physical_devices("GPU"))

    import ecg_dataset as ds
    import resnet1d                       # cnn1d is imported only for --arch cnn (cannot affect ResNet runs)
    cnn1d = None
    if args.arch == "cnn":
        import cnn1d
    n_leads = (12 if args.which == "12lead" else 1) if CH is None else len(CH)

    index = ds.build_index(data, which=args.which, cache_root=args.cache_dir, manifest_path=args.manifest)
    a = index.attrs
    log.info("index: %d of %d cohort recordings pass QC (cap %.1f mV) and are cached | "
             "QC exclusions %s | passed QC but uncached %d",
             len(index), a.get("n_total"), a.get("max_abs_cap_mv"), a.get("qc_excluded"),
             a.get("n_dropped_uncached"))
    if len(index) == 0:
        log.error("No usable recordings found. Run notebook 05 (preprocessing) first."); sys.exit(1)
    # A real run must see the whole cohort's QC outcome: anything not genuinely judged by QC
    # (absent from the manifest, raw file missing, transient read/worker error, passed QC but
    # array absent) means preprocessing is incomplete, not that the recording failed QC.
    incomplete = {k: v for k, v in (a.get("qc_excluded") or {}).items()
                  if k in ("not_in_manifest", "no_qc_record", "missing", "read_error") or k.startswith("error")}
    if a.get("n_dropped_uncached"):
        incomplete["passed_qc_but_uncached"] = a["n_dropped_uncached"]
    if incomplete and not args.smoke:
        log.error("preprocessing is incomplete %s - re-run preprocess.py / notebook 05 before training.",
                  incomplete); sys.exit(1)
    exclude_sha = None
    if args.exclude_subjects:
        ex_bytes = Path(args.exclude_subjects).read_bytes()
        exclude_sha = hashlib.sha256(ex_bytes).hexdigest()
        import pandas as pd
        ex_ids = set(pd.read_csv(args.exclude_subjects).subject_id.astype(int))
        n0, c0 = len(index), int(index.cad_chd.sum())
        index = index[~index.subject_id.isin(ex_ids)].reset_index(drop=True)
        log.info("exclude-subjects %s (sha256 %s): %d listed, index %d -> %d recordings, cases %d -> %d",
                 args.exclude_subjects, exclude_sha[:16], len(ex_ids), n0, len(index), c0, int(index.cad_chd.sum()))
    holdout = ds.holdout_frame(index)

    # Fingerprint of exactly what this run trains on and with which settings. A resumed run must
    # match it, so folds can never be trained on different cohorts/caps/hyperparameters and then
    # ensembled together.
    import ecg_preprocess as ep
    cohort_csv = index[["subject_id", "study_id", "split", "cv_fold", "cad_chd"]] \
        .sort_values("subject_id").to_csv(index=False).encode()
    pool = None
    pool_sha = None
    if args.train_ecgs == "all":
        # added only for all-ECG runs, so index-ECG runs (rebuild1) keep their original fingerprint
        pool = ds.build_train_pool_allecg(data, which=args.which, cache_root=args.cache_dir, manifest_path=args.allecg_manifest)
        # Same patients as the primary run (fixed in advance): only patients whose index ECG passes QC.
        # S1 differs only in using their additional ECGs for training.
        n_before = pool.subject_id.nunique()
        pool = pool[pool.subject_id.isin(set(index.subject_id))].reset_index(drop=True)
        pool.attrs["n_patients"] = int(pool.subject_id.nunique())
        log.info("all-ECG pool restricted to index-QC-passing patients: %d -> %d patients", n_before, pool.attrs["n_patients"])
        if set(pool.subject_id) & set(holdout.subject_id):
            log.error("holdout patient in the all-ECG training pool - refusing"); sys.exit(1)
        pool_sha = hashlib.sha256(pool[["subject_id", "study_id", "cv_fold", "cad_chd"]]
                                  .sort_values("study_id").to_csv(index=False).encode()).hexdigest()
        log.info("all-ECG training pool: %d QC-passing ECGs of %d development patients (%d of %d listed ECGs failed QC)",
                 len(pool), pool.attrs["n_patients"], pool.attrs["qc_failed"], pool.attrs["n_list"])
    import augment as aug
    settings = build_settings(
        args, a.get("max_abs_cap_mv"), ep.check_cache_params(args.cache_dir or data / ds.CACHE_SUBDIR),
        resnet1d.INPUT_SCALE_PER_MV, ds.LOADER_WORKERS, CH=CH,
        lead_names=[ep.EXPECT_LEADS[c] for c in CH] if CH is not None else None,
        train_pool_sha256=pool_sha, augment_params=aug.PARAMS,
        weight_decay_exclude=resnet1d.WEIGHT_DECAY_EXCLUDE,
        arch_params=cnn1d.ARCH_PARAMS if args.arch == "cnn" else None)
    fingerprint = run_fingerprint(cohort_csv, settings)
    log.info("S2 options: augment %s | weight_decay %g (%s) | base_filters %d", args.augment, args.weight_decay,
             "AdamW" if args.weight_decay else "Adam", args.base_filters)
    log.info("architecture: %s", args.arch)
    log.info("run fingerprint %s (cohort sha256 %s)", fingerprint[:16], hashlib.sha256(cohort_csv).hexdigest()[:16])

    # --- startup smoke test: build model and run one batch, before any long training ---
    smoke_model = build_model(args, n_leads, dropout=0.0)
    log.info("model params: %d", smoke_model.count_params())
    probe = ds.make_sequence(index.head(min(len(index), args.batch_size)),
                             batch_size=args.batch_size, shuffle=False, channels=CH)
    xb, yb = probe[0]
    pb = smoke_model.predict(xb, verbose=0)
    log.info("smoke: input %s -> output %s (ok)", xb.shape, pb.shape)
    assert xb.shape[1:] == (2500, n_leads) and pb.shape[1] == 1, "shape mismatch in smoke test"

    run_cfg = {"which": args.which, "run_id": run_id, "smoke": bool(args.smoke), "seed": args.seed,
               "n_index": int(len(index)), "qc_excluded": a.get("qc_excluded"),
               "max_abs_cap_mv": a.get("max_abs_cap_mv"),
               "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
               "patience": args.patience, "base_filters": args.base_filters,
               "dropout": args.dropout, "class_weights": args.class_weights, "n_leads": n_leads,
               "holdout_n": int(len(holdout)), "holdout_cases": int(holdout.cad_chd.sum()),
               "fingerprint": fingerprint, "settings": settings,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "resumed": []}
    if exclude_sha:
        run_cfg["exclude_subjects_sha256"] = exclude_sha
    if args.augment:
        run_cfg["augment"] = True
    if args.weight_decay:
        run_cfg["weight_decay"] = args.weight_decay
    if args.arch != "resnet":
        run_cfg["arch"] = args.arch
    if prev_cfg.exists():
        prev = json.loads(prev_cfg.read_text())
        prev_arch = (prev.get("settings") or {}).get("arch", "resnet")
        if prev_arch != args.arch:
            log.error("this folder holds a %s run; refusing to resume it with --arch %s. Use a new --run-id.",
                      prev_arch, args.arch); sys.exit(1)
        if prev.get("fingerprint") != fingerprint:
            log.error("this folder was started with a different cohort/settings (fingerprint %s vs now %s); "
                      "refusing to mix. Use a new --run-id.", str(prev.get("fingerprint"))[:16], fingerprint[:16])
            sys.exit(1)
        run_cfg = prev                                   # keep the original record and log the resume
        run_cfg.setdefault("resumed", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    _atomic_write_text(prev_cfg, json.dumps(run_cfg, indent=2))

    folds = [int(f) for f in args.folds.split(",") if f != ""]
    epochs = 1 if args.smoke else args.epochs
    for f in folds:
        model_path = out / f"fold{f}.keras"
        val_csv = out / f"fold{f}_val_predictions.csv"
        hold_csv = out / f"fold{f}_holdout_predictions.csv"
        done_marker = out / f"fold{f}_complete.json"
        # Resume. fold{f}_complete.json is written only after fit() returns, so it separates a
        # finished model from a ModelCheckpoint left behind by a crash mid-fold.
        #   complete + both predictions -> skip
        #   complete, predictions missing -> reload the finished model, regenerate predictions
        #   model file but not complete -> partial: retrain the fold from scratch
        #   marker without its model file -> incomplete: retrain
        if done_marker.exists():
            mk = json.loads(done_marker.read_text())
            if mk.get("fingerprint") != fingerprint:
                log.error("fold %d marker has fingerprint %s, run is %s - refusing to mix.",
                          f, str(mk.get("fingerprint"))[:16], fingerprint[:16]); sys.exit(1)
        complete = done_marker.exists() and model_path.exists()
        if complete and val_csv.exists() and hold_csv.exists():
            log.info("fold %d: complete with predictions, skipping", f); continue
        if not complete and (model_path.exists() or done_marker.exists()):
            log.warning("fold %d: incomplete fold (model %s, marker %s) - retraining from scratch "
                        "(old files kept as *.partial)", f, model_path.exists(), done_marker.exists())
            tag = time.strftime("%Y%m%d-%H%M%S")
            for stale in (model_path, done_marker, val_csv, hold_csv, out / f"fold{f}_history.csv"):
                if stale.exists():
                    stale.rename(stale.with_name(f"{stale.name}.{tag}.partial"))
        train_df, val_df = ds.split_frames(index, f)
        if pool is not None:
            train_df = pool[pool.cv_fold != f].reset_index(drop=True)      # all ECGs of the other folds' patients
            assert not set(train_df.subject_id) & set(val_df.subject_id), "validation patient in training pool"
            assert not set(train_df.subject_id) & set(holdout.subject_id), "holdout patient in training pool"
        if args.smoke:
            if pool is not None:
                keep = train_df.subject_id.drop_duplicates().head(256)
                train_df = train_df[train_df.subject_id.isin(keep)].reset_index(drop=True)
            else:
                train_df = train_df.head(256)
            val_df = val_df.head(128)
        cw = ds.class_weights(train_df.cad_chd) if args.class_weights == "balanced" else None
        n_tr_pat = train_df.subject_id.nunique()
        log.info("fold %d: train %d ECGs of %d patients (%.1f%% pos patients) val %d | class_weights %s | train_ecgs %s",
                 f, len(train_df), n_tr_pat, 100*train_df.drop_duplicates("subject_id").cad_chd.mean(), len(val_df),
                 {k: round(v, 3) for k, v in cw.items()} if cw else "none", args.train_ecgs)
        tf.keras.utils.set_random_seed(args.seed + f)   # per-fold init (close, not bit-identical: cuDNN is non-deterministic)
        if pool is not None:
            tr = ds.make_patient_sampled_sequence(train_df, batch_size=args.batch_size, seed=args.seed + f, channels=CH)
        else:
            tr = ds.make_sequence(train_df, batch_size=args.batch_size, shuffle=True, seed=args.seed + f, channels=CH,
                                  augment=args.augment)   # the only augmented sequence (training)
        va = ds.make_sequence(val_df, batch_size=args.batch_size, shuffle=False, channels=CH)
        if complete:
            log.info("fold %d: finished model present but predictions missing - reloading, not retraining", f)
            model = tf.keras.models.load_model(model_path)
        else:
            model = build_model(args, n_leads)
            cbs = [
                tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                                 patience=args.patience, restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_auc", mode="max",
                                                   save_best_only=True),
                tf.keras.callbacks.CSVLogger(str(out / f"fold{f}_history.csv")),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max",
                                                     factor=0.3, patience=max(3, args.patience // 3)),
            ]
            hist = model.fit(tr, validation_data=va, epochs=epochs, class_weight=cw, callbacks=cbs, verbose=2)
            # EarlyStopping(restore_best_weights) leaves the best weights in memory. Save them
            # explicitly so the file always matches the model used for the predictions below.
            model.save(model_path)
            vh = [v for v in hist.history.get("val_auc", []) if np.isfinite(v)]
            _atomic_write_text(done_marker, json.dumps({
                "fold": f, "fingerprint": fingerprint, "epochs_run": len(hist.history.get("val_auc", [])),
                "best_epoch": int(np.argmax(vh)) + 1 if vh else None,
                "best_val_auc": float(np.max(vh)) if vh else None,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))

        def predict_frame(df, tag):
            seq = ds.make_sequence(df, batch_size=args.batch_size, shuffle=False, channels=CH)
            prob = model.predict(seq, verbose=0).ravel()
            o = df[["subject_id", "study_id", "cad_chd"]].copy()
            o["y_prob"] = prob
            _atomic_write_text(out / f"fold{f}_{tag}.csv",
                               o.rename(columns={"cad_chd": "y_true"}).to_csv(index=False))

        predict_frame(val_df, "val_predictions")       # OOF, for threshold selection
        predict_frame(holdout, "holdout_predictions")  # per-fold holdout, for the ensemble
        log.info("fold %d done -> %s", f, model_path.name)

    log.info("all requested folds complete for %s", args.which)


if __name__ == "__main__":
    main()
