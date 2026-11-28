"""
ecg_dataset.py. Data indexing and batching for training.

Maps the rebuilt splits to cached preprocessed arrays and serves batches. The index
building and array loading are plain pandas/numpy (testable without TensorFlow), and the
Keras Sequence wrapper is imported lazily.

Design.
  * One row per cohort patient, from the rebuilt splits + labels.
  * A recording is used only if the QC manifest (re-judged at the current amplitude cap via
    ecg_preprocess.qc_decision) says it passes and its cached array exists. The manifest must
    have been built with the current preprocessing parameters (cache_params_sha).
  * Fold selectors give train/val for each CV fold and the held-out test set, all at
    the patient level (no subject in two partitions).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

CACHE_SUBDIR = "cache/preproc_250hz_bp0p5_40_mv"   # 4th-order sos, even 2-s pad, mV (no z-score)


def cache_path(cache_root: Path, which: str, study_id) -> Path:
    return Path(cache_root) / which / str(study_id)[:2] / f"{study_id}.npy"


MANIFEST_REL = "metadata/ecg_qc_manifest_rebuilt.csv"
LOADER_WORKERS = 4   # thread workers for EcgSequence (order-preserving, see make_sequence)


def build_index(data_dir, which: str = "12lead", require_cached: bool = True,
                cache_root=None, manifest_path=None) -> pd.DataFrame:
    """Join splits + labels + QC to cache paths. which in {'12lead','lead1'}.

    A recording is used only if it passes QC: the manifest's stored metrics are re-judged
    with ecg_preprocess.qc_decision at the current MAX_ABS_MV (so a changed cap takes
    effect without re-processing), and its cached array must exist. Both models share the
    same QC (a recording is cached only if all 12 leads pass), so the 12-lead and Lead I
    cohorts are the same patients.
    """
    import ecg_preprocess as ep
    data = Path(data_dir)
    cache_root = Path(cache_root) if cache_root else data / CACHE_SUBDIR
    manifest_path = Path(manifest_path) if manifest_path else data / MANIFEST_REL
    ep.check_cache_params(cache_root)            # refuse a cache built with other parameters
    splits = pd.read_csv(data / "splits/cad_chd_rebuilt/subject_split_assignments_cad_chd_rebuilt.csv")
    labels = pd.read_csv(data / "metadata/cohort_rebuilt_labels.csv",
                         usecols=["subject_id", "study_id"])
    idx = splits.merge(labels, on="subject_id", how="left")
    missing_study = int(idx.study_id.isna().sum())
    if missing_study:
        raise ValueError(f"{missing_study} split subjects have no study_id in the labels file; "
                         "splits and cohort_rebuilt_labels.csv are out of sync.")
    if not manifest_path.exists():
        raise FileNotFoundError(f"QC manifest {manifest_path} not found - run notebook 05 first.")
    man = pd.read_csv(manifest_path)
    want_sha = ep.cache_params_sha()
    if "cache_params_sha" not in man or set(man.cache_params_sha.dropna().astype(str)) != {want_sha}:
        raise ValueError(f"QC manifest {manifest_path} was not built with the current preprocessing "
                         f"parameters (expected cache_params_sha {want_sha}); re-run preprocess.py.")
    man = ep.apply_qc(man)
    if man.study_id.duplicated().any():
        raise ValueError(f"{int(man.study_id.duplicated().sum())} duplicated study_ids in {manifest_path}")
    if idx.study_id.duplicated().any() or idx.subject_id.duplicated().any():
        raise ValueError("splits/labels contain duplicated subjects or study_ids")
    n_total = len(idx)
    idx = idx.merge(man[["study_id", "ok", "reason"]], on="study_id", how="left")
    idx["reason"] = idx.reason.fillna("not_in_manifest")
    qc_counts = idx.loc[idx.ok != True, "reason"].value_counts().to_dict()
    idx = idx[idx.ok == True].drop(columns=["ok", "reason"])
    idx["npy"] = [cache_path(cache_root, which, s) for s in idx.study_id]
    n_uncached = 0
    if require_cached:
        exists = np.fromiter((p.exists() for p in idx.npy), dtype=bool, count=len(idx))
        n_uncached = int((~exists).sum())
        idx = idx[exists]
    idx = idx.reset_index(drop=True)
    idx.attrs.update(n_total=n_total, qc_excluded=qc_counts, n_dropped_uncached=n_uncached,
                     max_abs_cap_mv=ep.MAX_ABS_MV)
    return idx


def split_frames(index: pd.DataFrame, fold: int):
    """Return (train_df, val_df) for a CV fold: val = that fold, train = other dev folds."""
    dev = index[index.split == "trainval"]
    train = dev[dev.cv_fold != fold].reset_index(drop=True)
    val = dev[dev.cv_fold == fold].reset_index(drop=True)
    return train, val


def holdout_frame(index: pd.DataFrame) -> pd.DataFrame:
    return index[index.split == "test"].reset_index(drop=True)


def class_weights(y) -> dict:
    """Balanced class weights {0: w0, 1: w1}."""
    y = np.asarray(y); n = len(y); n1 = int(y.sum()); n0 = n - n1
    if n0 == 0 or n1 == 0:
        return {0: 1.0, 1: 1.0}
    return {0: n / (2.0 * n0), 1: n / (2.0 * n1)}


def load_array(path) -> np.ndarray:
    return np.load(path).astype("float32")


def make_sequence(index_df, batch_size=64, shuffle=True, seed=0, channels=None, augment=False):
    """Return a keras.utils.Sequence yielding (X, y). Imported lazily. channels: optional list of channel
    indices to keep (lead-subset study). None keeps all channels (unchanged behaviour).
    augment: S2 candidate (a), training only (config/augment.py). Default False = unchanged behaviour.
    Allowed only with shuffle=True (the training sequence), so validation/holdout/prediction sequences
    can never be augmented. The augmentation draws come from augment.batch_rng(seed, epoch, batch), a
    stream separate from the shuffle rng, so the shuffle order is identical with and without it."""
    from tensorflow import keras
    if augment:
        if not shuffle:
            raise ValueError("augment=True is for the training sequence only (requires shuffle=True)")
        import augment as aug

    class EcgSequence(keras.utils.Sequence):
        def __init__(self, df, batch_size, shuffle, seed):
            # 4 loader threads (not processes): Keras' OrderedEnqueuer keeps batch order and the
            # on_epoch_end shuffle deterministic, and the threads overlap disk reads with GPU compute.
            super().__init__(workers=LOADER_WORKERS, use_multiprocessing=False)
            self.paths = df.npy.to_numpy()
            self.y = df.cad_chd.to_numpy().astype("float32")
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.seed = seed
            self.rng = np.random.default_rng(seed)
            self.order = np.arange(len(self.paths))
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(self.paths) / self.batch_size))

        def __getitem__(self, i):
            sl = self.order[i * self.batch_size:(i + 1) * self.batch_size]
            X = np.stack([load_array(self.paths[j]) for j in sl], axis=0)
            if channels is not None:
                X = np.ascontiguousarray(X[:, :, channels])
            if augment:
                X = aug.augment_batch(X, aug.batch_rng(self.seed, self.epoch, i))
            return X, self.y[sl].reshape(-1, 1)   # (B,1) to match the Dense(1) output exactly

        def on_epoch_end(self):
            # epoch counts completed on_epoch_end calls (0 after __init__) and is used only by augmentation.
            # Keras stops the loader threads before calling on_epoch_end, so no batch sees a mixed epoch.
            self.epoch = getattr(self, "epoch", -1) + 1
            if self.shuffle:
                self.rng.shuffle(self.order)

    return EcgSequence(index_df, batch_size, shuffle, seed)


# ----------------------------------------------------------------------------- S1: all-ECG training
ALLECG_LIST_REL = "metadata/allecg_trainval_ecgs_eligible.csv"   # S1: time-consistent list
ALLECG_MANIFEST_REL = "metadata/ecg_qc_manifest_allecg_trainval.csv"


def build_train_pool_allecg(data_dir, which: str = "12lead", cache_root=None, manifest_path=None) -> pd.DataFrame:
    """S1 (secondary analysis). Every QC-passing ECG of development patients, for
    training only (validation and holdout always use build_index, i.e. the index ECG). One row per
    ECG with subject_id, study_id, cv_fold, cad_chd (patient-level label) and npy path.
    Refuses holdout patients, duplicate ECGs, a manifest built with other preprocessing parameters,
    and any ECG of the list missing from the manifest. QC-passing ECGs must all be cached."""
    import ecg_preprocess as ep
    data = Path(data_dir)
    cache_root = Path(cache_root) if cache_root else data / CACHE_SUBDIR
    manifest_path = Path(manifest_path) if manifest_path else data / ALLECG_MANIFEST_REL
    ep.check_cache_params(cache_root)
    lst = pd.read_csv(data / ALLECG_LIST_REL, usecols=["subject_id", "study_id", "cv_fold", "cad_chd"])
    splits = pd.read_csv(data / "splits/cad_chd_rebuilt/subject_split_assignments_cad_chd_rebuilt.csv")
    test = set(splits.loc[splits.split == "test", "subject_id"])
    if set(lst.subject_id) & test:
        raise ValueError("all-ECG list contains holdout patients")
    chk = lst.drop_duplicates("subject_id").merge(splits, on="subject_id", suffixes=("", "_s"), validate="1:1")
    if not ((chk.cv_fold == chk.cv_fold_s) & (chk.cad_chd == chk.cad_chd_s) & (chk.split == "trainval")).all():
        raise ValueError("all-ECG list disagrees with the splits file (fold/label/split)")
    if not lst.study_id.is_unique:
        raise ValueError("duplicate ECGs in the all-ECG list")
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found - run preprocess.py --cohort-file {ALLECG_LIST_REL}")
    man = pd.read_csv(manifest_path)
    if "cache_params_sha" not in man or set(man.cache_params_sha.dropna().astype(str)) != {ep.cache_params_sha()}:
        raise ValueError("all-ECG manifest was built with other preprocessing parameters")
    if man.study_id.duplicated().any() or set(lst.study_id) - set(man.study_id):
        raise ValueError("all-ECG manifest is incomplete or has duplicates - re-run preprocessing")
    bad = man[~man.status.isin(["processed", "cached"])]
    if len(bad):
        raise ValueError(f"{len(bad)} ECGs not processed in the all-ECG manifest: {bad.status.value_counts().to_dict()}")
    man = ep.apply_qc(man)
    pool = lst.merge(man[["study_id", "ok"]], on="study_id", validate="1:1")
    qc_failed = int((~pool.ok).sum())
    pool = pool[pool.ok].drop(columns="ok").reset_index(drop=True)
    pool["npy"] = [cache_path(cache_root, which, s) for s in pool.study_id]
    missing = int((~np.fromiter((p.exists() for p in pool.npy), bool, len(pool))).sum())
    if missing:
        raise ValueError(f"{missing} QC-passing ECGs have no cached array - preprocessing incomplete")
    pool.attrs.update(n_list=int(len(lst)), qc_failed=qc_failed, n_patients=int(pool.subject_id.nunique()))
    return pool


def make_patient_sampled_sequence(pool_df, batch_size=64, seed=0, channels=None):
    """Training sequence that, every epoch, draws one random ECG per patient from pool_df (rows =
    ECGs), then shuffles the patients. Epoch length = number of patients. Reproducible given seed."""
    from tensorflow import keras

    class PatientSampledSequence(keras.utils.Sequence):
        def __init__(self, df, batch_size, seed):
            super().__init__(workers=LOADER_WORKERS, use_multiprocessing=False)
            g = df.groupby("subject_id", sort=True)
            self.subjects = np.array(list(g.groups.keys()))
            self.paths = [df.loc[idx, "npy"].to_numpy() for idx in g.groups.values()]
            ylab = g.cad_chd.agg(["min", "max"])
            if (ylab["min"] != ylab["max"]).any():
                raise ValueError("a patient has inconsistent labels across ECGs")
            self.y = ylab["max"].to_numpy().astype("float32")
            self.batch_size = batch_size
            self.rng = np.random.default_rng(seed)
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(self.subjects) / self.batch_size))

        def __getitem__(self, i):
            sl = self.order[i * self.batch_size:(i + 1) * self.batch_size]
            X = np.stack([load_array(self.choice[j]) for j in sl], axis=0)
            if channels is not None:
                X = np.ascontiguousarray(X[:, :, channels])
            return X, self.y[sl].reshape(-1, 1)

        def on_epoch_end(self):
            self.choice = np.array([p[self.rng.integers(len(p))] for p in self.paths], dtype=object)
            self.order = self.rng.permutation(len(self.subjects))

    return PatientSampledSequence(pool_df, batch_size, seed)
