# CAIRED

Analysis code for the paper *Lead I versus the 12-Lead Electrocardiogram for Deep Learning Detection of Coded Coronary Heart Disease in Hospital Patients* (Borg, Scerri and Butler,
Electronics, 2026).

We trained the same one-dimensional residual network twice on MIMIC-IV-ECG, once on the full 12-lead ECG and once on
Lead I alone. The two models differ only in the number of input channels. Everything else (patients, folds,
preprocessing, training and evaluation) is shared, so any difference between them comes from the leads.

## What is not here

There is no data in this repository. That means no MIMIC waveforms or clinical tables and nothing derived from them,
such as cohort or label files, splits, caches, predictions or notebook outputs. The trained model weights are not here
either. They were trained on credentialed data and are available from the corresponding author on request to
researchers with PhysioNet credentialed access to MIMIC-IV.

Anyone running the code needs their own access to the data through PhysioNet.

## Data

- MIMIC-IV version 3.1 (credentialed access, https://doi.org/10.13026/kpb9-mt58). Only the `hosp` module is used
  (`patients`, `admissions`, `diagnoses_icd`, `d_icd_diagnoses` and `procedures_icd`).
- MIMIC-IV-ECG version 1.0 (open access, https://doi.org/10.13026/4nqg-sb35), with `record_list.csv` and
  `machine_measurements.csv`. Unpacked it takes about 152 GB.
- For the robustness analysis only, the MIT-BIH Noise Stress Test Database and the training set of the
  PhysioNet/Computing in Cardiology Challenge 2017.
- For an exploratory external check that is not part of the paper, the PTB Diagnostic ECG Database
  and the Chongqing acute coronary syndrome data set.

The code expects this layout under `data/`, which git ignores.

```
data/raw/mimic-iv-3.1/hosp/*.csv.gz
data/raw/mimic-iv-ecg-diagnostic-electrocardiogram/{files/,record_list.csv,machine_measurements.csv}
data/raw/nstdb/
data/raw/cinc2017/training2017/
data/external/ptbdb/ptb-diagnostic-ecg-database-1.0.0/
data/external/chongqing/
```

Scripts find the repository from `CAIRED_ROOT` (by default the folder above the script) and the data from
`CAIRED_DATA` (by default `<root>/data`).

## Environment

We used Python 3.12 with TensorFlow 2.20 and Keras 3.12 on Ubuntu, with one RTX 4090 (24 GB), 24 CPU cores and 62 GB
of RAM. The preprocessing cache needs about 25 GB. Training the two primary models (five folds each) took about five
and a half hours. The full set of experiments in the paper took several GPU days.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r env/requirements-rebuild.txt
```

`env/venv-freeze-20261118.txt` is the full list of packages we had installed. If TensorFlow does not see the GPU,
install `tensorflow[and-cuda]==2.20.0` instead.

## Layout

| Path | Contents |
|---|---|
| `config/` | The analysis logic, imported by every script. Phenotype code lists, the index-ECG rule, preprocessing and quality control, the networks, statistics, the evaluation, Grad-CAM and the robustness simulations. |
| `notebooks/` | Cohort, labels, splits, care setting and preprocessing checks (outputs removed). |
| top level | Preprocessing, training, evaluation and the main analysis scripts. |
| `scripts/` | Cohort builders for the all-ECG analysis and the calibration of the robustness simulations. |
| `checks/` | Later analyses and the figure scripts, each in a folder named by the date it was run. |
| `dashboard/` | A local proof-of-concept that turns an uploaded ECG into a short report (see its README). |
| `env/` | Requirements. |

## Running the analysis

Run everything from the repository root with the environment active. The evaluation scripts are meant to run once
and will not overwrite their output.

1. Cohort, labels and splits. Run notebooks (notebook 02, an audit of an earlier version of the labels, is not
   included) `01_phenotype_definitions`, `03_rebuild_cohort_labels_splits` and
   `04_ecg_care_setting`. They select adults with their most recent ECG, label CAD/CHD as ICD-9-CM 410-414 or
   ICD-10-CM I20-I25 in any encounter and split patients into five folds and a 20% holdout (seed 20261116).
2. Preprocessing. `python preprocess.py` filters every ECG at 0.5 to 40 Hz, checks it, resamples it to 250 Hz and
   caches it. It can be stopped and restarted. Notebook `05_ecg_preprocessing_qc` summarises the checks.
3. Primary models.
   ```bash
   python train.py --which 12lead --run-id rebuild1 --smoke    # quick check of the pipeline
   python train.py --which 12lead --run-id rebuild1
   python train.py --which lead1  --run-id rebuild1
   ```
   Training resumes fold by fold. Each run folder records exactly which patients and settings it used and refuses to
   resume with different ones.
4. Holdout evaluation. `python evaluate_holdout.py --run-id rebuild1`, then `python run_paper_analyses.py --run-id
   rebuild1` for agreement, subgroups, the cross-condition analysis, the incremental value and the cohort table.
5. Further analyses.

| Analysis | Commands |
|---|---|
| All time-consistent ECGs | `scripts/build_allecg_cohort.py`, `scripts/build_allecg_eligible.py`, `preprocess.py --cohort-file data/metadata/allecg_trainval_ecgs_eligible.csv --manifest data/metadata/ecg_qc_manifest_allecg_trainval.csv`, `train.py --which {12lead,lead1} --run-id allecg1 --train-ecgs all`, `evaluate_holdout.py --run-id allecg1`, `compare_s1.py` |
| Lead subsets | `train.py --which 12lead --leads <subset> --run-id leads1` for each subset in `config/lead_subsets.py`, then `evaluate_leads.py`. Second seeds with `--run-id leads1_seed2 --seed 20271116`, then `evaluate_leads_secondary.py --part seeds` and `--part occlusion` |
| Robustness | in this order, `scripts/stress_reference_power.py`, `run_stress_test.py`, `scripts/stress_calibration_cinc.py`, `run_stress_device.py`, `run_stress_device_a3.py`, `run_stress_pair.py`, `scripts/figure_stress_device.py` |
| Grad-CAM, occlusion and randomisation | `run_gradcam.py --run-id rebuild1`, `run_xai.py --part {statements,focality,occlusion,randomisation}` |
| Training changes on the first fold | `train.py ... --folds 0 --augment` and `train.py ... --folds 0 --base-filters 32 --weight-decay 1e-4` |
| Smaller network | `train.py --which {12lead,lead1} --run-id cnn1 --arch cnn`, `evaluate_holdout.py --run-id cnn1`, `compare_cnn.py` |
| Retraining without infarction | `checks/2026-11-26_step56_nomi_training/build_exclusion.py`, `train.py ... --run-id nomi1 --exclude-subjects ...` and the size-matched control `--run-id sizectl1`, then `checks/2026-11-26_step56_nomi_training/analyse_nomi.py` |
| Further analyses | `analyse_discordant.py`, `analyse_posthoc.py --run-id rebuild1`, `checks/2026-11-26_step61_further_analyses/run_gaps.py`, `checks/2026-11-26_step62_gpu_extras/run_extras.py` and the scripts in `checks/` for structural disease, age as a reference and ensemble recalibration |
| External check (exploratory, not in the paper) | `checks/2026-11-25_step50_external_poc/build_labels.py`, then `run_external_poc.py` |
| Figures | the `make_*_figure.py` scripts in `checks/`, after the analyses they plot. They write to `figures/`. |

Small tests of the smaller network are in `checks/2026-11-23_step31_cnn/`, and the dashboard has its own in
`dashboard/tests/`.

## Citing

Please cite the paper (see `CITATION.cff`) and the data.

- Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. Sci Data
  2023;10:1.
- Johnson A, Bulgarelli L, Pollard T, et al. MIMIC-IV (version 3.1). PhysioNet 2024. doi:10.13026/kpb9-mt58
- Gow B, Pollard T, Nathanson LA, et al. MIMIC-IV-ECG. Diagnostic Electrocardiogram Matched Subset (version 1.0).
  PhysioNet 2023. doi:10.13026/4nqg-sb35
- Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation
  2000;101(23):e215-e220.
- Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors. Computers in Cardiology 1984;11:381-384.
- Clifford GD, Liu C, Moody B, et al. AF classification from a short single lead ECG recording. The PhysioNet/Computing
  in Cardiology Challenge 2017. Computing in Cardiology 2017;44.

## Licence

The code is released under the licence in `LICENSE`. It gives no rights to MIMIC-IV, MIMIC-IV-ECG or any other data,
which stay under their own PhysioNet licences and data use agreements.
