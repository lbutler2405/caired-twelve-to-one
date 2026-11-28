# CAIRED dashboard

This is a proof of concept for the CAIRED paper. A doctor uploads an ECG and gets back a short PDF report with the
result of the 12-lead and Lead I models, a comparison with age and sex, recording checks and the Grad-CAM map. It is
for research use only. It is not a medical device and should not be used to make clinical decisions.

The models were trained on MIMIC-IV under the PhysioNet Credentialed Health Data License. The weights are not part of
this repository and are not served by the app. The app runs on the machine that holds them, and the code is public
in line with the licence.

## What it does with an upload

The file is read in memory. Only the signal, the sampling rate, the lead names, age in whole years and sex are kept.
Names, dates of birth, recording dates and times, device fields, free-text header comments and the file name are
dropped as the file is read. The report lists the kinds of field removed but never their content, and columns of a CSV
file that are not leads are only counted. WFDB files have to be read from disk by the wfdb package. They are written to
a private temporary folder (in RAM where the system has one) and deleted straight after. Nothing is stored and the
server log holds only the request line, status and duration.

The signal then goes through the same steps as in training. A 10-s window is taken (from 2 s when the recording is long
enough, as for the handheld recordings in the paper), band-pass filtered at 0.5 to 40 Hz with a zero-phase fourth-order
Butterworth filter, checked for flat leads and amplitudes above 10 mV and resampled to 250 Hz. Each of the five fold
models gives a probability that is recalibrated with its own Platt map. The result is the mean of the five, compared
with the mean of the five development Youden thresholds. Age and sex use the logistic models fitted on the development
patients, with and without the ECG score. A 12-lead upload runs both models. A single-lead upload runs the Lead I model.
The sensitivity, specificity and predictive values printed in the report are those of this rule in the holdout
patients.

The flags in the report come from the paper. They cover reversed polarity, a signal too small to be in millivolts,
noise, irregular rhythm, recordings from handheld devices, results close to the threshold (using the test-retest
results) and results that change between 10-s windows of a long recording. Noise is measured with the template SNR
used to calibrate the robustness analysis (config/stress_device.py), whose median was 17.0 dB in clean hospital ECGs and
5.7 dB in the handheld recordings of the PhysioNet/CinC 2017 Challenge. When a flag asks for a repeat recording the
result is greyed out.

## Formats

WFDB records (.hea with its .dat, or both in a .zip), CSV files with lead names in the first row (comma, semicolon or
tab separated, and a time column in seconds or milliseconds gives the sampling rate), a single column without a header
taken as Lead I, Apple Watch ECG exports and PhysioNet/CinC 2017 .mat files. At least 10 s of recording and Lead I are
needed, sampled at 100 to 2,000 Hz, and recordings longer than 10 minutes are refused.

## Running it

It needs Python 3.12 with the packages in requirements.txt (the same versions as the analysis), the project's config
folder one level up and the trained runs in runs/rebuild1. Inference runs on the CPU, using four threads by default
(CAIRED_THREADS), and takes 10 to 20 s. The models are loaded when the server starts.

    cd dashboard
    python -m caired_dash.server

The page is then at http://127.0.0.1:8765 and /healthz says when the models are ready. The server listens on this
machine only and answers only to its own host names. For access from elsewhere it should sit behind an
access-controlled tunnel that requires a named login and uses TLS, with the tunnel's host name added to
CAIRED_DASH_HOSTNAMES. CAIRED_DASH_USER and CAIRED_DASH_PASSWORD add basic authentication as a second layer.
deploy/caired-dashboard.service is a systemd unit for running it as a service. Edit the paths and user first.

The app needs two things that are not in this repository, the trained runs (runs/rebuild1) and
params/caired_params.json with the recalibration and age and sex coefficients. Both are derived from MIMIC-IV and are
available from the corresponding author on request to researchers with PhysioNet credentialed access. Anyone with the
data and a trained run can rebuild the parameter file with export_params.py, which refits these models with the same
code as the evaluation and checks them against the saved results.

The reader tests in tests/ run without the weights, and the layout test needs the parameter file (python -m unittest discover -s tests). tests/check_against_holdout.py
checks on this machine that the app reproduces the stored predictions of the fold models for a sample of holdout ECGs
(largest difference below 1e-4).

## Examples

examples/make_examples.py builds the example uploads from open data. These are two records of the PTB Diagnostic ECG
Database and two recordings of the PhysioNet/Computing in Cardiology Challenge 2017 (both ODC-By 1.0), plus synthetic
watch exports with made-up identifiers to test the anonymisation. examples/run_examples.py makes a report for each.
No MIMIC data is used for the examples.
