# Aviation Message Severity Classification from Noisy Whisper ASR

This project builds and evaluates a 3-class aviation message severity classifier:

- `NORMAL`
- `URGENCY`
- `DISTRESS`

The model is trained on noisy Whisper transcripts generated from synthetic multi-speaker audio.

## Current Status

Implemented in the repository:

1. Script generation
2. Split generation
3. Synthetic audio generation
4. Whisper ASR export
5. Mandatory baselines:
   - keyword rules (`mayday` / `pan pan`)
   - TF-IDF + Logistic Regression
6. Transformer training (`xlm-roberta-base`)
7. Evaluation and reporting (operational metrics + confusion matrices)
8. Live microphone demo UI


Manual/outside automation:

- Labeling of the `error type` column in `outputs/reports/error_analysis.md`.
- Final report PDF and demo video packaging.

## Repository Layout

```text
run.sh                                # entrypoint: sets up env and runs dataset/train/eval/demo stages
src/
  resources/
    scripts.jsonl                      # seed script bank
  datasets/
    generate_scripts.py                # script expansion to target size
    make_splits.py                     # train/val/test split files
    generate_audio_messages.py         # synthetic audio generation
    run_whisper_asr.py                 # ASR + transcript/dataset export
  make_dataset.py                      # one-command dataset pipeline + checks
  train.py                             # baselines + transformer orchestration
  eval.py                              # combined evaluation/report generation
  demo.py                              # real-time mic -> Whisper -> classifier UI
  train/
    train_keyword_baseline.py          # keyword-rule baseline (mayday/pan-pan) training + eval artifacts
    train_baseline.py                  # TF-IDF + Logistic Regression baseline training/evaluation
    train_llm.py                       # Transformer fine-tuning/evaluation pipeline (best model + metrics)
    loss_curve_artifacts.py            # utilities to export training log history and loss curve files
    plot_results.py                    # renders an SVG confusion matrix from the latest transformer run CSV

data/
  scripts/
    scripts_1000.jsonl                 # expanded clean-text script corpus (id, severity, template/group metadata)
  splits/
    train_ids.txt                      # training split IDs (one example id per line)
    val_ids.txt                        # validation split IDs (one example id per line)
    test_ids.txt                       # test split IDs (one example id per line)
    split_assignments.jsonl            # canonical id -> split mapping used by downstream stages
  audio/
    train/*.wav                        # synthesized training audio files
    val/*.wav                          # synthesized validation audio files
    test/*.wav                         # synthesized test audio files
    audio_manifest.jsonl               # per-example audio generation metadata (voice, effects, status, path)
    generation_report.json             # aggregate audio generation settings, counts, and failures
  whisper/
    transcripts.jsonl                  # per-audio Whisper transcripts with metadata and processing status
    dataset_whisper.jsonl              # generate ASR dataset from Whisper
    segments/                          # per-example Whisper segment JSON files (timestamps + text chunks)
    asr_report.json                    # aggregate ASR configuration, throughput, and failure summary
  dataset.jsonl                        # checked dataset used to train the models
  dataset_checks.json                  # dataset integrity/consistency checks

models/
  whisper/                             # local Whisper model cache used by dataset and demo commands

outputs/
  baselines/
    keyword/run_*/                     # timestamped keyword baseline runs (metrics, confusion matrix, predictions)
    tfidf_lr/run_*/                    # timestamped TF-IDF+LR baseline runs (metrics, confusion matrix, predictions)
  transformer/
    run_*/                             # timestamped transformer runs (trainer state, best model, metrics, curves)
  reports/
    metrics.json                       # consolidated cross-model metrics and delta comparisons
    confusion_matrix.png               # combined confusion-matrix visualization across evaluated models
    error_analysis.md                  # sampled model mistakes table for manual error analysis
```

## Requirements

- Python `>=3.12`
- `pip` (for installing `requirements.txt`, auto-handled by `run.sh`)
- `ffmpeg` available in `PATH`
- TTS backend for audio generation:
  - macOS: `say` (used by `--tts-backend auto` when available)
  - cross-platform: `pyttsx3`

## Setup

The virtual environment is created automatically by `run.sh`.

On macOS, ensure certificates and `ffmpeg` are available:
```bash
open /Applications/Python\ 3.*/Install\ Certificates.command
brew update
brew install ffmpeg
```

You can set up the venv by yourself with:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

## Troubleshooting

If you get:
```
urllib.error.URLError: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate in certificate chain (_ssl.c:1077)>
[...]
RuntimeError: Failed to download/load Whisper model due to TLS verification errors.
Try one of:
  1) --ca-bundle /path/to/your/company-ca.pem
  2) export SSL_CERT_FILE=/path/to/your/company-ca.pem
  3) --allow-insecure-model-download (last resort)
```

Then run this again:
```
open /Applications/Python\ 3.*/Install\ Certificates.command
```

## Quick start

For the default `full` pipeline `create venv -> make dataset -> train -> eval -> demo`, run:

```bash
./run.sh
```

To select a stage explicitly, run:

```bash
./run.sh [dataset|train|eval|demo|all|full]
```

To print the built-in usage help, run:

```bash
./run.sh --help
```

Options:

- `dataset`: scripts -> splits -> audio -> Whisper -> `data/dataset.jsonl` + checks
- `train`: keyword baseline + TF-IDF baseline + transformer training (without eval)
- `eval`: consolidated reports under `outputs/reports`
- `demo`: live mic UI
- `all`: `make dataset -> train -> eval` (`train`/`eval` may be skipped if trained models already exist)
- `full`: `make dataset -> train -> eval -> demo` (`train`/`eval` may be skipped if trained models already exist; interactive, blocks until UI is closed)

## Direct Commands

### 1) Build Dataset

```bash
.venv/bin/python src/make_dataset.py \
  --scripts-jsonl data/scripts/scripts_1000.jsonl \
  --splits-dir data/splits \
  --audio-root data/audio \
  --whisper-out-dir data/whisper \
  --dataset-jsonl data/dataset.jsonl \
  --checks-report data/dataset_checks.json \
  --total 1000 --train 700 --val 150 --test 150 \
  --seed 42 \
  --tts-backend auto \
  --num-speakers 3 \
  --rate-min 155 --rate-max 210 \
  --noise-snr-db 25 \
  --split-isolated-speakers \
  --english-only \
  --whisper-backend whisper \
  --whisper-model small \
  --whisper-language en \
  --ignore-missing-audio
```

If model download fails with TLS/certificate errors (common on corporate/intercepted networks), add one of:

```bash
--whisper-ca-bundle /path/to/company-ca.pem
```

or, as last resort:

```bash
--whisper-insecure-model-download
```

### 2) Train Baselines + Transformer

```bash
.venv/bin/python src/train.py \
  --dataset-jsonl data/dataset.jsonl \
  --train-ids data/splits/train_ids.txt \
  --val-ids data/splits/val_ids.txt \
  --test-ids data/splits/test_ids.txt \
  --baseline-output-dir outputs/baselines \
  --transformer-output-dir outputs/transformer \
  --num-epochs 5 \
  --train-batch-size 16 \
  --use-class-weights \
  --save-test-predictions \
  --skip-eval
```

The repository pipeline trains from `data/dataset.jsonl`, the canonical dataset written by `src/make_dataset.py`.
`src/train.py` also accepts `data/whisper/dataset_whisper.jsonl` if you want to work directly from the raw ASR export.

### 3) Build Reports

```bash
.venv/bin/python src/eval.py \
  --keyword-baseline-runs-root outputs/baselines/keyword \
  --tfidf-baseline-runs-root outputs/baselines/tfidf_lr \
  --transformer-runs-root outputs/transformer \
  --out-dir outputs/reports
```

### 4) Run Live Demo

```bash
.venv/bin/python src/demo.py \
  --backend auto \
  --model small.en \
  --language en \
  --whisper-cache-dir models/whisper \
  --context-seconds 10 \
  --decode-window-seconds 3 \
  --step-seconds 0.5 \
  --min-buffer-seconds 0.5
```

`src/demo.py` automatically resolves the latest transformer `best_model` under `outputs/transformer/` unless `--severity-model-dir` is provided.

## Main Generated Artifacts

- Dataset:
  - `data/whisper/dataset_whisper.jsonl`
  - `data/dataset.jsonl`
  - `data/dataset_checks.json`
- Baselines:
  - `outputs/baselines/keyword/run_*/metrics_test.json`
  - `outputs/baselines/tfidf_lr/run_*/metrics_test.json`
- Transformer:
  - `outputs/transformer/run_*/best_model/`
  - `outputs/transformer/run_*/metrics_test.json`
  - `outputs/transformer/run_*/confusion_matrix_test.csv`
  - `outputs/transformer/run_*/loss_curves.{csv,svg,json}`
- Consolidated reports:
  - `outputs/reports/metrics.json`
  - `outputs/reports/confusion_matrix.png`
  - `outputs/reports/error_analysis.md`

## Notes

- `run.sh` defaults to `full` when no stage is provided.
- `run.sh` creates/uses a virtual environment at `.venv` (or `$VENV_DIR` if set).
- `run.sh` installs/updates dependencies from `requirements.txt` via `pip`.
- Set `FORCE_PIP_SYNC=1` to force a dependency reinstall on the next `run.sh` invocation.
- `all` and `full` skip retraining if prior baseline/transformer artifacts already exist; set `FORCE_TRAIN=1` to force a new training run.
- `all` and `full` skip report generation if report artifacts already exist; set `FORCE_EVAL=1` to force a fresh evaluation run.
- `outputs/reports/error_analysis.md` is generated by `src/eval.py`; the `error type` column is left as `TODO` for manual labeling.
