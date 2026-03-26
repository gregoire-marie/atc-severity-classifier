#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

UV_BIN="${UV_BIN:-uv}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
PYPROJECT_FILE="${PYPROJECT_FILE:-$ROOT_DIR/pyproject.toml}"

declare -a UV_PY
STEP="${1:-full}"
TRAIN_RAN=0

require_command() {
  local cmd="$1"
  local hint="$2"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Missing required command: $cmd. $hint" >&2
    exit 1
  fi
}

ensure_env() {
  require_command "$UV_BIN" "Install uv and ensure it is available in PATH."

  if [[ ! -f "$PYPROJECT_FILE" ]]; then
    echo "Missing project file: $PYPROJECT_FILE" >&2
    echo "Expected a uv project with dependencies declared in pyproject.toml." >&2
    echo "If you are migrating from requirements.txt, run once:" >&2
    echo "  uv add -r requirements.txt" >&2
    exit 1
  fi

  export UV_PROJECT_ENVIRONMENT="$VENV_DIR"

  echo "[setup] syncing uv environment at $UV_PROJECT_ENVIRONMENT"
  "$UV_BIN" sync

  UV_PY=("$UV_BIN" run --no-sync python)
}

run_dataset() {
  require_command "ffmpeg" "Install ffmpeg and ensure it is available in PATH."
  "${UV_PY[@]}" src/make_dataset.py \
    --scripts-jsonl data/scripts/scripts_1000.jsonl \
    --splits-dir data/splits \
    --audio-root data/audio \
    --whisper-out-dir data/whisper \
    --dataset-jsonl data/dataset.jsonl \
    --checks-report data/dataset_checks.json \
    --total 1000 \
    --train 700 \
    --val 150 \
    --test 150 \
    --seed 42 \
    --tts-backend auto \
    --num-speakers 3 \
    --rate-min 155 \
    --rate-max 210 \
    --noise-snr-db 25 \
    --split-isolated-speakers \
    --english-only \
    --whisper-backend whisper \
    --whisper-model small \
    --whisper-language en \
    --ignore-missing-audio
}

run_train() {
  "${UV_PY[@]}" src/train.py \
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
}

has_run_artifact_file() {
  local runs_root="$1"
  local relative_file="$2"
  local run_dir
  for run_dir in "$runs_root"/run_*; do
    [[ -d "$run_dir" ]] || continue
    if [[ -f "$run_dir/$relative_file" ]]; then
      return 0
    fi
  done
  return 1
}

has_transformer_model_artifact() {
  local runs_root="$1"
  local run_dir
  local model_dir
  for run_dir in "$runs_root"/run_*; do
    [[ -d "$run_dir" ]] || continue
    model_dir="$run_dir/best_model"
    if [[ -f "$model_dir/config.json" ]] && [[ -f "$model_dir/model.safetensors" || -f "$model_dir/pytorch_model.bin" ]]; then
      return 0
    fi
  done
  return 1
}

has_existing_training_artifacts() {
  has_run_artifact_file "$ROOT_DIR/outputs/baselines/keyword" "metrics_test.json" &&
    has_run_artifact_file "$ROOT_DIR/outputs/baselines/tfidf_lr" "metrics_test.json" &&
    has_transformer_model_artifact "$ROOT_DIR/outputs/transformer"
}

has_existing_eval_artifacts() {
  [[ -f "$ROOT_DIR/outputs/reports/metrics.json" ]] &&
    [[ -f "$ROOT_DIR/outputs/reports/confusion_matrix.png" ]]
}

maybe_run_train() {
  if [[ "${FORCE_TRAIN:-0}" == "1" ]]; then
    echo "[train] FORCE_TRAIN=1 -> running training."
    run_train
    TRAIN_RAN=1
    return
  fi

  if has_existing_training_artifacts; then
    echo "[train] Existing training artifacts detected; skipping retraining."
    echo "        Set FORCE_TRAIN=1 to force a new training run."
    return
  fi

  run_train
  TRAIN_RAN=1
}

run_eval() {
  "${UV_PY[@]}" src/eval.py \
    --keyword-baseline-runs-root outputs/baselines/keyword \
    --tfidf-baseline-runs-root outputs/baselines/tfidf_lr \
    --transformer-runs-root outputs/transformer \
    --out-dir outputs/reports
}

maybe_run_eval() {
  if [[ "$TRAIN_RAN" == "1" ]]; then
    run_eval
    return
  fi

  if [[ "${FORCE_EVAL:-0}" == "1" ]]; then
    echo "[eval] FORCE_EVAL=1 -> running evaluation."
    run_eval
    return
  fi

  if has_existing_eval_artifacts; then
    echo "[eval] Existing report artifacts detected; skipping evaluation."
    echo "       Set FORCE_EVAL=1 to force a new evaluation run."
    return
  fi

  run_eval
}

run_demo() {
  "${UV_PY[@]}" src/demo.py \
    --backend auto \
    --model small.en \
    --language en \
    --whisper-cache-dir models/whisper \
    --context-seconds 10 \
    --decode-window-seconds 3 \
    --step-seconds 0.5 \
    --min-buffer-seconds 0.5
}

usage() {
  cat <<'EOF'
Usage:
  ./run.sh [dataset|train|eval|demo|all|full]

Stages:
  dataset  Build dataset: scripts -> splits -> audio -> Whisper -> data/dataset.jsonl + checks.
  train    Run baselines + transformer training (without eval step).
  eval     Generate reports in outputs/reports.
  demo     Launch live mic demo UI using latest saved transformer model.
  all      dataset -> train (or skip if already trained) -> eval (or skip if already saved).
  full     dataset -> train (or skip if already trained) -> eval (or skip if already saved) -> demo.

Environment:
  UV_BIN=uv            Override uv executable path/name.
  VENV_DIR=.venv       Override uv project environment directory.
  FORCE_TRAIN=1        Force a fresh training run even if previous artifacts exist.
  FORCE_EVAL=1         Force a fresh evaluation run even if previous report artifacts exist.
EOF
}

ensure_env

case "$STEP" in
  dataset)
    run_dataset
    ;;
  train)
    run_train
    ;;
  eval)
    run_eval
    ;;
  demo)
    run_demo
    ;;
  all)
    run_dataset
    maybe_run_train
    maybe_run_eval
    ;;
  full)
    run_dataset
    maybe_run_train
    maybe_run_eval
    run_demo
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    echo "Unknown step: $STEP" >&2
    usage
    exit 1
    ;;
esac