#!/usr/bin/env python3
"""Compute evaluation reports for keyword baseline, TF-IDF baseline, and transformer."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import struct
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score

LOGGER = logging.getLogger("eval")

LABELS = ["NORMAL", "URGENCY", "DISTRESS"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ERROR_ANALYSIS_ROWS_BY_MODEL = {
    "baseline_keyword": 5,
    "baseline_tfidf_lr": 5,
    "transformer": 10,
}


@dataclass(frozen=True)
class ModelSources:
    name: str
    run_dir: Path
    predictions_path: Path | None
    cm_csv_path: Path | None
    metrics_json_path: Path | None


@dataclass(frozen=True)
class ModelEvaluation:
    name: str
    sources: ModelSources
    rows: List[Dict[str, Any]] | None
    test_size: int
    metrics: Dict[str, float]
    classification_report: Dict[str, Any]
    confusion_matrix: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute required evaluation reports for both baselines and transformer.",
    )

    parser.add_argument("--keyword-baseline-predictions-jsonl", type=Path, default=None)
    parser.add_argument("--keyword-baseline-run-dir", type=Path, default=None)
    parser.add_argument("--keyword-baseline-runs-root", type=Path, default=Path("outputs/baselines/keyword"))

    parser.add_argument("--tfidf-baseline-predictions-jsonl", type=Path, default=None)
    parser.add_argument("--tfidf-baseline-run-dir", type=Path, default=None)
    parser.add_argument("--tfidf-baseline-runs-root", type=Path, default=Path("outputs/baselines/tfidf_lr"))

    # Legacy aliases for the former single-baseline layout.
    parser.add_argument("--baseline-predictions-jsonl", type=Path, default=None)
    parser.add_argument("--baseline-run-dir", type=Path, default=None)
    parser.add_argument("--baseline-runs-root", type=Path, default=None)

    parser.add_argument("--transformer-predictions-jsonl", type=Path, default=None)
    parser.add_argument("--transformer-run-dir", type=Path, default=None)
    parser.add_argument("--transformer-runs-root", type=Path, default=Path("outputs/transformer"))

    parser.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=None,
        help="Legacy alias for --transformer-predictions-jsonl.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Legacy alias for --transformer-run-dir.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Legacy alias for --transformer-runs-root.",
    )

    parser.add_argument("--out-dir", type=Path, default=Path("outputs/reports"))
    parser.add_argument(
        "--scripts-jsonl",
        type=Path,
        default=None,
        help="Optional scripts JSONL with id + clean_text to include true script in error analysis.",
    )
    parser.add_argument("--top-errors", type=int, default=20)
    parser.add_argument("--no-error-analysis", action="store_true")

    args = parser.parse_args()

    if args.baseline_predictions_jsonl is not None and args.tfidf_baseline_predictions_jsonl is not None:
        parser.error("Use only one of --baseline-predictions-jsonl and --tfidf-baseline-predictions-jsonl.")
    if args.baseline_run_dir is not None and args.tfidf_baseline_run_dir is not None:
        parser.error("Use only one of --baseline-run-dir and --tfidf-baseline-run-dir.")
    if args.baseline_runs_root is not None and args.tfidf_baseline_runs_root != Path("outputs/baselines/tfidf_lr"):
        parser.error("Use only one of --baseline-runs-root and --tfidf-baseline-runs-root.")

    if args.baseline_predictions_jsonl is not None:
        args.tfidf_baseline_predictions_jsonl = args.baseline_predictions_jsonl
    if args.baseline_run_dir is not None:
        args.tfidf_baseline_run_dir = args.baseline_run_dir
    if args.baseline_runs_root is not None:
        args.tfidf_baseline_runs_root = args.baseline_runs_root

    if args.predictions_jsonl is not None and args.transformer_predictions_jsonl is not None:
        parser.error("Use only one of --predictions-jsonl and --transformer-predictions-jsonl.")
    if args.run_dir is not None and args.transformer_run_dir is not None:
        parser.error("Use only one of --run-dir and --transformer-run-dir.")
    if args.runs_root is not None and args.transformer_runs_root != Path("outputs/transformer"):
        parser.error("Use only one of --runs-root and --transformer-runs-root.")

    if args.predictions_jsonl is not None:
        args.transformer_predictions_jsonl = args.predictions_jsonl
    if args.run_dir is not None:
        args.transformer_run_dir = args.run_dir
    if args.runs_root is not None:
        args.transformer_runs_root = args.runs_root

    _validate_model_selector(
        parser,
        "keyword-baseline",
        args.keyword_baseline_predictions_jsonl,
        args.keyword_baseline_run_dir,
    )
    _validate_model_selector(
        parser,
        "tfidf-baseline",
        args.tfidf_baseline_predictions_jsonl,
        args.tfidf_baseline_run_dir,
    )
    _validate_model_selector(
        parser,
        "transformer",
        args.transformer_predictions_jsonl,
        args.transformer_run_dir,
    )

    return args


def _validate_model_selector(
    parser: argparse.ArgumentParser,
    model_name: str,
    predictions_jsonl: Path | None,
    run_dir: Path | None,
) -> None:
    selected = [path for path in (predictions_jsonl, run_dir) if path is not None]
    if len(selected) > 1:
        parser.error(f"Use only one of --{model_name}-predictions-jsonl or --{model_name}-run-dir.")


def normalize_severity(raw_value: str) -> str:
    value = raw_value.strip().upper().replace("_", " ").replace("-", " ")
    value = " ".join(value.split())
    if value in {"NORMAL"}:
        return "NORMAL"
    if value in {"URGENCY", "PAN PAN", "PANPAN"}:
        return "URGENCY"
    if value in {"DISTRESS", "MAYDAY", "MAY DAY"}:
        return "DISTRESS"
    raise ValueError(f"Unsupported severity label: {raw_value!r}")


def _artifact_paths_from_run_dir(run_dir: Path) -> Tuple[Path | None, Path | None, Path | None]:
    predictions_path = run_dir / "test_predictions.jsonl"
    cm_csv_path = run_dir / "confusion_matrix_test.csv"
    metrics_json_path = run_dir / "metrics_test.json"
    return (
        predictions_path if predictions_path.exists() else None,
        cm_csv_path if cm_csv_path.exists() else None,
        metrics_json_path if metrics_json_path.exists() else None,
    )


def resolve_model_sources(
    name: str,
    predictions_jsonl: Path | None,
    run_dir: Path | None,
    runs_root: Path,
) -> ModelSources:
    if predictions_jsonl is not None:
        if not predictions_jsonl.exists():
            raise FileNotFoundError(f"{name}: predictions file does not exist: {predictions_jsonl}")
        inferred_run_dir = predictions_jsonl.parent
        pred, cm_csv, metrics_json = _artifact_paths_from_run_dir(inferred_run_dir)
        return ModelSources(
            name=name,
            run_dir=inferred_run_dir,
            predictions_path=predictions_jsonl,
            cm_csv_path=cm_csv,
            metrics_json_path=metrics_json,
        )

    if run_dir is not None:
        if not run_dir.exists():
            raise FileNotFoundError(f"{name}: run dir does not exist: {run_dir}")
        pred, cm_csv, metrics_json = _artifact_paths_from_run_dir(run_dir)
        if pred is None and cm_csv is None and metrics_json is None:
            raise FileNotFoundError(
                f"{name}: no evaluation artifacts found in {run_dir}. "
                "Expected one of test_predictions.jsonl, confusion_matrix_test.csv, metrics_test.json."
            )
        return ModelSources(
            name=name,
            run_dir=run_dir,
            predictions_path=pred,
            cm_csv_path=cm_csv,
            metrics_json_path=metrics_json,
        )

    if not runs_root.exists():
        raise FileNotFoundError(f"{name}: runs root does not exist: {runs_root}")

    run_dirs = sorted(
        (path for path in runs_root.glob("run_*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in run_dirs:
        pred, cm_csv, metrics_json = _artifact_paths_from_run_dir(candidate)
        if pred is not None or cm_csv is not None or metrics_json is not None:
            return ModelSources(
                name=name,
                run_dir=candidate,
                predictions_path=pred,
                cm_csv_path=cm_csv,
                metrics_json_path=metrics_json,
            )

    raise FileNotFoundError(
        f"{name}: no run_* directory with evaluation artifacts under {runs_root}. "
        "Run training first."
    )


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number} in {path}: {exc}") from exc
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def resolve_scripts_jsonl(path: Path | None) -> Path | None:
    if path is not None:
        return path if path.exists() else None

    candidates = [
        Path("data/scripts/scripts_1000.jsonl"),
        Path(".save/data/scripts/scripts_1000.jsonl"),
        Path("src/resources/scripts.jsonl"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_true_scripts_map(path: Path | None) -> Dict[str, str]:
    if path is None:
        return {}

    rows = load_jsonl(path)
    out: Dict[str, str] = {}
    for row in rows:
        example_id = _safe_str(row.get("id"))
        if not example_id:
            continue
        clean_text = _safe_str(row.get("clean_text"))
        if clean_text:
            out[example_id] = clean_text
    return out


def extract_labels(rows: Sequence[Dict[str, Any]], source_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    y_true: List[int] = []
    y_pred: List[int] = []
    for index, row in enumerate(rows, start=1):
        if "true_severity" not in row or "predicted_severity" not in row:
            raise ValueError(
                f"Missing true_severity/predicted_severity in row {index} of {source_path}. "
                "Expected train_llm.py or train_baseline.py prediction schema."
            )
        true_label = normalize_severity(str(row["true_severity"]))
        pred_label = normalize_severity(str(row["predicted_severity"]))
        y_true.append(LABEL2ID[true_label])
        y_pred.append(LABEL2ID[pred_label])
    return np.array(y_true, dtype=int), np.array(y_pred, dtype=int)


def compute_operational_metrics_from_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray]:
    label_ids = [LABEL2ID[label] for label in LABELS]
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    metrics = compute_operational_metrics_from_cm(cm)
    return metrics, cm


def compute_operational_metrics_from_cm(cm: np.ndarray) -> Dict[str, float]:
    normal_id = LABEL2ID["NORMAL"]
    urgency_id = LABEL2ID["URGENCY"]
    distress_id = LABEL2ID["DISTRESS"]

    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = float(correct / total) if total else 0.0

    def _recall(label_id: int) -> float:
        denominator = int(cm[label_id].sum())
        return float(cm[label_id, label_id] / denominator) if denominator else 0.0

    false_alarm_count = int(cm[normal_id, urgency_id] + cm[normal_id, distress_id])
    normal_count = int(cm[normal_id].sum())
    false_alarm_rate = float(false_alarm_count / normal_count) if normal_count else 0.0

    return {
        "accuracy": accuracy,
        "recall_urgency": _recall(urgency_id),
        "recall_distress": _recall(distress_id),
        "false_alarm_normal_to_emergency_count": int(false_alarm_count),
        "false_alarm_normal_to_emergency_rate": false_alarm_rate,
    }


def load_confusion_matrix_csv(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise ValueError(f"Invalid confusion matrix CSV (too few rows): {path}")
    header = rows[0]
    if len(header) < 2:
        raise ValueError(f"Invalid confusion matrix CSV header: {path}")

    pred_labels = [normalize_severity(label) for label in header[1:]]
    pred_index = {label: idx for idx, label in enumerate(pred_labels)}

    matrix_by_true: Dict[str, List[int]] = {}
    for row in rows[1:]:
        if len(row) < len(pred_labels) + 1:
            raise ValueError(f"Invalid confusion matrix CSV row length in {path}: {row}")
        true_label = normalize_severity(row[0])
        try:
            values = [int(float(value)) for value in row[1 : len(pred_labels) + 1]]
        except ValueError as exc:
            raise ValueError(f"Non-numeric confusion matrix value in {path}: {row}") from exc
        matrix_by_true[true_label] = values

    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for true_label in LABELS:
        if true_label not in matrix_by_true:
            raise ValueError(f"Missing true label '{true_label}' in confusion matrix CSV {path}")
        source_row = matrix_by_true[true_label]
        for pred_label in LABELS:
            if pred_label not in pred_index:
                raise ValueError(f"Missing predicted label '{pred_label}' in confusion matrix CSV {path}")
            cm[LABEL2ID[true_label], LABEL2ID[pred_label]] = source_row[pred_index[pred_label]]
    return cm


def load_confusion_matrix_from_metrics_json(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    cm_payload = payload.get("confusion_matrix")
    if not isinstance(cm_payload, dict):
        raise ValueError(f"No confusion_matrix object in metrics JSON {path}")
    labels = cm_payload.get("labels")
    matrix = cm_payload.get("matrix")
    if not isinstance(labels, list) or not isinstance(matrix, list):
        raise ValueError(f"Invalid confusion_matrix format in metrics JSON {path}")
    if len(matrix) != len(labels):
        raise ValueError(f"Invalid confusion_matrix dimensions in metrics JSON {path}")

    normalized_labels = [normalize_severity(str(label)) for label in labels]
    label_to_idx = {label: idx for idx, label in enumerate(normalized_labels)}

    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for true_label in LABELS:
        if true_label not in label_to_idx:
            raise ValueError(f"Missing label '{true_label}' in metrics JSON confusion matrix {path}")
        true_idx = label_to_idx[true_label]
        row = matrix[true_idx]
        if not isinstance(row, list) or len(row) != len(labels):
            raise ValueError(f"Invalid confusion_matrix row for label '{true_label}' in {path}")
        for pred_label in LABELS:
            pred_idx = label_to_idx[pred_label]
            cm[LABEL2ID[true_label], LABEL2ID[pred_label]] = int(float(row[pred_idx]))
    return cm


def classification_report_from_cm(cm: np.ndarray) -> Dict[str, Any]:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    total = float(cm.sum())

    def _safe_div(numerator: float, denominator: float) -> float:
        return float(numerator / denominator) if denominator else 0.0

    per_label: Dict[str, Dict[str, float]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    for idx, label in enumerate(LABELS):
        precision = _safe_div(tp[idx], predicted[idx])
        recall = _safe_div(tp[idx], support[idx])
        f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0

        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": float(support[idx]),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    accuracy = _safe_div(float(tp.sum()), total)
    macro_avg = {
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "f1-score": float(np.mean(f1s)) if f1s else 0.0,
        "support": total,
    }

    weighted_den = total if total else 1.0
    weighted_avg = {
        "precision": float(np.dot(precisions, support) / weighted_den),
        "recall": float(np.dot(recalls, support) / weighted_den),
        "f1-score": float(np.dot(f1s, support) / weighted_den),
        "support": total,
    }

    report: Dict[str, Any] = dict(per_label)
    report["accuracy"] = accuracy
    report["macro avg"] = macro_avg
    report["weighted avg"] = weighted_avg
    return report


def evaluate_model(sources: ModelSources) -> ModelEvaluation:
    rows: List[Dict[str, Any]] | None = None
    if sources.predictions_path is not None:
        rows = load_jsonl(sources.predictions_path)
        y_true, y_pred = extract_labels(rows, sources.predictions_path)
        metrics, cm = compute_operational_metrics_from_arrays(y_true, y_pred)
        report = classification_report(
            y_true,
            y_pred,
            labels=[LABEL2ID[label] for label in LABELS],
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
        test_size = int(len(rows))
    elif sources.cm_csv_path is not None:
        cm = load_confusion_matrix_csv(sources.cm_csv_path)
        metrics = compute_operational_metrics_from_cm(cm)
        report = classification_report_from_cm(cm)
        test_size = int(cm.sum())
    elif sources.metrics_json_path is not None:
        cm = load_confusion_matrix_from_metrics_json(sources.metrics_json_path)
        metrics = compute_operational_metrics_from_cm(cm)
        report = classification_report_from_cm(cm)
        test_size = int(cm.sum())
    else:
        raise FileNotFoundError(
            f"{sources.name}: no usable evaluation artifact found in {sources.run_dir}. "
            "Need test_predictions.jsonl or confusion_matrix_test.csv."
        )

    return ModelEvaluation(
        name=sources.name,
        sources=sources,
        rows=rows,
        test_size=test_size,
        metrics=metrics,
        classification_report=report,
        confusion_matrix=cm,
    )


def json_default_serializer(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default_serializer)


def _chunk(tag: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", checksum)


def _write_png(path: Path, width: int, height: int, rows: Sequence[bytearray]) -> None:
    raw = bytearray()
    for row in rows:
        raw.append(0)
        raw.extend(row)
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=9)
    png = bytearray()
    png.extend(b"\x89PNG\r\n\x1a\n")
    png.extend(_chunk(b"IHDR", ihdr))
    png.extend(_chunk(b"IDAT", compressed))
    png.extend(_chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(png))


def _create_canvas(width: int, height: int, color: Tuple[int, int, int]) -> List[bytearray]:
    row = bytearray(color * width)
    return [bytearray(row) for _ in range(height)]


def _set_pixel(rows: Sequence[bytearray], width: int, height: int, x: int, y: int, color: Tuple[int, int, int]) -> None:
    if x < 0 or x >= width or y < 0 or y >= height:
        return
    offset = x * 3
    rows[y][offset] = color[0]
    rows[y][offset + 1] = color[1]
    rows[y][offset + 2] = color[2]


def _fill_rect(
    rows: Sequence[bytearray],
    width: int,
    height: int,
    x0: int,
    y0: int,
    rect_width: int,
    rect_height: int,
    color: Tuple[int, int, int],
) -> None:
    x1 = max(0, min(width, x0 + rect_width))
    y1 = max(0, min(height, y0 + rect_height))
    x0 = max(0, x0)
    y0 = max(0, y0)
    if x0 >= x1 or y0 >= y1:
        return
    for y in range(y0, y1):
        row = rows[y]
        for x in range(x0, x1):
            offset = x * 3
            row[offset] = color[0]
            row[offset + 1] = color[1]
            row[offset + 2] = color[2]


def _draw_rect_border(
    rows: Sequence[bytearray],
    width: int,
    height: int,
    x: int,
    y: int,
    rect_width: int,
    rect_height: int,
    border_color: Tuple[int, int, int],
    border: int = 1,
) -> None:
    _fill_rect(rows, width, height, x, y, rect_width, border, border_color)
    _fill_rect(rows, width, height, x, y + rect_height - border, rect_width, border, border_color)
    _fill_rect(rows, width, height, x, y, border, rect_height, border_color)
    _fill_rect(rows, width, height, x + rect_width - border, y, border, rect_height, border_color)


FONT_5X7: Dict[str, Tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10000", "10011", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
}


def _draw_text(
    rows: Sequence[bytearray],
    width: int,
    height: int,
    x: int,
    y: int,
    text: str,
    color: Tuple[int, int, int],
    scale: int = 1,
    char_spacing: int = 1,
) -> None:
    cursor_x = x
    for raw_char in text:
        char = raw_char.upper()
        glyph = FONT_5X7.get(char, FONT_5X7[" "])
        for gy, line in enumerate(glyph):
            for gx, cell in enumerate(line):
                if cell == "1":
                    for sy in range(scale):
                        for sx in range(scale):
                            _set_pixel(
                                rows,
                                width,
                                height,
                                cursor_x + gx * scale + sx,
                                y + gy * scale + sy,
                                color,
                            )
        cursor_x += (5 * scale) + char_spacing


def _text_width(text: str, scale: int = 1, char_spacing: int = 1) -> int:
    if not text:
        return 0
    return len(text) * (5 * scale) + (len(text) - 1) * char_spacing


def _blend_color(value: float) -> Tuple[int, int, int]:
    value = min(1.0, max(0.0, value))
    c0 = (235, 245, 255)
    c1 = (8, 69, 148)
    return (
        int(c0[0] + (c1[0] - c0[0]) * value),
        int(c0[1] + (c1[1] - c0[1]) * value),
        int(c0[2] + (c1[2] - c0[2]) * value),
    )


def _draw_confusion_panel(
    rows: Sequence[bytearray],
    width: int,
    height: int,
    panel_left: int,
    panel_top: int,
    panel_title: str,
    cm: np.ndarray,
    labels: Sequence[str],
    max_val: int,
) -> None:
    n = len(labels)
    cell = 88
    matrix_left = panel_left + 150
    matrix_top = panel_top + 70
    matrix_size = n * cell
    legend_x = matrix_left + matrix_size + 24
    legend_w = 20

    title_scale = 2
    title_x = panel_left + max(8, (530 - _text_width(panel_title, scale=title_scale, char_spacing=1)) // 2)
    _draw_text(rows, width, height, title_x, panel_top + 8, panel_title, (17, 24, 39), scale=title_scale)

    border_color = (205, 213, 225)
    for i in range(n):
        for j in range(n):
            value = int(cm[i, j])
            norm = (value / max_val) if max_val else 0.0
            x = matrix_left + j * cell
            y = matrix_top + i * cell
            _fill_rect(rows, width, height, x, y, cell, cell, _blend_color(norm))
            _draw_rect_border(rows, width, height, x, y, cell, cell, border_color, border=2)

            v_scale = 2
            value_text = str(value)
            tx = x + (cell - _text_width(value_text, scale=v_scale, char_spacing=1)) // 2
            ty = y + (cell - 7 * v_scale) // 2
            text_color = (255, 255, 255) if norm > 0.55 else (17, 24, 39)
            _draw_text(rows, width, height, tx, ty, value_text, text_color, scale=v_scale)

    _draw_rect_border(rows, width, height, matrix_left, matrix_top, matrix_size, matrix_size, (120, 130, 145), border=2)

    pred_title = "PREDICTED LABEL"
    pred_scale = 1
    pred_x = matrix_left + (matrix_size - _text_width(pred_title, scale=pred_scale, char_spacing=1)) // 2
    _draw_text(
        rows,
        width,
        height,
        pred_x,
        matrix_top + matrix_size + 30,
        pred_title,
        (30, 41, 59),
        scale=pred_scale,
    )

    true_title = "TRUE LABEL"
    _draw_text(rows, width, height, panel_left + 20, matrix_top - 24, true_title, (30, 41, 59), scale=1)

    for j, label in enumerate(labels):
        lbl_scale = 1
        x_center = matrix_left + j * cell + cell // 2
        tx = x_center - _text_width(label, scale=lbl_scale, char_spacing=1) // 2
        _draw_text(rows, width, height, tx, matrix_top - 18, label, (17, 24, 39), scale=lbl_scale)

    for i, label in enumerate(labels):
        lbl_scale = 1
        y_center = matrix_top + i * cell + cell // 2
        ty = y_center - (7 * lbl_scale) // 2
        _draw_text(rows, width, height, panel_left + 20, ty, label, (17, 24, 39), scale=lbl_scale)

    legend_y = matrix_top
    legend_h = matrix_size
    for k in range(legend_h):
        frac = 1.0 - (k / max(1, legend_h - 1))
        color = _blend_color(frac)
        _fill_rect(rows, width, height, legend_x, legend_y + k, legend_w, 1, color)
    _draw_rect_border(rows, width, height, legend_x, legend_y, legend_w, legend_h, border_color, border=1)
    _draw_text(rows, width, height, legend_x + legend_w + 8, legend_y + 2, str(max_val), (17, 24, 39), scale=1)
    _draw_text(rows, width, height, legend_x + legend_w + 8, legend_y + legend_h - 10, "0", (17, 24, 39), scale=1)


def save_confusion_matrices_png(path: Path, evaluations: Sequence[ModelEvaluation], labels: Sequence[str]) -> None:
    if not evaluations:
        raise ValueError("No model evaluations provided for confusion matrix rendering.")

    panel_width = 530
    panel_gap = 28
    outer_pad = 30
    panel_top = 84

    width = outer_pad * 2 + panel_width * len(evaluations) + panel_gap * max(0, len(evaluations) - 1)
    height = 560
    rows = _create_canvas(width, height, (255, 255, 255))

    title = "CONFUSION MATRICES TEST"
    title_scale = 3
    title_x = max(12, (width - _text_width(title, scale=title_scale, char_spacing=2)) // 2)
    _draw_text(rows, width, height, title_x, 24, title, (17, 24, 39), scale=title_scale, char_spacing=2)

    max_val = 0
    for evaluation in evaluations:
        if evaluation.confusion_matrix.size:
            max_val = max(max_val, int(np.max(evaluation.confusion_matrix)))

    for idx, evaluation in enumerate(evaluations):
        panel_left = outer_pad + idx * (panel_width + panel_gap)
        panel_title = evaluation.name.upper()
        _draw_confusion_panel(
            rows,
            width,
            height,
            panel_left=panel_left,
            panel_top=panel_top,
            panel_title=panel_title,
            cm=evaluation.confusion_matrix,
            labels=labels,
            max_val=max_val,
        )

    _write_png(path, width, height, rows)


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _extract_confidence(row: Dict[str, Any]) -> float | None:
    raw = row.get("confidence")
    if raw is not None:
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None
    probs = row.get("probabilities")
    if isinstance(probs, dict):
        parsed: List[float] = []
        for key in LABELS:
            try:
                parsed.append(float(probs.get(key, 0.0)))
            except (TypeError, ValueError):
                parsed.append(0.0)
        if parsed:
            return max(parsed)
    return None


def _iter_misclassified(rows: Sequence[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    for row in rows:
        true_raw = row.get("true_severity")
        pred_raw = row.get("predicted_severity")
        if true_raw is None or pred_raw is None:
            continue
        try:
            true_label = normalize_severity(str(true_raw))
            pred_label = normalize_severity(str(pred_raw))
        except ValueError:
            continue
        if true_label != pred_label:
            yield row


def _markdown_escape_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def _append_model_error_section(
    lines: List[str],
    evaluation: ModelEvaluation,
    top_errors: int,
    true_scripts_by_id: Dict[str, str],
) -> None:
    model_name = evaluation.name.upper()
    lines.append(f"## {model_name}")
    lines.append(f"- Source run: `{evaluation.sources.run_dir}`")
    if evaluation.rows is None:
        lines.append("- `test_predictions.jsonl` not available, so sample-level error analysis is skipped.")
        lines.append("")
        return

    rows = evaluation.rows
    misclassified = list(_iter_misclassified(rows))
    total = len(rows)
    errors = len(misclassified)
    error_rate = (errors / total) if total else 0.0

    misclassified_sorted = sorted(
        misclassified,
        key=lambda row: (_extract_confidence(row) is None, -(_extract_confidence(row) or 0.0)),
    )
    target_rows = ERROR_ANALYSIS_ROWS_BY_MODEL.get(evaluation.name, max(1, top_errors))
    selected = misclassified_sorted[: max(1, target_rows)]

    lines.append(f"- Total test examples: {total}")
    lines.append(f"- Misclassifications: {errors} ({error_rate:.2%})")
    lines.append(f"- Listed mistakes: {len(selected)}")
    lines.append("")

    if not selected:
        lines.append("No misclassified rows found.")
        lines.append("")
        return

    lines.append("| true script | Whisper text | true label | prediction | confidence | error type |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for row in selected:
        example_id = _safe_str(row.get("id"))
        true_label = normalize_severity(str(row["true_severity"]))
        pred_label = normalize_severity(str(row["predicted_severity"]))
        conf = _extract_confidence(row)
        conf_txt = f"{conf:.4f}" if conf is not None else "n/a"
        true_script = true_scripts_by_id.get(example_id, "")
        if len(true_script) > 320:
            true_script = true_script[:317] + "..."
        text = _safe_str(row.get("whisper_text"))
        if len(text) > 320:
            text = text[:317] + "..."
        lines.append(
            "| "
            f"{_markdown_escape_cell(true_script)} | "
            f"{_markdown_escape_cell(text)} | "
            f"{true_label} | "
            f"{pred_label} | "
            f"{conf_txt} | "
            "TODO: Human analysis |"
        )
    lines.append("")


def write_error_analysis(
    path: Path,
    evaluations: Sequence[ModelEvaluation],
    top_errors: int,
    true_scripts_by_id: Dict[str, str],
) -> None:
    lines: List[str] = []
    lines.append("# Error Analysis")
    lines.append("")
    lines.append("This file presents 20 mistakes made by the different models and show:"
                 "- the true script,"
                 "- the Whisper transcribed text,"
                 "- the true label,"
                 "- the prediction,"
                 "- the confidence,"
                 "- a human classified cause of error: ASR issue, model issue, label/data issue.")
    lines.append("")
    for evaluation in evaluations:
        _append_model_error_section(lines, evaluation, top_errors, true_scripts_by_id)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _model_payload(evaluation: ModelEvaluation) -> Dict[str, Any]:
    return {
        "source_run_dir": str(evaluation.sources.run_dir),
        "source_predictions_jsonl": str(evaluation.sources.predictions_path) if evaluation.sources.predictions_path else None,
        "source_confusion_matrix_csv": str(evaluation.sources.cm_csv_path) if evaluation.sources.cm_csv_path else None,
        "source_metrics_json": str(evaluation.sources.metrics_json_path) if evaluation.sources.metrics_json_path else None,
        "test_size": evaluation.test_size,
        "metrics": evaluation.metrics,
        "classification_report": evaluation.classification_report,
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": evaluation.confusion_matrix.tolist(),
        },
    }


def build_metric_delta_payload(
    reference_metrics: Dict[str, float],
    candidate_metrics: Dict[str, float],
) -> Dict[str, float]:
    return {
        "accuracy_delta_candidate_minus_reference": candidate_metrics["accuracy"] - reference_metrics["accuracy"],
        "recall_urgency_delta_candidate_minus_reference": candidate_metrics["recall_urgency"]
        - reference_metrics["recall_urgency"],
        "recall_distress_delta_candidate_minus_reference": candidate_metrics["recall_distress"]
        - reference_metrics["recall_distress"],
        "false_alarm_rate_delta_candidate_minus_reference": candidate_metrics[
            "false_alarm_normal_to_emergency_rate"
        ]
        - reference_metrics["false_alarm_normal_to_emergency_rate"],
    }


def resolve_keyword_runs_root(path: Path) -> Path:
    if path.exists():
        return path

    legacy_candidates = [
        Path("outputs/baseline/keyword"),
        Path("outputs/baseline"),
    ]
    for candidate in legacy_candidates:
        if candidate.exists():
            if any(run_dir.is_dir() for run_dir in candidate.glob("run_*")):
                return candidate
    return path


def resolve_tfidf_runs_root(path: Path) -> Path:
    if path.exists():
        return path

    # Legacy layouts used outputs/baseline*.
    legacy_roots = [
        Path("outputs/baseline"),
        Path("outputs/baselines"),
    ]
    for legacy_root in legacy_roots:
        if not legacy_root.exists():
            continue
        has_legacy_runs = any(candidate.is_dir() for candidate in legacy_root.glob("run_*"))
        if has_legacy_runs:
            return legacy_root
        legacy_tfidf = legacy_root / "tfidf_lr"
        if legacy_tfidf.exists():
            return legacy_tfidf

    return path


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    scripts_jsonl = resolve_scripts_jsonl(args.scripts_jsonl)
    if scripts_jsonl is None:
        LOGGER.warning(
            "No scripts JSONL found; 'true script' column in error_analysis.md will be empty. "
            "Use --scripts-jsonl to provide it explicitly."
        )
    else:
        LOGGER.info("Using scripts JSONL: %s", scripts_jsonl)
    true_scripts_by_id = load_true_scripts_map(scripts_jsonl)

    keyword_baseline_sources = resolve_model_sources(
        name="baseline_keyword",
        predictions_jsonl=args.keyword_baseline_predictions_jsonl,
        run_dir=args.keyword_baseline_run_dir,
        runs_root=resolve_keyword_runs_root(args.keyword_baseline_runs_root),
    )
    tfidf_baseline_sources = resolve_model_sources(
        name="baseline_tfidf_lr",
        predictions_jsonl=args.tfidf_baseline_predictions_jsonl,
        run_dir=args.tfidf_baseline_run_dir,
        runs_root=resolve_tfidf_runs_root(args.tfidf_baseline_runs_root),
    )
    transformer_sources = resolve_model_sources(
        name="transformer",
        predictions_jsonl=args.transformer_predictions_jsonl,
        run_dir=args.transformer_run_dir,
        runs_root=args.transformer_runs_root,
    )

    LOGGER.info("Keyword baseline source run: %s", keyword_baseline_sources.run_dir)
    LOGGER.info("TF-IDF baseline source run: %s", tfidf_baseline_sources.run_dir)
    LOGGER.info("Transformer source run: %s", transformer_sources.run_dir)

    keyword_baseline_eval = evaluate_model(keyword_baseline_sources)
    tfidf_baseline_eval = evaluate_model(tfidf_baseline_sources)
    transformer_eval = evaluate_model(transformer_sources)
    evaluations = [keyword_baseline_eval, tfidf_baseline_eval, transformer_eval]

    out_dir = args.out_dir
    metrics_path = out_dir / "metrics.json"
    cm_png_path = out_dir / "confusion_matrix.png"
    error_analysis_path = out_dir / "error_analysis.md"

    metrics_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "models": {
            "baseline_keyword": _model_payload(keyword_baseline_eval),
            "baseline_tfidf_lr": _model_payload(tfidf_baseline_eval),
            "transformer": _model_payload(transformer_eval),
        },
        "comparison": {
            "baseline_tfidf_lr_minus_baseline_keyword": build_metric_delta_payload(
                reference_metrics=keyword_baseline_eval.metrics,
                candidate_metrics=tfidf_baseline_eval.metrics,
            ),
            "transformer_minus_baseline_keyword": build_metric_delta_payload(
                reference_metrics=keyword_baseline_eval.metrics,
                candidate_metrics=transformer_eval.metrics,
            ),
            "transformer_minus_baseline_tfidf_lr": build_metric_delta_payload(
                reference_metrics=tfidf_baseline_eval.metrics,
                candidate_metrics=transformer_eval.metrics,
            ),
        },
    }

    save_json(metrics_path, metrics_payload)
    save_confusion_matrices_png(cm_png_path, evaluations=evaluations, labels=LABELS)
    LOGGER.info("Wrote %s", metrics_path)
    LOGGER.info("Wrote %s", cm_png_path)

    if not args.no_error_analysis:
        write_error_analysis(
            path=error_analysis_path,
            evaluations=evaluations,
            top_errors=max(1, args.top_errors),
            true_scripts_by_id=true_scripts_by_id,
        )
        LOGGER.info("Wrote %s", error_analysis_path)


if __name__ == "__main__":
    main()
