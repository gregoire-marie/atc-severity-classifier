#!/usr/bin/env python3
"""Train a TF-IDF + Logistic Regression severity baseline from Whisper transcripts."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import logging
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger("train_baseline")

LABELS = ["NORMAL", "URGENCY", "DISTRESS"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}


@dataclass(frozen=True)
class Example:
    example_id: str
    whisper_text: str
    severity: str
    speaker_id: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a TF-IDF + Logistic Regression baseline from Whisper transcript JSONL outputs."
    )
    parser.add_argument("--dataset-jsonl", type=Path, required=True, help="Path to dataset JSONL file.")
    parser.add_argument("--train-ids", type=Path, help="Path to train split ID list.")
    parser.add_argument("--val-ids", type=Path, help="Path to validation split ID list.")
    parser.add_argument("--test-ids", type=Path, help="Path to test split ID list.")

    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baselines/tfidf_lr"))
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--min-df", type=int, default=1)
    parser.add_argument("--max-df", type=float, default=1.0)

    parser.add_argument("--c", type=float, default=1.0, help="Inverse regularization strength for LogisticRegression.")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--class-weight-balanced", action="store_true", help="Use class_weight='balanced'.")
    parser.add_argument("--save-test-predictions", action="store_true")

    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)

    args = parser.parse_args()

    if args.ngram_min < 1 or args.ngram_max < args.ngram_min:
        parser.error("--ngram-min must be >= 1 and --ngram-max must be >= --ngram-min.")

    if args.max_features <= 0:
        parser.error("--max-features must be > 0.")

    if args.min_df <= 0:
        parser.error("--min-df must be > 0.")

    if not (0 < args.max_df <= 1.0):
        parser.error("--max-df must be in (0, 1].")

    if args.c <= 0:
        parser.error("--c must be > 0.")

    id_file_args = [args.train_ids, args.val_ids, args.test_ids]
    has_any_split_file = any(path is not None for path in id_file_args)
    has_all_split_files = all(path is not None for path in id_file_args)
    if has_any_split_file and not has_all_split_files:
        parser.error("Either provide all --train-ids/--val-ids/--test-ids files or none.")

    if not has_all_split_files:
        ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            parser.error("--train-ratio + --val-ratio + --test-ratio must sum to 1.0.")

    return args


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


def load_dataset_jsonl(path: Path) -> Dict[str, Example]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")

    records: Dict[str, Example] = {}
    dropped_empty = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            content = line.strip()
            if not content:
                continue

            try:
                row = json.loads(content)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number} in {path}: {exc}") from exc

            for field in ("id", "whisper_text", "severity"):
                if field not in row:
                    raise ValueError(f"Missing field '{field}' at line {line_number} in {path}.")

            example_id = str(row["id"]).strip()
            if not example_id:
                raise ValueError(f"Empty 'id' at line {line_number} in {path}.")
            if example_id in records:
                raise ValueError(f"Duplicate id '{example_id}' found at line {line_number} in {path}.")

            whisper_text = str(row["whisper_text"]).strip()
            if not whisper_text:
                dropped_empty += 1
                continue

            severity = normalize_severity(str(row["severity"]))
            speaker_id = str(row["speaker_id"]).strip() if row.get("speaker_id") is not None else None

            records[example_id] = Example(
                example_id=example_id,
                whisper_text=whisper_text,
                severity=severity,
                speaker_id=speaker_id,
            )

    if not records:
        raise ValueError(f"No valid examples found in {path}.")
    if dropped_empty:
        LOGGER.warning("Dropped %d examples with empty whisper_text.", dropped_empty)

    return records


def load_id_list(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Split ID file does not exist: {path}")
    ids: List[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            value = line.strip()
            if not value:
                continue
            if value in seen:
                raise ValueError(f"Duplicate ID '{value}' in split file {path}.")
            seen.add(value)
            ids.append(value)
    if not ids:
        raise ValueError(f"Split file {path} is empty.")
    return ids


def split_from_files(
    records_by_id: Dict[str, Example],
    train_ids_path: Path,
    val_ids_path: Path,
    test_ids_path: Path,
) -> Tuple[List[Example], List[Example], List[Example]]:
    train_ids = load_id_list(train_ids_path)
    val_ids = load_id_list(val_ids_path)
    test_ids = load_id_list(test_ids_path)

    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("Split files overlap: train/val/test IDs must be disjoint.")

    all_split_ids = train_set | val_set | test_set
    unknown_ids = sorted(example_id for example_id in all_split_ids if example_id not in records_by_id)
    if unknown_ids:
        missing_preview = ", ".join(unknown_ids[:10])
        raise ValueError(f"{len(unknown_ids)} split IDs are not present in dataset (first: {missing_preview}).")

    unused_ids = set(records_by_id) - all_split_ids
    if unused_ids:
        LOGGER.warning("%d dataset examples are not assigned to any split and will be ignored.", len(unused_ids))

    return (
        [records_by_id[example_id] for example_id in train_ids],
        [records_by_id[example_id] for example_id in val_ids],
        [records_by_id[example_id] for example_id in test_ids],
    )


def split_automatically(
    records_by_id: Dict[str, Example],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[Example], List[Example], List[Example]]:
    records = list(records_by_id.values())
    ids = np.array([record.example_id for record in records])
    labels = np.array([LABEL2ID[record.severity] for record in records])

    def _stratify_or_none(y: np.ndarray) -> np.ndarray | None:
        counts = np.bincount(y, minlength=len(LABELS))
        return y if np.all(counts >= 2) else None

    try:
        train_val_ids, test_ids, train_val_labels, _ = train_test_split(
            ids,
            labels,
            test_size=test_ratio,
            random_state=seed,
            stratify=_stratify_or_none(labels),
        )
        val_fraction = val_ratio / (train_ratio + val_ratio)
        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=val_fraction,
            random_state=seed,
            stratify=_stratify_or_none(train_val_labels),
        )
    except ValueError as exc:
        LOGGER.warning("Stratified split failed (%s). Falling back to random split without stratification.", exc)
        train_val_ids, test_ids = train_test_split(ids, test_size=test_ratio, random_state=seed, stratify=None)
        val_fraction = val_ratio / (train_ratio + val_ratio)
        train_ids, val_ids = train_test_split(
            train_val_ids, test_size=val_fraction, random_state=seed, stratify=None
        )

    return (
        [records_by_id[example_id] for example_id in train_ids.tolist()],
        [records_by_id[example_id] for example_id in val_ids.tolist()],
        [records_by_id[example_id] for example_id in test_ids.tolist()],
    )


def compute_label_counts(examples: Sequence[Example]) -> Dict[str, int]:
    counts = {label: 0 for label in LABELS}
    for example in examples:
        counts[example.severity] += 1
    return counts


def compute_operational_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    label_ids = [LABEL2ID[label] for label in LABELS]
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    recalls = recall_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    normal_id = LABEL2ID["NORMAL"]
    urgency_id = LABEL2ID["URGENCY"]
    distress_id = LABEL2ID["DISTRESS"]

    false_alarm_count = int(cm[normal_id, urgency_id] + cm[normal_id, distress_id])
    normal_count = int(cm[normal_id].sum())
    false_alarm_rate = float(false_alarm_count / normal_count) if normal_count else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_urgency": float(recalls[urgency_id]),
        "recall_distress": float(recalls[distress_id]),
        "false_alarm_normal_to_emergency_count": int(false_alarm_count),
        "false_alarm_normal_to_emergency_rate": false_alarm_rate,
    }
    return metrics, cm


def create_run_dir(base_output_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_output_dir / f"run_{timestamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = base_output_dir / f"run_{timestamp}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def json_default_serializer(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default_serializer)


def save_confusion_matrix_csv(path: Path, cm: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + LABELS)
        for row_index, row in enumerate(cm):
            writer.writerow([LABELS[row_index]] + row.tolist())


def save_prediction_jsonl(
    path: Path,
    examples: Sequence[Example],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for example, true_id, pred_id, prob_vector in zip(examples, y_true, y_pred, probabilities):
            row = {
                "id": example.example_id,
                "speaker_id": example.speaker_id,
                "whisper_text": example.whisper_text,
                "true_severity": ID2LABEL[int(true_id)],
                "predicted_severity": ID2LABEL[int(pred_id)],
                "confidence": float(np.max(prob_vector)),
                "probabilities": {label: float(prob_vector[LABEL2ID[label]]) for label in LABELS},
            }
            handle.write(json.dumps(row) + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def validate_non_empty_splits(
    train_examples: Sequence[Example],
    val_examples: Sequence[Example],
    test_examples: Sequence[Example],
) -> None:
    if not train_examples:
        raise ValueError("Train split is empty.")
    if not val_examples:
        raise ValueError("Validation split is empty.")
    if not test_examples:
        raise ValueError("Test split is empty.")


def validate_split_for_training(train_examples: Sequence[Example]) -> None:
    counts = compute_label_counts(train_examples)
    missing = [label for label, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Train split is missing classes: {missing}. Training cannot proceed safely.")


def log_split_stats(name: str, examples: Sequence[Example]) -> None:
    counts = compute_label_counts(examples)
    LOGGER.info(
        "%s: n=%d | NORMAL=%d URGENCY=%d DISTRESS=%d",
        name,
        len(examples),
        counts["NORMAL"],
        counts["URGENCY"],
        counts["DISTRESS"],
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    metrics, cm = compute_operational_metrics(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        labels=[LABEL2ID[label] for label in LABELS],
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {"metrics": metrics, "classification_report": report, "confusion_matrix": cm}


def main() -> None:
    args = parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    seed_everything(args.seed)

    records_by_id = load_dataset_jsonl(args.dataset_jsonl)
    LOGGER.info("Loaded %d valid examples from %s", len(records_by_id), args.dataset_jsonl)

    if args.train_ids and args.val_ids and args.test_ids:
        train_examples, val_examples, test_examples = split_from_files(
            records_by_id, args.train_ids, args.val_ids, args.test_ids
        )
    else:
        train_examples, val_examples, test_examples = split_automatically(
            records_by_id, args.seed, args.train_ratio, args.val_ratio, args.test_ratio
        )

    validate_non_empty_splits(train_examples, val_examples, test_examples)
    validate_split_for_training(train_examples)
    log_split_stats("Train", train_examples)
    log_split_stats("Val", val_examples)
    log_split_stats("Test", test_examples)

    run_dir = create_run_dir(args.output_dir)
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Artifacts will be saved to: %s", run_dir)

    run_config = {
        "dataset_jsonl": str(args.dataset_jsonl),
        "train_ids": str(args.train_ids) if args.train_ids else None,
        "val_ids": str(args.val_ids) if args.val_ids else None,
        "test_ids": str(args.test_ids) if args.test_ids else None,
        "seed": args.seed,
        "ngram_range": [args.ngram_min, args.ngram_max],
        "max_features": args.max_features,
        "min_df": args.min_df,
        "max_df": args.max_df,
        "c": args.c,
        "max_iter": args.max_iter,
        "class_weight_balanced": args.class_weight_balanced,
        "train_size": len(train_examples),
        "val_size": len(val_examples),
        "test_size": len(test_examples),
    }
    save_json(run_dir / "run_config.json", run_config)

    vectorizer = TfidfVectorizer(
        ngram_range=(args.ngram_min, args.ngram_max),
        max_features=args.max_features,
        min_df=args.min_df,
        max_df=args.max_df,
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
    )

    classifier_kwargs: Dict[str, Any] = {
        "C": args.c,
        "max_iter": args.max_iter,
        "random_state": args.seed,
        "class_weight": "balanced" if args.class_weight_balanced else None,
        "solver": "lbfgs",
    }
    signature = inspect.signature(LogisticRegression.__init__)
    if "multi_class" in signature.parameters:
        classifier_kwargs["multi_class"] = "multinomial"
    classifier = LogisticRegression(**classifier_kwargs)

    train_texts = [example.whisper_text for example in train_examples]
    train_labels = np.array([LABEL2ID[example.severity] for example in train_examples], dtype=int)
    val_texts = [example.whisper_text for example in val_examples]
    val_labels = np.array([LABEL2ID[example.severity] for example in val_examples], dtype=int)
    test_texts = [example.whisper_text for example in test_examples]
    test_labels = np.array([LABEL2ID[example.severity] for example in test_examples], dtype=int)

    x_train = vectorizer.fit_transform(train_texts)
    x_val = vectorizer.transform(val_texts)
    x_test = vectorizer.transform(test_texts)

    LOGGER.info("Starting baseline training...")
    classifier.fit(x_train, train_labels)
    LOGGER.info("Training complete.")

    val_pred = classifier.predict(x_val)
    val_proba = classifier.predict_proba(x_val)
    test_pred = classifier.predict(x_test)
    test_proba = classifier.predict_proba(x_test)

    val_eval = evaluate_predictions(val_labels, val_pred)
    test_eval = evaluate_predictions(test_labels, test_pred)

    payload = {
        "val_metrics": val_eval["metrics"],
        "test_metrics": test_eval["metrics"],
        "classification_report_val": val_eval["classification_report"],
        "classification_report_test": test_eval["classification_report"],
        "label_mapping": LABEL2ID,
    }
    save_json(run_dir / "metrics_test.json", payload)
    save_confusion_matrix_csv(run_dir / "confusion_matrix_test.csv", test_eval["confusion_matrix"])

    dump(vectorizer, model_dir / "vectorizer.joblib")
    dump(classifier, model_dir / "logreg.joblib")

    if args.save_test_predictions:
        save_prediction_jsonl(run_dir / "test_predictions.jsonl", test_examples, test_labels, test_pred, test_proba)
        save_prediction_jsonl(run_dir / "val_predictions.jsonl", val_examples, val_labels, val_pred, val_proba)

    LOGGER.info(
        "Validation metrics: accuracy=%.4f | recall_urgency=%.4f | recall_distress=%.4f | false_alarm_rate=%.4f",
        val_eval["metrics"]["accuracy"],
        val_eval["metrics"]["recall_urgency"],
        val_eval["metrics"]["recall_distress"],
        val_eval["metrics"]["false_alarm_normal_to_emergency_rate"],
    )
    LOGGER.info(
        "Test metrics: accuracy=%.4f | recall_urgency=%.4f | recall_distress=%.4f | false_alarm_rate=%.4f",
        test_eval["metrics"]["accuracy"],
        test_eval["metrics"]["recall_urgency"],
        test_eval["metrics"]["recall_distress"],
        test_eval["metrics"]["false_alarm_normal_to_emergency_rate"],
    )
    LOGGER.info("Finished. Outputs written to %s", run_dir)


if __name__ == "__main__":
    main()
