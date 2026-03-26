#!/usr/bin/env python3
"""Train the Transformer severity classifier from Whisper transcripts (JSONL)."""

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
import torch
import transformers
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from loss_curve_artifacts import write_loss_curve_artifacts

LOGGER = logging.getLogger("train_llm")

LABELS = ["NORMAL", "URGENCY", "DISTRESS"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}


@dataclass(frozen=True)
class Example:
    example_id: str
    whisper_text: str
    severity: str
    speaker_id: str | None


class WhisperSeverityDataset(torch.utils.data.Dataset):
    def __init__(self, examples: Sequence[Example], tokenizer: Any, max_length: int) -> None:
        self.examples = list(examples)
        self.labels = [LABEL2ID[example.severity] for example in self.examples]
        self.encodings = tokenizer(
            [example.whisper_text for example in self.examples],
            truncation=True,
            max_length=max_length,
            padding=False,
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


class WeightedLossTrainer(Trainer):
    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
        **_: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits") if isinstance(outputs, dict) else outputs.logits

        loss_fct = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device) if self.class_weights is not None else None
        )
        loss = loss_fct(logits.view(-1, len(LABELS)), labels.view(-1))

        if return_outputs:
            return loss, outputs
        return loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Transformer classifier from Whisper transcript JSONL outputs."
    )
    parser.add_argument("--dataset-jsonl", type=Path, required=True, help="Path to dataset JSONL file.")
    parser.add_argument("--train-ids", type=Path, help="Path to train split ID list.")
    parser.add_argument("--val-ids", type=Path, help="Path to validation split ID list.")
    parser.add_argument("--test-ids", type=Path, help="Path to test split ID list.")

    parser.add_argument("--model-name", type=str, default="xlm-roberta-base")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/transformer"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=128)

    parser.add_argument("--num-epochs", type=float, default=5.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--metric-for-best-model", type=str, default="eval_recall_distress")
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--save-test-predictions", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")

    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)

    args = parser.parse_args()

    id_file_args = [args.train_ids, args.val_ids, args.test_ids]
    has_any_split_file = any(path is not None for path in id_file_args)
    has_all_split_files = all(path is not None for path in id_file_args)
    if has_any_split_file and not has_all_split_files:
        parser.error("Either provide all --train-ids/--val-ids/--test-ids files or none.")

    if not has_all_split_files:
        ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            parser.error("--train-ratio + --val-ratio + --test-ratio must sum to 1.0.")

    if args.metric_for_best_model not in {"eval_recall_distress", "eval_recall_urgency", "eval_loss"}:
        parser.error("--metric-for-best-model must be one of: eval_recall_distress, eval_recall_urgency, eval_loss.")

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


def compute_class_weights(train_labels: Sequence[int]) -> torch.Tensor:
    counts = np.bincount(np.array(train_labels), minlength=len(LABELS))
    if np.any(counts == 0):
        missing = [LABELS[index] for index, count in enumerate(counts) if count == 0]
        raise ValueError(f"Cannot compute class weights. Missing class(es) in train split: {missing}.")
    weights = counts.sum() / (len(LABELS) * counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


def compute_operational_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray]:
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


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    metrics, _ = compute_operational_metrics(labels, preds)
    return metrics


def build_training_args(args: argparse.Namespace, output_dir: Path) -> TrainingArguments:
    greater_is_better = args.metric_for_best_model != "eval_loss"
    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.num_epochs,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": args.metric_for_best_model,
        "greater_is_better": greater_is_better,
        "seed": args.seed,
        "dataloader_num_workers": args.num_workers,
        "remove_unused_columns": False,
        "logging_strategy": "steps",
        "save_strategy": "epoch",
        "report_to": "none",
        "fp16": torch.cuda.is_available(),
    }
    if args.warmup_ratio > 0:
        kwargs["warmup_ratio"] = args.warmup_ratio

    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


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


def save_json(path: Path, payload: Any) -> None:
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
    torch.manual_seed(seed)
    set_seed(seed)


def validate_split_for_training(train_examples: Sequence[Example]) -> None:
    counts = compute_label_counts(train_examples)
    missing = [label for label, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Train split is missing classes: {missing}. Training cannot proceed safely.")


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


def log_split_stats(name: str, examples: Sequence[Example]) -> None:
    counts = compute_label_counts(examples)
    LOGGER.info("%s: n=%d | NORMAL=%d URGENCY=%d DISTRESS=%d", name, len(examples), counts["NORMAL"], counts["URGENCY"], counts["DISTRESS"])


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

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
    trainer_output_dir = run_dir / "hf_trainer"
    LOGGER.info("Artifacts will be saved to: %s", run_dir)

    run_config = {
        "dataset_jsonl": str(args.dataset_jsonl),
        "train_ids": str(args.train_ids) if args.train_ids else None,
        "val_ids": str(args.val_ids) if args.val_ids else None,
        "test_ids": str(args.test_ids) if args.test_ids else None,
        "model_name": args.model_name,
        "seed": args.seed,
        "max_length": args.max_length,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "logging_steps": args.logging_steps,
        "warmup_ratio": args.warmup_ratio,
        "early_stopping_patience": args.early_stopping_patience,
        "metric_for_best_model": args.metric_for_best_model,
        "use_class_weights": args.use_class_weights,
        "train_size": len(train_examples),
        "val_size": len(val_examples),
        "test_size": len(test_examples),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
    }
    save_json(run_dir / "run_config.json", run_config)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=True,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        local_files_only=args.local_files_only,
    )

    train_dataset = WhisperSeverityDataset(train_examples, tokenizer=tokenizer, max_length=args.max_length)
    val_dataset = WhisperSeverityDataset(val_examples, tokenizer=tokenizer, max_length=args.max_length)
    test_dataset = WhisperSeverityDataset(test_examples, tokenizer=tokenizer, max_length=args.max_length)

    class_weights = None
    if args.use_class_weights:
        class_weights = compute_class_weights(train_dataset.labels)
        LOGGER.info("Class weights: %s", class_weights.tolist())

    training_args = build_training_args(args, trainer_output_dir)
    callbacks: List[Any] = []
    if args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if torch.cuda.is_available() else None,
    )

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": collator,
        "compute_metrics": compute_metrics,
        "callbacks": callbacks,
    }
    trainer_signature = inspect.signature(Trainer.__init__)
    if "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer

    if args.use_class_weights:
        trainer = WeightedLossTrainer(class_weights=class_weights, **trainer_kwargs)
    else:
        trainer = Trainer(**trainer_kwargs)

    LOGGER.info("Starting training...")
    train_result = trainer.train()
    LOGGER.info("Training complete.")
    curve_artifacts = write_loss_curve_artifacts(
        run_dir=run_dir,
        log_history=list(trainer.state.log_history or []),
    )

    best_model_dir = run_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    raw_predictions = trainer.predict(test_dataset)
    logits = raw_predictions.predictions[0] if isinstance(raw_predictions.predictions, tuple) else raw_predictions.predictions
    y_true = raw_predictions.label_ids.astype(int)
    y_pred = np.argmax(logits, axis=-1).astype(int)
    probabilities = torch.softmax(torch.tensor(logits), dim=-1).cpu().numpy()

    operational_metrics, cm = compute_operational_metrics(y_true, y_pred)
    class_report = classification_report(
        y_true,
        y_pred,
        labels=[LABEL2ID[label] for label in LABELS],
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    final_payload = {
        "test_metrics": operational_metrics,
        "classification_report": class_report,
        "trainer_train_metrics": train_result.metrics,
        "trainer_test_metrics": raw_predictions.metrics,
        "label_mapping": LABEL2ID,
        "training_curve_artifacts": curve_artifacts,
    }

    save_json(run_dir / "metrics_test.json", final_payload)
    save_confusion_matrix_csv(run_dir / "confusion_matrix_test.csv", cm)

    if args.save_test_predictions:
        save_prediction_jsonl(run_dir / "test_predictions.jsonl", test_examples, y_true, y_pred, probabilities)

    LOGGER.info(
        "Test metrics: accuracy=%.4f | recall_urgency=%.4f | recall_distress=%.4f | false_alarm_rate=%.4f",
        operational_metrics["accuracy"],
        operational_metrics["recall_urgency"],
        operational_metrics["recall_distress"],
        operational_metrics["false_alarm_normal_to_emergency_rate"],
    )
    LOGGER.info("Finished. Outputs written to %s", run_dir)


if __name__ == "__main__":
    main()
