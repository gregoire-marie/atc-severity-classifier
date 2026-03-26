#!/usr/bin/env python3
"""Run both baselines + transformer training, then delegate reporting to eval.py."""

from __future__ import annotations

import argparse
import logging
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

LOGGER = logging.getLogger("train_pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run keyword baseline + TF-IDF baseline + Transformer training, "
            "then generate reports via eval.py."
        )
    )
    parser.add_argument(
        "--dataset-jsonl",
        type=Path,
        default=Path("data/whisper/dataset_whisper.jsonl"),
        help="Path to dataset JSONL file.",
    )
    parser.add_argument("--train-ids", type=Path, help="Path to train split ID list.")
    parser.add_argument("--val-ids", type=Path, help="Path to validation split ID list.")
    parser.add_argument("--test-ids", type=Path, help="Path to test split ID list.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-test-predictions", action="store_true", default=True)

    parser.add_argument(
        "--baseline-output-dir",
        type=Path,
        default=Path("outputs/baselines"),
        help=(
            "Baselines root directory. Outputs are written to "
            "<root>/keyword/run_* and <root>/tfidf_lr/run_*."
        ),
    )
    parser.add_argument("--keyword-baseline-extra-args", type=str, default="")
    parser.add_argument(
        "--tfidf-baseline-extra-args",
        "--baseline-extra-args",
        dest="tfidf_baseline_extra_args",
        type=str,
        default="",
    )

    parser.add_argument(
        "--transformer-output-dir",
        "--output-dir",
        dest="transformer_output_dir",
        type=Path,
        default=Path("outputs/transformer"),
    )
    parser.add_argument(
        "--num-epochs",
        type=float,
        default=30,
        help="Forwarded to train_llm.py --num-epochs (default aligned with previous usage).",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=16,
        help="Forwarded to train_llm.py --train-batch-size (default aligned with previous usage).",
    )
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--transformer-extra-args", type=str, default="")

    parser.add_argument("--eval-out-dir", type=Path, default=Path("outputs/reports"))
    parser.add_argument("--eval-predictions-jsonl", type=Path, default=None)
    parser.add_argument("--eval-run-dir", type=Path, default=None)
    parser.add_argument("--eval-extra-args", type=str, default="")

    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip both keyword baseline and TF-IDF baseline.",
    )
    parser.add_argument("--skip-keyword-baseline", action="store_true")
    parser.add_argument("--skip-tfidf-baseline", action="store_true")
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Deprecated alias of --skip-eval; retained for backward compatibility.",
    )

    parser.add_argument(
        "--python-bin",
        type=str,
        default=sys.executable,
        help="Python interpreter used to launch child training scripts.",
    )

    args = parser.parse_args()

    id_file_args = [args.train_ids, args.val_ids, args.test_ids]
    has_any_split_file = any(path is not None for path in id_file_args)
    has_all_split_files = all(path is not None for path in id_file_args)
    if has_any_split_file and not has_all_split_files:
        parser.error("Either provide all --train-ids/--val-ids/--test-ids files or none.")

    if args.eval_predictions_jsonl is not None and args.eval_run_dir is not None:
        parser.error("Use only one of --eval-predictions-jsonl or --eval-run-dir.")

    return args


def build_shared_data_args(args: argparse.Namespace) -> List[str]:
    shared = ["--dataset-jsonl", str(args.dataset_jsonl)]
    if args.train_ids and args.val_ids and args.test_ids:
        shared.extend(
            [
                "--train-ids",
                str(args.train_ids),
                "--val-ids",
                str(args.val_ids),
                "--test-ids",
                str(args.test_ids),
            ]
        )
    return shared


def run_command(step_name: str, command: List[str]) -> None:
    LOGGER.info("Running %s: %s", step_name, shlex.join(command))
    subprocess.run(command, check=True)


def script_paths() -> tuple[Path, Path, Path, Path]:
    src_dir = Path(__file__).resolve().parent
    keyword_baseline_script = src_dir / "train" / "train_keyword_baseline.py"
    tfidf_baseline_script = src_dir / "train" / "train_baseline.py"
    transformer_script = src_dir / "train" / "train_llm.py"
    eval_script = src_dir / "eval.py"
    return keyword_baseline_script, tfidf_baseline_script, transformer_script, eval_script


def ensure_scripts_exist(paths: Sequence[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        rendered = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required script(s) not found: {rendered}")


def parse_extra_args(extra: str) -> List[str]:
    return shlex.split(extra) if extra.strip() else []


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    keyword_baseline_script, tfidf_baseline_script, transformer_script, eval_script = script_paths()
    ensure_scripts_exist([keyword_baseline_script, tfidf_baseline_script, transformer_script, eval_script])

    if args.skip_plot:
        LOGGER.warning("--skip-plot is deprecated; using --skip-eval semantics.")
        args.skip_eval = True

    shared_data_args = build_shared_data_args(args)

    try:
        baselines_root = args.baseline_output_dir
        keyword_baseline_out_dir = baselines_root / "keyword"
        tfidf_baseline_out_dir = baselines_root / "tfidf_lr"

        if not args.skip_baseline and not args.skip_keyword_baseline:
            keyword_cmd = [args.python_bin, str(keyword_baseline_script), *shared_data_args]
            keyword_cmd.extend(["--output-dir", str(keyword_baseline_out_dir), "--seed", str(args.seed)])
            if args.save_test_predictions:
                keyword_cmd.append("--save-test-predictions")
            keyword_cmd.extend(parse_extra_args(args.keyword_baseline_extra_args))
            run_command("baseline_keyword", keyword_cmd)

        if not args.skip_baseline and not args.skip_tfidf_baseline:
            tfidf_cmd = [args.python_bin, str(tfidf_baseline_script), *shared_data_args]
            tfidf_cmd.extend(["--output-dir", str(tfidf_baseline_out_dir), "--seed", str(args.seed)])
            if args.save_test_predictions:
                tfidf_cmd.append("--save-test-predictions")
            tfidf_cmd.extend(parse_extra_args(args.tfidf_baseline_extra_args))
            run_command("baseline_tfidf_lr", tfidf_cmd)

        if not args.skip_transformer:
            transformer_cmd = [args.python_bin, str(transformer_script), *shared_data_args]
            transformer_cmd.extend(["--output-dir", str(args.transformer_output_dir), "--seed", str(args.seed)])
            transformer_cmd.extend(["--num-epochs", str(args.num_epochs)])
            transformer_cmd.extend(["--train-batch-size", str(args.train_batch_size)])
            if args.use_class_weights:
                transformer_cmd.append("--use-class-weights")
            if args.local_files_only:
                transformer_cmd.append("--local-files-only")
            if args.save_test_predictions:
                transformer_cmd.append("--save-test-predictions")
            transformer_cmd.extend(parse_extra_args(args.transformer_extra_args))
            run_command("transformer", transformer_cmd)

        if not args.skip_eval:
            eval_cmd = [args.python_bin, str(eval_script), "--out-dir", str(args.eval_out_dir)]
            eval_cmd.extend(["--keyword-baseline-runs-root", str(keyword_baseline_out_dir)])
            eval_cmd.extend(["--tfidf-baseline-runs-root", str(tfidf_baseline_out_dir)])
            eval_cmd.extend(["--transformer-runs-root", str(args.transformer_output_dir)])
            if args.eval_predictions_jsonl is not None:
                eval_cmd.extend(["--transformer-predictions-jsonl", str(args.eval_predictions_jsonl)])
            elif args.eval_run_dir is not None:
                eval_cmd.extend(["--transformer-run-dir", str(args.eval_run_dir)])
            eval_cmd.extend(parse_extra_args(args.eval_extra_args))
            run_command("eval", eval_cmd)

    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc

    LOGGER.info("Training pipeline completed successfully.")


if __name__ == "__main__":
    main()
