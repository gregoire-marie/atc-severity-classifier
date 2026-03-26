from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


VALID_SPLITS = ("train", "val", "test")
VALID_SPLIT_SET = set(VALID_SPLITS)
VALID_SEVERITIES = {"NORMAL", "URGENCY", "DISTRESS"}
OK_AUDIO_STATUSES = {"generated", "skipped_existing", "ok"}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_SPACES_RE = re.compile(r"\s+")
_CALLSIGN_TOKEN_RE = re.compile(r"\b[a-z]{2,}\d+[a-z]*\b", flags=re.IGNORECASE)
_NUMBER_TOKEN_RE = re.compile(r"\b\d+[a-z]?\b", flags=re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the full dataset pipeline in one command: "
            "generate scripts -> make splits -> generate audio -> run Whisper ASR -> build data/dataset.jsonl "
            "and run dataset integrity checks."
        )
    )

    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable))

    parser.add_argument("--scripts-template-jsonl", type=Path, default=Path("src/resources/scripts.jsonl"))
    parser.add_argument("--scripts-jsonl", type=Path, default=Path("data/scripts/scripts_1000.jsonl"))
    parser.add_argument("--total", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--train", type=int, default=700)
    parser.add_argument("--val", type=int, default=150)
    parser.add_argument("--test", type=int, default=150)

    parser.add_argument("--audio-root", type=Path, default=Path("data/audio"))
    parser.add_argument("--tts-backend", choices=["auto", "say", "pyttsx3"], default="auto")
    parser.add_argument(
        "--voices",
        type=str,
        default="Aman,Daniel,Fred,Junior,Karen,Kathy,Moira,Rishi,Samantha,Tessa",
        help="Comma-separated voice list forwarded to generate_audio_messages.py --voices.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=3,
        help=(
            "Number of synthetic speaker slots forwarded to audio generation. "
            "With --split-isolated-speakers, this count is per split "
            "(train/val/test each get this many voices, so 3 x num-speakers voices are needed). "
            "When split isolation is enabled, generation fails if voices are insufficient. "
            "Without split isolation, one shared pool of num-speakers voices is reused across all splits."
        ),
    )
    parser.add_argument(
        "--split-isolated-speakers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Forward --split-isolated-speakers to audio generation (enabled by default).",
    )
    parser.add_argument(
        "--english-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Forward --english-only to audio generation (enabled by default).",
    )
    parser.add_argument("--rate-min", type=int, default=155)
    parser.add_argument("--rate-max", type=int, default=280)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument(
        "--atc-effects-profile",
        choices=["none", "light", "medium", "heavy", "mixed"],
        default="heavy",
    )
    parser.add_argument("--noise-snr-db", type=float, default=None)
    parser.add_argument("--leading-silence-ms", type=int, default=80)
    parser.add_argument("--trailing-silence-ms", type=int, default=120)
    parser.add_argument("--silence-jitter-ms", type=int, default=60)
    parser.add_argument("--audio-log-every", type=int, default=50)
    parser.add_argument("--overwrite-audio", action="store_true")
    parser.add_argument("--audio-limit", type=int, default=0)
    parser.add_argument("--audio-stop-on-error", action="store_true")

    parser.add_argument("--whisper-out-dir", type=Path, default=Path("data/whisper"))
    parser.add_argument("--whisper-backend", choices=["auto", "whisper", "faster-whisper"], default="whisper")
    parser.add_argument("--whisper-model", type=str, default="small")
    parser.add_argument("--whisper-device", type=str, default="auto")
    parser.add_argument("--whisper-language", type=str, default="en")
    parser.add_argument("--whisper-model-cache-dir", type=Path, default=Path("models/whisper"))
    parser.add_argument(
        "--whisper-ca-bundle",
        type=Path,
        default=None,
        help="Optional PEM CA bundle path for Whisper model downloads.",
    )
    parser.add_argument(
        "--whisper-insecure-model-download",
        action="store_true",
        help="Disable TLS verification while downloading Whisper model files (last resort).",
    )
    parser.add_argument("--overwrite-asr", action="store_true")
    parser.add_argument(
        "--ignore-missing-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--asr-limit", type=int, default=0)

    parser.add_argument("--dataset-jsonl", type=Path, default=Path("data/dataset.jsonl"))
    parser.add_argument("--checks-report", type=Path, default=Path("data/dataset_checks.json"))
    parser.add_argument("--allow-missing-dataset-ids", action="store_true")
    parser.add_argument("--fail-on-warnings", action="store_true", default=True)

    parser.add_argument("--skip-generate-scripts", action="store_true")
    parser.add_argument("--skip-splits", action="store_true")
    parser.add_argument("--skip-generate-audio", action="store_true")
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument(
        "--overwrite-scripts",
        action="store_true",
        help="Regenerate scripts JSONL even if it already exists.",
    )
    parser.add_argument(
        "--overwrite-splits",
        action="store_true",
        help="Regenerate split files even if they already exist.",
    )
    parser.add_argument("--dry-run-steps", action="store_true", help="Print step commands but do not execute them.")

    args = parser.parse_args()

    if args.total <= 0:
        parser.error("--total must be > 0.")
    if args.train <= 0 or args.val <= 0 or args.test <= 0:
        parser.error("--train/--val/--test must all be > 0.")
    if args.train + args.val + args.test != args.total:
        parser.error("--train + --val + --test must equal --total.")
    if args.num_speakers <= 0:
        parser.error("--num-speakers must be > 0.")
    if args.rate_min <= 0 or args.rate_max <= 0:
        parser.error("--rate-min and --rate-max must be > 0.")
    if args.rate_min > args.rate_max:
        parser.error("--rate-min cannot be greater than --rate-max.")
    if args.sample_rate <= 0:
        parser.error("--sample-rate must be > 0.")
    if args.leading_silence_ms < 0 or args.trailing_silence_ms < 0:
        parser.error("--leading-silence-ms and --trailing-silence-ms must be >= 0.")
    if args.silence_jitter_ms < 0:
        parser.error("--silence-jitter-ms must be >= 0.")
    if args.audio_log_every <= 0:
        parser.error("--audio-log-every must be > 0.")
    if args.audio_limit < 0:
        parser.error("--audio-limit must be >= 0.")
    if args.asr_limit < 0:
        parser.error("--asr-limit must be >= 0.")

    return args


def resolve_script_path(project_root: Path, script_stem: str) -> Path:
    candidates = [
        project_root / "src" / f"{script_stem}.py",
        project_root / "src" / "scripts" / f"{script_stem}.py",
        project_root / "src" / "datasets" / f"{script_stem}.py",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find {script_stem}.py. Checked: {checked}")


def run_step(step_name: str, command: Sequence[str], dry_run: bool, cwd: Path) -> None:
    printable = " ".join(command)
    print(f"[step] {step_name}")
    print(f"       {printable}")
    if dry_run:
        return
    subprocess.run(command, check=True, cwd=str(cwd))


def resolve_relative_to(root: Path, path: Path) -> Path:
    if path.is_absolute():
        return path
    return root / path


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number} in {path}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def read_ids_file(path: Path) -> List[str]:
    ids: List[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = line.strip()
            if not value:
                continue
            if value in seen:
                raise ValueError(f"Duplicate id '{value}' in {path} at line {line_number}.")
            seen.add(value)
            ids.append(value)
    if not ids:
        raise ValueError(f"Split file is empty: {path}")
    return ids


def normalize_text(text: str) -> str:
    normalized = text.lower()
    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    normalized = _SPACES_RE.sub(" ", normalized).strip()
    return normalized


def redact_callsign_and_numbers(text: str) -> str:
    value = text.strip()
    if "," in value:
        _, tail = value.split(",", 1)
        value = "<callsign>," + tail
    value = _CALLSIGN_TOKEN_RE.sub("<callsign>", value)
    value = _NUMBER_TOKEN_RE.sub("<num>", value)
    return value


def check_exists(path: Path, hard_errors: List[str], description: str) -> bool:
    if path.exists():
        return True
    hard_errors.append(f"Missing {description}: {path}")
    return False


def build_split_map(
    split_ids: Mapping[str, List[str]],
    hard_errors: List[str],
) -> Dict[str, str]:
    split_map: Dict[str, str] = {}
    for split, ids in split_ids.items():
        for example_id in ids:
            prev = split_map.get(example_id)
            if prev is not None and prev != split:
                hard_errors.append(
                    f"ID '{example_id}' appears in multiple split files ({prev}, {split})."
                )
            split_map[example_id] = split
    return split_map


def summarize_overlap(items_a: set[str], items_b: set[str]) -> Tuple[int, List[str]]:
    overlap = sorted(items_a & items_b)
    return len(overlap), overlap[:10]


def run_checks_and_build_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    hard_errors: List[str] = []
    warnings: List[str] = []
    stats: Dict[str, Any] = {}

    scripts_jsonl = args.scripts_jsonl
    splits_dir = args.splits_dir
    audio_root = args.audio_root
    whisper_out_dir = args.whisper_out_dir
    asr_dataset_jsonl = whisper_out_dir / "dataset_whisper.jsonl"
    transcripts_jsonl = whisper_out_dir / "transcripts.jsonl"
    audio_manifest_jsonl = audio_root / "audio_manifest.jsonl"

    scripts_rows: List[Dict[str, Any]] = []
    scripts_by_id: Dict[str, Dict[str, Any]] = {}

    if check_exists(scripts_jsonl, hard_errors, "scripts JSONL"):
        scripts_rows = read_jsonl(scripts_jsonl)
        for line_number, row in enumerate(scripts_rows, start=1):
            example_id = str(row.get("id", "")).strip()
            severity = str(row.get("severity", "")).strip().upper()
            clean_text = str(row.get("clean_text", "")).strip()
            if not example_id:
                hard_errors.append(f"scripts JSONL line {line_number}: missing id.")
                continue
            if example_id in scripts_by_id:
                hard_errors.append(f"Duplicate script id '{example_id}' in {scripts_jsonl}.")
                continue
            if severity not in VALID_SEVERITIES:
                hard_errors.append(
                    f"scripts JSONL line {line_number}: invalid severity '{severity}' for id={example_id}."
                )
            if not clean_text:
                hard_errors.append(f"scripts JSONL line {line_number}: empty clean_text for id={example_id}.")
            scripts_by_id[example_id] = row

    stats["scripts_total"] = len(scripts_by_id)

    split_ids: Dict[str, List[str]] = {}
    for split in VALID_SPLITS:
        split_file = splits_dir / f"{split}_ids.txt"
        if not check_exists(split_file, hard_errors, f"{split} split file"):
            continue
        try:
            split_ids[split] = read_ids_file(split_file)
        except ValueError as exc:
            hard_errors.append(str(exc))

    if len(split_ids) == len(VALID_SPLITS):
        train_set = set(split_ids["train"])
        val_set = set(split_ids["val"])
        test_set = set(split_ids["test"])

        count, preview = summarize_overlap(train_set, val_set)
        if count:
            hard_errors.append(f"train_ids and val_ids overlap ({count}). First: {preview}")

        count, preview = summarize_overlap(train_set, test_set)
        if count:
            hard_errors.append(f"train_ids and test_ids overlap ({count}). First: {preview}")

        count, preview = summarize_overlap(val_set, test_set)
        if count:
            hard_errors.append(f"val_ids and test_ids overlap ({count}). First: {preview}")

        expected_sizes = {"train": args.train, "val": args.val, "test": args.test}
        for split in VALID_SPLITS:
            actual = len(split_ids[split])
            if actual != expected_sizes[split]:
                warnings.append(
                    f"{split}_ids.txt has {actual} ids but expected {expected_sizes[split]} from CLI arguments."
                )

        if scripts_by_id:
            split_union = train_set | val_set | test_set
            script_ids = set(scripts_by_id)

            missing = sorted(script_ids - split_union)
            extra = sorted(split_union - script_ids)
            if missing:
                hard_errors.append(
                    f"{len(missing)} script ids are missing from split files. First: {missing[:10]}"
                )
            if extra:
                hard_errors.append(
                    f"{len(extra)} split ids do not exist in scripts JSONL. First: {extra[:10]}"
                )

    split_map = build_split_map(split_ids, hard_errors) if split_ids else {}
    stats["split_sizes"] = {split: len(ids) for split, ids in split_ids.items()}

    assignments_path = splits_dir / "split_assignments.jsonl"
    if assignments_path.exists():
        assignment_rows = read_jsonl(assignments_path)
        assignment_map: Dict[str, str] = {}
        for index, row in enumerate(assignment_rows, start=1):
            example_id = str(row.get("id", "")).strip()
            split = str(row.get("split", "")).strip().lower()
            if not example_id or split not in VALID_SPLIT_SET:
                hard_errors.append(f"Invalid row #{index} in split_assignments.jsonl: {row}")
                continue
            if example_id in assignment_map:
                hard_errors.append(f"Duplicate id '{example_id}' in split_assignments.jsonl.")
                continue
            assignment_map[example_id] = split
        if split_map:
            mismatches = [
                f"{example_id}:{split_map.get(example_id)}!={split}"
                for example_id, split in assignment_map.items()
                if split_map.get(example_id) != split
            ]
            if mismatches:
                hard_errors.append(
                    f"split_assignments.jsonl does not match train/val/test id files. First: {mismatches[:10]}"
                )

    exact_dup_groups = 0
    redacted_dup_groups = 0
    if scripts_by_id and split_map:
        normalized_to_splits: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        redacted_to_splits: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        template_to_splits: Dict[str, set[str]] = defaultdict(set)

        for example_id, row in scripts_by_id.items():
            split = split_map.get(example_id)
            if split is None:
                continue
            clean_text = str(row.get("clean_text", "")).strip()
            template_id = str(row.get("template_id", "")).strip()

            normalized = normalize_text(clean_text)
            normalized_to_splits[normalized][split].append(example_id)

            redacted = normalize_text(redact_callsign_and_numbers(clean_text))
            redacted_to_splits[redacted][split].append(example_id)

            if template_id:
                template_to_splits[template_id].add(split)

        exact_cross_split_examples: List[str] = []
        for normalized, per_split in normalized_to_splits.items():
            if len(per_split) <= 1:
                continue
            exact_dup_groups += 1
            preview_ids: List[str] = []
            for split in VALID_SPLITS:
                preview_ids.extend(per_split.get(split, [])[:2])
            exact_cross_split_examples.append(f"text='{normalized[:80]}' ids={preview_ids[:6]}")

        if exact_dup_groups:
            hard_errors.append(
                "Exact cross-split script duplicates detected "
                f"({exact_dup_groups} groups). First: {exact_cross_split_examples[:5]}"
            )

        redacted_cross_split_examples: List[str] = []
        for redacted, per_split in redacted_to_splits.items():
            if len(per_split) <= 1:
                continue
            redacted_dup_groups += 1
            preview_ids = []
            for split in VALID_SPLITS:
                preview_ids.extend(per_split.get(split, [])[:2])
            redacted_cross_split_examples.append(f"pattern='{redacted[:80]}' ids={preview_ids[:6]}")

        if redacted_dup_groups:
            warnings.append(
                "Potential near-duplicate script leakage across splits "
                f"(callsign/number-redacted patterns: {redacted_dup_groups} groups). "
                f"First: {redacted_cross_split_examples[:5]}"
            )

        templates_across_splits = sorted(
            template_id for template_id, splits in template_to_splits.items() if len(splits) > 1
        )
        if templates_across_splits:
            warnings.append(
                "Template leakage warning: some template_id values appear in multiple splits. "
                f"Count={len(templates_across_splits)} First={templates_across_splits[:10]}"
            )
        stats["templates_across_splits"] = len(templates_across_splits)

    stats["exact_duplicate_groups_cross_split"] = exact_dup_groups
    stats["near_duplicate_groups_cross_split"] = redacted_dup_groups

    dataset_rows_raw: List[Dict[str, Any]] = []
    canonical_dataset_rows: List[Dict[str, Any]] = []
    dataset_by_id: Dict[str, Dict[str, Any]] = {}
    dataset_split_counts: Counter[str] = Counter()
    dataset_label_counts: Counter[str] = Counter()
    split_label_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    speakers_by_split: Dict[str, set[str]] = defaultdict(set)
    metadata_leakage_hits = 0

    if check_exists(asr_dataset_jsonl, hard_errors, "ASR dataset JSONL"):
        dataset_rows_raw = read_jsonl(asr_dataset_jsonl)
        for line_number, row in enumerate(dataset_rows_raw, start=1):
            for field in ("id", "whisper_text", "severity"):
                if field not in row:
                    hard_errors.append(f"{asr_dataset_jsonl} line {line_number}: missing '{field}'.")
            example_id = str(row.get("id", "")).strip()
            whisper_text = str(row.get("whisper_text", "")).strip()
            severity = str(row.get("severity", "")).strip().upper()
            split = str(row.get("split", "")).strip().lower()
            if not split and example_id in split_map:
                split = split_map[example_id]

            if not example_id:
                hard_errors.append(f"{asr_dataset_jsonl} line {line_number}: empty id.")
                continue
            if example_id in dataset_by_id:
                hard_errors.append(f"Duplicate id '{example_id}' in {asr_dataset_jsonl}.")
                continue
            if not whisper_text:
                hard_errors.append(f"{asr_dataset_jsonl} line {line_number}: empty whisper_text for id={example_id}.")
            if severity not in VALID_SEVERITIES:
                hard_errors.append(
                    f"{asr_dataset_jsonl} line {line_number}: invalid severity '{severity}' for id={example_id}."
                )
            if split not in VALID_SPLIT_SET:
                hard_errors.append(
                    f"{asr_dataset_jsonl} line {line_number}: invalid split '{split}' for id={example_id}."
                )
            if scripts_by_id and example_id not in scripts_by_id:
                hard_errors.append(f"{asr_dataset_jsonl}: id '{example_id}' does not exist in scripts JSONL.")
            if split_map and example_id in split_map and split != split_map[example_id]:
                hard_errors.append(
                    f"{asr_dataset_jsonl}: split mismatch for id={example_id}: dataset={split} expected={split_map[example_id]}"
                )

            speaker_id_raw = row.get("speaker_id")
            speaker_id = str(speaker_id_raw).strip() if speaker_id_raw is not None else None
            if speaker_id == "":
                speaker_id = None

            text_lower = whisper_text.lower()
            if (
                re.search(r"\b(severity|label)\b", text_lower)
                or re.search(r"\bsc_\d{3,}\b", text_lower)
                or ".wav" in text_lower
            ):
                metadata_leakage_hits += 1

            dataset_record = {
                "id": example_id,
                "whisper_text": whisper_text,
                "severity": severity,
                "speaker_id": speaker_id,
                "split": split,
            }
            dataset_by_id[example_id] = dataset_record
            canonical_dataset_rows.append(
                {
                    "id": example_id,
                    "whisper_text": whisper_text,
                    "severity": severity,
                    "speaker_id": speaker_id,
                }
            )
            dataset_split_counts[split] += 1
            dataset_label_counts[severity] += 1
            split_label_counts[split][severity] += 1
            if speaker_id:
                speakers_by_split[split].add(speaker_id)

    stats["dataset_rows_raw"] = len(dataset_rows_raw)
    stats["dataset_rows_validated"] = len(dataset_by_id)
    stats["dataset_split_counts"] = dict(dataset_split_counts)
    stats["dataset_label_counts"] = dict(dataset_label_counts)
    stats["metadata_leakage_text_hits"] = metadata_leakage_hits

    if metadata_leakage_hits:
        warnings.append(
            f"Metadata leakage warning: found {metadata_leakage_hits} transcript rows containing "
            "severity/label/file-like tokens."
        )

    if split_map and dataset_by_id:
        all_split_ids = set(split_map)
        dataset_ids = set(dataset_by_id)
        missing_dataset_ids = sorted(all_split_ids - dataset_ids)
        extra_dataset_ids = sorted(dataset_ids - all_split_ids)

        if extra_dataset_ids:
            hard_errors.append(
                f"{len(extra_dataset_ids)} dataset ids are not present in split files. First: {extra_dataset_ids[:10]}"
            )
        if missing_dataset_ids:
            message = (
                f"{len(missing_dataset_ids)} ids from split files are missing from dataset_whisper.jsonl. "
                f"First: {missing_dataset_ids[:10]}"
            )
            if args.allow_missing_dataset_ids:
                warnings.append(message)
            else:
                hard_errors.append(message)
        stats["missing_dataset_ids"] = len(missing_dataset_ids)
        stats["extra_dataset_ids"] = len(extra_dataset_ids)

    if dataset_by_id:
        for split in VALID_SPLITS:
            if dataset_split_counts[split] == 0:
                hard_errors.append(f"Dataset has zero rows for split '{split}'.")

        missing_train_classes = sorted(VALID_SEVERITIES - set(split_label_counts["train"]))
        if missing_train_classes:
            hard_errors.append(
                f"Train split is missing severity class(es): {missing_train_classes}. "
                "Training cannot proceed safely."
            )
        for split in ("val", "test"):
            missing_classes = sorted(VALID_SEVERITIES - set(split_label_counts[split]))
            if missing_classes:
                warnings.append(f"{split} split is missing severity class(es): {missing_classes}.")

    speaker_overlap_messages: List[str] = []
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap_count, preview = summarize_overlap(speakers_by_split[left], speakers_by_split[right])
        if overlap_count:
            speaker_overlap_messages.append(f"{left}/{right}: {overlap_count} speakers (first: {preview})")
    if speaker_overlap_messages:
        warnings.append(
            "Speaker leakage warning: overlapping speaker_id across splits. "
            + " | ".join(speaker_overlap_messages)
        )
    stats["speaker_counts_by_split"] = {split: len(speakers) for split, speakers in speakers_by_split.items()}

    if transcripts_jsonl.exists():
        transcript_rows = read_jsonl(transcripts_jsonl)
        failed_rows = sum(1 for row in transcript_rows if str(row.get("status", "")).lower() != "ok")
        stats["transcript_rows_total"] = len(transcript_rows)
        stats["transcript_rows_not_ok"] = failed_rows

    if audio_manifest_jsonl.exists():
        manifest_rows = read_jsonl(audio_manifest_jsonl)
        voices_by_split: Dict[str, set[str]] = defaultdict(set)
        for row in manifest_rows:
            split = str(row.get("split", "")).strip().lower()
            status = str(row.get("status", "")).strip().lower()
            if split not in VALID_SPLIT_SET or status not in OK_AUDIO_STATUSES:
                continue
            voice = str(row.get("voice_engine_id") or row.get("voice") or "").strip()
            if voice:
                voices_by_split[split].add(voice)

        session_overlap_messages: List[str] = []
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap_count, preview = summarize_overlap(voices_by_split[left], voices_by_split[right])
            if overlap_count:
                session_overlap_messages.append(f"{left}/{right}: {overlap_count} voices (first: {preview})")
        if session_overlap_messages:
            warnings.append(
                "Recording-session leakage warning: overlapping voice/session signatures across splits. "
                + " | ".join(session_overlap_messages)
            )
        stats["voice_counts_by_split"] = {split: len(voices) for split, voices in voices_by_split.items()}

    canonical_dataset_rows.sort(key=lambda row: row["id"])
    write_jsonl(args.dataset_jsonl, canonical_dataset_rows)

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "failed" if hard_errors else "ok",
        "hard_error_count": len(hard_errors),
        "warning_count": len(warnings),
        "hard_errors": hard_errors,
        "warnings": warnings,
        "paths": {
            "scripts_jsonl": str(scripts_jsonl),
            "splits_dir": str(splits_dir),
            "audio_manifest_jsonl": str(audio_manifest_jsonl),
            "whisper_dataset_jsonl": str(asr_dataset_jsonl),
            "canonical_dataset_jsonl": str(args.dataset_jsonl),
        },
        "stats": stats,
    }
    write_json(args.checks_report, report)

    if hard_errors:
        raise RuntimeError(
            f"Dataset checks failed with {len(hard_errors)} hard error(s). "
            f"See report: {args.checks_report}"
        )
    if args.fail_on_warnings and warnings:
        raise RuntimeError(
            f"Dataset checks produced {len(warnings)} warning(s), and --fail-on-warnings is enabled. "
            f"See report: {args.checks_report}"
        )

    return report


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parent.parent

    args.python_bin = resolve_relative_to(project_root, args.python_bin)
    args.scripts_template_jsonl = resolve_relative_to(project_root, args.scripts_template_jsonl)
    args.scripts_jsonl = resolve_relative_to(project_root, args.scripts_jsonl)
    args.splits_dir = resolve_relative_to(project_root, args.splits_dir)
    args.audio_root = resolve_relative_to(project_root, args.audio_root)
    args.whisper_out_dir = resolve_relative_to(project_root, args.whisper_out_dir)
    args.whisper_model_cache_dir = resolve_relative_to(project_root, args.whisper_model_cache_dir)
    if args.whisper_ca_bundle is not None:
        args.whisper_ca_bundle = resolve_relative_to(project_root, args.whisper_ca_bundle)
    args.dataset_jsonl = resolve_relative_to(project_root, args.dataset_jsonl)
    args.checks_report = resolve_relative_to(project_root, args.checks_report)

    python_bin = str(args.python_bin)

    scripts_path = resolve_script_path(project_root, "generate_scripts")
    splits_path = resolve_script_path(project_root, "make_splits")
    audio_path = resolve_script_path(project_root, "generate_audio_messages")
    asr_path = resolve_script_path(project_root, "run_whisper_asr")

    split_assignments_jsonl = args.splits_dir / "split_assignments.jsonl"
    train_ids_path = args.splits_dir / "train_ids.txt"
    val_ids_path = args.splits_dir / "val_ids.txt"
    test_ids_path = args.splits_dir / "test_ids.txt"

    if not args.skip_generate_scripts:
        if args.scripts_jsonl.exists() and not args.overwrite_scripts:
            print(f"[step] generate_scripts")
            print(f"       skip existing file: {args.scripts_jsonl} (use --overwrite-scripts to regenerate)")
        else:
            cmd = [
                python_bin,
                str(scripts_path),
                "--in_path",
                str(args.scripts_template_jsonl),
                "--out_path",
                str(args.scripts_jsonl),
                "--total",
                str(args.total),
                "--seed",
                str(args.seed),
            ]
            run_step("generate_scripts", cmd, args.dry_run_steps, cwd=project_root)

    if not args.skip_splits:
        split_files_exist = (
            train_ids_path.exists()
            and val_ids_path.exists()
            and test_ids_path.exists()
            and split_assignments_jsonl.exists()
        )
        if split_files_exist and not args.overwrite_splits:
            print("[step] make_splits")
            print(
                "       skip existing split files in "
                f"{args.splits_dir} (use --overwrite-splits to regenerate)"
            )
        else:
            cmd = [
                python_bin,
                str(splits_path),
                "--in_path",
                str(args.scripts_jsonl),
                "--out_dir",
                str(args.splits_dir),
                "--train",
                str(args.train),
                "--val",
                str(args.val),
                "--test",
                str(args.test),
                "--seed",
                str(args.seed),
            ]
            run_step("make_splits", cmd, args.dry_run_steps, cwd=project_root)

    if not args.skip_generate_audio:
        cmd = [
            python_bin,
            str(audio_path),
            "--scripts-jsonl",
            str(args.scripts_jsonl),
            "--split-assignments-jsonl",
            str(split_assignments_jsonl),
            "--out-dir",
            str(args.audio_root),
            "--tts-backend",
            args.tts_backend,
            "--voices",
            args.voices,
            "--num-speakers",
            str(args.num_speakers),
            "--rate-min",
            str(args.rate_min),
            "--rate-max",
            str(args.rate_max),
            "--sample-rate",
            str(args.sample_rate),
            "--atc-effects-profile",
            args.atc_effects_profile,
            "--leading-silence-ms",
            str(args.leading_silence_ms),
            "--trailing-silence-ms",
            str(args.trailing_silence_ms),
            "--silence-jitter-ms",
            str(args.silence_jitter_ms),
            "--log-every",
            str(args.audio_log_every),
            "--seed",
            str(args.seed),
        ]
        if args.noise_snr_db is not None:
            cmd.extend(["--noise-snr-db", str(args.noise_snr_db)])
        if args.split_isolated_speakers:
            cmd.append("--split-isolated-speakers")
        if args.english_only:
            cmd.append("--english-only")
        if args.overwrite_audio:
            cmd.append("--overwrite")
        if args.audio_limit > 0:
            cmd.extend(["--limit", str(args.audio_limit)])
        if args.audio_stop_on_error:
            cmd.append("--stop-on-error")
        run_step("generate_audio_messages", cmd, args.dry_run_steps, cwd=project_root)

    if not args.skip_asr:
        cmd = [
            python_bin,
            str(asr_path),
            "--audio-root",
            str(args.audio_root),
            "--scripts-jsonl",
            str(args.scripts_jsonl),
            "--split-assignments-jsonl",
            str(split_assignments_jsonl),
            "--out-dir",
            str(args.whisper_out_dir),
            "--backend",
            args.whisper_backend,
            "--model",
            args.whisper_model,
            "--language",
            args.whisper_language,
        ]
        if args.whisper_device != "auto":
            cmd.extend(["--device", args.whisper_device])
        if args.whisper_model_cache_dir != Path("models/whisper"):
            cmd.extend(["--model-cache-dir", str(args.whisper_model_cache_dir)])
        if args.whisper_ca_bundle is not None:
            cmd.extend(["--ca-bundle", str(args.whisper_ca_bundle)])
        if args.whisper_insecure_model_download:
            cmd.append("--allow-insecure-model-download")
        if args.ignore_missing_audio:
            cmd.append("--ignore-missing-audio")
        if args.overwrite_asr:
            cmd.append("--overwrite")
        if args.asr_limit > 0:
            cmd.extend(["--limit", str(args.asr_limit)])
        run_step("run_whisper_asr", cmd, args.dry_run_steps, cwd=project_root)

    report = run_checks_and_build_dataset(args)

    print("[done] dataset pipeline completed")
    print(f"       canonical dataset: {args.dataset_jsonl}")
    print(f"       checks report:     {args.checks_report}")
    print(
        f"       hard_errors={report['hard_error_count']} "
        f"warnings={report['warning_count']}"
    )


if __name__ == "__main__":
    main()
