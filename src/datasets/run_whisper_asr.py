from __future__ import annotations

import argparse
import json
import os
import shutil
import ssl
import time
import urllib.error
import wave
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


VALID_SPLITS = {"train", "val", "test"}
OK_STATUSES = {"generated", "ok", "skipped_existing"}


@dataclass(frozen=True)
class AudioItem:
    id: str
    split: str
    audio_path: Path
    audio_path_rel: str
    speaker_id: str | None
    severity: str | None


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} in {path}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_scripts_severity_map(path: Path | None) -> Dict[str, str]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"scripts JSONL not found: {path}")

    severity_map: Dict[str, str] = {}
    rows = read_jsonl(path)
    for index, row in enumerate(rows, start=1):
        example_id = str(row.get("id", "")).strip()
        severity = str(row.get("severity", "")).strip().upper()
        if not example_id or not severity:
            raise ValueError(f"Missing id/severity in scripts JSONL row #{index}: {row}")
        if example_id in severity_map:
            raise ValueError(f"Duplicate id in scripts JSONL: {example_id}")
        severity_map[example_id] = severity
    return severity_map


def read_ids_file(path: Path) -> List[str]:
    ids: List[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = line.strip()
            if not value:
                continue
            if value in seen:
                raise ValueError(f"Duplicate id '{value}' in {path} at line {line_number}")
            seen.add(value)
            ids.append(value)
    if not ids:
        raise ValueError(f"Split ids file is empty: {path}")
    return ids


def load_assignment_map_from_jsonl(path: Path) -> Dict[str, str]:
    rows = read_jsonl(path)
    assignment: Dict[str, str] = {}
    for index, row in enumerate(rows, start=1):
        example_id = str(row.get("id", "")).strip()
        split = str(row.get("split", "")).strip().lower()
        if not example_id or split not in VALID_SPLITS:
            raise ValueError(f"Invalid row #{index} in split assignments: {row}")
        if example_id in assignment:
            raise ValueError(f"Duplicate assignment id in {path}: {example_id}")
        assignment[example_id] = split
    return assignment


def load_assignment_map_from_ids(train_ids: Path, val_ids: Path, test_ids: Path) -> Dict[str, str]:
    assignment: Dict[str, str] = {}
    for split, path in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        ids = read_ids_file(path)
        for example_id in ids:
            if example_id in assignment:
                raise ValueError(f"Duplicate id across split files: {example_id}")
            assignment[example_id] = split
    return assignment


def load_existing_transcripts(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    rows = read_jsonl(path)
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        example_id = str(row.get("id", "")).strip()
        if not example_id:
            continue
        out[example_id] = row
    return out


def probe_wav(path: Path) -> Dict[str, Any]:
    with wave.open(str(path), "rb") as reader:
        channels = reader.getnchannels()
        sample_width = reader.getsampwidth()
        sample_rate = reader.getframerate()
        num_frames = reader.getnframes()
    duration_sec = float(num_frames / sample_rate) if sample_rate else 0.0
    return {
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate_hz": sample_rate,
        "num_frames": num_frames,
        "duration_sec": duration_sec,
    }


def discover_audio_from_manifest(
    manifest_path: Path,
    audio_root: Path,
    allowed_splits: set[str],
    severity_map: Dict[str, str],
) -> List[AudioItem]:
    rows = read_jsonl(manifest_path)
    items: List[AudioItem] = []
    for index, row in enumerate(rows, start=1):
        status = str(row.get("status", "generated")).strip().lower()
        if status and status not in OK_STATUSES:
            continue

        example_id = str(row.get("id", "")).strip()
        split = str(row.get("split", "")).strip().lower()
        if not example_id or split not in VALID_SPLITS:
            raise ValueError(f"Invalid audio manifest row #{index}: {row}")
        if split not in allowed_splits:
            continue

        audio_path_raw = str(row.get("audio_path", "")).strip()
        if not audio_path_raw:
            raise ValueError(f"Missing audio_path in manifest row #{index}")

        audio_path = Path(audio_path_raw)
        if not audio_path.is_absolute():
            audio_path = audio_root / audio_path
        audio_path = audio_path.resolve()
        if not audio_path.exists():
            continue

        try:
            audio_rel = audio_path.relative_to(audio_root.resolve()).as_posix()
        except ValueError:
            audio_rel = audio_path.name

        speaker_id_raw = row.get("speaker_id")
        speaker_id = str(speaker_id_raw).strip() if speaker_id_raw is not None else None
        if speaker_id == "":
            speaker_id = None

        items.append(
            AudioItem(
                id=example_id,
                split=split,
                audio_path=audio_path,
                audio_path_rel=audio_rel,
                speaker_id=speaker_id,
                severity=severity_map.get(example_id),
            )
        )
    return items


def discover_audio_from_directories(
    audio_root: Path,
    allowed_splits: set[str],
    severity_map: Dict[str, str],
    assignment_map: Dict[str, str] | None,
) -> List[AudioItem]:
    audio_root = audio_root.resolve()
    items: List[AudioItem] = []

    # Prefer split subdirectories if present.
    used_split_subdirs = False
    for split in sorted(allowed_splits):
        split_dir = audio_root / split
        if not split_dir.exists() or not split_dir.is_dir():
            continue
        used_split_subdirs = True
        for wav_path in sorted(split_dir.glob("*.wav")):
            example_id = wav_path.stem
            items.append(
                AudioItem(
                    id=example_id,
                    split=split,
                    audio_path=wav_path.resolve(),
                    audio_path_rel=wav_path.relative_to(audio_root).as_posix(),
                    speaker_id=None,
                    severity=severity_map.get(example_id),
                )
            )

    if used_split_subdirs:
        return items

    # Fallback: recursive scan with split inferred from assignment map.
    if assignment_map is None:
        raise ValueError(
            "No split subdirectories found under audio root and no split assignment map provided. "
            "Provide --split-assignments-jsonl (or train/val/test ids)."
        )

    for wav_path in sorted(audio_root.rglob("*.wav")):
        example_id = wav_path.stem
        split = assignment_map.get(example_id)
        if split is None or split not in allowed_splits:
            continue
        items.append(
            AudioItem(
                id=example_id,
                split=split,
                audio_path=wav_path.resolve(),
                audio_path_rel=wav_path.relative_to(audio_root).as_posix(),
                speaker_id=None,
                severity=severity_map.get(example_id),
            )
        )
    return items


def choose_backend(requested_backend: str) -> str:
    if requested_backend == "whisper":
        return "whisper"
    if requested_backend == "faster-whisper":
        return "faster-whisper"

    # auto
    try:
        import whisper  # noqa: F401

        return "whisper"
    except Exception:  # noqa: BLE001
        pass
    try:
        import faster_whisper  # noqa: F401

        return "faster-whisper"
    except Exception:  # noqa: BLE001
        pass
    raise RuntimeError(
        "No Whisper backend found. Install one of:\n"
        "  pip install openai-whisper\n"
        "or\n"
        "  pip install faster-whisper"
    )


def ensure_ffmpeg_available() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "Missing `ffmpeg` executable in PATH.\n"
            "Install ffmpeg and re-run ASR.\n"
            "macOS (Homebrew): brew install ffmpeg\n"
            "Debian/Ubuntu: sudo apt-get install ffmpeg"
        )


def resolve_device(device_arg: str, backend: str) -> str:
    if device_arg != "auto":
        return device_arg
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if backend == "whisper" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def _looks_like_ssl_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLError):
            return True
        if isinstance(current, urllib.error.URLError) and isinstance(current.reason, ssl.SSLError):
            return True
        next_exc = current.__cause__ or current.__context__
        if isinstance(next_exc, BaseException):
            current = next_exc
        else:
            current = None
    return False


def resolve_ca_bundle_path(cli_ca_bundle: Path | None) -> Path | None:
    candidates: List[Tuple[str, str]] = []
    if cli_ca_bundle is not None:
        candidates.append(("--ca-bundle", str(cli_ca_bundle)))
    for env_name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        value = os.environ.get(env_name, "").strip()
        if value:
            candidates.append((env_name, value))

    for source, raw_path in candidates:
        candidate = Path(raw_path).expanduser()
        if candidate.exists() and candidate.is_file():
            print(f"[info] using CA bundle from {source}: {candidate}")
            return candidate
        print(f"[warn] ignoring invalid CA bundle path from {source}: {candidate}")
    return None


@contextmanager
def temporary_https_context(factory: Any) -> Any:
    if factory is None:
        yield
        return
    previous_factory = ssl._create_default_https_context
    ssl._create_default_https_context = factory
    try:
        yield
    finally:
        ssl._create_default_https_context = previous_factory


class WhisperBackend:
    def __init__(
        self,
        model_name: str,
        device: str,
        language: str | None,
        temperature: float,
        condition_on_previous_text: bool,
        model_cache_dir: Path | None,
        ca_bundle_path: Path | None,
        allow_insecure_model_download: bool,
    ) -> None:
        import whisper

        cache_dir = str(model_cache_dir) if model_cache_dir is not None else None
        self.model = self._load_model(
            whisper_module=whisper,
            model_name=model_name,
            device=device,
            cache_dir=cache_dir,
            ca_bundle_path=ca_bundle_path,
            allow_insecure_model_download=allow_insecure_model_download,
        )
        self.device = device
        self.language = language
        self.temperature = temperature
        self.condition_on_previous_text = condition_on_previous_text
        self.fp16 = device == "cuda"

    @staticmethod
    def _load_model(
        whisper_module: Any,
        model_name: str,
        device: str,
        cache_dir: str | None,
        ca_bundle_path: Path | None,
        allow_insecure_model_download: bool,
    ) -> Any:
        attempts: List[Tuple[str, Any]] = [("default TLS", None)]

        if ca_bundle_path is not None:
            def _create_context_with_bundle(*_args: Any, **_kwargs: Any) -> ssl.SSLContext:
                return ssl.create_default_context(cafile=str(ca_bundle_path))

            attempts.append(("custom CA bundle TLS", _create_context_with_bundle))

        if allow_insecure_model_download:
            attempts.append(("insecure TLS", ssl._create_unverified_context))

        last_exc: BaseException | None = None
        for mode_label, factory in attempts:
            try:
                with temporary_https_context(factory):
                    return whisper_module.load_model(model_name, device=device, download_root=cache_dir)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if not _looks_like_ssl_error(exc):
                    raise
                print(f"[warn] Whisper model download failed with {mode_label}: {exc}")

        if last_exc is not None:
            guidance = (
                "Failed to download/load Whisper model due to TLS verification errors.\n"
                "Try one of:\n"
                "  1) --ca-bundle /path/to/your/company-ca.pem\n"
                "  2) export SSL_CERT_FILE=/path/to/your/company-ca.pem\n"
                "  3) --allow-insecure-model-download (last resort)"
            )
            raise RuntimeError(guidance) from last_exc
        raise RuntimeError("Failed to initialize Whisper model.")

    def transcribe(self, audio_path: Path) -> Dict[str, Any]:
        result = self.model.transcribe(
            str(audio_path),
            task="transcribe",
            language=self.language,
            temperature=self.temperature,
            condition_on_previous_text=self.condition_on_previous_text,
            fp16=self.fp16,
            verbose=False,
        )
        segments = result.get("segments") or []
        return {
            "whisper_text": str(result.get("text", "")).strip(),
            "language": result.get("language"),
            "segments": segments,
            "raw": {
                "avg_logprob": result.get("avg_logprob"),
                "compression_ratio": result.get("compression_ratio"),
                "no_speech_prob": result.get("no_speech_prob"),
            },
        }


class FasterWhisperBackend:
    def __init__(
        self,
        model_name: str,
        device: str,
        language: str | None,
        temperature: float,
        condition_on_previous_text: bool,
        beam_size: int,
        compute_type: str,
        model_cache_dir: Path | None,
    ) -> None:
        from faster_whisper import WhisperModel

        if device == "mps":
            device = "cpu"
        cache_dir = str(model_cache_dir) if model_cache_dir is not None else None
        self.model = WhisperModel(model_name, device=device, compute_type=compute_type, download_root=cache_dir)
        self.language = language
        self.temperature = temperature
        self.condition_on_previous_text = condition_on_previous_text
        self.beam_size = beam_size

    def transcribe(self, audio_path: Path) -> Dict[str, Any]:
        segments_iter, info = self.model.transcribe(
            str(audio_path),
            language=self.language,
            beam_size=self.beam_size,
            temperature=self.temperature,
            condition_on_previous_text=self.condition_on_previous_text,
        )
        segments: List[Dict[str, Any]] = []
        pieces: List[str] = []
        for segment in segments_iter:
            text = str(segment.text).strip()
            if text:
                pieces.append(text)
            segments.append(
                {
                    "id": segment.id,
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "text": segment.text,
                    "avg_logprob": getattr(segment, "avg_logprob", None),
                    "no_speech_prob": getattr(segment, "no_speech_prob", None),
                    "compression_ratio": getattr(segment, "compression_ratio", None),
                }
            )
        return {
            "whisper_text": " ".join(pieces).strip(),
            "language": getattr(info, "language", None),
            "segments": segments,
            "raw": {
                "language_probability": getattr(info, "language_probability", None),
                "duration": getattr(info, "duration", None),
            },
        }


def build_transcriber(args: argparse.Namespace, backend: str) -> Any:
    device = resolve_device(args.device, backend)
    ca_bundle_path = resolve_ca_bundle_path(args.ca_bundle)
    if backend == "whisper":
        return WhisperBackend(
            model_name=args.model,
            device=device,
            language=args.language,
            temperature=args.temperature,
            condition_on_previous_text=args.condition_on_previous_text,
            model_cache_dir=args.model_cache_dir,
            ca_bundle_path=ca_bundle_path,
            allow_insecure_model_download=args.allow_insecure_model_download,
        )
    return FasterWhisperBackend(
        model_name=args.model,
        device=device,
        language=args.language,
        temperature=args.temperature,
        condition_on_previous_text=args.condition_on_previous_text,
        beam_size=args.beam_size,
        compute_type=args.compute_type,
        model_cache_dir=args.model_cache_dir,
    )


def parse_split_list(raw: str) -> set[str]:
    values = {part.strip().lower() for part in raw.split(",") if part.strip()}
    if not values:
        raise ValueError("No split selected. Use --splits train,val,test (or subset).")
    invalid = values - VALID_SPLITS
    if invalid:
        raise ValueError(f"Invalid split names: {sorted(invalid)}")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Whisper ASR on generated audio files and produce transcript JSONL outputs."
    )
    parser.add_argument("--audio-root", type=Path, default=Path("data/audio"))
    parser.add_argument(
        "--audio-manifest",
        type=Path,
        default=None,
        help="Optional audio manifest from step 2 (audio_manifest.jsonl).",
    )
    parser.add_argument(
        "--scripts-jsonl",
        type=Path,
        default=Path("src/main/resources/scripts_1000.jsonl"),
        help="Scripts file used to attach severity labels in output dataset.",
    )
    parser.add_argument(
        "--split-assignments-jsonl",
        type=Path,
        default=Path("data/splits/split_assignments.jsonl"),
        help="Optional split assignment file (used for checks/fallback split inference).",
    )
    parser.add_argument("--train-ids", type=Path, default=None)
    parser.add_argument("--val-ids", type=Path, default=None)
    parser.add_argument("--test-ids", type=Path, default=None)
    parser.add_argument("--splits", type=str, default="train,val,test")

    parser.add_argument("--out-dir", type=Path, default=Path("data/whisper"))
    parser.add_argument("--transcripts-jsonl", type=Path, default=None)
    parser.add_argument("--dataset-jsonl", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--segments-dir", type=Path, default=None)

    parser.add_argument("--backend", choices=["auto", "whisper", "faster-whisper"], default="auto")
    parser.add_argument("--model", type=str, default="small")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--condition-on-previous-text", action="store_true")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--compute-type", type=str, default="int8_float16")
    parser.add_argument("--model-cache-dir", type=Path, default=Path("models/whisper"))
    parser.add_argument(
        "--ca-bundle",
        type=Path,
        default=None,
        help=(
            "Path to a PEM CA bundle for HTTPS model downloads. "
            "If omitted, SSL_CERT_FILE/REQUESTS_CA_BUNDLE/CURL_CA_BUNDLE are checked."
        ),
    )
    parser.add_argument(
        "--allow-insecure-model-download",
        action="store_true",
        help="Disable TLS verification while downloading Whisper model files.",
    )

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--ignore-missing-audio", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate discovery/splits without ASR inference.")

    args = parser.parse_args()

    split_id_args = [args.train_ids, args.val_ids, args.test_ids]
    has_any_split_ids = any(path is not None for path in split_id_args)
    has_all_split_ids = all(path is not None for path in split_id_args)
    if has_any_split_ids and not has_all_split_ids:
        parser.error("Either provide all --train-ids/--val-ids/--test-ids or none.")
    if has_all_split_ids:
        args.split_assignments_jsonl = None

    if args.limit < 0:
        parser.error("--limit must be >= 0.")
    if args.log_every <= 0:
        parser.error("--log-every must be > 0.")

    return args


def main() -> None:
    args = parse_args()

    selected_splits = parse_split_list(args.splits)
    audio_root = args.audio_root.resolve()
    if not audio_root.exists():
        raise FileNotFoundError(f"Audio root does not exist: {audio_root}")

    severity_map = load_scripts_severity_map(args.scripts_jsonl if args.scripts_jsonl else None)

    assignment_map: Dict[str, str] | None = None
    if args.split_assignments_jsonl is not None and args.split_assignments_jsonl.exists():
        assignment_map = load_assignment_map_from_jsonl(args.split_assignments_jsonl)
    elif args.train_ids and args.val_ids and args.test_ids:
        assignment_map = load_assignment_map_from_ids(args.train_ids, args.val_ids, args.test_ids)

    if args.audio_manifest is not None:
        items = discover_audio_from_manifest(
            manifest_path=args.audio_manifest,
            audio_root=audio_root,
            allowed_splits=selected_splits,
            severity_map=severity_map,
        )
    else:
        items = discover_audio_from_directories(
            audio_root=audio_root,
            allowed_splits=selected_splits,
            severity_map=severity_map,
            assignment_map=assignment_map,
        )

    dedup: Dict[str, AudioItem] = {}
    duplicates: List[str] = []
    for item in items:
        if item.id in dedup:
            duplicates.append(item.id)
            continue
        dedup[item.id] = item
    if duplicates:
        preview = ", ".join(sorted(set(duplicates))[:10])
        raise ValueError(f"Duplicate audio example IDs discovered: {preview}")
    items = [dedup[item_id] for item_id in sorted(dedup)]

    if assignment_map:
        split_mismatch: List[str] = []
        for item in items:
            expected = assignment_map.get(item.id)
            if expected and expected != item.split:
                split_mismatch.append(f"{item.id}:{item.split}!={expected}")
        if split_mismatch:
            preview = ", ".join(split_mismatch[:10])
            raise ValueError(f"Audio split mismatch against assignments: {preview}")

        missing_audio_ids = [
            example_id
            for example_id, split in assignment_map.items()
            if split in selected_splits and example_id not in dedup
        ]
        if missing_audio_ids and not args.ignore_missing_audio:
            preview = ", ".join(missing_audio_ids[:10])
            raise ValueError(
                f"{len(missing_audio_ids)} IDs from split assignments have no audio files. "
                f"Use --ignore-missing-audio to proceed. First: {preview}"
            )
        if missing_audio_ids:
            print(f"[warn] missing audio for {len(missing_audio_ids)} assigned IDs.")

    if args.limit > 0:
        items = items[: args.limit]

    if not items:
        raise ValueError("No audio items found after filtering.")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    transcripts_path = args.transcripts_jsonl or (out_dir / "transcripts.jsonl")
    dataset_path = args.dataset_jsonl or (out_dir / "dataset_whisper.jsonl")
    report_path = args.report_json or (out_dir / "asr_report.json")
    segments_dir = args.segments_dir or (out_dir / "segments")

    existing = load_existing_transcripts(transcripts_path)
    to_process: List[AudioItem] = []
    skipped_cached = 0
    if args.overwrite:
        to_process = list(items)
    else:
        for item in items:
            prev = existing.get(item.id)
            if prev and str(prev.get("status", "")).lower() == "ok":
                skipped_cached += 1
            else:
                to_process.append(item)

    split_counts = Counter(item.split for item in items)
    print(f"Discovered {len(items)} audio files across splits: {dict(split_counts)}")
    print(f"Already transcribed (cache): {skipped_cached}; to process: {len(to_process)}")

    backend = "dry-run"
    if args.dry_run:
        if args.backend == "auto":
            backend = "auto"
        else:
            backend = args.backend
    else:
        backend = choose_backend(args.backend)
        if backend == "whisper":
            ensure_ffmpeg_available()

    results_by_id: Dict[str, Dict[str, Any]] = dict(existing)
    failures: List[Dict[str, Any]] = []
    runtime_sec_sum = 0.0

    if args.dry_run:
        print("Dry-run mode: skipping Whisper model load and transcription.")
    else:
        transcriber = build_transcriber(args, backend)
        segments_dir.mkdir(parents=True, exist_ok=True)

        total = len(to_process)
        for index, item in enumerate(to_process, start=1):
            started = time.perf_counter()
            audio_meta = probe_wav(item.audio_path)

            row: Dict[str, Any] = {
                "id": item.id,
                "split": item.split,
                "audio_path": item.audio_path_rel,
                "severity": item.severity,
                "speaker_id": item.speaker_id,
                "backend": backend,
                "model": args.model,
                "status": "ok",
                "error": None,
                **audio_meta,
            }

            segments: List[Dict[str, Any]] = []
            try:
                result = transcriber.transcribe(item.audio_path)
                whisper_text = str(result.get("whisper_text", "")).strip()
                segments = result.get("segments") or []

                row["whisper_text"] = whisper_text
                row["language"] = result.get("language")
                row["num_segments"] = len(segments)
                row["raw"] = result.get("raw", {})

                segment_payload = {
                    "id": item.id,
                    "split": item.split,
                    "audio_path": item.audio_path_rel,
                    "backend": backend,
                    "model": args.model,
                    "language": row.get("language"),
                    "segments": segments,
                }
                segment_file = segments_dir / f"{item.split}__{item.id}.json"
                write_json(segment_file, segment_payload)
                row["segments_path"] = segment_file.relative_to(out_dir).as_posix()

            except Exception as exc:  # noqa: BLE001
                row["status"] = "failed"
                row["error"] = str(exc)
                row["whisper_text"] = ""
                row["language"] = None
                row["num_segments"] = 0
                row["raw"] = {}
                failures.append({"id": item.id, "split": item.split, "error": str(exc)})

            elapsed = time.perf_counter() - started
            row["asr_runtime_sec"] = elapsed
            runtime_sec_sum += elapsed
            results_by_id[item.id] = row

            if index % args.log_every == 0 or index == total:
                ok_count = sum(
                    1 for it in to_process[:index] if results_by_id.get(it.id, {}).get("status") == "ok"
                )
                fail_count = index - ok_count
                print(f"[{index}/{total}] ok={ok_count} failed={fail_count}")

    # Ensure all selected items have rows (including dry-run entries)
    if args.dry_run:
        for item in items:
            if item.id in results_by_id and not args.overwrite:
                continue
            audio_meta = probe_wav(item.audio_path)
            results_by_id[item.id] = {
                "id": item.id,
                "split": item.split,
                "audio_path": item.audio_path_rel,
                "severity": item.severity,
                "speaker_id": item.speaker_id,
                "backend": backend,
                "model": args.model,
                "status": "dry_run",
                "error": None,
                "whisper_text": "",
                "language": None,
                "num_segments": 0,
                "raw": {},
                "asr_runtime_sec": 0.0,
                **audio_meta,
            }

    selected_rows = [results_by_id[item.id] for item in items if item.id in results_by_id]
    all_rows = sorted(
        results_by_id.values(),
        key=lambda row: (str(row.get("split", "")), str(row.get("id", ""))),
    )
    write_jsonl(transcripts_path, all_rows)

    dataset_rows: List[Dict[str, Any]] = []
    for row in all_rows:
        if str(row.get("status", "")).lower() != "ok":
            continue
        whisper_text = str(row.get("whisper_text", "")).strip()
        severity = row.get("severity")
        if not whisper_text or not severity:
            continue
        dataset_rows.append(
            {
                "id": row["id"],
                "whisper_text": whisper_text,
                "severity": severity,
                "speaker_id": row.get("speaker_id"),
                "split": row.get("split"),
            }
        )
    write_jsonl(dataset_path, dataset_rows)

    status_counts_selected = Counter(str(row.get("status", "unknown")).lower() for row in selected_rows)
    status_counts_global = Counter(str(row.get("status", "unknown")).lower() for row in all_rows)
    split_status_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in all_rows:
        split = str(row.get("split", "unknown"))
        status = str(row.get("status", "unknown")).lower()
        split_status_counts[split][status] += 1

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audio_root": str(audio_root),
        "scripts_jsonl": str(args.scripts_jsonl) if args.scripts_jsonl else None,
        "split_source": str(args.split_assignments_jsonl)
        if args.split_assignments_jsonl
        else {
            "train_ids": str(args.train_ids) if args.train_ids else None,
            "val_ids": str(args.val_ids) if args.val_ids else None,
            "test_ids": str(args.test_ids) if args.test_ids else None,
        },
        "backend": backend,
        "model": args.model,
        "device": resolve_device(args.device, backend),
        "settings": {
            "language": args.language,
            "temperature": args.temperature,
            "condition_on_previous_text": args.condition_on_previous_text,
            "beam_size": args.beam_size,
            "compute_type": args.compute_type,
            "overwrite": args.overwrite,
            "dry_run": args.dry_run,
            "limit": args.limit,
        },
        "outputs": {
            "transcripts_jsonl": str(transcripts_path),
            "dataset_jsonl": str(dataset_path),
            "segments_dir": str(segments_dir),
        },
        "totals": {
            "discovered_selected": len(items),
            "to_process": len(to_process),
            "skipped_cached": skipped_cached,
            "status_counts_selected": dict(status_counts_selected),
            "status_counts_global": dict(status_counts_global),
            "transcript_rows_total": len(all_rows),
            "dataset_rows": len(dataset_rows),
            "runtime_sec_sum": runtime_sec_sum,
        },
        "split_status_counts": {split: dict(counts) for split, counts in split_status_counts.items()},
        "failures": failures,
    }
    write_json(report_path, report_payload)

    if not args.dry_run and not dataset_rows:
        raise RuntimeError(
            "ASR produced zero usable dataset rows. "
            f"Check failures in report: {report_path}"
        )

    print("Done.")
    print(f"Transcripts: {transcripts_path}")
    print(f"Dataset:     {dataset_path}")
    print(f"Report:      {report_path}")
    if failures:
        print(f"Failures:    {len(failures)}")


if __name__ == "__main__":
    main()
