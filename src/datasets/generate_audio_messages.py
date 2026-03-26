from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import tempfile
import wave
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


VALID_SPLITS = {"train", "val", "test"}
VALID_SEVERITIES = {"NORMAL", "URGENCY", "DISTRESS"}
NOVELTY_VOICE_NAMES = {
    "Bad News",
    "Bahh",
    "Bells",
    "Boing",
    "Bubbles",
    "Cellos",
    "Deranged",
    "Good News",
    "Hysterical",
    "Jester",
    "Pipe Organ",
    "Princess",
    "Ralph",
    "Superstar",
    "Trinoids",
    "Whisper",
    "Wobble",
    "Zarvox",
}
ATC_EFFECT_PROFILE_CHOICES = ("none", "light", "medium", "heavy", "mixed")
ATC_MIXED_PROFILE_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("light", 0.45),
    ("medium", 0.4),
    ("heavy", 0.15),
)


@dataclass(frozen=True)
class ScriptRow:
    id: str
    severity: str
    clean_text: str
    template_id: str | None
    group_id: str | None


@dataclass(frozen=True)
class VoiceInfo:
    name: str
    locale: str
    engine_id: str


@dataclass(frozen=True)
class AudioEffectSettings:
    requested_profile: str
    applied_profile: str
    highpass_hz: float | None
    lowpass_hz: float | None
    noise_snr_db: float | None
    hum_freq_hz: int | None
    hum_level: float
    crackle_events: int
    crackle_strength: float
    dropout_events: int
    dropout_min_ms: int
    dropout_max_ms: int
    dropout_min_gain: float
    dropout_max_gain: float
    distortion_drive: float
    gain_start: float
    gain_end: float
    ptt_start_clip_ms: int
    ptt_end_clip_ms: int
    leading_silence_ms: int
    trailing_silence_ms: int
    target_peak: float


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


def parse_scripts(path: Path) -> Dict[str, ScriptRow]:
    rows = read_jsonl(path)
    scripts: Dict[str, ScriptRow] = {}
    for index, row in enumerate(rows, start=1):
        example_id = str(row.get("id", "")).strip()
        severity = str(row.get("severity", "")).strip().upper()
        clean_text = str(row.get("clean_text", "")).strip()
        if not example_id or not severity or not clean_text:
            raise ValueError(
                f"Invalid scripts row #{index}: expected non-empty id/severity/clean_text, got {row}"
            )
        if severity not in VALID_SEVERITIES:
            raise ValueError(f"Invalid severity '{severity}' for id={example_id}.")
        if example_id in scripts:
            raise ValueError(f"Duplicate id '{example_id}' in {path}.")
        scripts[example_id] = ScriptRow(
            id=example_id,
            severity=severity,
            clean_text=clean_text,
            template_id=str(row.get("template_id", "")).strip() or None,
            group_id=str(row.get("group_id", "")).strip() or None,
        )
    if not scripts:
        raise ValueError(f"No usable script rows found in {path}.")
    return scripts


def parse_assignments_from_jsonl(path: Path) -> List[Tuple[str, str]]:
    rows = read_jsonl(path)
    assignments: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        example_id = str(row.get("id", "")).strip()
        split = str(row.get("split", "")).strip().lower()
        if not example_id or split not in VALID_SPLITS:
            raise ValueError(f"Invalid split assignment row #{index}: {row}")
        if example_id in seen:
            raise ValueError(f"Duplicate assignment for id={example_id} in {path}.")
        seen.add(example_id)
        assignments.append((example_id, split))
    return assignments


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
        raise ValueError(f"Split id file is empty: {path}")
    return ids


def parse_assignments_from_id_files(
    train_ids_path: Path, val_ids_path: Path, test_ids_path: Path
) -> List[Tuple[str, str]]:
    train_ids = read_ids_file(train_ids_path)
    val_ids = read_ids_file(val_ids_path)
    test_ids = read_ids_file(test_ids_path)

    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("train/val/test id files overlap; expected disjoint partitions.")

    assignments: List[Tuple[str, str]] = []
    assignments.extend((example_id, "train") for example_id in train_ids)
    assignments.extend((example_id, "val") for example_id in val_ids)
    assignments.extend((example_id, "test") for example_id in test_ids)
    return assignments


def run_command(command: Sequence[str]) -> None:
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        stdout = (exc.stdout or "").strip()
        details = stderr if stderr else stdout
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{details}") from exc


def parse_voice_line(line: str) -> VoiceInfo | None:
    # Handle localized outputs like:
    # "Aman (Anglais (Inde)) en_IN    # Hello! My name is Aman."
    # "Daniel              en_GB    # Hello! My name is Daniel."
    head = line.split("#", maxsplit=1)[0].strip()
    if not head:
        return None
    match = re.match(r"^(?P<name>.+?)\s+(?P<locale>[a-z]{2}_[A-Z]{2})\s*$", head)
    if not match:
        return None
    name = match.group("name").strip()
    locale = match.group("locale").strip()
    if not name or not locale:
        return None
    return VoiceInfo(name=name, locale=locale, engine_id=name)


def list_say_voices(say_bin: str) -> List[VoiceInfo]:
    result = subprocess.run([say_bin, "-v", "?"], check=True, capture_output=True, text=True)
    voices: List[VoiceInfo] = []
    for line in result.stdout.splitlines():
        parsed = parse_voice_line(line)
        if parsed is not None:
            voices.append(parsed)
    if not voices:
        raise RuntimeError("No voices detected from `say -v ?`.")
    return voices


def _extract_locale_from_pyttsx3_voice(raw_voice: Any) -> str:
    raw_languages = getattr(raw_voice, "languages", None)
    if isinstance(raw_languages, (list, tuple)):
        for raw_value in raw_languages:
            if isinstance(raw_value, bytes):
                text = raw_value.decode("utf-8", errors="ignore")
            else:
                text = str(raw_value)
            text = text.strip().lstrip("\x05")
            locale_match = re.search(r"([a-z]{2}[-_][A-Za-z]{2})", text, flags=re.IGNORECASE)
            if locale_match:
                return locale_match.group(1).replace("-", "_")
            if re.fullmatch(r"[a-z]{2}", text.lower()):
                return text.lower()

    voice_id = str(getattr(raw_voice, "id", "")).strip()
    locale_match = re.search(r"([a-z]{2}[-_][A-Za-z]{2})", voice_id, flags=re.IGNORECASE)
    if locale_match:
        return locale_match.group(1).replace("-", "_")

    return "unknown"


def list_pyttsx3_voices() -> List[VoiceInfo]:
    try:
        import pyttsx3
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "pyttsx3 backend requested but package is unavailable. Install dependencies and retry."
        ) from exc

    engine = pyttsx3.init()
    raw_voices = engine.getProperty("voices") or []
    voices: List[VoiceInfo] = []
    for index, raw_voice in enumerate(raw_voices):
        engine_id = str(getattr(raw_voice, "id", "")).strip() or f"voice_{index}"
        name = str(getattr(raw_voice, "name", "")).strip() or engine_id
        locale = _extract_locale_from_pyttsx3_voice(raw_voice)
        voices.append(VoiceInfo(name=name, locale=locale, engine_id=engine_id))
    try:
        engine.stop()
    except Exception:  # noqa: BLE001
        pass
    if not voices:
        raise RuntimeError("No voices detected from pyttsx3.")
    return voices


def choose_tts_backend(requested_backend: str) -> str:
    if requested_backend in {"say", "pyttsx3"}:
        return requested_backend

    # auto: prefer macOS `say` when available, otherwise pyttsx3.
    if shutil.which("say"):
        return "say"
    try:
        import pyttsx3  # noqa: F401

        return "pyttsx3"
    except Exception:  # noqa: BLE001
        pass

    raise RuntimeError(
        "No supported TTS backend found. Either:\n"
        "  - use macOS with `say`\n"
        "  - or install pyttsx3"
    )


class Pyttsx3Synthesizer:
    def __init__(self) -> None:
        try:
            import pyttsx3
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "pyttsx3 backend selected but pyttsx3 is unavailable."
            ) from exc
        self._engine = pyttsx3.init()

    def synthesize_to_file(self, text: str, voice_engine_id: str, rate: int, output_path: Path) -> None:
        self._engine.setProperty("voice", voice_engine_id)
        self._engine.setProperty("rate", rate)
        self._engine.save_to_file(text, str(output_path))
        self._engine.runAndWait()

    def close(self) -> None:
        try:
            self._engine.stop()
        except Exception:  # noqa: BLE001
            pass


def unique_preserve_order(items: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def unique_voices_preserve_order(items: Sequence[VoiceInfo]) -> List[VoiceInfo]:
    out: List[VoiceInfo] = []
    seen_engine_ids: set[str] = set()
    for item in items:
        if item.engine_id in seen_engine_ids:
            continue
        seen_engine_ids.add(item.engine_id)
        out.append(item)
    return out


def choose_voice_pool(
    available_voices: Sequence[VoiceInfo],
    requested_voices: str | None,
    english_only: bool,
    allow_novelty_voices: bool,
    tts_backend: str,
) -> List[VoiceInfo]:
    available_names = [v.name for v in available_voices]

    def _voice_alias(name: str) -> str:
        # Normalize for user-friendly matching of localized names.
        # Example: "Aman (Anglais (Inde))" -> "aman"
        return name.split(" (", maxsplit=1)[0].strip().lower()

    alias_to_voice: Dict[str, VoiceInfo] = {}
    for voice in available_voices:
        alias_to_voice.setdefault(voice.name.strip().lower(), voice)
        alias_to_voice.setdefault(_voice_alias(voice.name), voice)
        alias_to_voice.setdefault(voice.engine_id.strip().lower(), voice)

    if requested_voices:
        requested = [part.strip() for part in requested_voices.split(",") if part.strip()]
        requested = unique_preserve_order(requested)
        if not requested:
            raise ValueError("`--voices` was provided but no valid names were parsed.")
        resolved: List[VoiceInfo] = []
        missing: List[str] = []
        for name in requested:
            resolved_voice = alias_to_voice.get(name.strip().lower())
            if resolved_voice is None:
                missing.append(name)
            else:
                resolved.append(resolved_voice)
        if missing:
            sample = ", ".join(available_names)
            raise ValueError(f"Requested voice(s) not installed: {missing}. Available examples: {sample}")
        return unique_voices_preserve_order(resolved)

    def _is_novelty(voice: VoiceInfo) -> bool:
        return tts_backend == "say" and voice.name in NOVELTY_VOICE_NAMES

    candidate_voices = list(available_voices)
    if not allow_novelty_voices:
        filtered = [v for v in available_voices if not _is_novelty(v)]
        if filtered:
            candidate_voices = filtered

    if english_only:
        english = [v for v in candidate_voices if v.locale.lower().startswith("en")]
        english = unique_voices_preserve_order(english)
        if english:
            return english

    return unique_voices_preserve_order(candidate_voices)


def stable_u64(*parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def build_split_voice_map(
    splits_present: Sequence[str],
    voice_pool: Sequence[VoiceInfo],
    num_speakers: int,
    seed: int,
    split_isolated: bool,
) -> Tuple[Dict[str, List[VoiceInfo]], str]:
    if num_speakers <= 0:
        raise ValueError("`--num-speakers` must be > 0.")

    rng = random.Random(seed)
    pool = list(voice_pool)
    rng.shuffle(pool)

    if split_isolated:
        needed = len(splits_present) * num_speakers
        if len(pool) < needed:
            raise ValueError(
                "Not enough voices available for --split-isolated-speakers. "
                f"Need {needed} unique voices for {len(splits_present)} splits x {num_speakers} speakers, "
                f"but found {len(pool)} selectable voices."
            )
        split_voice_map: Dict[str, List[VoiceInfo]] = {}
        cursor = 0
        for split in splits_present:
            split_voice_map[split] = pool[cursor : cursor + num_speakers]
            cursor += num_speakers
        return split_voice_map, "split_isolated"

    if len(pool) < num_speakers:
        raise ValueError(
            f"Not enough voices available for num_speakers={num_speakers}. "
            f"Found {len(pool)} selectable voices."
        )
    shared = pool[:num_speakers]
    split_voice_map = {split: list(shared) for split in splits_present}
    return split_voice_map, "shared"


def compute_rate_for_example(example_id: str, seed: int, min_rate: int, max_rate: int) -> int:
    if min_rate > max_rate:
        raise ValueError("`--rate-min` cannot be greater than `--rate-max`.")
    if min_rate == max_rate:
        return min_rate
    rng = random.Random(stable_u64("rate", str(seed), example_id))
    return int(round(rng.uniform(min_rate, max_rate)))


def _rng_int_range(rng: random.Random, bounds: Tuple[int, int]) -> int:
    lo, hi = bounds
    if hi < lo:
        raise ValueError(f"Invalid integer range {bounds}")
    return rng.randint(lo, hi)


def _rng_float_range(rng: random.Random, bounds: Tuple[float, float]) -> float:
    lo, hi = bounds
    if hi < lo:
        raise ValueError(f"Invalid float range {bounds}")
    return rng.uniform(lo, hi)


def _select_effect_profile(requested_profile: str, seed_token: str) -> str:
    if requested_profile != "mixed":
        return requested_profile
    rng = random.Random(stable_u64("effect_profile", seed_token))
    profiles = [name for name, _ in ATC_MIXED_PROFILE_WEIGHTS]
    weights = [weight for _, weight in ATC_MIXED_PROFILE_WEIGHTS]
    return rng.choices(profiles, weights=weights, k=1)[0]


def build_audio_effect_settings(
    seed_token: str,
    requested_profile: str,
    base_noise_snr_db: float | None,
    noise_snr_jitter_db: float,
    leading_silence_ms: int,
    trailing_silence_ms: int,
    silence_jitter_ms: int,
) -> AudioEffectSettings:
    applied_profile = _select_effect_profile(requested_profile, seed_token)
    rng = random.Random(stable_u64("effect_settings", seed_token))

    if applied_profile == "none":
        return AudioEffectSettings(
            requested_profile=requested_profile,
            applied_profile="none",
            highpass_hz=None,
            lowpass_hz=None,
            noise_snr_db=base_noise_snr_db,
            hum_freq_hz=None,
            hum_level=0.0,
            crackle_events=0,
            crackle_strength=0.0,
            dropout_events=0,
            dropout_min_ms=0,
            dropout_max_ms=0,
            dropout_min_gain=1.0,
            dropout_max_gain=1.0,
            distortion_drive=1.0,
            gain_start=1.0,
            gain_end=1.0,
            ptt_start_clip_ms=0,
            ptt_end_clip_ms=0,
            leading_silence_ms=leading_silence_ms,
            trailing_silence_ms=trailing_silence_ms,
            target_peak=0.0,
        )

    # Roughly models VHF radio constraints plus stochastic transmission artifacts.
    profile_ranges: Dict[str, Dict[str, Any]] = {
        "light": {
            "highpass_hz": (230.0, 320.0),
            "lowpass_hz": (3000.0, 3600.0),
            "noise_snr_db": (24.0, 34.0),
            "hum_level": (0.0, 0.0025),
            "crackle_events": (0, 2),
            "crackle_strength": (0.015, 0.055),
            "dropout_events": (0, 1),
            "dropout_ms": (20, 70),
            "dropout_gain": (0.5, 0.85),
            "distortion_drive": (1.05, 1.3),
            "gain": (0.93, 1.08),
            "ptt_start_clip_ms": (0, 28),
            "ptt_end_clip_ms": (0, 18),
            "ptt_prob": 0.12,
            "target_peak": (0.84, 0.95),
        },
        "medium": {
            "highpass_hz": (260.0, 380.0),
            "lowpass_hz": (2700.0, 3400.0),
            "noise_snr_db": (18.0, 30.0),
            "hum_level": (0.0005, 0.0055),
            "crackle_events": (1, 4),
            "crackle_strength": (0.03, 0.1),
            "dropout_events": (0, 2),
            "dropout_ms": (35, 120),
            "dropout_gain": (0.2, 0.65),
            "distortion_drive": (1.2, 1.7),
            "gain": (0.9, 1.12),
            "ptt_start_clip_ms": (0, 45),
            "ptt_end_clip_ms": (0, 30),
            "ptt_prob": 0.22,
            "target_peak": (0.78, 0.92),
        },
        "heavy": {
            "highpass_hz": (300.0, 460.0),
            "lowpass_hz": (2200.0, 3000.0),
            "noise_snr_db": (12.0, 24.0),
            "hum_level": (0.0025, 0.009),
            "crackle_events": (3, 8),
            "crackle_strength": (0.07, 0.2),
            "dropout_events": (1, 3),
            "dropout_ms": (70, 190),
            "dropout_gain": (0.0, 0.4),
            "distortion_drive": (4.0, 5.0),
            "gain": (0.85, 1.15),
            "ptt_start_clip_ms": (0, 75),
            "ptt_end_clip_ms": (0, 55),
            "ptt_prob": 0.35,
            "target_peak": (0.7, 0.88),
        },
    }
    config = profile_ranges[applied_profile]

    if base_noise_snr_db is None:
        noise_snr_db = _rng_float_range(rng, config["noise_snr_db"])
    else:
        snr_jitter = _rng_float_range(rng, (-noise_snr_jitter_db, noise_snr_jitter_db))
        noise_snr_db = max(3.0, float(base_noise_snr_db) + snr_jitter)

    leading_jitter = rng.randint(-silence_jitter_ms, silence_jitter_ms) if silence_jitter_ms > 0 else 0
    trailing_jitter = rng.randint(-silence_jitter_ms, silence_jitter_ms) if silence_jitter_ms > 0 else 0
    effective_leading = max(0, leading_silence_ms + leading_jitter)
    effective_trailing = max(0, trailing_silence_ms + trailing_jitter)

    ptt_start = _rng_int_range(rng, config["ptt_start_clip_ms"]) if rng.random() < config["ptt_prob"] else 0
    ptt_end = _rng_int_range(rng, config["ptt_end_clip_ms"]) if rng.random() < config["ptt_prob"] else 0

    hum_level = _rng_float_range(rng, config["hum_level"])
    if hum_level <= 0.0001:
        hum_hz: int | None = None
        hum_level = 0.0
    else:
        hum_hz = 50 if rng.random() < 0.5 else 60

    gain_start = _rng_float_range(rng, config["gain"])
    gain_end = _rng_float_range(rng, config["gain"])
    if rng.random() < 0.25:
        # Keep some items flat to avoid synthetic-sounding constant drift.
        gain_end = gain_start

    return AudioEffectSettings(
        requested_profile=requested_profile,
        applied_profile=applied_profile,
        highpass_hz=_rng_float_range(rng, config["highpass_hz"]),
        lowpass_hz=_rng_float_range(rng, config["lowpass_hz"]),
        noise_snr_db=noise_snr_db,
        hum_freq_hz=hum_hz,
        hum_level=hum_level,
        crackle_events=_rng_int_range(rng, config["crackle_events"]),
        crackle_strength=_rng_float_range(rng, config["crackle_strength"]),
        dropout_events=_rng_int_range(rng, config["dropout_events"]),
        dropout_min_ms=config["dropout_ms"][0],
        dropout_max_ms=config["dropout_ms"][1],
        dropout_min_gain=config["dropout_gain"][0],
        dropout_max_gain=config["dropout_gain"][1],
        distortion_drive=_rng_float_range(rng, config["distortion_drive"]),
        gain_start=gain_start,
        gain_end=gain_end,
        ptt_start_clip_ms=ptt_start,
        ptt_end_clip_ms=ptt_end,
        leading_silence_ms=effective_leading,
        trailing_silence_ms=effective_trailing,
        target_peak=_rng_float_range(rng, config["target_peak"]),
    )


def _apply_highpass_filter(samples: List[float], sample_rate: int, cutoff_hz: float) -> None:
    if len(samples) < 2 or cutoff_hz <= 0:
        return
    dt = 1.0 / float(sample_rate)
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    alpha = rc / (rc + dt)
    prev_x = samples[0]
    prev_y = samples[0]
    for idx in range(1, len(samples)):
        x = samples[idx]
        y = alpha * (prev_y + x - prev_x)
        samples[idx] = y
        prev_x = x
        prev_y = y


def _apply_lowpass_filter(samples: List[float], sample_rate: int, cutoff_hz: float) -> None:
    if len(samples) < 2 or cutoff_hz <= 0:
        return
    dt = 1.0 / float(sample_rate)
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    alpha = dt / (rc + dt)
    y = samples[0]
    for idx in range(1, len(samples)):
        y = y + alpha * (samples[idx] - y)
        samples[idx] = y


def _apply_gain_ramp(samples: List[float], start_gain: float, end_gain: float) -> None:
    if not samples:
        return
    if len(samples) == 1:
        samples[0] *= start_gain
        return
    gain = start_gain
    step = (end_gain - start_gain) / float(len(samples) - 1)
    for idx in range(len(samples)):
        samples[idx] *= gain
        gain += step


def _compute_rms(samples: Sequence[float]) -> float:
    if not samples:
        return 0.0
    power = 0.0
    for sample in samples:
        power += sample * sample
    return math.sqrt(power / len(samples))


def _add_crackle(samples: List[float], sample_rate: int, event_count: int, strength: float, rng: random.Random) -> None:
    if not samples or event_count <= 0 or strength <= 0:
        return
    for _ in range(event_count):
        start = rng.randrange(0, len(samples))
        duration_ms = rng.uniform(1.0, 16.0)
        duration = max(1, int(round((duration_ms / 1000.0) * sample_rate)))
        end = min(len(samples), start + duration)
        for idx in range(start, end):
            rel = (idx - start) / max(1.0, float(duration))
            decay = math.exp(-5.5 * rel)
            samples[idx] += rng.uniform(-1.0, 1.0) * strength * decay


def _add_dropouts(
    samples: List[float],
    sample_rate: int,
    event_count: int,
    min_ms: int,
    max_ms: int,
    min_gain: float,
    max_gain: float,
    rng: random.Random,
) -> None:
    if not samples or event_count <= 0:
        return
    if max_ms <= 0:
        return
    for _ in range(event_count):
        duration_ms = rng.randint(max(1, min_ms), max(1, max_ms))
        duration = max(1, int(round((duration_ms / 1000.0) * sample_rate)))
        if duration >= len(samples):
            start = 0
            duration = len(samples)
        else:
            start = rng.randrange(0, len(samples) - duration + 1)
        gain = rng.uniform(min_gain, max_gain)
        ramp = max(1, min(duration // 3, int(round(0.01 * sample_rate))))
        end = start + duration
        for idx in range(start, end):
            rel = idx - start
            if rel < ramp:
                weight = 1.0 - (1.0 - gain) * (rel / float(ramp))
            elif rel >= duration - ramp:
                tail = duration - rel
                weight = 1.0 - (1.0 - gain) * (tail / float(ramp))
            else:
                weight = gain
            samples[idx] *= weight


def _apply_soft_clip(samples: List[float], drive: float) -> None:
    if not samples or drive <= 1.0:
        return
    norm = math.tanh(drive)
    if norm <= 0:
        return
    for idx in range(len(samples)):
        samples[idx] = math.tanh(samples[idx] * drive) / norm


def _float_to_int16(sample: float) -> int:
    clipped = max(-1.0, min(1.0, sample))
    if clipped >= 0:
        return int(round(clipped * 32767.0))
    return int(round(clipped * 32768.0))


def apply_audio_effects_in_place(
    wav_path: Path,
    effect_settings: AudioEffectSettings,
    seed_token: str,
) -> None:
    with wave.open(str(wav_path), "rb") as reader:
        channels = reader.getnchannels()
        sampwidth = reader.getsampwidth()
        framerate = reader.getframerate()
        frames = reader.getnframes()
        raw_audio = reader.readframes(frames)

    if channels != 1 or sampwidth != 2:
        raise RuntimeError(
            f"Expected mono 16-bit PCM WAV after conversion, got channels={channels}, sampwidth={sampwidth}"
        )

    samples = array.array("h")
    samples.frombytes(raw_audio)

    float_samples = [sample / 32768.0 for sample in samples]
    rng = random.Random(stable_u64("audio_effects", seed_token))

    if float_samples:
        clip_start_frames = int(round((effect_settings.ptt_start_clip_ms / 1000.0) * framerate))
        clip_end_frames = int(round((effect_settings.ptt_end_clip_ms / 1000.0) * framerate))
        if clip_start_frames > 0 or clip_end_frames > 0:
            max_trim = max(0, len(float_samples) - 1)
            total_trim = min(max_trim, clip_start_frames + clip_end_frames)
            if clip_start_frames + clip_end_frames > max_trim and clip_start_frames + clip_end_frames > 0:
                ratio = clip_start_frames / float(clip_start_frames + clip_end_frames)
                clip_start_frames = int(round(total_trim * ratio))
                clip_end_frames = total_trim - clip_start_frames
            left = clip_start_frames
            right = len(float_samples) - clip_end_frames
            float_samples = float_samples[left:right]

    if effect_settings.highpass_hz is not None:
        _apply_highpass_filter(float_samples, framerate, effect_settings.highpass_hz)
    if effect_settings.lowpass_hz is not None:
        _apply_lowpass_filter(float_samples, framerate, effect_settings.lowpass_hz)

    _apply_gain_ramp(float_samples, effect_settings.gain_start, effect_settings.gain_end)

    if effect_settings.hum_freq_hz is not None and effect_settings.hum_level > 0 and float_samples:
        phase1 = rng.uniform(0.0, 2.0 * math.pi)
        phase2 = rng.uniform(0.0, 2.0 * math.pi)
        omega = 2.0 * math.pi * (effect_settings.hum_freq_hz / float(framerate))
        for idx in range(len(float_samples)):
            hum = effect_settings.hum_level * math.sin(phase1 + idx * omega)
            hum += 0.45 * effect_settings.hum_level * math.sin(phase2 + idx * omega * 2.0)
            float_samples[idx] += hum

    if effect_settings.noise_snr_db is not None and float_samples:
        signal_rms = _compute_rms(float_samples)
        if signal_rms > 0:
            noise_rms = signal_rms / (10.0 ** (effect_settings.noise_snr_db / 20.0))
            for idx in range(len(float_samples)):
                float_samples[idx] += rng.gauss(0.0, noise_rms)

    _add_crackle(
        samples=float_samples,
        sample_rate=framerate,
        event_count=effect_settings.crackle_events,
        strength=effect_settings.crackle_strength,
        rng=rng,
    )

    _add_dropouts(
        samples=float_samples,
        sample_rate=framerate,
        event_count=effect_settings.dropout_events,
        min_ms=effect_settings.dropout_min_ms,
        max_ms=effect_settings.dropout_max_ms,
        min_gain=effect_settings.dropout_min_gain,
        max_gain=effect_settings.dropout_max_gain,
        rng=rng,
    )

    _apply_soft_clip(float_samples, effect_settings.distortion_drive)

    if float_samples and effect_settings.target_peak > 0:
        peak = max(abs(value) for value in float_samples)
        if peak > 0:
            gain = min(2.0, effect_settings.target_peak / peak)
            for idx in range(len(float_samples)):
                float_samples[idx] *= gain

    lead_frames = int(round((effect_settings.leading_silence_ms / 1000.0) * framerate))
    tail_frames = int(round((effect_settings.trailing_silence_ms / 1000.0) * framerate))

    out_samples = array.array("h")
    if lead_frames > 0:
        out_samples.extend([0] * lead_frames)
    for sample in float_samples:
        out_samples.append(_float_to_int16(sample))
    if tail_frames > 0:
        out_samples.extend([0] * tail_frames)

    tmp_wav = wav_path.with_suffix(".tmp.wav")
    try:
        with wave.open(str(tmp_wav), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(framerate)
            writer.writeframes(out_samples.tobytes())
        tmp_wav.replace(wav_path)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)


def synthesize_to_wav(
    text: str,
    voice_engine_id: str,
    rate: int,
    output_wav_path: Path,
    tts_backend: str,
    ffmpeg_bin: str,
    say_bin: str | None,
    pyttsx3_synthesizer: Pyttsx3Synthesizer | None,
    sample_rate: int,
    effect_settings: AudioEffectSettings,
    seed_token: str,
    allow_empty_audio: bool,
) -> None:
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tts_") as tmp_dir:
        tmp_input_audio = Path(tmp_dir) / "speech_input.wav"
        tmp_wav = Path(tmp_dir) / "speech.wav"

        if tts_backend == "say":
            if say_bin is None:
                raise RuntimeError("Internal error: say backend selected without `say` binary.")
            tmp_input_audio = Path(tmp_dir) / "speech.aiff"
            run_command([say_bin, "-v", voice_engine_id, "-r", str(rate), "-o", str(tmp_input_audio), text])
        elif tts_backend == "pyttsx3":
            if pyttsx3_synthesizer is None:
                raise RuntimeError("Internal error: pyttsx3 backend selected without synthesizer.")
            pyttsx3_synthesizer.synthesize_to_file(
                text=text,
                voice_engine_id=voice_engine_id,
                rate=rate,
                output_path=tmp_input_audio,
            )
        else:
            raise RuntimeError(f"Unsupported TTS backend: {tts_backend}")

        if not tmp_input_audio.exists():
            raise RuntimeError(f"TTS backend did not produce audio file: {tmp_input_audio}")

        run_command(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp_input_audio),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(tmp_wav),
            ]
        )
        shutil.move(str(tmp_wav), str(output_wav_path))

    info_after_convert = probe_wav(output_wav_path)
    if info_after_convert["num_frames"] == 0 and not allow_empty_audio:
        raise RuntimeError(
            "Synthesized WAV has 0 audio frames. This usually means speech synthesis is blocked "
            "(e.g., sandboxed/headless environment). Re-run on a local machine or pass "
            "`--allow-empty-audio` only for dry runs."
        )

    apply_audio_effects_in_place(
        wav_path=output_wav_path,
        effect_settings=effect_settings,
        seed_token=seed_token,
    )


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic radio audio messages from script JSONL + split assignments."
    )
    parser.add_argument(
        "--scripts-jsonl",
        type=Path,
        default=Path("src/main/resources/scripts_1000.jsonl"),
        help="Path to scripts JSONL containing id, severity, clean_text.",
    )
    parser.add_argument(
        "--split-assignments-jsonl",
        type=Path,
        default=Path("data/splits/split_assignments.jsonl"),
        help="JSONL mapping id -> split (train|val|test).",
    )
    parser.add_argument("--train-ids", type=Path, default=None, help="Optional train IDs file (one id per line).")
    parser.add_argument("--val-ids", type=Path, default=None, help="Optional val IDs file.")
    parser.add_argument("--test-ids", type=Path, default=None, help="Optional test IDs file.")

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/audio"),
        help="Root output dir. Audio goes to <out-dir>/<split>/<id>.wav.",
    )
    parser.add_argument(
        "--manifest-jsonl",
        type=Path,
        default=None,
        help="Manifest output path (default: <out-dir>/audio_manifest.jsonl).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Summary report output path (default: <out-dir>/generation_report.json).",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tts-backend",
        choices=["auto", "say", "pyttsx3"],
        default="auto",
        help="TTS engine backend. auto prefers macOS `say` and falls back to pyttsx3.",
    )
    parser.add_argument("--num-speakers", type=int, default=3, help="Synthetic speaker count.")
    parser.add_argument(
        "--split-isolated-speakers",
        action="store_true",
        help=(
            "Require disjoint voice sets per split to reduce speaker leakage. "
            "Fails if there are not enough selectable voices."
        ),
    )
    parser.add_argument(
        "--voices",
        type=str,
        default=None,
        help="Comma-separated voice names/ids from the active backend. Default uses auto-selected voices.",
    )
    parser.add_argument(
        "--english-only",
        action="store_true",
        help="When auto-selecting voices, prefer locales starting with 'en'.",
    )
    parser.add_argument(
        "--allow-novelty-voices",
        action="store_true",
        help="Allow novelty/effect voices (disabled by default for realistic speech).",
    )
    parser.add_argument("--rate-min", type=int, default=160, help="Minimum speaking rate (words per minute).")
    parser.add_argument("--rate-max", type=int, default=210, help="Maximum speaking rate.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Output WAV sample rate.")
    parser.add_argument(
        "--atc-effects-profile",
        choices=list(ATC_EFFECT_PROFILE_CHOICES),
        default="mixed",
        help=(
            "ATC channel degradation profile: none keeps clean TTS (+ optional --noise-snr-db), "
            "mixed randomly selects light/medium/heavy per message."
        ),
    )
    parser.add_argument(
        "--noise-snr-db",
        type=float,
        default=None,
        help=(
            "Base additive white-noise level in dB SNR. If omitted, profile-driven SNR is used for "
            "light/medium/heavy effects."
        ),
    )
    parser.add_argument(
        "--noise-snr-jitter-db",
        type=float,
        default=3.0,
        help="Per-message SNR randomization around --noise-snr-db.",
    )
    parser.add_argument(
        "--allow-empty-audio",
        action="store_true",
        help="Allow zero-frame outputs (useful only for restricted CI/sandbox dry runs).",
    )
    parser.add_argument("--leading-silence-ms", type=int, default=80)
    parser.add_argument("--trailing-silence-ms", type=int, default=120)
    parser.add_argument(
        "--silence-jitter-ms",
        type=int,
        default=60,
        help="Random +/- jitter applied per message to leading/trailing silence.",
    )

    parser.add_argument("--overwrite", action="store_true", help="Regenerate files even if they already exist.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of examples to process.")
    parser.add_argument("--log-every", type=int, default=25, help="Progress print frequency.")
    parser.add_argument("--stop-on-error", action="store_true", help="Abort at first synthesis error.")

    args = parser.parse_args()

    split_id_args = [args.train_ids, args.val_ids, args.test_ids]
    has_any_split_ids = any(path is not None for path in split_id_args)
    has_all_split_ids = all(path is not None for path in split_id_args)
    if has_any_split_ids and not has_all_split_ids:
        parser.error("Either provide all --train-ids/--val-ids/--test-ids or none.")
    if has_all_split_ids:
        args.split_assignments_jsonl = None

    if args.num_speakers <= 0:
        parser.error("--num-speakers must be > 0.")
    if args.rate_min <= 0 or args.rate_max <= 0:
        parser.error("--rate-min/--rate-max must be positive.")
    if args.rate_min > args.rate_max:
        parser.error("--rate-min cannot be greater than --rate-max.")
    if args.sample_rate <= 0:
        parser.error("--sample-rate must be positive.")
    if args.leading_silence_ms < 0 or args.trailing_silence_ms < 0:
        parser.error("--leading-silence-ms and --trailing-silence-ms must be >= 0.")
    if args.silence_jitter_ms < 0:
        parser.error("--silence-jitter-ms must be >= 0.")
    if args.noise_snr_jitter_db < 0:
        parser.error("--noise-snr-jitter-db must be >= 0.")
    if args.limit < 0:
        parser.error("--limit must be >= 0.")
    if args.log_every <= 0:
        parser.error("--log-every must be > 0.")

    return args


def main() -> None:
    args = parse_args()

    scripts = parse_scripts(args.scripts_jsonl)

    if args.split_assignments_jsonl is not None:
        assignments = parse_assignments_from_jsonl(args.split_assignments_jsonl)
    else:
        assignments = parse_assignments_from_id_files(args.train_ids, args.val_ids, args.test_ids)

    seen: set[str] = set()
    missing_ids: List[str] = []
    for example_id, _ in assignments:
        if example_id in seen:
            raise ValueError(f"Duplicate id '{example_id}' in split assignments.")
        seen.add(example_id)
        if example_id not in scripts:
            missing_ids.append(example_id)
    if missing_ids:
        preview = ", ".join(missing_ids[:10])
        raise ValueError(f"{len(missing_ids)} assignment IDs not found in scripts JSONL. First: {preview}")

    unused_ids = sorted(set(scripts) - seen)
    if unused_ids:
        print(f"[warn] {len(unused_ids)} scripts are not assigned to any split; they will be ignored.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` command not found. Install ffmpeg and ensure it is in PATH.")

    tts_backend = choose_tts_backend(args.tts_backend)
    say_bin: str | None = None
    pyttsx3_synthesizer: Pyttsx3Synthesizer | None = None

    if tts_backend == "say":
        say_bin = shutil.which("say")
        if not say_bin:
            raise RuntimeError("TTS backend `say` selected but `say` command is unavailable.")
        available_voices = list_say_voices(say_bin)
    elif tts_backend == "pyttsx3":
        available_voices = list_pyttsx3_voices()
        pyttsx3_synthesizer = Pyttsx3Synthesizer()
    else:
        raise RuntimeError(f"Unsupported TTS backend: {tts_backend}")

    voice_pool = choose_voice_pool(
        available_voices=available_voices,
        requested_voices=args.voices,
        english_only=args.english_only,
        allow_novelty_voices=args.allow_novelty_voices,
        tts_backend=tts_backend,
    )

    splits_present = sorted({split for _, split in assignments})
    split_voice_map, effective_mode = build_split_voice_map(
        splits_present=splits_present,
        voice_pool=voice_pool,
        num_speakers=args.num_speakers,
        seed=args.seed,
        split_isolated=args.split_isolated_speakers,
    )

    items: List[Tuple[ScriptRow, str]] = [(scripts[example_id], split) for example_id, split in assignments]
    if args.limit > 0:
        items = items[: args.limit]

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest_jsonl or (out_dir / "audio_manifest.jsonl")
    report_path = args.report_json or (out_dir / "generation_report.json")

    print(f"Generating {len(items)} audio files into {out_dir}")
    print(f"TTS backend: {tts_backend}")
    print(f"Speaker mode: {effective_mode}; num_speakers={args.num_speakers}")
    print(f"ATC effects profile: {args.atc_effects_profile}")

    status_counts: Counter[str] = Counter()
    split_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    speaker_counts: Counter[str] = Counter()
    effect_profile_counts: Counter[str] = Counter()
    failures: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []

    total = len(items)
    try:
        for index, (row, split) in enumerate(items, start=1):
            speaker_index = stable_u64("speaker", str(args.seed), row.id) % args.num_speakers
            speaker_id = (
                f"{split}_spk{speaker_index + 1:02d}"
                if effective_mode == "split_isolated"
                else f"spk{speaker_index + 1:02d}"
            )
            voice = split_voice_map[split][speaker_index]
            rate = compute_rate_for_example(row.id, args.seed, args.rate_min, args.rate_max)
            seed_token = f"{args.seed}:{row.id}"
            effect_settings = build_audio_effect_settings(
                seed_token=seed_token,
                requested_profile=args.atc_effects_profile,
                base_noise_snr_db=args.noise_snr_db,
                noise_snr_jitter_db=args.noise_snr_jitter_db,
                leading_silence_ms=args.leading_silence_ms,
                trailing_silence_ms=args.trailing_silence_ms,
                silence_jitter_ms=args.silence_jitter_ms,
            )

            wav_path = out_dir / split / f"{row.id}.wav"
            rel_wav_path = wav_path.relative_to(out_dir).as_posix()
            status = "generated"
            error_msg: str | None = None
            audio_info: Dict[str, Any] | None = None

            try:
                if wav_path.exists() and not args.overwrite:
                    status = "skipped_existing"
                else:
                    synthesize_to_wav(
                        text=row.clean_text,
                        voice_engine_id=voice.engine_id,
                        rate=rate,
                        output_wav_path=wav_path,
                        tts_backend=tts_backend,
                        ffmpeg_bin=ffmpeg_bin,
                        say_bin=say_bin,
                        pyttsx3_synthesizer=pyttsx3_synthesizer,
                        sample_rate=args.sample_rate,
                        effect_settings=effect_settings,
                        seed_token=seed_token,
                        allow_empty_audio=args.allow_empty_audio,
                    )

                audio_info = probe_wav(wav_path)
                if audio_info["num_frames"] == 0 and not args.allow_empty_audio:
                    raise RuntimeError(
                        f"WAV has 0 frames: {wav_path}. Use --overwrite to regenerate or "
                        "--allow-empty-audio for dry runs only."
                    )

            except Exception as exc:  # noqa: BLE001
                status = "failed"
                error_msg = str(exc)
                failures.append({"id": row.id, "split": split, "error": error_msg})
                if wav_path.exists():
                    wav_path.unlink(missing_ok=True)
                if args.stop_on_error:
                    raise

            status_counts[status] += 1
            split_counts[split][status] += 1
            speaker_counts[speaker_id] += 1
            effect_profile_counts[effect_settings.applied_profile] += 1

            manifest_row: Dict[str, Any] = {
                "id": row.id,
                "split": split,
                "severity": row.severity,
                "template_id": row.template_id,
                "group_id": row.group_id,
                "speaker_id": speaker_id,
                "tts_backend": tts_backend,
                "voice": voice.name,
                "voice_engine_id": voice.engine_id,
                "voice_locale": voice.locale,
                "rate_wpm": rate,
                "audio_path": rel_wav_path,
                "clean_text": row.clean_text,
                "atc_effects_profile": effect_settings.applied_profile,
                "audio_effects": asdict(effect_settings),
                "status": status,
                "error": error_msg,
            }
            if audio_info is not None:
                manifest_row.update(audio_info)
            manifest_rows.append(manifest_row)

            if index % args.log_every == 0 or index == total:
                print(
                    f"[{index}/{total}] generated={status_counts['generated']} "
                    f"skipped={status_counts['skipped_existing']} failed={status_counts['failed']}"
                )
    finally:
        if pyttsx3_synthesizer is not None:
            pyttsx3_synthesizer.close()

    write_jsonl(manifest_path, manifest_rows)

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scripts_jsonl": str(args.scripts_jsonl),
        "split_source": str(args.split_assignments_jsonl)
        if args.split_assignments_jsonl is not None
        else {
            "train_ids": str(args.train_ids),
            "val_ids": str(args.val_ids),
            "test_ids": str(args.test_ids),
        },
        "output_dir": str(out_dir),
        "manifest_jsonl": str(manifest_path),
        "tts_backend": tts_backend,
        "speaker_mode": effective_mode,
        "num_speakers": args.num_speakers,
        "split_voice_map": {split: [voice.name for voice in voices] for split, voices in split_voice_map.items()},
        "settings": {
            "seed": args.seed,
            "tts_backend_arg": args.tts_backend,
            "rate_min": args.rate_min,
            "rate_max": args.rate_max,
            "sample_rate": args.sample_rate,
            "atc_effects_profile": args.atc_effects_profile,
            "noise_snr_db": args.noise_snr_db,
            "noise_snr_jitter_db": args.noise_snr_jitter_db,
            "allow_empty_audio": args.allow_empty_audio,
            "leading_silence_ms": args.leading_silence_ms,
            "trailing_silence_ms": args.trailing_silence_ms,
            "silence_jitter_ms": args.silence_jitter_ms,
            "overwrite": args.overwrite,
            "limit": args.limit,
        },
        "totals": {
            "requested": total,
            "generated": status_counts["generated"],
            "skipped_existing": status_counts["skipped_existing"],
            "failed": status_counts["failed"],
        },
        "split_status_counts": {split: dict(counts) for split, counts in split_counts.items()},
        "speaker_counts": dict(speaker_counts),
        "effect_profile_counts": dict(effect_profile_counts),
        "failures": failures,
    }
    write_json(report_path, report_payload)

    print("Done.")
    print(f"Manifest: {manifest_path}")
    print(f"Report:   {report_path}")
    if failures:
        print(f"Failures: {len(failures)} (see report JSON)")


if __name__ == "__main__":
    main()
