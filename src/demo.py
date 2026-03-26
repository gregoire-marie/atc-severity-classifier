from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import queue
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import scrolledtext, ttk


DEFAULT_LABELS = ["NORMAL", "URGENCY", "DISTRESS"]
SEVERITY_COLORS = {
    "NORMAL": "#16a34a",
    "URGENCY": "#ea580c",
    "DISTRESS": "#dc2626",
}


def is_hf_model_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_config = (path / "config.json").exists()
    has_weights = (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()
    return has_config and has_weights


def normalize_severity_model_dir(path: Path) -> Path:
    candidate = path.expanduser()
    if is_hf_model_dir(candidate):
        return candidate
    best_model = candidate / "best_model"
    if is_hf_model_dir(best_model):
        return best_model
    return candidate


def resolve_latest_severity_model_dir() -> Path:
    runs_root = Path(__file__).resolve().parents[1] / "outputs" / "transformer"
    if not runs_root.exists():
        raise FileNotFoundError(
            f"Default transformer runs directory not found: {runs_root}. "
            "Pass --severity-model-dir explicitly."
        )

    candidates: list[tuple[datetime, Path]] = []
    for run_dir in runs_root.iterdir():
        if not run_dir.is_dir():
            continue
        model_dir = normalize_severity_model_dir(run_dir)
        if not is_hf_model_dir(model_dir):
            continue
        run_dt: datetime | None = None
        if run_dir.name.startswith("run_"):
            try:
                run_dt = datetime.strptime(run_dir.name[4:], "%Y%m%d_%H%M%S")
            except ValueError:
                run_dt = None
        if run_dt is None:
            run_dt = datetime.fromtimestamp(run_dir.stat().st_mtime)
        candidates.append((run_dt, model_dir))

    if not candidates:
        raise FileNotFoundError(
            f"No trained transformer model found under {runs_root}. "
            "Expected at least one run with a valid best_model directory."
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def pick_backend(requested: str) -> str:
    if requested in {"whisper", "faster-whisper"}:
        return requested
    try:
        import faster_whisper  # noqa: F401

        return "faster-whisper"
    except Exception:
        pass
    try:
        import whisper  # noqa: F401

        return "whisper"
    except Exception as exc:
        raise RuntimeError(
            "No Whisper backend is available. Install `faster-whisper` or `openai-whisper`."
        ) from exc


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    elif arr.ndim != 1:
        arr = arr.reshape(-1)
    return np.clip(arr, -1.0, 1.0)


def resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be > 0")
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    target_size = max(1, int(round(audio.shape[0] * target_rate / source_rate)))
    source_index = np.linspace(0.0, float(audio.shape[0] - 1), num=audio.shape[0], dtype=np.float32)
    target_index = np.linspace(0.0, float(audio.shape[0] - 1), num=target_size, dtype=np.float32)
    return np.interp(target_index, source_index, audio).astype(np.float32)


def rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float32, copy=False)))))


def extract_incremental_text(previous: str, current: str) -> str:
    prev_tokens = previous.split()
    curr_tokens = current.split()
    if not curr_tokens:
        return ""
    if not prev_tokens:
        return " ".join(curr_tokens)

    max_overlap = min(len(prev_tokens), len(curr_tokens))
    overlap = 0
    for size in range(max_overlap, 0, -1):
        if prev_tokens[-size:] == curr_tokens[:size]:
            overlap = size
            break
    return " ".join(curr_tokens[overlap:]).strip()


@dataclass
class DecodeResult:
    status: str
    turn: int
    text: str
    asr_latency_s: float
    rms_value: float
    error: str = ""


class RingAudioBuffer:
    def __init__(self, max_seconds: float, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.capacity = max(1, int(round(max_seconds * sample_rate)))
        self.buffer = np.zeros(self.capacity, dtype=np.float32)
        self.write_pos = 0
        self.length = 0
        self.lock = threading.Lock()

    def append(self, audio: np.ndarray) -> None:
        chunk = to_mono_float32(audio)
        if chunk.size == 0:
            return
        with self.lock:
            if chunk.size >= self.capacity:
                self.buffer[:] = chunk[-self.capacity :]
                self.write_pos = 0
                self.length = self.capacity
                return

            end = self.write_pos + chunk.size
            if end <= self.capacity:
                self.buffer[self.write_pos : end] = chunk
            else:
                first = self.capacity - self.write_pos
                self.buffer[self.write_pos :] = chunk[:first]
                self.buffer[: chunk.size - first] = chunk[first:]
            self.write_pos = (self.write_pos + chunk.size) % self.capacity
            self.length = min(self.capacity, self.length + chunk.size)

    def available_seconds(self) -> float:
        with self.lock:
            return float(self.length / self.sample_rate)

    def snapshot_last(self, seconds: float) -> np.ndarray:
        wanted = max(1, int(round(seconds * self.sample_rate)))
        with self.lock:
            take = min(wanted, self.length)
            if take <= 0:
                return np.empty((0,), dtype=np.float32)
            start = (self.write_pos - take) % self.capacity
            if start < self.write_pos:
                return self.buffer[start : self.write_pos].copy()
            return np.concatenate([self.buffer[start:], self.buffer[: self.write_pos]]).copy()

    def reset(self) -> None:
        with self.lock:
            self.buffer.fill(0.0)
            self.write_pos = 0
            self.length = 0


class WhisperEngine:
    def __init__(
        self,
        backend: str,
        model_name: str,
        device: str,
        language: str | None,
        beam_size: int,
        temperature: float,
        cache_dir: Path | None,
        compute_type: str,
        vad_filter: bool,
        initial_prompt: str | None,
        cpu_threads: int,
        num_workers: int,
    ) -> None:
        self.backend = pick_backend(backend)
        self.model_name = model_name
        self.requested_device = resolve_device(device)
        self.language = language
        self.beam_size = beam_size
        self.temperature = temperature
        self.cache_dir = cache_dir
        self.compute_type = compute_type
        self.vad_filter = vad_filter
        self.initial_prompt = initial_prompt.strip() if initial_prompt else None
        self.cpu_threads = max(0, cpu_threads)
        self.num_workers = max(1, num_workers)

        self.model: Any
        self.device: str
        self.active_compute_type: str = "n/a"

        if self.backend == "whisper":
            self._init_openai_whisper()
        else:
            self._init_faster_whisper()

    def _init_openai_whisper(self) -> None:
        import whisper

        device = self.requested_device
        if device == "mps":
            device = "mps"
        download_root = str(self.cache_dir) if self.cache_dir is not None else None
        self.model = whisper.load_model(self.model_name, device=device, download_root=download_root)
        self.device = device
        self.active_compute_type = "fp16" if self.device == "cuda" else "fp32"

    def _compute_type_candidates(self, device: str) -> list[str]:
        requested = (self.compute_type or "").strip().lower()
        if requested not in {"", "auto"}:
            return [requested]
        if device == "cuda":
            return ["float16", "int8_float16", "int8", "float32"]
        return ["int8", "int8_float32", "float32"]

    def _init_faster_whisper(self) -> None:
        from faster_whisper import WhisperModel

        device = self.requested_device
        # ctranslate2 does not support MPS execution.
        if device == "mps":
            device = "cpu"

        download_root = str(self.cache_dir) if self.cache_dir is not None else None
        last_exc: Exception | None = None
        for candidate in self._compute_type_candidates(device):
            try:
                self.model = WhisperModel(
                    self.model_name,
                    device=device,
                    compute_type=candidate,
                    cpu_threads=self.cpu_threads,
                    num_workers=self.num_workers,
                    download_root=download_root,
                )
                self.device = device
                self.active_compute_type = candidate
                return
            except Exception as exc:
                last_exc = exc
        raise RuntimeError("Could not initialize faster-whisper with available compute types.") from last_exc

    @property
    def model_name(self) -> str:
        return self._model_name

    @model_name.setter
    def model_name(self, value: str) -> None:
        self._model_name = value

    def warmup(self) -> None:
        silence = np.zeros((16000,), dtype=np.float32)
        self.transcribe(silence, sample_rate=16000)

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        mono = to_mono_float32(audio)
        if sample_rate != 16000:
            mono = resample_linear(mono, sample_rate, 16000)

        if self.backend == "whisper":
            result = self.model.transcribe(
                mono,
                task="transcribe",
                language=self.language,
                beam_size=self.beam_size,
                temperature=self.temperature,
                condition_on_previous_text=False,
                initial_prompt=self.initial_prompt,
                fp16=self.device == "cuda",
                verbose=False,
            )
            return str(result.get("text", "")).strip()

        segments, _ = self.model.transcribe(
            mono,
            language=self.language,
            beam_size=self.beam_size,
            temperature=self.temperature,
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,
            vad_filter=self.vad_filter,
        )
        parts: list[str] = []
        for segment in segments:
            text = str(getattr(segment, "text", "")).strip()
            if text:
                parts.append(text)
        return " ".join(parts).strip()


class SeverityClassifier:
    def __init__(self, model_dir: Path, device: str, max_length: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not model_dir.exists():
            raise FileNotFoundError(f"Severity model directory not found: {model_dir}")

        self.torch = torch
        self.device = self._resolve_torch_device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.to(self.device)
        self.model.eval()
        self.id2label = self._build_id2label()
        self.labels = [self.id2label[k] for k in sorted(self.id2label.keys())]

    def _resolve_torch_device(self, device_arg: str) -> Any:
        if device_arg != "auto":
            return self.torch.device(device_arg)
        if self.torch.cuda.is_available():
            return self.torch.device("cuda")
        if hasattr(self.torch.backends, "mps") and self.torch.backends.mps.is_available():
            return self.torch.device("mps")
        return self.torch.device("cpu")

    def _build_id2label(self) -> dict[int, str]:
        raw = getattr(self.model.config, "id2label", None)
        if isinstance(raw, dict) and raw:
            parsed: dict[int, str] = {}
            for key, value in raw.items():
                parsed[int(key)] = str(value)
            return parsed
        return {idx: label for idx, label in enumerate(DEFAULT_LABELS)}

    def predict(self, text: str) -> tuple[str, float, dict[str, float]]:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with self.torch.no_grad():
            logits = self.model(**encoded).logits[0]
            probs = self.torch.softmax(logits, dim=-1)
        pred_id = int(self.torch.argmax(probs).item())
        label = self.id2label.get(pred_id, str(pred_id))
        confidence = float(probs[pred_id].item())
        distribution = {
            self.id2label.get(i, str(i)): float(probs[i].item())
            for i in range(probs.shape[0])
        }
        return label, confidence, distribution


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Textbook real-time pipeline UI "
            "(microphone -> Whisper ASR -> severity model inference)."
        )
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "faster-whisper", "whisper"],
        default="auto",
        help="ASR backend to use: auto-detect, faster-whisper, or openai-whisper.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="small.en",
        help="Whisper model name or local path (e.g. small, small.en).",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda/mps")
    parser.add_argument(
        "--compute-type",
        type=str,
        default="auto",
        help=(
            "faster-whisper compute type (e.g. auto, float16, int8); "
            "ignored by openai-whisper."
        ),
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Spoken language hint for ASR (ISO code), e.g. en; set empty for auto-detect.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=1,
        help="Beam search width for decoding. Higher values may improve accuracy but increase latency.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="ASR decoding temperature. Use 0.0 for deterministic decoding.",
    )
    parser.add_argument(
        "--vad-filter",
        action="store_true",
        help="Enable voice activity detection to skip non-speech regions (faster-whisper).",
    )
    parser.add_argument(
        "--initial-prompt",
        type=str,
        default="",
        help="Optional text prompt passed to Whisper to bias transcription context.",
    )
    parser.add_argument(
        "--whisper-cache-dir",
        type=Path,
        default=Path("models/whisper"),
        help="Directory used to download/store Whisper model files.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help="Number of CPU threads for ASR backend (0 lets backend choose).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of worker threads for faster-whisper transcription.",
    )
    parser.add_argument(
        "--severity-model-dir",
        type=Path,
        default=None,
        help=(
            "Path to trained severity classifier directory (best_model). "
            "If omitted, the latest model under outputs/transformer is used."
        ),
    )
    parser.add_argument("--severity-device", type=str, default="auto", help="auto/cpu/cuda/mps")
    parser.add_argument(
        "--severity-max-length",
        type=int,
        default=128,
        help="Maximum tokenized transcript length fed to the severity classifier.",
    )
    parser.add_argument(
        "--severity-context-seconds",
        type=float,
        default=8.0,
        help="Rolling transcript horizon used for severity classification.",
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Microphone capture sample rate in Hz.",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=1,
        help="Number of input audio channels to capture.",
    )
    parser.add_argument(
        "--context-seconds",
        type=float,
        default=10.0,
        help="Total rolling audio context retained for decoding.",
    )
    parser.add_argument(
        "--decode-window-seconds",
        type=float,
        default=3.0,
        help="Most recent audio duration decoded on each ASR pass.",
    )
    parser.add_argument(
        "--step-seconds",
        type=float,
        default=0.5,
        help="Interval between decode attempts.",
    )
    parser.add_argument(
        "--min-buffer-seconds",
        type=float,
        default=1.2,
        help="Minimum buffered audio required before first decode.",
    )
    parser.add_argument(
        "--stream-block-seconds",
        type=float,
        default=0.1,
        help="Audio callback block size in seconds.",
    )
    parser.add_argument(
        "--silence-rms-threshold",
        type=float,
        default=0.01,
        help="RMS threshold below which buffered audio is treated as silence.",
    )
    parser.add_argument(
        "--disable-dedupe",
        action="store_true",
        help="Disable incremental text deduplication across successive decodes.",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=300,
        help="Maximum transcript lines kept in the UI before trimming.",
    )

    parser.add_argument(
        "--poll-ms",
        type=int,
        default=30,
        help="UI polling interval in milliseconds for refreshing queue updates.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Textbook Realtime Whisper",
        help="Window title text.",
    )
    parser.add_argument(
        "--geometry",
        type=str,
        default="1000x700",
        help="Tkinter window geometry, e.g. WIDTHxHEIGHT.",
    )
    parser.add_argument("--warmup", action="store_true", help="Run one silence decode after model load.", default=True)

    args = parser.parse_args()
    if args.sample_rate <= 0:
        parser.error("--sample-rate must be > 0")
    if args.channels <= 0:
        parser.error("--channels must be > 0")
    if args.beam_size <= 0:
        parser.error("--beam-size must be > 0")
    if args.context_seconds <= 0:
        parser.error("--context-seconds must be > 0")
    if args.decode_window_seconds <= 0:
        parser.error("--decode-window-seconds must be > 0")
    if args.step_seconds <= 0:
        parser.error("--step-seconds must be > 0")
    if args.min_buffer_seconds <= 0:
        parser.error("--min-buffer-seconds must be > 0")
    if args.stream_block_seconds <= 0:
        parser.error("--stream-block-seconds must be > 0")
    if args.silence_rms_threshold < 0:
        parser.error("--silence-rms-threshold must be >= 0")
    if args.poll_ms <= 0:
        parser.error("--poll-ms must be > 0")
    if args.max_lines <= 0:
        parser.error("--max-lines must be > 0")
    if args.cpu_threads < 0:
        parser.error("--cpu-threads must be >= 0")
    if args.num_workers <= 0:
        parser.error("--num-workers must be > 0")
    if args.severity_max_length <= 0:
        parser.error("--severity-max-length must be > 0")
    if args.severity_context_seconds <= 0:
        parser.error("--severity-context-seconds must be > 0")
    if args.decode_window_seconds > args.context_seconds:
        parser.error("--decode-window-seconds cannot exceed --context-seconds")
    if args.step_seconds > args.decode_window_seconds:
        parser.error("--step-seconds cannot exceed --decode-window-seconds")
    if args.min_buffer_seconds > args.context_seconds:
        parser.error("--min-buffer-seconds cannot exceed --context-seconds")
    if args.severity_model_dir is not None:
        args.severity_model_dir = normalize_severity_model_dir(args.severity_model_dir)
        if not args.severity_model_dir.exists():
            parser.error(f"--severity-model-dir not found: {args.severity_model_dir}")
        if not is_hf_model_dir(args.severity_model_dir):
            parser.error(
                "--severity-model-dir must point to a valid Hugging Face model directory "
                "(or a run directory containing best_model)."
            )
    else:
        try:
            args.severity_model_dir = resolve_latest_severity_model_dir()
        except FileNotFoundError as exc:
            parser.error(str(exc))
    return args


class RealtimeWhisperUI:
    def __init__(self, args: argparse.Namespace, engine: WhisperEngine, classifier: SeverityClassifier) -> None:
        self.args = args
        self.engine = engine
        self.classifier = classifier

        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.result_queue: queue.Queue[DecodeResult] = queue.Queue()
        self.stream: sd.InputStream | None = None
        self.worker: threading.Thread | None = None
        self.pending_audio: np.ndarray | None = None

        max_seconds = max(
            self.args.context_seconds + self.args.step_seconds * 4.0,
            self.args.decode_window_seconds + self.args.step_seconds * 3.0,
            1.0,
        )
        self.buffer = RingAudioBuffer(max_seconds=max_seconds, sample_rate=self.args.sample_rate)
        self.running = False
        self.turn_index = 1
        self.last_window_text = ""
        self.next_decode_time = 0.0

        self.transcript_lines: deque[str] = deque(maxlen=self.args.max_lines)
        self.severity_context_chunks: deque[dict[str, Any]] = deque()
        self.severity_context_seconds = 0.0
        self.class_labels = list(self.classifier.labels)

        self.root = tk.Tk()
        self.root.title(self.args.title)
        self.root.geometry(self.args.geometry)
        self.root.minsize(860, 560)
        self.root.configure(bg="#0f172a")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self.root.after(self.args.poll_ms, self._poll)

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#111827", padx=16, pady=14)
        header.pack(fill="x")

        tk.Label(
            header,
            text="Textbook Realtime Whisper",
            bg="#111827",
            fg="#f8fafc",
            font=("Helvetica", 20, "bold"),
        ).pack(anchor="w")

        self.status_var = tk.StringVar(
            value=(
                f"Ready | backend={self.engine.backend} model={self.engine.model_name} "
                f"device={self.engine.device} compute={self.engine.active_compute_type} "
                f"| severity_device={self.classifier.device} "
                f"| severity_context={self.args.severity_context_seconds:.1f}s"
            )
        )
        tk.Label(
            header,
            textvariable=self.status_var,
            bg="#111827",
            fg="#cbd5e1",
            font=("Helvetica", 10),
        ).pack(anchor="w", pady=(6, 0))

        controls = tk.Frame(self.root, bg="#0f172a", padx=16, pady=10)
        controls.pack(fill="x")

        self.start_button = tk.Button(
            controls,
            text="Start",
            command=self._start,
            bg="#2563eb",
            fg="#ffffff",
            relief="flat",
            padx=14,
            pady=8,
            font=("Helvetica", 10, "bold"),
        )
        self.start_button.pack(side="left")

        self.stop_button = tk.Button(
            controls,
            text="Stop",
            command=self._stop,
            state="disabled",
            bg="#334155",
            fg="#ffffff",
            relief="flat",
            padx=14,
            pady=8,
            font=("Helvetica", 10, "bold"),
        )
        self.stop_button.pack(side="left", padx=(8, 0))

        tk.Button(
            controls,
            text="Clear",
            command=self._clear_transcript,
            bg="#1f2937",
            fg="#e2e8f0",
            relief="flat",
            padx=14,
            pady=8,
            font=("Helvetica", 10, "bold"),
        ).pack(side="left", padx=(8, 0))

        severity_frame = tk.Frame(self.root, bg="#0f172a", padx=16, pady=6)
        severity_frame.pack(fill="x")

        self.severity_var = tk.StringVar(value="WAITING")
        self.severity_badge = tk.Label(
            severity_frame,
            textvariable=self.severity_var,
            bg="#475569",
            fg="#ffffff",
            padx=16,
            pady=12,
            font=("Helvetica", 20, "bold"),
        )
        self.severity_badge.pack(fill="x")

        self.confidence_var = tk.StringVar(value="Confidence: -")
        tk.Label(
            severity_frame,
            textvariable=self.confidence_var,
            bg="#0f172a",
            fg="#e2e8f0",
            font=("Helvetica", 11, "bold"),
            pady=4,
        ).pack(anchor="w")

        probs_frame = tk.LabelFrame(
            self.root,
            text="Class Probabilities",
            bg="#0f172a",
            fg="#e2e8f0",
            padx=12,
            pady=8,
            font=("Helvetica", 10, "bold"),
        )
        probs_frame.pack(fill="x", padx=16, pady=(0, 6))

        style = ttk.Style()
        try:
            style.theme_use("default")
        except Exception:
            pass
        style.configure("Severity.Horizontal.TProgressbar", troughcolor="#1f2937", background="#38bdf8")

        self.prob_bars: dict[str, ttk.Progressbar] = {}
        self.prob_value_vars: dict[str, tk.StringVar] = {}
        for label in self.class_labels:
            row = tk.Frame(probs_frame, bg="#0f172a")
            row.pack(fill="x", pady=3)

            tk.Label(
                row,
                text=label,
                width=10,
                anchor="w",
                bg="#0f172a",
                fg="#e2e8f0",
                font=("Helvetica", 10, "bold"),
            ).pack(side="left")

            bar = ttk.Progressbar(row, mode="determinate", maximum=1.0, style="Severity.Horizontal.TProgressbar")
            bar.pack(side="left", fill="x", expand=True, padx=(8, 8))
            self.prob_bars[label] = bar

            value_var = tk.StringVar(value="0.000")
            tk.Label(
                row,
                textvariable=value_var,
                width=7,
                anchor="e",
                bg="#0f172a",
                fg="#cbd5e1",
                font=("Helvetica", 10),
            ).pack(side="right")
            self.prob_value_vars[label] = value_var

        self.metrics_var = tk.StringVar(value="ASR: - | CLS: - | RMS: - | AudioBuf: 0.0s | TextCtx: 0.0s")
        tk.Label(
            self.root,
            textvariable=self.metrics_var,
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Helvetica", 10),
            padx=16,
            pady=4,
        ).pack(anchor="w")

        latest_frame = tk.LabelFrame(
            self.root,
            text="Latest Window Text",
            bg="#0f172a",
            fg="#e2e8f0",
            padx=12,
            pady=10,
            font=("Helvetica", 10, "bold"),
        )
        latest_frame.pack(fill="x", padx=16, pady=(6, 0))

        self.latest_text_var = tk.StringVar(value="Waiting for speech...")
        tk.Label(
            latest_frame,
            textvariable=self.latest_text_var,
            bg="#0f172a",
            fg="#f8fafc",
            anchor="w",
            justify="left",
            wraplength=940,
            font=("Helvetica", 11),
        ).pack(fill="x")

        history_frame = tk.LabelFrame(
            self.root,
            text="Transcript",
            bg="#0f172a",
            fg="#e2e8f0",
            padx=12,
            pady=10,
            font=("Helvetica", 10, "bold"),
        )
        history_frame.pack(fill="both", expand=True, padx=16, pady=(10, 16))

        self.transcript_box = scrolledtext.ScrolledText(
            history_frame,
            wrap="word",
            bg="#111827",
            fg="#f8fafc",
            insertbackground="#f8fafc",
            relief="flat",
            font=("Menlo", 12),
            padx=10,
            pady=10,
        )
        self.transcript_box.pack(fill="both", expand=True)
        self.transcript_box.insert("1.0", "Press Start and speak into your microphone.\n")
        self.transcript_box.config(state="disabled")

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _audio_callback(self, indata: np.ndarray, _: int, __: Any, status: Any) -> None:
        if status:
            self.result_queue.put(
                DecodeResult(
                    status="warning",
                    turn=0,
                    text="",
                    asr_latency_s=0.0,
                    rms_value=0.0,
                    error=str(status),
                )
            )
        self.audio_queue.put(indata.copy())

    def _start(self) -> None:
        if self.running:
            return
        self._drain_queue(self.audio_queue)
        self._drain_queue(self.result_queue)
        self.buffer.reset()

        try:
            self.stream = sd.InputStream(
                samplerate=self.args.sample_rate,
                channels=self.args.channels,
                dtype="float32",
                blocksize=max(1, int(round(self.args.stream_block_seconds * self.args.sample_rate))),
                callback=self._audio_callback,
            )
            self.stream.start()
        except Exception as exc:
            self._set_status(f"Microphone init failed: {exc}")
            return

        self.running = True
        self.turn_index = 1
        self.last_window_text = ""
        self.pending_audio = None
        self.worker = None
        self.severity_context_chunks.clear()
        self.severity_context_seconds = 0.0
        self.next_decode_time = time.monotonic() + self.args.min_buffer_seconds

        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self._reset_severity()
        self._set_status("Streaming started.")

    def _stop(self) -> None:
        if not self.running:
            return
        self.running = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.pending_audio = None
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self._set_status("Streaming stopped.")

    def _clear_transcript(self) -> None:
        self.transcript_lines.clear()
        self.last_window_text = ""
        self.severity_context_chunks.clear()
        self.severity_context_seconds = 0.0
        self.latest_text_var.set("Waiting for speech...")
        self._reset_severity()
        self.metrics_var.set("ASR: - | CLS: - | RMS: - | AudioBuf: 0.0s | TextCtx: 0.0s")
        self.transcript_box.config(state="normal")
        self.transcript_box.delete("1.0", "end")
        self.transcript_box.insert("1.0", "Transcript cleared.\n")
        self.transcript_box.config(state="disabled")

    def _decode_worker(self, audio_window: np.ndarray, turn: int) -> None:
        start = time.monotonic()
        power = rms(audio_window)
        if power < self.args.silence_rms_threshold:
            self.result_queue.put(
                DecodeResult(
                    status="silence",
                    turn=turn,
                    text="",
                    asr_latency_s=time.monotonic() - start,
                    rms_value=power,
                )
            )
            return

        try:
            asr_t0 = time.monotonic()
            text = self.engine.transcribe(audio_window, sample_rate=self.args.sample_rate)
            asr_latency = time.monotonic() - asr_t0
            if not text:
                self.result_queue.put(
                    DecodeResult(
                        status="empty",
                        turn=turn,
                        text="",
                        asr_latency_s=asr_latency,
                        rms_value=power,
                    )
                )
                return
            self.result_queue.put(
                DecodeResult(
                    status="ok",
                    turn=turn,
                    text=text,
                    asr_latency_s=asr_latency,
                    rms_value=power,
                )
            )
        except Exception as exc:
            self.result_queue.put(
                DecodeResult(
                    status="error",
                    turn=turn,
                    text="",
                    asr_latency_s=time.monotonic() - start,
                    rms_value=power,
                    error=str(exc),
                )
            )

    def _append_transcript(self, chunk: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.transcript_lines.append(f"[{stamp}] {chunk}")
        self.transcript_box.config(state="normal")
        self.transcript_box.delete("1.0", "end")
        self.transcript_box.insert("1.0", "\n".join(self.transcript_lines) + "\n")
        self.transcript_box.see("end")
        self.transcript_box.config(state="disabled")

    def _append_severity_context(self, text: str, seconds: float) -> str:
        duration = max(0.0, float(seconds))
        normalized = " ".join(str(text).split()).strip()
        self.severity_context_chunks.append({"text": normalized, "seconds": duration})
        self.severity_context_seconds += duration

        while self.severity_context_chunks and self.severity_context_seconds > self.args.severity_context_seconds + 1e-9:
            removed = self.severity_context_chunks.popleft()
            self.severity_context_seconds -= float(removed.get("seconds", 0.0))
            if self.severity_context_seconds < 0.0:
                self.severity_context_seconds = 0.0

        parts = [str(chunk.get("text", "")).strip() for chunk in self.severity_context_chunks]
        return " ".join(part for part in parts if part).strip()

    def _reset_severity(self) -> None:
        self.severity_var.set("WAITING")
        self.severity_badge.config(bg="#475569")
        self.confidence_var.set("Confidence: -")
        for label in self.class_labels:
            self.prob_bars[label]["value"] = 0.0
            self.prob_value_vars[label].set("0.000")

    def _update_severity(self, severity: str, confidence: float, distribution: dict[str, float] | None) -> None:
        self.severity_var.set(severity)
        self.severity_badge.config(bg=SEVERITY_COLORS.get(severity, "#475569"))
        self.confidence_var.set(f"Confidence: {confidence:.3f}")
        current_distribution = distribution or {}
        for label in self.class_labels:
            value = float(current_distribution.get(label, 0.0))
            self.prob_bars[label]["value"] = value
            self.prob_value_vars[label].set(f"{value:.3f}")

    @staticmethod
    def _drain_queue(target: queue.Queue[Any]) -> None:
        while True:
            try:
                target.get_nowait()
            except queue.Empty:
                break

    def _poll(self) -> None:
        if self.running:
            while True:
                try:
                    chunk = self.audio_queue.get_nowait()
                except queue.Empty:
                    break
                self.buffer.append(chunk)

            while True:
                try:
                    result = self.result_queue.get_nowait()
                except queue.Empty:
                    break

                if result.status == "warning":
                    self._set_status(f"Audio warning: {result.error}")
                    continue
                if result.status == "error":
                    self._reset_severity()
                    self.metrics_var.set(
                        "ASR: {asr:.3f}s | CLS: - | RMS: {rms:.4f} | AudioBuf: {buf:.1f}s | TextCtx: {ctx:.1f}s".format(
                            asr=result.asr_latency_s,
                            rms=result.rms_value,
                            buf=self.buffer.available_seconds(),
                            ctx=self.severity_context_seconds,
                        )
                    )
                    self._set_status(f"Decode error on turn {result.turn}: {result.error}")
                    continue

                incremental = ""
                if result.status == "silence":
                    self.latest_text_var.set("(silence)")
                    self._set_status("Listening...")
                elif result.status == "empty":
                    self.latest_text_var.set("(empty decode)")
                    self._set_status("Listening... (decode returned no text)")
                elif result.status == "ok":
                    self.latest_text_var.set(result.text if result.text else "(empty decode)")
                    if self.args.disable_dedupe:
                        incremental = result.text
                    else:
                        incremental = extract_incremental_text(self.last_window_text, result.text)
                    self.last_window_text = result.text
                else:
                    self._set_status(f"Unexpected status: {result.status}")
                    continue

                rolling_context = self._append_severity_context(incremental, self.args.step_seconds)
                cls_latency = 0.0
                if rolling_context:
                    cls_t0 = time.monotonic()
                    severity, confidence, distribution = self.classifier.predict(rolling_context)
                    cls_latency = time.monotonic() - cls_t0
                    self._update_severity(
                        severity=severity,
                        confidence=confidence,
                        distribution=distribution,
                    )
                else:
                    self._reset_severity()

                if incremental:
                    self._append_transcript(incremental)
                    self._set_status(f"Updated turn {result.turn}.")
                else:
                    if result.status == "silence":
                        self._set_status("Listening...")
                    elif result.status == "empty":
                        self._set_status("Listening... (decode returned no text)")
                    else:
                        self._set_status("Listening... (no new words)")

                self.metrics_var.set(
                    "ASR: {asr:.3f}s | CLS: {cls:.3f}s | RMS: {rms:.4f} | AudioBuf: {buf:.1f}s | TextCtx: {ctx:.1f}s".format(
                        asr=result.asr_latency_s,
                        cls=cls_latency,
                        rms=result.rms_value,
                        buf=self.buffer.available_seconds(),
                        ctx=self.severity_context_seconds,
                    )
                )

            now = time.monotonic()
            worker_busy = self.worker is not None and self.worker.is_alive()

            if not worker_busy and self.pending_audio is not None:
                audio_window = self.pending_audio
                self.pending_audio = None
                self.worker = threading.Thread(
                    target=self._decode_worker,
                    args=(audio_window, self.turn_index),
                    daemon=True,
                )
                self.worker.start()
                self.turn_index += 1
                worker_busy = True

            if now >= self.next_decode_time:
                if self.buffer.available_seconds() >= self.args.min_buffer_seconds:
                    window = self.buffer.snapshot_last(self.args.decode_window_seconds)
                    if worker_busy:
                        # Keep only the latest decode request to minimize staleness.
                        self.pending_audio = window
                    else:
                        self.worker = threading.Thread(
                            target=self._decode_worker,
                            args=(window, self.turn_index),
                            daemon=True,
                        )
                        self.worker.start()
                        self.turn_index += 1
                self.next_decode_time = now + self.args.step_seconds

        self.root.after(self.args.poll_ms, self._poll)

    def _on_close(self) -> None:
        self._stop()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    args = parse_args()

    classifier = SeverityClassifier(
        model_dir=args.severity_model_dir,
        device=args.severity_device,
        max_length=args.severity_max_length,
    )
    engine = WhisperEngine(
        backend=args.backend,
        model_name=args.model,
        device=args.device,
        language=args.language,
        beam_size=args.beam_size,
        temperature=args.temperature,
        cache_dir=args.whisper_cache_dir,
        compute_type=args.compute_type,
        vad_filter=args.vad_filter,
        initial_prompt=args.initial_prompt,
        cpu_threads=args.cpu_threads,
        num_workers=args.num_workers,
    )

    print(
        f"Loaded backend={engine.backend} model={engine.model_name} "
        f"device={engine.device} compute={engine.active_compute_type}"
    )
    print(
        f"Loaded severity model={args.severity_model_dir} "
        f"device={classifier.device} labels={','.join(classifier.labels)} "
        f"context={args.severity_context_seconds:.1f}s"
    )
    if args.warmup:
        t0 = time.monotonic()
        engine.warmup()
        print(f"Warmup complete in {time.monotonic() - t0:.2f}s")

    app = RealtimeWhisperUI(args=args, engine=engine, classifier=classifier)
    app.run()


if __name__ == "__main__":
    main()
