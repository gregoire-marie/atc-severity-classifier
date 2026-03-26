#!/usr/bin/env python3
"""Utilities to materialize explicit training-log and loss-curve artifacts."""

from __future__ import annotations

import csv
import json
import logging
from html import escape
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

LOGGER = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_loss_points(
    log_history: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    train_points: List[Dict[str, float]] = []
    eval_points: List[Dict[str, float]] = []

    for entry in log_history:
        if not isinstance(entry, dict):
            continue
        step_value = _to_float(entry.get("step"))
        epoch_value = _to_float(entry.get("epoch"))
        if step_value is None or epoch_value is None:
            continue

        step = int(step_value)
        train_loss = _to_float(entry.get("loss"))
        if train_loss is not None:
            train_points.append({"step": step, "epoch": epoch_value, "loss": train_loss})

        eval_loss = _to_float(entry.get("eval_loss"))
        if eval_loss is not None:
            eval_points.append({"step": step, "epoch": epoch_value, "loss": eval_loss})

    train_points.sort(key=lambda row: (row["step"], row["epoch"]))
    eval_points.sort(key=lambda row: (row["step"], row["epoch"]))
    return train_points, eval_points


def save_loss_curves_csv(
    path: Path,
    train_points: Sequence[Dict[str, float]],
    eval_points: Sequence[Dict[str, float]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["series", "step", "epoch", "loss"])
        for series_name, points in (("train", train_points), ("eval", eval_points)):
            for point in points:
                writer.writerow([series_name, int(point["step"]), point["epoch"], point["loss"]])


def _polyline_points(
    points: Sequence[Dict[str, float]],
    scale_x: Any,
    scale_y: Any,
) -> str:
    return " ".join(f"{scale_x(point['step']):.2f},{scale_y(point['loss']):.2f}" for point in points)


def save_loss_curves_svg(
    path: Path,
    train_points: Sequence[Dict[str, float]],
    eval_points: Sequence[Dict[str, float]],
) -> None:
    width = 980
    height = 560
    left = 90
    right = 220
    top = 60
    bottom = 80
    plot_width = width - left - right
    plot_height = height - top - bottom

    all_points = list(train_points) + list(eval_points)
    if not all_points:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            '<rect width="100%" height="100%" fill="#ffffff"/>'
            '<text x="50%" y="45%" text-anchor="middle" font-size="24" fill="#111827">'
            "Training Loss Curves"
            "</text>"
            '<text x="50%" y="52%" text-anchor="middle" font-size="15" fill="#6b7280">'
            "No loss entries were found in trainer log history."
            "</text>"
            "</svg>"
        )
        path.write_text(svg, encoding="utf-8")
        return

    min_step = min(point["step"] for point in all_points)
    max_step = max(point["step"] for point in all_points)
    min_loss = min(point["loss"] for point in all_points)
    max_loss = max(point["loss"] for point in all_points)

    if min_step == max_step:
        min_step -= 1
        max_step += 1
    if min_loss == max_loss:
        min_loss -= 1.0
        max_loss += 1.0

    def scale_x(step: float) -> float:
        return left + ((step - min_step) / (max_step - min_step)) * plot_width

    def scale_y(loss: float) -> float:
        return top + (1.0 - ((loss - min_loss) / (max_loss - min_loss))) * plot_height

    x_ticks = 5
    y_ticks = 5
    train_color = "#1d4ed8"
    eval_color = "#dc2626"

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    )
    parts.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    parts.append('<style>text { font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; }</style>')
    parts.append('<text x="490" y="34" text-anchor="middle" font-size="26" font-weight="700" fill="#111827">')
    parts.append("Training Loss Curves")
    parts.append("</text>")
    parts.append(
        f'<text x="490" y="52" text-anchor="middle" font-size="13" fill="#6b7280">train points: {len(train_points)} | eval points: {len(eval_points)}</text>'
    )

    for idx in range(x_ticks + 1):
        frac = idx / x_ticks
        x = left + frac * plot_width
        step_value = min_step + frac * (max_step - min_step)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{top + plot_height + 24}" text-anchor="middle" font-size="12" fill="#374151">{step_value:.0f}</text>'
        )

    for idx in range(y_ticks + 1):
        frac = idx / y_ticks
        y = top + frac * plot_height
        loss_value = max_loss - frac * (max_loss - min_loss)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" font-size="12" fill="#374151">{loss_value:.3f}</text>'
        )

    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#9ca3af" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="{left + plot_width / 2:.2f}" y="{height - 22}" text-anchor="middle" font-size="14" fill="#111827">Training step</text>'
    )
    parts.append(
        f'<text x="26" y="{top + plot_height / 2:.2f}" text-anchor="middle" transform="rotate(-90 26 {top + plot_height / 2:.2f})" font-size="14" fill="#111827">Loss</text>'
    )

    for _label, points, color in (
        ("Train loss", train_points, train_color),
        ("Eval loss", eval_points, eval_color),
    ):
        if not points:
            continue
        poly_points = _polyline_points(points, scale_x=scale_x, scale_y=scale_y)
        parts.append(
            f'<polyline points="{poly_points}" fill="none" stroke="{color}" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        if len(points) <= 120:
            for point in points:
                parts.append(
                    f'<circle cx="{scale_x(point["step"]):.2f}" cy="{scale_y(point["loss"]):.2f}" r="2.5" fill="{color}"/>'
                )

    legend_x = left + plot_width + 30
    legend_y = top + 40
    legend_entries: Iterable[Tuple[str, str, int]] = (
        ("Train loss", train_color, len(train_points)),
        ("Eval loss", eval_color, len(eval_points)),
    )
    for idx, (label, color, count) in enumerate(legend_entries):
        y = legend_y + idx * 34
        parts.append(
            f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 26}" y2="{y}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
        )
        parts.append(f'<circle cx="{legend_x + 13}" cy="{y}" r="3" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 34}" y="{y + 4}" font-size="13" fill="#111827">{escape(label)} ({count})</text>'
        )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_loss_curve_artifacts(
    run_dir: Path,
    log_history: Sequence[Dict[str, Any]],
    *,
    source_trainer_state: str | None = None,
) -> Dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    train_points, eval_points = extract_loss_points(log_history)

    history_path = run_dir / "training_log_history.json"
    curves_csv_path = run_dir / "loss_curves.csv"
    curves_svg_path = run_dir / "loss_curves.svg"
    curves_json_path = run_dir / "loss_curves.json"

    with history_path.open("w", encoding="utf-8") as handle:
        json.dump({"log_history": list(log_history)}, handle, indent=2, default=_json_default)

    save_loss_curves_csv(curves_csv_path, train_points=train_points, eval_points=eval_points)
    save_loss_curves_svg(curves_svg_path, train_points=train_points, eval_points=eval_points)

    summary_payload: Dict[str, Any] = {
        "num_log_events": len(log_history),
        "num_train_loss_points": len(train_points),
        "num_eval_loss_points": len(eval_points),
        "train_loss_points": train_points,
        "eval_loss_points": eval_points,
    }
    if source_trainer_state:
        summary_payload["source_trainer_state"] = source_trainer_state
    with curves_json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, default=_json_default)

    if not train_points and not eval_points:
        LOGGER.warning("No train/eval loss points were found in log history for %s", run_dir)

    return {
        "training_log_history": str(history_path),
        "loss_curves_csv": str(curves_csv_path),
        "loss_curves_svg": str(curves_svg_path),
        "loss_curves_json": str(curves_json_path),
    }


def _checkpoint_step_from_name(name: str) -> int:
    if not name.startswith("checkpoint-"):
        return -1
    suffix = name.split("-", maxsplit=1)[1]
    try:
        return int(suffix)
    except ValueError:
        return -1


def find_latest_trainer_state_path(run_dir: Path) -> Path:
    hf_dir = run_dir / "hf_trainer"
    direct_path = hf_dir / "trainer_state.json"
    if direct_path.exists():
        return direct_path

    candidates = list(hf_dir.glob("checkpoint-*/trainer_state.json"))
    if not candidates:
        raise FileNotFoundError(f"No trainer_state.json found under {hf_dir}")

    return max(candidates, key=lambda path: _checkpoint_step_from_name(path.parent.name))


def load_log_history_from_run_dir(run_dir: Path) -> Tuple[List[Dict[str, Any]], Path]:
    trainer_state_path = find_latest_trainer_state_path(run_dir)
    with trainer_state_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    log_history = payload.get("log_history")
    if not isinstance(log_history, list):
        raise ValueError(f"'log_history' not found or invalid in {trainer_state_path}")
    return log_history, trainer_state_path
