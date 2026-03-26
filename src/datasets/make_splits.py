from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


Severity = str  # "NORMAL" | "URGENCY" | "DISTRESS"
SplitName = str  # "train" | "val" | "test"

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_SPACES_RE = re.compile(r"\s+")
_CALLSIGN_TOKEN_RE = re.compile(r"\b[a-z]{2,}\d+[a-z]*\b", flags=re.IGNORECASE)
_NUMBER_TOKEN_RE = re.compile(r"\b\d+[a-z]?\b", flags=re.IGNORECASE)


@dataclass(frozen=True)
class Row:
    """A single row from scripts JSONL.

    Attributes:
        id: Example identifier (e.g., sc_000123).
        severity: Class label among NORMAL, URGENCY, DISTRESS.
        template_id: Template identifier used for leakage-safe grouping.
        clean_text: Script text used for near-duplicate grouping.
    """

    id: str
    severity: Severity
    template_id: str
    clean_text: str


def read_jsonl_rows(path: Path) -> List[Row]:
    """Read a JSONL file containing scripts.

    Args:
        path: Path to scripts JSONL (one JSON object per line).

    Returns:
        List of Row objects.

    Raises:
        ValueError: If JSON is invalid or required fields are missing.
    """
    rows: List[Row] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {i}: {e}") from e

            ex_id = str(obj.get("id", "")).strip()
            severity = str(obj.get("severity", "")).strip()
            if not ex_id or not severity:
                raise ValueError(f"Missing id/severity on line {i}: {obj}")
            template_id = str(obj.get("template_id", "")).strip() or ex_id
            clean_text = str(obj.get("clean_text", "")).strip()
            rows.append(
                Row(
                    id=ex_id,
                    severity=severity,
                    template_id=template_id,
                    clean_text=clean_text,
                )
            )
    return rows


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


def balanced_targets(
    total_by_sev: Mapping[Severity, int],
    split_sizes: Mapping[SplitName, int],
) -> Dict[SplitName, Dict[Severity, int]]:
    """Compute integer per-split targets per severity AND enforce exact split totals.

    Steps:
    1) Largest-remainder rounding per severity so sums per severity are exact.
    2) Rebalance targets across splits (moving 1 unit of a severity from a surplus split
       to a deficit split) so that each split total matches split_sizes exactly.
    """
    total = sum(total_by_sev.values())
    if total <= 0:
        raise ValueError("Empty dataset.")

    splits = list(split_sizes.keys())
    severities = list(total_by_sev.keys())

    # Ideal (non-integer) targets
    ideal: Dict[SplitName, Dict[Severity, float]] = {s: {} for s in splits}
    for s in splits:
        for sev in severities:
            ideal[s][sev] = total_by_sev[sev] * (split_sizes[s] / total)

    # 1) Initial integer targets via largest remainder per severity
    targets: Dict[SplitName, Dict[Severity, int]] = {s: {} for s in splits}
    for sev, sev_total in total_by_sev.items():
        raw = {s: ideal[s][sev] for s in splits}
        floors = {s: int(math.floor(raw[s])) for s in splits}
        rem = sev_total - sum(floors.values())

        # start with floors
        for s in splits:
            targets[s][sev] = floors[s]

        # distribute remainders to largest fractional parts
        remainders = sorted(
            splits, key=lambda s: (raw[s] - floors[s]), reverse=True
        )
        for k in range(rem):
            targets[remainders[k]][sev] += 1

    # 2) Rebalance to enforce exact split totals
    def split_total(s: SplitName) -> int:
        return sum(targets[s].values())

    def delta_sq_error_move(s_from: SplitName, s_to: SplitName, sev: Severity) -> float:
        """Change in sum of squared errors if we move 1 unit of sev from s_from to s_to."""
        if targets[s_from][sev] <= 0:
            return float("inf")
        # current
        a = targets[s_from][sev]
        b = targets[s_to][sev]
        ia = ideal[s_from][sev]
        ib = ideal[s_to][sev]
        cur = (a - ia) ** 2 + (b - ib) ** 2
        new = ((a - 1) - ia) ** 2 + ((b + 1) - ib) ** 2
        return new - cur

    # while some split is too large/small, move units
    max_iters = 10000
    for _ in range(max_iters):
        totals = {s: split_total(s) for s in splits}
        surplus = [s for s in splits if totals[s] > split_sizes[s]]
        deficit = [s for s in splits if totals[s] < split_sizes[s]]
        if not surplus and not deficit:
            break

        s_from = surplus[0]
        s_to = deficit[0]

        # choose severity move that least harms approximation (min delta squared error)
        best_sev = None
        best_delta = None
        for sev in severities:
            if targets[s_from][sev] <= 0:
                continue
            d = delta_sq_error_move(s_from, s_to, sev)
            if best_delta is None or d < best_delta:
                best_delta = d
                best_sev = sev

        if best_sev is None:
            raise RuntimeError(f"Cannot rebalance targets from {s_from} to {s_to}.")

        targets[s_from][best_sev] -= 1
        targets[s_to][best_sev] += 1
    else:
        raise RuntimeError("Rebalancing did not converge.")

    # final sanity: totals must match
    for s in splits:
        if split_total(s) != split_sizes[s]:
            raise RuntimeError(
                f"Internal error: split {s} has total {split_total(s)} != {split_sizes[s]}"
            )
    # and per severity totals must match
    for sev in severities:
        if sum(targets[s][sev] for s in splits) != total_by_sev[sev]:
            raise RuntimeError(f"Internal error: severity {sev} totals mismatch.")

    return targets


def assign_template_blocks_for_severity(
    template_to_ids: Mapping[str, Sequence[str]],
    target_counts: Mapping[SplitName, int],
) -> Dict[str, SplitName]:
    """Assign whole template blocks to splits for one severity class.

    This enforces template-disjoint splits while matching exact per-split counts
    for the severity.
    """
    target_train = int(target_counts.get("train", 0))
    target_val = int(target_counts.get("val", 0))
    target_test = int(target_counts.get("test", 0))

    templates = list(template_to_ids.keys())
    block_sizes = [len(template_to_ids[template_id]) for template_id in templates]
    total_examples = sum(block_sizes)
    expected_total = target_train + target_val + target_test
    if total_examples != expected_total:
        raise RuntimeError(
            f"Template block totals mismatch for severity partition: "
            f"have {total_examples}, expected {expected_total}."
        )

    suffix_totals = [0] * (len(block_sizes) + 1)
    for i in range(len(block_sizes) - 1, -1, -1):
        suffix_totals[i] = suffix_totals[i + 1] + block_sizes[i]

    @lru_cache(maxsize=None)
    def can_assign(index: int, rem_val: int, rem_test: int) -> bool:
        if rem_val < 0 or rem_test < 0:
            return False
        remaining = suffix_totals[index]
        if rem_val + rem_test > remaining:
            return False
        if index == len(block_sizes):
            return rem_val == 0 and rem_test == 0

        block_size = block_sizes[index]
        prefer_val_first = rem_val >= rem_test
        order: Tuple[SplitName, ...] = (
            ("val", "test", "train") if prefer_val_first else ("test", "val", "train")
        )

        for split in order:
            if split == "val":
                if rem_val >= block_size and can_assign(index + 1, rem_val - block_size, rem_test):
                    return True
            elif split == "test":
                if rem_test >= block_size and can_assign(index + 1, rem_val, rem_test - block_size):
                    return True
            else:
                if can_assign(index + 1, rem_val, rem_test):
                    return True
        return False

    if not can_assign(0, target_val, target_test):
        largest_blocks = sorted(block_sizes, reverse=True)[:10]
        raise RuntimeError(
            "Could not find an exact template-disjoint assignment for one severity class. "
            f"Targets train/val/test={target_train}/{target_val}/{target_test}; "
            f"template_blocks={len(block_sizes)}; largest_block_sizes={largest_blocks}"
        )

    assignment: Dict[str, SplitName] = {}
    index = 0
    rem_val = target_val
    rem_test = target_test
    while index < len(block_sizes):
        block_size = block_sizes[index]
        template_id = templates[index]
        prefer_val_first = rem_val >= rem_test
        order: Tuple[SplitName, ...] = (
            ("val", "test", "train") if prefer_val_first else ("test", "val", "train")
        )

        chosen_split: SplitName | None = None
        for split in order:
            if split == "val":
                if rem_val >= block_size and can_assign(index + 1, rem_val - block_size, rem_test):
                    chosen_split = split
                    rem_val -= block_size
                    break
            elif split == "test":
                if rem_test >= block_size and can_assign(index + 1, rem_val, rem_test - block_size):
                    chosen_split = split
                    rem_test -= block_size
                    break
            else:
                if can_assign(index + 1, rem_val, rem_test):
                    chosen_split = split
                    break

        if chosen_split is None:
            raise RuntimeError("Internal error while reconstructing template assignments.")
        assignment[template_id] = chosen_split
        index += 1

    if rem_val != 0 or rem_test != 0:
        raise RuntimeError("Internal error: unresolved val/test remainder after assignment.")

    realized = Counter()
    for template_id, split in assignment.items():
        realized[split] += len(template_to_ids[template_id])

    expected = {"train": target_train, "val": target_val, "test": target_test}
    for split in ("train", "val", "test"):
        if realized[split] != expected[split]:
            raise RuntimeError(
                f"Internal error: realized {split}={realized[split]} != expected {expected[split]}."
            )

    return assignment


def build_template_components_for_severity(rows: Sequence[Row]) -> Dict[str, List[str]]:
    """Build template components connected by redacted-text collisions.

    Templates that generate the same callsign/number-redacted text are assigned
    together to avoid cross-split near-duplicate leakage.
    """
    templates = sorted({row.template_id for row in rows})
    if not templates:
        return {}

    parent: Dict[str, str] = {template_id: template_id for template_id in templates}

    def find(template_id: str) -> str:
        root = template_id
        while parent[root] != root:
            root = parent[root]
        while parent[template_id] != template_id:
            nxt = parent[template_id]
            parent[template_id] = root
            template_id = nxt
        return root

    def union(left: str, right: str) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    pattern_to_templates: Dict[str, set[str]] = defaultdict(set)
    for row in rows:
        redacted = normalize_text(redact_callsign_and_numbers(row.clean_text))
        if redacted:
            pattern_to_templates[redacted].add(row.template_id)

    for templates_for_pattern in pattern_to_templates.values():
        if len(templates_for_pattern) <= 1:
            continue
        ordered = sorted(templates_for_pattern)
        base = ordered[0]
        for template_id in ordered[1:]:
            union(base, template_id)

    components: Dict[str, List[str]] = defaultdict(list)
    for template_id in templates:
        components[find(template_id)].append(template_id)
    for component_templates in components.values():
        component_templates.sort()
    return dict(components)


def write_ids(path: Path, ids: Iterable[str]) -> None:
    """Write ids one per line.

    Args:
        path: Output path.
        ids: Iterable of example ids.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for ex_id in ids:
            f.write(ex_id + "\n")


def write_assignments_jsonl(path: Path, assignments: Iterable[Tuple[str, SplitName]]) -> None:
    """Write id->split assignments as JSONL.

    Args:
        path: Output JSONL path.
        assignments: Iterable of (id, split).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for ex_id, split in assignments:
            f.write(json.dumps({"id": ex_id, "split": split}, ensure_ascii=False) + "\n")


def main() -> None:
    """Create template-disjoint stratified train/val/test splits."""
    p = argparse.ArgumentParser()
    p.add_argument("--in_path", type=str, default="data/scripts/scripts_1000.jsonl")
    p.add_argument("--out_dir", type=str, default="data/splits")
    p.add_argument("--train", type=int, default=700)
    p.add_argument("--val", type=int, default=150)
    p.add_argument("--test", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    in_path = Path(args.in_path)
    out_dir = Path(args.out_dir)

    rows = read_jsonl_rows(in_path)
    n = len(rows)

    split_sizes: Dict[SplitName, int] = {"train": args.train, "val": args.val, "test": args.test}
    if sum(split_sizes.values()) != n:
        raise ValueError(
            f"Split sizes sum to {sum(split_sizes.values())} but dataset has {n} rows."
        )

    # Ensure unique ids
    ids = [r.id for r in rows]
    if len(ids) != len(set(ids)):
        dup = [k for k, v in Counter(ids).items() if v > 1][:10]
        raise ValueError(f"Duplicate ids detected (first examples): {dup}")

    # Collect rows per severity and template (template-disjoint splitting).
    by_sev_rows: Dict[Severity, List[Row]] = defaultdict(list)
    template_to_severity: Dict[str, Severity] = {}
    for r in rows:
        existing = template_to_severity.get(r.template_id)
        if existing is None:
            template_to_severity[r.template_id] = r.severity
        elif existing != r.severity:
            raise ValueError(
                f"template_id={r.template_id} mixes severities ({existing} vs {r.severity}). "
                "Template-disjoint splitter expects one severity per template_id."
            )
        by_sev_rows[r.severity].append(r)

    total_by_sev = {
        sev: len(sev_rows)
        for sev, sev_rows in by_sev_rows.items()
    }
    targets = balanced_targets(total_by_sev, split_sizes)

    rng = random.Random(args.seed)
    split_ids: Dict[SplitName, List[str]] = {"train": [], "val": [], "test": []}
    template_split: Dict[str, SplitName] = {}

    # Allocate template components while matching exact per-severity targets.
    for sev, sev_rows in by_sev_rows.items():
        template_map: Dict[str, List[str]] = defaultdict(list)
        for row in sev_rows:
            template_map[row.template_id].append(row.id)

        components = build_template_components_for_severity(sev_rows)
        component_ids: Dict[str, List[str]] = {}
        component_to_templates: Dict[str, List[str]] = {}
        for component_root, component_templates in components.items():
            ids: List[str] = []
            for template_id in component_templates:
                ids.extend(template_map[template_id])
            component_ids[component_root] = ids
            component_to_templates[component_root] = component_templates

        component_roots = sorted(component_ids.keys())
        rng.shuffle(component_roots)
        ordered_component_map = {
            component_root: component_ids[component_root]
            for component_root in component_roots
        }

        t_train = targets["train"].get(sev, 0)
        t_val = targets["val"].get(sev, 0)
        t_test = targets["test"].get(sev, 0)
        assignment = assign_template_blocks_for_severity(
            template_to_ids=ordered_component_map,
            target_counts={"train": t_train, "val": t_val, "test": t_test},
        )
        for component_root, split in assignment.items():
            for template_id in component_to_templates[component_root]:
                if template_id in template_split and template_split[template_id] != split:
                    raise RuntimeError(
                        f"Internal error: template {template_id} assigned to multiple splits "
                        f"({template_split[template_id]} vs {split})."
                    )
                template_split[template_id] = split

            split_ids[split].extend(ordered_component_map[component_root])

    # Ensure each template appears in exactly one split.
    for template_id in template_to_severity:
        if template_id not in template_split:
            raise RuntimeError(
                f"Internal error: template {template_id} was not assigned to any split."
            )

    # Shuffle within each split to mix severities
    for s in split_ids:
        rng.shuffle(split_ids[s])

    # Final sanity
    if {len(split_ids["train"]), len(split_ids["val"]), len(split_ids["test"])} != {
        args.train,
        args.val,
        args.test,
    }:
        raise RuntimeError(f"Wrong split sizes: { {k: len(v) for k, v in split_ids.items()} }")

    all_out = split_ids["train"] + split_ids["val"] + split_ids["test"]
    if len(all_out) != n or len(set(all_out)) != n:
        raise RuntimeError("Split outputs are not a partition (overlap or missing).")

    # Count severities per split
    sev_of: Dict[str, Severity] = {r.id: r.severity for r in rows}
    per_split_counts: Dict[SplitName, Dict[Severity, int]] = {}
    for s in ["train", "val", "test"]:
        c = Counter(sev_of[i] for i in split_ids[s])
        per_split_counts[s] = dict(c)

    # Write files
    write_ids(out_dir / "train_ids.txt", split_ids["train"])
    write_ids(out_dir / "val_ids.txt", split_ids["val"])
    write_ids(out_dir / "test_ids.txt", split_ids["test"])

    assignments: List[Tuple[str, SplitName]] = []
    assignments += [(i, "train") for i in split_ids["train"]]
    assignments += [(i, "val") for i in split_ids["val"]]
    assignments += [(i, "test") for i in split_ids["test"]]
    write_assignments_jsonl(out_dir / "split_assignments.jsonl", assignments)

    print("Wrote splits to:", out_dir)
    print("Sizes:", {k: len(v) for k, v in split_ids.items()})
    print("Global severity counts:", dict(total_by_sev))
    print("Per-split severity counts:")
    for s in ["train", "val", "test"]:
        print(f"  {s}: {per_split_counts[s]}")
    print("Per-split severity targets:")
    for s in ["train", "val", "test"]:
        print(f"  {s}: {dict(targets[s])}")
    print(
        "Per-split template counts:",
        dict(Counter(template_split[template_id] for template_id in template_split)),
    )


if __name__ == "__main__":
    main()
