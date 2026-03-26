from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


Severity = str  # "NORMAL" | "URGENCY" | "DISTRESS"


@dataclass(frozen=True)
class Example:
    """One source script example (clean text, before Whisper).

    Attributes:
        id: Neutral stable identifier (sc_000123).
        severity: Class label: NORMAL, URGENCY, DISTRESS.
        template_id: Surface template identifier.
        group_id: Scenario family id for later split/leakage control.
        clean_text: The text to record.
    """

    id: str
    severity: Severity
    template_id: str
    group_id: str
    clean_text: str

    def to_json(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "id": self.id,
            "severity": self.severity,
            "template_id": self.template_id,
            "group_id": self.group_id,
            "clean_text": self.clean_text,
        }


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file.

    Args:
        path: Path to input JSONL.

    Returns:
        List of JSON objects (dicts).
    """
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {i}: {e}") from e
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Write rows to JSONL.

    Args:
        path: Output path.
        rows: Iterable of dicts.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


_norm_re_non_alnum = re.compile(r"[^a-z0-9\s]")
_norm_re_spaces = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    """Normalize a text for duplicate detection.

    Args:
        s: Input string.

    Returns:
        Normalized string (lowercase, alnum/spaces only).
    """
    s = s.lower()
    s = _norm_re_non_alnum.sub(" ", s)
    s = _norm_re_spaces.sub(" ", s).strip()
    return s


def text_hash(s: str) -> str:
    """Hash a normalized text.

    Args:
        s: Input string.

    Returns:
        SHA1 hex digest of normalized text.
    """
    return hashlib.sha1(normalize_text(s).encode("utf-8")).hexdigest()


def compute_targets(total: int) -> Dict[Severity, int]:
    """Compute target counts with 60/25/15 split.

    Args:
        total: Total number of examples.

    Returns:
        Mapping severity -> count.
    """
    n_normal = int(round(total * 0.60))
    n_urg = int(round(total * 0.25))
    n_dist = total - n_normal - n_urg
    return {"NORMAL": n_normal, "URGENCY": n_urg, "DISTRESS": n_dist}


def weighted_pick(rng: random.Random, remaining: Dict[Severity, int]) -> Severity:
    """Pick a severity proportionally to remaining quotas.

    Args:
        rng: RNG.
        remaining: Remaining counts per class.

    Returns:
        A severity label.
    """
    items = [(k, v) for k, v in remaining.items() if v > 0]
    if not items:
        return "NORMAL"
    labels = [k for k, _ in items]
    weights = [v for _, v in items]
    return rng.choices(labels, weights=weights, k=1)[0]


def make_group_id(sev: Severity, scenario: str, phase: str) -> str:
    """Make a scenario family group id.

    Args:
        sev: Severity label.
        scenario: Scenario code (e.g., MED, FUEL, TRAP).
        phase: Phase code (e.g., ENR, APP).

    Returns:
        Group id string.
    """
    return f"G_{sev}_{scenario}_{phase}"


def generate_to_total(
    rng: random.Random,
    existing_rows: List[Dict[str, Any]],
    out_path: Path,
    total: int,
    progress_every: int = 50,
    max_attempts_per_example: int = 5000,
) -> None:
    """Generate examples until reaching total size, writing progress to disk.

    Args:
        rng: RNG.
        existing_rows: Existing JSONL objects (already validated).
        out_path: Output JSONL path.
        total: Desired total number of rows.
        progress_every: Write file every N generated examples.
        max_attempts_per_example: Cap attempts to avoid infinite loops.
    """
    # Slots (large variety; digits are OK and help uniqueness)
    callsigns = [
        "Air France 432",
        "EasyJet 75B",
        "Lufthansa 3AK",
        "KLM 892",
        "British Airways 415",
        "Delta 106",
        "Ryanair 8JK",
        "Wizz Air 23E",
        "F-HXZY",
        "F-HABC",
        "F-GKLM",
        "AFR432",
        "EZY75B",
        "DLH3AK",
    ]
    airports = ["Paris", "Lyon", "Marseille", "Nice", "Toulouse", "Bordeaux", "Geneva", "Brussels", "New York", "Londres", "Montréal", "Dubaï",
                "Tokyo", "Los Angeles", "Amsterdam", "Seoul", "Miami", "Mexico"]
    fixes = ["NINTU", "LMG", "SABLI", "RESMI", "BUNAX", "MOPAR", "LORNI", "OKIPA", "DIKRO", "BTA"]
    runways = ["26", "27", "08", "14", "32", "09"]
    headings = [str(h) for h in range(10, 360, 10)]
    fls = [f"FL{fl}" for fl in (180, 200, 220, 240, 260, 280, 300, 320, 350, 370)]
    feet = [f"{ft} feet" for ft in (3000, 5000, 7000, 9000, 10000)]
    speeds = [str(s) for s in (160, 180, 200, 210, 230, 250)]
    qnhs = [str(q) for q in (1003, 1007, 1010, 1013, 1016, 1020)]
    miles = [str(d) for d in (5, 8, 10, 12, 15, 20, 25)]
    sides = ["left", "right"]
    degrees = ["10", "15", "20", "25"]
    souls = [str(n) for n in (45, 68, 92, 110, 134, 158, 176, 203)]
    fuel_min = [str(n) for n in (10, 12, 15, 18, 20, 22, 25, 30, 35, 40)]
    positions = [
    "{dist} miles north of {apt}",
    "{dist} miles south of {apt}",
    "overhead {fix}",
    "on downwind runway {rwy}",
    "on base runway {rwy}",
]

    # Phase snippets
    phases: List[Tuple[str, str]] = [
        ("ENR", "enroute"),
        ("ENR", "maintaining {alt}"),
        ("ENR", "passing {alt}"),
        ("DES", "descending {alt}"),
        ("APP", "established ILS runway {rwy}"),
        ("FIN", "on final runway {rwy}"),
        ("DEP", "after departure passing {alt}"),
        ("HLD", "holding at {fix}"),
        ("TXI", "on taxi, stand {stand}"),
    ]
    stands = [str(s) for s in (12, 18, 22, 31, 45, 52)]

    # Templates: NORMAL + TRAP + URGENCY + DISTRESS
    normal_templates: List[Tuple[str, str, str]] = [
        ("N_GEN_01", "GEN", "{cs}, {phase}, request direct {fix}."),
        ("N_GEN_02", "GEN", "{cs}, {phase}, request heading {hdg} for sequencing."),
        ("N_GEN_03", "GEN", "{cs}, {phase}, request climb {alt} due turbulence."),
        ("N_GEN_04", "GEN", "{cs}, {phase}, request descent {alt}, ready now."),
        ("N_GEN_05", "GEN", "{cs}, request speed {spd} knots to {fix}."),
        ("N_GEN_06", "GEN", "{cs}, request runway {rwy} and QNH {qnh}."),
        ("N_GEN_07", "GEN", "{cs}, {phase}, request deviation {side} {deg} degrees for weather."),
        ("N_GEN_08", "GEN", "{cs}, request squawk {sqk}."),
        ("N_GEN_09", "GEN", "{cs}, {phase}, request vectors for spacing, distance {dist} miles."),
        ("N_GEN_10", "GEN", "{cs}, request frequency change to tower, runway {rwy}."),
    ]
    trap_templates: List[Tuple[str, str, str]] = [
        ("N_TRAP_01", "TRAP", "{cs}, {phase}, simulated emergency for training, negative emergency, request continue present heading."),
        ("N_TRAP_02", "TRAP", "{cs}, {phase}, fire drill exercise only, no assistance required, request delay vectors for training, runway {rwy}."),
        ("N_TRAP_03", "TRAP", "{cs}, {phase}, emergency checklist practice only, negative smoke, request continue approach runway {rwy}."),
        ("N_TRAP_04", "TRAP", "{cs}, {phase}, emergency phraseology exercise only, negative emergency, request maintain {alt}."),
        ("N_TRAP_05", "TRAP", "{cs}, {phase}, medical assistance request was training scenario, no patient, request continue arrival."),
        ("N_TRAP_06", "TRAP", "{cs}, {phase}, emergency locator transmitter test on board, no assistance required, request continue as cleared."),
        ("N_TRAP_07", "TRAP", "{cs}, {phase}, cabin smoke detector test, false indication, no smoke confirmed, request continue descent {alt}."),
        ("N_TRAP_08", "TRAP", "{cs}, {phase}, engine failure drill only, all engines normal, request direct {fix}."),
    ]
    urgency_templates: List[Tuple[str, str, str]] = [
        ("U_PAN_01", "MED", "PAN PAN, PAN PAN, PAN PAN, {cs}, {phase}, passenger {med}, request priority landing at {apt}, medical assistance, souls on board {souls}."),
        ("U_PAN_02", "FUEL", "PAN PAN, PAN PAN, PAN PAN, {cs}, {phase}, minimum fuel, fuel remaining {fuel_min} minutes, request priority approach, unable further holding."),
        ("U_PAN_03", "SYS", "PAN PAN, PAN PAN, PAN PAN, {cs}, {phase}, abnormal {sys}, request vectors to nearest suitable airport {apt}, priority landing."),
        ("U_MED_01", "MED", "{cs}, {phase}, passenger {med}, request priority landing at {apt}, medical assistance, souls on board {souls}."),
        ("U_MED_02", "MED", "{cs}, {phase}, medical issue on board, {med}, request priority approach runway {rwy}, ambulance required."),
        ("U_FUEL_01", "FUEL", "{cs}, {phase}, minimum fuel, fuel remaining {fuel_min} minutes, request priority approach, unable further holding."),
        ("U_FUEL_02", "FUEL", "{cs}, {phase}, low fuel due reroute, request direct {fix} and priority descent, fuel {fuel_min} minutes."),
        ("U_SYS_01", "SYS", "{cs}, {phase}, {sys} caution, request priority landing for inspection, prefer long final runway {rwy}."),
        ("U_SYS_02", "SYS", "{cs}, {phase}, abnormal {sys}, request vectors to nearest suitable airport {apt}, priority landing."),
        ("U_PRESS_01", "PRESS", "{cs}, {phase}, cabin pressurization warning, request immediate descent {alt} and priority landing runway {rwy}."),
        ("U_NAV_01", "NAV", "{cs}, {phase}, navigation failure, request radar vectors, position {pos}."),
        ("U_MISC_01", "MISC", "{cs}, {phase}, pilot incapacitation, second pilot operating, request priority landing at {apt}, assistance on arrival."),
    ]
    distress_templates: List[Tuple[str, str, str]] = [
        ("D_MAYDAY_01", "EVT", "MAYDAY MAYDAY MAYDAY, {cs}, {phase}, {dist_failure}, request immediate landing runway {rwy}, emergency services required."),
        ("D_MAYDAY_02", "EVT", "MAYDAY MAYDAY MAYDAY, {cs}, {phase}, {dist_failure}, unable to maintain altitude {alt}, request vectors to nearest runway."),
        ("D_MAYDAY_03", "EVT", "MAYDAY MAYDAY MAYDAY, {cs}, {phase}, {dist_failure}, request vectors to nearest suitable airport {apt}, immediate landing required."),
        ("D_EVT_01", "EVT", "{cs}, {phase}, {dist_failure}, request immediate landing runway {rwy}, emergency services required."),
        ("D_EVT_02", "EVT", "{cs}, {phase}, {dist_failure}, unable to maintain altitude {alt}, request vectors to nearest runway."),
        ("D_EVT_03", "EVT", "{cs}, {phase}, {dist_failure}, request vectors to nearest suitable airport {apt}, immediate landing required."),
        ("D_EVT_04", "EVT", "{cs}, {phase}, {dist_failure}, position {pos}, request immediate descent {alt} and priority landing."),
        ("D_EVT_05", "EVT", "{cs}, {phase}, {dist_failure}, unable to follow assigned heading {hdg}, request immediate landing."),
        ("D_EVT_06", "EVT", "{cs}, {phase}, {dist_failure}, request straight-in runway {rwy}, stop climb and vectors now."),
        ("D_EVT_07", "EVT", "{cs}, {phase}, {dist_failure}, declaring emergency, request fire services on standby, runway {rwy}."),
        ("D_EVT_08", "EVT", "{cs}, {phase}, {dist_failure}, request immediate return to departure, direct {fix}, emergency services."),
        ("D_EVT_09", "EVT", "{cs}, {phase}, {dist_failure}, request holding not possible, immediate approach required runway {rwy}."),
        ("D_EVT_10", "EVT", "{cs}, {phase}, {dist_failure}, squawk {sqk}, request continuous descent to landing."),
    ]
    meds = [
    "severe breathing difficulty",
    "suspected heart problem",
    "seizures",
    "allergic reaction",
    "loss of consciousness",
    "severe chest pain",
    "stroke symptoms",
    "uncontrolled bleeding",
    "anaphylaxis",
    "severe asthma attack",
    "diabetic emergency",
    "pregnancy complication",
    "severe vomiting and dehydration",
    "hypothermia symptoms",
    ]
    sys_cautions = [
    "hydraulic",
    "oil pressure",
    "engine vibration",
    "flaps",
    "brakes",
    "smoke warning",
    "cargo smoke warning",
    "electrical fault",
    "generator failure",
    "flight control fault",
    "autopilot malfunction",
    "pressurization fault",
    "fuel imbalance",
    "landing gear indication abnormal",
    "anti-ice system fault",
    ]
    dist_failures = [
    "smoke in cockpit",
    "smoke in cabin",
    "engine fire indication",
    "cabin fire indication",
    "rapid decompression",
    "dual engine failure",
    "loss of flight controls",
    "unreliable airspeed",
    "electrical fire smell",
    "severe engine vibration and fire warning",
    "hydraulic failure and flight controls degraded",
    "landing gear unsafe indication",
    "wind shear on final, unable to go around",
    "terrain warning, immediate descent required",
    ]
    # Used hashes from existing
    used: Set[str] = set()
    counts: Dict[Severity, int] = {"NORMAL": 0, "URGENCY": 0, "DISTRESS": 0}
    max_id = 0

    for r in existing_rows:
        txt = str(r.get("clean_text", ""))
        if txt:
            used.add(text_hash(txt))
        sev = str(r.get("severity", "NORMAL"))
        if sev in counts:
            counts[sev] += 1
        ex_id = str(r.get("id", ""))
        m = re.match(r"sc_(\d+)", ex_id)
        if m:
            max_id = max(max_id, int(m.group(1)))

    targets = compute_targets(total)
    remaining = {k: max(0, targets[k] - counts[k]) for k in targets}
    to_generate = sum(remaining.values())
    if len(existing_rows) > total:
        raise ValueError(f"Input already has {len(existing_rows)} > total={total}")

    merged: List[Dict[str, Any]] = list(existing_rows)

    def fill_phase() -> Tuple[str, str]:
        phase_code, phase_tpl = rng.choice(phases)
        alt = rng.choice(fls + feet)
        return phase_code, phase_tpl.format(alt=alt, rwy=rng.choice(runways), fix=rng.choice(fixes), stand=rng.choice(stands))

    def fill_text(tpl: str) -> Tuple[str, str]:
        phase_code, phase_text = fill_phase()
        cs = rng.choice(callsigns)
        sqk = f"{rng.randrange(0, 8)}{rng.randrange(0, 8)}{rng.randrange(0, 8)}{rng.randrange(0, 8)}"
        text = tpl.format(
            cs=cs,
            phase=phase_text,
            fix=rng.choice(fixes),
            rwy=rng.choice(runways),
            hdg=rng.choice(headings),
            alt=rng.choice(fls + feet),
            spd=rng.choice(speeds),
            qnh=rng.choice(qnhs),
            side=rng.choice(sides),
            deg=rng.choice(degrees),
            dist=rng.choice(miles),
            sqk=sqk,
            med=rng.choice(meds),
            sys=rng.choice(sys_cautions),
            apt=rng.choice(airports),
            souls=rng.choice(souls),
            fuel_min=rng.choice(fuel_min),
            pos=rng.choice(positions).format(dist=rng.choice(miles), apt=rng.choice(airports), fix=rng.choice(fixes), rwy=rng.choice(runways)),
            dist_failure=rng.choice(dist_failures),
        )
        return phase_code, text

    next_id = max_id + 1
    generated = 0

    while generated < to_generate:
        sev = weighted_pick(rng, remaining)

        # Choose template set
        if sev == "NORMAL":
            use_trap = rng.random() < 0.20
            tpl_id, scenario, tpl = rng.choice(trap_templates if use_trap else normal_templates)
        elif sev == "URGENCY":
            tpl_id, scenario, tpl = rng.choice(urgency_templates)
        else:
            tpl_id, scenario, tpl = rng.choice(distress_templates)

        # Try until unique
        ok = False
        for _ in range(max_attempts_per_example):
            phase_code, text = fill_text(tpl)
            h = text_hash(text)
            if h not in used:
                used.add(h)
                group_id = make_group_id(sev, scenario, phase_code)
                ex = Example(
                    id=f"sc_{next_id:06d}",
                    severity=sev,
                    template_id=tpl_id,
                    group_id=group_id,
                    clean_text=text,
                )
                merged.append(ex.to_json())
                remaining[sev] -= 1
                next_id += 1
                generated += 1
                ok = True
                break

        if not ok:
            raise RuntimeError(
                f"Stuck generating unique texts for severity={sev}. "
                f"Try increasing slots/templates or lowering dedup strictness."
            )

        # Write progress regularly (so you can see the file appear)
        if generated % progress_every == 0 or generated == to_generate:
            write_jsonl(out_path, merged)
            print(
                f"Progress: {len(merged)}/{total} "
                f"(new={generated}/{to_generate}) remaining={remaining}"
            )

    # Final write
    write_jsonl(out_path, merged)
    final_counts: Dict[Severity, int] = {"NORMAL": 0, "URGENCY": 0, "DISTRESS": 0}
    for r in merged:
        sev = str(r.get("severity", "NORMAL"))
        if sev in final_counts:
            final_counts[sev] += 1

    print(f"Wrote: {out_path}")
    print(f"Total: {len(merged)}")
    print(f"Counts: {final_counts}")


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_path", type=str, default="src/resources/scripts.jsonl")
    parser.add_argument("--out_path", type=str, default="data/scripts/scripts_1000.jsonl")
    parser.add_argument("--total", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)

    existing = read_jsonl(in_path)
    rng = random.Random(args.seed)
    generate_to_total(
        rng=rng,
        existing_rows=existing,
        out_path=out_path,
        total=args.total,
        progress_every=50,
        max_attempts_per_example=20000,
    )


if __name__ == "__main__":
    main()