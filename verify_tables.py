"""Verify Tables 1 to 5 from saved experiment outputs, using Python's standard library.

Run python3 verify_tables.py [PROJECT_ROOT]. The default root is the current
directory. The project root contains 07_Experiment_Outputs. Inputs are read only.
This checks the aggregation of saved predictions and flags, not model fitting.
"""
import argparse
import csv
import gzip
from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path
from statistics import mean

TRIALS = Path("05_Three_Error_Types_Comparison_2026_10_17")
REPAIRS = Path("06_Final_Selective_Repair")
SCENARIOS = ("up_3x", "up_1.5x", "down_2thirds", "down_1third")
GROUPS = ("primary_28", "october_2026")
POLICIES = ("Keep", "Adjusted", "Both")

# Printed values below serve only as checks after recomputing each row.
BLOOR = {
    "Keep 48": (83, 79, 4),
    "Use 12.29": (83, 43.29, 39.71),
    "City record (16)": (83, 47, 36),
}
GAPS = {
    "primary_28": (28, 3.95, 4.05, 3.28),
    "additional_2026": (156, 3.63, 3.64, 3.20),
    "retrospective_2025": (182, 4.03, 4.05, 3.67),
}
LABELS = {
    "location_typo": (0, 59, 59),
    "wrong_valid_location": (0, 0, 59),
    "wrong_valid_direction": (0, 0, 59),
}
# Columns: mean daily error by policy, target edits by each editing rule.
NUMERIC = {
    "primary_28": (
        (28.50, 11.91, 16.16, 18, 11),
        (7.18, 9.53, 7.82, 2, 2),
        (4.68, 7.40, 5.45, 0, 0),
        (9.57, 12.28, 10.34, 0, 0),
    ),
    "october_2026": (
        (25.84, 14.67, 17.66, 42, 22),
        (6.52, 13.46, 9.43, 6, 4),
        (4.24, 11.38, 7.40, 0, 0),
        (8.68, 16.14, 11.92, 1, 1),
    ),
}
# Intervals, adjusted alerts, automatic edits on agreement, held for review.
CONTROLS = {"primary_28": (1344, 9, 3, 6), "october_2026": (2976, 42, 19, 23)}


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as handle:
        yield from csv.DictReader(handle)


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def report(label, values, expected):
    rounded = tuple(round(number, 2) for number in values)
    check(label, rounded, expected)
    print(f"  {label}: " + " | ".join(
        f"{v:.2f}" if isinstance(v, float) else str(v) for v in rounded
    ))


def number(row, key):
    value = float(row[key])
    if not isfinite(value):
        raise ValueError(f"Non-finite {key} in {row['case_id']}")
    return value


def read_cells(path, cohort):
    days = defaultdict(dict)
    for row in rows(path):
        if row["cohort"] != cohort:
            continue
        key = (row["scenario"], row["case_id"])
        minute = int(row["minute"])
        if minute in days[key]:
            raise ValueError(f"Duplicate interval: {cohort}, {key}, {minute}")
        days[key][minute] = row

    expected_slots = set(range(420, 1140, 15))
    cases = {case for scenario, case in days if scenario == "unchanged"}
    check(f"{cohort} control site-days", len(cases), CONTROLS[cohort][0] // 48)
    for scenario in (*SCENARIOS, "unchanged"):
        check(f"{cohort} site-days for {scenario}",
              {case for name, case in days if name == scenario}, cases)
        for case in cases:
            slots = days[scenario, case]
            check(f"{cohort} intervals for {case} {scenario}", set(slots), expected_slots)
            for minute, row in slots.items():
                reference = number(days["unchanged", case][minute], "observed")
                check(f"{case} {minute} reference", number(row, "source_reference"), reference)
    return days


def flags(row):
    # Use signed log-residual flags. Rounded display bounds lose precision.
    adjusted = int(row["adjusted_sign"])
    historical = int(row["historical_sign"])
    if adjusted not in (-1, 0, 1) or historical not in (-1, 0, 1):
        raise ValueError(f"Invalid alert sign for {row['case_id']}")
    return adjusted != 0, adjusted != 0 and adjusted == historical


def check_bloor(days):
    print("Table 1. Bloor morning totals: 08:00, 09:00, drop")
    slots = days["up_3x", "3_20260706"]
    target = slots[585]
    check("Bloor 09:45 observed", number(target, "observed"), 48)
    check("Bloor 09:45 reference", number(target, "source_reference"), 16)
    check("Bloor 09:45 decisions", flags(target), (True, False))
    check("Bloor adjusted estimate", round(number(target, "adjusted"), 2), 12.29)
    for label, field in zip(BLOOR, ("observed", "adjusted", "source_reference")):
        def hour(start):
            return fsum(number(slots[m], field if m == 585 else "source_reference")
                        for m in range(start, start + 60, 15))
        first, second = hour(480), hour(540)
        report(label, (first, second, first - second), BLOOR[label])


def check_gaps(path):
    print("Table 2. Gaps, MAE for historical mean, median, adjusted median")
    estimators = ("historical_mean", "historical_median", "adjusted_median")
    trials = defaultdict(dict)
    for row in rows(path):
        if row["window"] != "prior_7d":
            continue
        key = (row["cohort"], row["estimator"])
        gap = (row["case_id"], row["target_minute"], number(row, "reference"))
        if gap in trials[key]:
            raise ValueError(f"Duplicate gap: {key}, {gap}")
        trials[key][gap] = abs(number(row, "prediction") - gap[2])
    for cohort, expected in GAPS.items():
        samples = [trials[cohort, method] for method in estimators]
        for sample in samples:
            check(f"{cohort} number of gaps", len(sample), expected[0])
            check(f"{cohort} paired gaps", sample.keys(), samples[0].keys())
        report(cohort, (len(samples[0]), *(mean(s.values()) for s in samples)), expected)


def check_labels(path):
    print("Table 3. Fully restored rows: valid label, spelling, city ID")
    methods = ("normalize_and_validate", "fuzzy_domain_lookup", "trusted_id_lookup")
    trials = defaultdict(dict)
    for row in rows(path):
        if row["scenario"] not in LABELS:
            continue
        key = (row["scenario"], row["method"])
        case = row["case_id"]
        if case in trials[key]:
            raise ValueError(f"Duplicate label trial: {key}, {case}")
        check(f"{case} initial errors", int(row["error_fields_before"]), 1)
        trials[key][case] = int(row["error_fields_after"]) == 0
    for scenario, expected in LABELS.items():
        samples = [trials[scenario, method] for method in methods]
        for sample in samples:
            check(f"{scenario} trials per method", len(sample), 59)
            check(f"{scenario} paired trials", sample.keys(), samples[0].keys())
        report(scenario, (sum(s.values()) for s in samples), expected)


def score_day(slots):
    losses = {policy: [] for policy in POLICIES}
    target_decisions = []
    for row in slots.values():
        observed = number(row, "observed")
        reference = number(row, "source_reference")
        alert, agree = flags(row)
        # The saved reference is used only after the action has been chosen.
        outputs = (observed, number(row, "adjusted") if alert else observed,
                   number(row, "adjusted") if agree else observed)
        for policy, output in zip(POLICIES, outputs):
            losses[policy].append(abs(output - reference))
        if observed != reference:
            target_decisions.append((alert, agree))
    check("Changes per test copy", len(target_decisions), 1)
    return tuple(fsum(losses[p]) for p in POLICIES) + target_decisions[0]


def check_numeric(data):
    print("Table 4. Mean daily absolute-error sums: Keep, Adjusted, Both; target edits")
    for cohort, days in data.items():
        for scenario, expected in zip(SCENARIOS, NUMERIC[cohort]):
            scores = [score_day(slots) for (name, _), slots in days.items() if name == scenario]
            columns = list(zip(*scores))
            values = [mean(col) for col in columns[:3]] + [sum(col) for col in columns[3:]]
            report(f"{cohort} {scenario} (n={len(scores)})", values, expected)


def check_controls(data):
    print("Table 5. Unaltered copies: intervals, adjusted alerts, both flag, review")
    for cohort, days in data.items():
        actions = [flags(row) for (name, _), slots in days.items()
                   if name == "unchanged" for row in slots.values()]
        alerts = sum(alert for alert, _ in actions)
        edits = sum(agree for _, agree in actions)
        reviews = sum(alert and not agree for alert, agree in actions)
        report(cohort, (len(actions), alerts, edits, reviews), CONTROLS[cohort])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", nargs="?", type=Path, default=Path.cwd())
    root = parser.parse_args().project_root / "07_Experiment_Outputs"
    data = {
        GROUPS[0]: read_cells(root / REPAIRS / "cells.csv.gz", GROUPS[0]),
        GROUPS[1]: read_cells(root / REPAIRS / "October_Followup/cells.csv.gz", GROUPS[1]),
    }
    check_bloor(data[GROUPS[0]])
    check_gaps(root / TRIALS / "missing_trials.csv")
    check_labels(root / TRIALS / "metadata_trials.csv")
    check_numeric(data)
    check_controls(data)
    print("PASS: All five tables match the report at the displayed precision.")


if __name__ == "__main__":
    main()
