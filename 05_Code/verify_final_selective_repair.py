"""Independent check of exported selective-repair answers and all three policy summaries."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "07_Experiment_Outputs/06_Final_Selective_Repair"
POLICIES = ("keep_observed", "replace_adjusted_flags", "replace_when_both_agree")
METHODS = ("historical", "adjusted")


def close(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-8), (x, y)


def run():
    daily = defaultdict(lambda: defaultdict(float))
    with (OUT / "calibration_bands.csv").open() as source:
        limits = {(r["site"], r["year"], r["weekend"], r["estimator"]): (
            float(r["lower_score"]), float(r["upper_score"]))
            for r in csv.DictReader(source) if r["lower_score"]}
    from datetime import date
    scenarios = defaultdict(list)
    with gzip.open(OUT / "cells.csv.gz", "rt") as source:
        for row in csv.DictReader(source):
            key = row["cohort"], row["site"], row["date"], row["scenario"]
            scenarios[key].append(row)
    continuous_equalities = 0
    for key, rows in scenarios.items():
        assert len(rows) == 48
        ratios = [float(r["observed"]) / float(r["historical"]) if r["historical"] and
                  float(r["historical"]) > 0 else None for r in rows]
        for i, r in enumerate(rows):
            observed, truth = float(r["observed"]), float(r["source_reference"])
            is_target = observed != truth
            assert is_target == (r["target"] == "True")
            other_ratios = [v for j, v in enumerate(ratios) if j != i and v is not None]
            if r["historical"] and len(other_ratios) >= 8:
                close(float(r["historical"])*statistics.median(other_ratios), r["adjusted"])
            else:
                assert not r["adjusted"]
            weekday = str(date.fromisoformat(r["date"]).weekday() >= 5)
            sides = []
            assessed = []
            for method in METHODS:
                pair = limits.get((r["site"], r["date"][:4], weekday, method+"_median"))
                valid = bool(r[method]) and pair is not None
                assessed.append(valid)
                side = 0
                if valid:
                    score = math.log1p(observed) - math.log1p(float(r[method]))
                    side = int(score > pair[1]) - int(score < pair[0])
                    if side != int(r[method+"_sign"]):
                        # Decimal serialization and the scalar libm may differ by a few ULPs exactly at a boundary.
                        assert min(abs(score-q) for q in pair) < 1e-13
                        side = int(r[method+"_sign"])
                        continuous_equalities += 1
                assert side == int(r[method+"_sign"]) and valid == (r[method+"_valid"] == "True")
                sides.append(side)
            agreement = sides[1] != 0 and sides[0] == sides[1]
            assert agreement == (r["agree"] == "True")
            assert (bool(sides[1]) and not agreement) == (r["review"] == "True")
            for policy, edit in zip(POLICIES, (False, bool(sides[1]), agreement)):
                after = float(r["adjusted"]) if edit else observed
                queue = policy == POLICIES[2] and bool(sides[1]) and not agreement
                a = daily[key + (policy,)]
                a["requested"] += 1
                a["adjusted_or_check_assessed"] += assessed[1]
                a["common_assessed"] += all(assessed)
                a["target_present"] += is_target
                a["target_assessed"] += is_target and assessed[1]
                a["auto_target"] += is_target and edit
                a["auto_other"] += not is_target and edit
                a["changed_other"] += not is_target and after != observed
                a["target_review"] += is_target and queue
                a["other_review"] += not is_target and queue
                a["before_error"] += abs(observed-truth)
                a["target_error_after"] += abs(after-truth) if is_target else 0
                a["collateral_error"] += abs(after-truth) if not is_target else 0
                a["total_error_after"] += abs(after-truth)
    with (OUT / "policy_day_results.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len(daily) == 5490
    for r in rows:
        data = daily[r["cohort"], r["site"], r["date"], r["scenario"], r["policy"]]
        for name, val in data.items():
            close(r[name], val)
    with (OUT / "policy_summary.csv").open() as source:
        summaries = list(csv.DictReader(source))
    for s in summaries:
        eligible = [v for (cohort, site, day, scenario, policy), v in daily.items()
                    if (cohort, scenario, policy) == (s["cohort"], s["scenario"], s["policy"])
                    and (s["population"] == "all_requested" or v["common_assessed"] == 48)]
        close(s["days"], len(eligible))
        for col, field in [("mean_before", "before_error"), ("mean_after", "total_error_after"),
                           ("mean_collateral", "collateral_error"), ("mean_target_after", "target_error_after")]:
            close(s[col], statistics.mean(v[field] for v in eligible))
        for col, field in [("auto_target","auto_target"), ("auto_other","auto_other"),
                           ("other_review","other_review"), ("target_review","target_review"),
                           ("assessed_bins","adjusted_or_check_assessed"), ("requested_bins","requested")]:
            close(s[col], sum(v[field] for v in eligible))
    result = {"cell_rows_checked": sum(map(len, scenarios.values())), "day_policy_rows_checked": len(rows),
              "summaries_checked": len(summaries), "scalar_boundary_roundoff_ties": continuous_equalities,
              "source": "Python standard library. Recalculate candidate-excluded adjustments, both signed decisions, review flags, interventions, damage, matched population and whole-day errors from the cell export.",
              "verified_sha256": {}}
    for name in ["cells.csv.gz","policy_day_results.csv","policy_summary.csv","calibration_bands.csv","worked_examples.csv"]:
        with (OUT/name).open("rb") as stream:
            result["verified_sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (OUT/"independent_checks.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
