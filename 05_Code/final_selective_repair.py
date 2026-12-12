"""Reproduce the frozen selective bicycle-count repair experiment.

Run with the bicycle project's .venv/bin/python. Original artifacts are read only.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import platform
import tempfile
import time

import numpy as np
import pandas as pd

import seasonal_window_15min_pilot as pilot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "07_Experiment_Outputs/06_Final_Selective_Repair"
LEGACY = ROOT / "07_Experiment_Outputs/05_Three_Error_Types_Comparison_2026_10_17"
PLAN_HASH = "8a79f6c37772d3709d9d5fb79d8f3506aed0dcce7e500e1d622ae349dfc5d431"
POLICIES = ("keep_observed", "replace_adjusted_flags", "replace_when_both_agree")
METHODS = ("historical_median", "adjusted_median")
KEY = ["cohort", "case_id", "site", "date", "scenario"]
CELL = ["cohort", "case_id", "site", "date", "minute"]
LEVEL = .99
WINDOW = "prior_7d"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(frame, path):
    options = {"compression": {"method": "gzip", "mtime": 0}} if path.suffix == ".gz" else {}
    frame.to_csv(path, index=False, **options)


def load_tables():
    return {s: pd.read_csv(pilot.SOURCE / f"prepared_site_{s}_15min.csv",
                           index_col="date", parse_dates=True).rename(columns=int).loc[:, pilot.MINUTES]
            for s in (3, 18)}


def calibration(tables):
    bands = {}
    rows = []
    for site, table in tables.items():
        for year in (2025, 2026):
            samples = {(weekend, method): [] for weekend in (False, True) for method in METHODS}
            for date, row in table.loc[f"{year}-04-01":f"{year}-06-30"].iterrows():
                history, _ = pilot.profile(table, date, WINDOW)
                obs = row.to_numpy(dtype=float)
                adjusted, _ = pilot.estimate(obs, history)
                for method, pred in zip(METHODS, (history, adjusted)):
                    score = np.log1p(obs) - np.log1p(pred)
                    samples[date.dayofweek >= 5, method].extend(score[np.isfinite(score)])
            for (weekend, method), values in samples.items():
                limits = np.quantile(values, [(1-LEVEL)/2, 1-(1-LEVEL)/2]) if len(values) >= 100 else (np.nan, np.nan)
                bands[site, year, weekend, method] = limits
                rows.append((site, year, weekend, method, len(values), *limits))
    return bands, pd.DataFrame(rows, columns=["site", "year", "weekend", "estimator",
                                              "calibration_scores", "lower_score", "upper_score"])


def flag(observed, estimate, limits):
    lo, hi = limits
    residual = np.log1p(observed) - np.log1p(estimate)
    valid = np.isfinite(residual) & np.isfinite(lo) & np.isfinite(hi)
    sign = np.where(valid & (residual > hi), 1, np.where(valid & (residual < lo), -1, 0))
    lower, upper = pilot.bounds(estimate, lo, hi)
    return valid, sign, lower, upper


def decide(observed, history, historical_limits, adjusted_limits):
    """Use observable inputs only. Each candidate's own value is excluded from its estimate."""
    adjusted, _ = pilot.estimate(observed, history)
    h_ok, h_sign, h_lo, h_hi = flag(observed, history, historical_limits)
    a_ok, a_sign, a_lo, a_hi = flag(observed, adjusted, adjusted_limits)
    agreement = (a_sign != 0) & (a_sign == h_sign) & h_ok & a_ok
    return pd.DataFrame(dict(minute=pilot.MINUTES, observed=observed, historical=history,
                             adjusted=adjusted, historical_low=h_lo, historical_high=h_hi,
                             adjusted_low=a_lo, adjusted_high=a_hi, historical_valid=h_ok,
                             adjusted_valid=a_ok, historical_sign=h_sign, adjusted_sign=a_sign,
                             agree=agreement, review=(a_sign != 0) & ~agreement))


def decisions(tables, bands):
    numeric = pd.read_csv(LEGACY / "numeric_observed_inputs.csv")
    controls = pd.read_csv(LEGACY / "unchanged_observed_inputs.csv").assign(scenario="unchanged")
    batches = pd.concat([numeric, controls], ignore_index=True)
    profiles = {}
    chunks = []
    for key, group in batches.groupby(KEY, sort=False):
        cohort, case, site, day, scenario = key
        date = pd.Timestamp(day)
        if (site, day) not in profiles:
            median, hist = pilot.profile(tables[site], date, WINDOW)
            profiles[site, day] = median, len(hist)
        median, n = profiles[site, day]
        group = group.sort_values("minute")
        np.testing.assert_array_equal(group.minute.to_numpy(), pilot.MINUTES)
        obs = group.observed_count.to_numpy(float)
        group_key = site, date.year, date.dayofweek >= 5
        found = decide(obs, median, bands[*group_key, METHODS[0]], bands[*group_key, METHODS[1]])
        chunks.append(found.assign(cohort=cohort, case_id=case, site=site, date=day,
                                   scenario=scenario, history_days=n))
    return pd.concat(chunks, ignore_index=True)


def evaluated(decided):
    truth = pd.read_csv(LEGACY / "evaluation_reference_cells.csv")[CELL + ["source_reference", "numeric_target"]]
    cells = decided.merge(truth, on=CELL, validate="many_to_one")
    assert len(cells) == len(decided)
    cells["target"] = cells.numeric_target & cells.scenario.ne("unchanged")
    np.testing.assert_array_equal(cells.target, cells.observed.ne(cells.source_reference))
    return cells.drop(columns="numeric_target")


def daily(cells, method):
    if method == "keep_observed":
        edit = np.zeros(len(cells), dtype=bool)
    elif method == "replace_adjusted_flags":
        edit = cells.adjusted_sign.ne(0)
    elif method == "historical_median_check":
        edit = cells.historical_sign.ne(0)
    else:
        edit = cells.agree
    history_only = method == "historical_median_check"
    pred = cells.historical if history_only else cells.adjusted
    valid = cells.historical_valid if history_only else cells.adjusted_valid
    common = cells.historical_valid & cells.adjusted_valid
    differs = edit & pred.ne(cells.observed)
    after = np.where(edit, pred, cells.observed)
    loss = np.abs(after - cells.source_reference)
    before = np.abs(cells.observed - cells.source_reference)
    review = cells.review & (method == "replace_when_both_agree")
    active_alert = cells.historical_sign.ne(0) if history_only else cells.adjusted_sign.ne(0)
    if method == "keep_observed":
        active_alert = np.zeros(len(cells), dtype=bool)
    data = cells[KEY].assign(
        requested=1, adjusted_or_check_assessed=valid, common_assessed=common, target_present=cells.target,
        target_assessed=cells.target & valid, detector_target_alerts=cells.target & active_alert,
        detector_other_alerts=~cells.target & active_alert, auto_target=cells.target & edit,
        auto_other=~cells.target & edit, changed_other=~cells.target & differs,
        target_review=cells.target & review, other_review=~cells.target & review,
        before_error=before, target_error_after=np.where(cells.target, loss, 0.0),
        collateral_error=np.where(cells.target, 0.0, loss), total_error_after=loss,
        signed_net_count_error=after - cells.source_reference)
    totals = data.groupby(KEY, as_index=False).sum()
    totals["policy"] = method
    totals["net_benefit"] = totals.before_error - totals.total_error_after
    return totals


def summaries(trials):
    frames = []
    for sample, rows in [("all_requested", trials), ("common_48", trials[trials.common_assessed.eq(48)])]:
        result = rows.groupby(["cohort", "scenario", "policy"]).agg(
            days=("case_id", "size"), requested_bins=("requested", "sum"),
            assessed_bins=("adjusted_or_check_assessed", "sum"), common_assessed_bins=("common_assessed", "sum"),
            targets=("target_present", "sum"), assessed_targets=("target_assessed", "sum"),
            target_alerts=("detector_target_alerts", "sum"), other_alerts=("detector_other_alerts", "sum"),
            auto_target=("auto_target", "sum"), auto_other=("auto_other", "sum"),
            unchanged_bins_actually_changed=("changed_other", "sum"), target_review=("target_review", "sum"),
            other_review=("other_review", "sum"), mean_before=("before_error", "mean"),
            mean_after=("total_error_after", "mean"), mean_target_after=("target_error_after", "mean"),
            mean_collateral=("collateral_error", "mean"), mean_net_benefit=("net_benefit", "mean"),
            days_improved=("net_benefit", lambda a: int((a > 1e-9).sum())),
            days_worsened=("net_benefit", lambda a: int((a < -1e-9).sum()))).reset_index()
        result["population"] = sample
        result["assessment_coverage"] = result.assessed_bins / result.requested_bins
        result["auto_target_fraction_all"] = result.auto_target.div(result.targets.replace(0, np.nan))
        result["auto_precision"] = result.auto_target.div((result.auto_target + result.auto_other).replace(0, np.nan))
        result["other_auto_fraction_assessed"] = result.auto_other.div(
            (result.assessed_bins - result.assessed_targets).replace(0, np.nan))
        frames.append(result)
    return pd.concat(frames, ignore_index=True)


def check_values(left, right):
    np.testing.assert_allclose(np.asarray(left, dtype=float), np.asarray(right, dtype=float),
                               atol=1e-9, rtol=1e-12, equal_nan=True)


def legacy_checks(cells, cases, band_table):
    old = pd.read_csv(LEGACY / "numeric_trials.csv")
    old = old[old.window.eq(WINDOW) & old.level.eq(LEVEL)]
    control = pd.read_csv(LEGACY / "unchanged_controls.csv")
    control = control[control.window.eq(WINDOW) & control.level.eq(LEVEL)]
    original_bands = pd.read_csv(LEGACY / "calibration_bands.csv")
    original_bands = original_bands[original_bands.window.eq(WINDOW) & original_bands.level.eq(LEVEL)]
    group = ["site", "year", "weekend", "estimator"]
    keys = ["calibration_scores", "lower_score", "upper_score"]
    compare = band_table.merge(original_bands, on=group, suffixes=("", "_old"), validate="one_to_one")
    assert len(compare) == len(band_table) == 16
    check_values(compare[keys], compare[[k+"_old" for k in keys]])
    counts = {}
    for method, policy, prefix in [(METHODS[0], "historical_median_check", "historical"),
                                   (METHODS[1], POLICIES[1], "adjusted")]:
        current = cases if policy == POLICIES[1] else daily(cells, policy)
        current = current[current.policy.eq(policy)]
        numeric = current[current.scenario.ne("unchanged")].merge(old[old.estimator.eq(method)],
                    on=KEY, suffixes=("", "_old"), validate="one_to_one")
        assert len(numeric) == len(old[old.estimator.eq(method)]) == 1464
        for col, oldcol in [("auto_target", "detected"), ("auto_other", "false_positives"),
                            ("target_assessed", "target_assessed_old"), ("before_error","before_error_old"),
                            ("total_error_after","total_error_after_old"), ("collateral_error","collateral_error_old"),
                            ("target_error_after","target_error_after_old")]:
            check_values(numeric[col], numeric[oldcol])
        target = cells[cells.target].merge(old[old.estimator.eq(method)], on=KEY, suffixes=("", "_old"),
                                            validate="one_to_one")
        for col, oldcol in [(prefix, "prediction"), (prefix+"_low", "lower"), (prefix+"_high", "upper"),
                            ("observed", "observed_old"), ("source_reference", "reference"), ("minute", "target_minute")]:
            check_values(target[col], target[oldcol])
        clean = current[current.scenario.eq("unchanged")].merge(control[control.estimator.eq(method)],
                   on=KEY[:-1], suffixes=("", "_old"), validate="one_to_one")
        assert len(clean) == len(control[control.estimator.eq(method)]) == 366
        check_values(clean.auto_other, clean["flags"])
        check_values(clean.adjusted_or_check_assessed, clean.assessed)
        examples = pd.read_csv(LEGACY / "numeric_example_cells.csv")
        examples = examples[examples.estimator.eq(method) & examples.level.eq(LEVEL)]
        matched = cells.merge(examples[KEY+["minute","flagged","prediction","lower","upper"]],
                              on=KEY+["minute"], validate="one_to_one")
        assert len(matched) == 96
        for col, oldcol in [(prefix, "prediction"), (prefix+"_low", "lower"), (prefix+"_high", "upper")]:
            check_values(matched[col], matched[oldcol])
        check_values(matched[prefix+"_sign"].ne(0), matched.flagged)
        counts[method] = dict(numeric_cases=len(numeric), unchanged_days=len(clean), example_cells=len(matched))
    return counts


def demonstration(cells):
    targets = cells[cells.cohort.eq("primary_28") & cells.target]
    picks = [targets[targets.site.eq(s) & targets.scenario.eq(scenario)].sort_values("date").head(1)
             for s, scenario in [(3, "up_3x"), (18, "down_1third")]]
    controls = cells[cells.cohort.eq("primary_28") & cells.scenario.eq("unchanged") & cells.review]
    picks.append(controls.sort_values(["date", "site", "minute"]).head(1))
    return pd.concat(picks, ignore_index=True)


def run():
    started = time.perf_counter()
    assert sha(OUT / "experiment_plan.json") == PLAN_HASH
    tables = load_tables()
    protected = json.loads((LEGACY / "protected_inputs_before.json").read_text())
    files = [pilot.SOURCE/f"prepared_site_{s}_15min.csv" for s in tables]
    assert all(sha(p) == protected[str(p.relative_to(ROOT))] for p in files)
    # Beginning-of-series check for any earlier July-to-September cohort usable under the fixed policy.
    summer_2023 = [(s, d, len(pilot.profile(t, d, WINDOW)[1])) for s, t in tables.items()
                   for d in t.loc["2023-07-01":"2023-09-30"].index]
    assert max(n for _, _, n in summer_2023) == 0
    bands, band_table = calibration(tables)
    cells = evaluated(decisions(tables, bands))
    assert len(cells) == 366 * 5 * 48 and not cells.duplicated(KEY+["minute"]).any()
    cases = pd.concat([daily(cells, policy) for policy in POLICIES], ignore_index=True)
    assert cases.requested.eq(48).all()
    check_values(cases.total_error_after, cases.collateral_error + cases.target_error_after)
    checks = legacy_checks(cells, cases, band_table)
    summary = summaries(cases)
    assert len(summary) == 90
    files += [LEGACY / name for name in ["numeric_observed_inputs.csv", "unchanged_observed_inputs.csv",
               "evaluation_reference_cells.csv", "calibration_bands.csv", "numeric_trials.csv",
               "unchanged_controls.csv", "numeric_example_cells.csv", "protected_inputs_before.json"]]
    files += [Path(pilot.__file__).resolve(), Path(__file__).resolve(), OUT/"experiment_plan.json"]
    metadata = dict(verified_at_utc=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter()-started, 2),
                    python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                    input_and_code_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
                    checked_against_legacy=checks, inspected_2023_site_days=len(summer_2023),
                    max_matching_history_days_summer_2023=0, cells=len(cells), policy_day_rows=len(cases),
                    calibration_groups=len(band_table), plan_sha256=PLAN_HASH)
    with tempfile.TemporaryDirectory(dir=OUT) as scratch:
        staged = Path(scratch)
        for name, frame in [("cells.csv.gz", cells), ("policy_day_results.csv", cases), ("policy_summary.csv", summary),
                            ("calibration_bands.csv", band_table), ("worked_examples.csv", demonstration(cells))]:
            save(frame, staged / name)
        (staged / "verification.json").write_text(json.dumps(metadata, indent=2)+"\n")
        for p in staged.iterdir():
            os.replace(p, OUT / p.name)
    return summary


if __name__ == "__main__":
    frame = run()
    print(frame[frame.population.eq("all_requested") & frame.cohort.eq("primary_28")][
        ["scenario", "policy", "auto_target", "auto_other", "other_review", "mean_before", "mean_after"]].to_string(index=False))
