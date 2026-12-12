import numpy as np
import pandas as pd

MINUTES = np.arange(420, 1140, 15)
SCENARIOS = {"up_1.5x": 1.5, "up_3x": 3, "down_2thirds": 2/3, "down_1third": 1/3}
POLICIES = ("keep_observed", "replace_adjusted_flags", "replace_when_both_agree")
METHODS = ("historical_median", "adjusted_median")
KEY = ["cohort", "case_id", "site", "date", "scenario"]


def profile(table, date):
    dates = table.index
    eligible = (dates.year < date.year) & (dates.year >= date.year - 8)
    eligible &= (dates.dayofweek >= 5) == (date.dayofweek >= 5)
    # Map dates to a leap year so February 29 keeps its own position.
    days = table.attrs["calendar_days"]
    gap = np.abs(days - date.replace(year=2000).dayofyear)
    history = table.loc[eligible & (np.minimum(gap, 366 - gap) <= 7)]
    median = history.median().to_numpy(float) if len(history) >= 8 else np.full(48, np.nan)
    return median, history


def estimate(observed, base):
    # Exclude each interval from its own adjustment.
    predicted = np.full(48, np.nan)
    usable = np.isfinite(observed) & np.isfinite(base) & (base > 0)
    for j in range(48):
        keep = usable.copy()
        keep[j] = False
        if keep.sum() >= 8 and np.isfinite(base[j]):
            predicted[j] = max(0., base[j] * np.median(observed[keep] / base[keep]))
    return predicted


def bounds(pred, low, high):
    return np.maximum(0., np.expm1(np.log1p(pred)+low)), np.maximum(0., np.expm1(np.log1p(pred)+high))


def calibration(tables):
    bands = {}
    rows = []
    for site, table in tables.items():
        for year in (2025, 2026):
            samples = {(weekend, method): [] for weekend in (False, True) for method in METHODS}
            for date, row in table.loc[f"{year}-04-01":f"{year}-06-30"].iterrows():
                history, _ = profile(table, date)
                obs = row.to_numpy(dtype=float)
                adjusted = estimate(obs, history)
                for method, pred in zip(METHODS, (history, adjusted)):
                    score = np.log1p(obs) - np.log1p(pred)
                    samples[date.dayofweek >= 5, method].extend(score[np.isfinite(score)])
            for (weekend, method), values in samples.items():
                for level in (0.99, 0.95):
                    tail = (1 - level) / 2
                    limits = np.quantile(values, [tail, 1-tail]) if len(values) >= 100 else (np.nan, np.nan)
                    bands[site, year, weekend, method, level] = limits
                    rows.append((site, year, weekend, method, level, len(values), *limits))
    return bands, pd.DataFrame(rows, columns=["site", "year", "weekend", "estimator", "level",
                                              "calibration_scores", "lower_score", "upper_score"])


def flag(observed, estimate, limits):
    lo, hi = limits
    residual = np.log1p(observed) - np.log1p(estimate)
    valid = np.isfinite(residual) & np.isfinite(lo) & np.isfinite(hi)
    sign = np.where(valid & (residual > hi), 1, np.where(valid & (residual < lo), -1, 0))
    lower, upper = bounds(estimate, lo, hi)
    return valid, sign, lower, upper


def decide(observed, history, historical_limits, adjusted_limits):
    """Use observable inputs only. Each candidate's own value is excluded from its estimate."""
    adjusted = estimate(observed, history)
    h_ok, h_sign, h_lo, h_hi = flag(observed, history, historical_limits)
    a_ok, a_sign, a_lo, a_hi = flag(observed, adjusted, adjusted_limits)
    agreement = (a_sign != 0) & (a_sign == h_sign) & h_ok & a_ok
    return pd.DataFrame(dict(minute=MINUTES, observed=observed, historical=history,
                             adjusted=adjusted, historical_low=h_lo, historical_high=h_hi,
                             adjusted_low=a_lo, adjusted_high=a_hi, historical_valid=h_ok,
                             adjusted_valid=a_ok, historical_sign=h_sign, adjusted_sign=a_sign,
                             agree=agreement, review=(a_sign != 0) & ~agreement))


def daily(cells, method):
    if method == "keep_observed":
        edit = np.zeros(len(cells), dtype=bool)
    elif method == "replace_adjusted_flags":
        edit = cells.adjusted_sign.ne(0)
    else:
        edit = cells.agree
    pred = cells.adjusted
    valid = cells.adjusted_valid
    common = cells.historical_valid & cells.adjusted_valid
    differs = edit & pred.ne(cells.observed)
    after = np.where(edit, pred, cells.observed)
    loss = np.abs(after - cells.source_reference)
    before = np.abs(cells.observed - cells.source_reference)
    review = cells.review & (method == "replace_when_both_agree")
    active_alert = cells.adjusted_sign.ne(0)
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
