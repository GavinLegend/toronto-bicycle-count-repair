# Contains information licensed under the Open Government Licence – Toronto.
# https://open.toronto.ca/dataset/permanent-bicycle-counters/
# https://open.toronto.ca/open-data-licence/
import hashlib

import numpy as np
import pandas as pd

from . import counts


def sample(tables):
    rng = np.random.default_rng(76420261017)
    selected = set()
    allocation = {7: (3, 1), 8: (4, 1), 9: (3, 2)}
    for site, table in tables.items():
        pool = table.loc["2026-07":"2026-09"].index
        dates = []
        for month, sizes in allocation.items():
            for weekend, size in zip((False, True), sizes):
                eligible = pool[(pool.month == month) & ((pool.dayofweek >= 5) == weekend)]
                dates.extend(rng.choice(eligible.to_numpy(), size=size, replace=False))
        for date in sorted(pd.to_datetime(dates)):
            row = table.loc[date].to_numpy()
            selected.add((site, date))
            yield "primary_28", site, date, rng.integers(48), rng.choice(np.flatnonzero(row >= 2))

    periods = [("additional_2026", "2026-07", "2026-09"),
               ("retrospective_2025", "2025-07", "2025-09"),
               ("october_2026", "2026-10", "2026-10")]
    for cohort, start, end in periods:
        for site, table in tables.items():
            for date, row in table.loc[start:end].iterrows():
                if (site, date) in selected:
                    continue
                eligible = np.flatnonzero(row.to_numpy() >= 2)
                if not len(eligible):
                    continue
                key = f"7642026101705/{cohort}/{site}/{date:%Y-%m-%d}"
                seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
                rng = np.random.default_rng(seed)
                # Keep the draw order for October even though only counts are tested.
                yield cohort, site, date, rng.integers(48), rng.choice(eligible)


def missing(reference, j, median, history):
    observed = reference.copy()
    observed[j] = np.nan
    mean = history.iloc[:, j].mean() if len(history) >= 8 else np.nan
    estimates = {"historical_mean": mean, "historical_median": median[j],
                 "adjusted_median": counts.estimate(observed, median)[j]}
    for method, value in estimates.items():
        yield dict(estimator=method, target_minute=counts.MINUTES[j], prediction=value,
                   reference=reference[j], absolute_error=abs(value - reference[j]))


def run(data, out):
    # Date and minutes since midnight, one row per complete day.
    tables = {}
    for site, name in [(3, "bloor"), (18, "sherbourne")]:
        table = pd.read_csv(data / f"{name}.csv", index_col="date", parse_dates=True)
        table.columns = table.columns.astype(int)
        assert table.index.is_unique and table.index.is_monotonic_increasing
        assert np.array_equal(table.columns, counts.MINUTES) and table.notna().all().all()
        table.attrs["calendar_days"] = pd.to_datetime("2000-" + table.index.strftime("%m-%d")).dayofyear
        tables[site] = table

    bands, calibration = counts.calibration(tables)
    calibration.to_csv(out / "calibration.csv", index=False)
    gaps, trials, sensitivity = [], [], []
    for cohort, site, date, gap, target in sample(tables):
        key = dict(cohort=cohort, site=site, date=str(date.date()), case_id=f"{site}_{date:%Y%m%d}")
        reference = tables[site].loc[date].to_numpy(float)
        median, history = counts.profile(tables[site], date)
        if cohort != "october_2026":
            gaps.extend(dict(**key, **row) for row in missing(reference, gap, median, history))
        group = (site, date.year, date.dayofweek >= 5)
        limits = [bands[*group, method, 0.99] for method in counts.METHODS]
        for scenario, scale in {**counts.SCENARIOS, "unchanged": 1}.items():
            observed = reference.copy()
            observed[target] = np.rint(observed[target] * scale)
            result = counts.decide(observed, median, *limits)
            result = result.assign(**key, scenario=scenario, history_days=len(history))
            # The original counts are used for scoring after both decisions.
            result["source_reference"] = reference
            result["target"] = observed != reference
            assert result.target.sum() == (scenario != "unchanged")
            trials.append(result)
            if cohort == "primary_28" and scenario in ("up_3x", "unchanged"):
                limits95 = [bands[*group, method, 0.95] for method in counts.METHODS]
                test = counts.decide(observed, median, *limits95)
                sensitivity.append(test.assign(**key, scenario=scenario, source_reference=reference,
                                               target=observed != reference))

    gaps = pd.DataFrame(gaps)
    gaps.to_csv(out / "missing_trials.csv", index=False)
    cells = pd.concat(trials, ignore_index=True)
    assert not cells.duplicated(counts.KEY + ["minute"]).any()
    cells.to_csv(out / "cells.csv.gz", index=False)
    days = pd.concat([counts.daily(cells, policy) for policy in counts.POLICIES], ignore_index=True)
    np.testing.assert_allclose(days.total_error_after, days.target_error_after + days.collateral_error)
    days.to_csv(out / "days.csv", index=False)
    summary = counts.summaries(days)
    summary.to_csv(out / "counts.csv", index=False)
    check = counts.daily(pd.concat(sensitivity, ignore_index=True), counts.POLICIES[1])
    counts.summaries(check).to_csv(out / "sensitivity.csv", index=False)
    return gaps, cells, summary
