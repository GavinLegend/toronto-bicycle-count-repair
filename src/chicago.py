# Divvy trip data, https://divvybikes.com/system-data
# May 2024 departures by quarter hour, with limits from April to June 2023.
import numpy as np
import pandas as pd

from . import counts


def run(data, out):
    study = pd.read_csv(data / "chicago.csv", parse_dates=["slot"])
    limits = pd.read_csv(data / "chicago_limits.csv").set_index(["weekend", "method"])
    decisions = []
    for day, group in study.groupby(study.slot.dt.normalize(), sort=True):
        expected = day + pd.to_timedelta(counts.MINUTES, unit="m")
        np.testing.assert_array_equal(group.slot.to_numpy(), expected.to_numpy())
        bands = [limits.loc[(day.dayofweek >= 5, m), ["lo", "hi"]].to_numpy()
                 for m in counts.METHODS]
        decisions.append(counts.decide(group.observed.to_numpy(float),
                                       group.historical.to_numpy(float), *bands))
    cells = pd.concat(decisions, ignore_index=True)
    cells["slot"] = study.slot
    cells["reference_rides"] = study.reference_rides
    cells.to_csv(out / "chicago_intervals.csv", index=False)

    # Distinct trip IDs provide the reference only after the decisions.
    reference = study.reference_rides
    excess = cells.observed - reference
    affected = excess > 0
    edits = [pd.Series(False, index=cells.index), cells.adjusted_sign.ne(0), cells.agree]
    rows = []
    for name, change in zip(counts.POLICIES, edits):
        error = (cells.observed.where(~change, cells.adjusted) - reference).abs()
        rows.append(dict(policy=name, assessed_slots=len(cells), overcount_slots=affected.sum(),
                         edited_slots=change.sum(), edited_overcount_slots=(change & affected).sum(),
                         edited_reference_matching_slots=(change & ~affected).sum(),
                         overcount_slots_improved=(error < excess).sum(), sum_absolute_error=error.sum(),
                         mean_daily_sum_absolute_error=error.sum()/study.slot.dt.normalize().nunique()))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "chicago.csv", index=False)
    return summary
