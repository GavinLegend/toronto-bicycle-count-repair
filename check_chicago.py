"""Replay May 2024 decisions on derived Divvy intervals without trip-level data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "05_Code"))
import final_selective_repair as model

EXTERNAL = ROOT / "07_Experiment_Outputs/08_External_Divvy_Counts"


def main():
    study = pd.read_csv(EXTERNAL / "analysis.csv", parse_dates=["slot"])
    bands = pd.read_csv(EXTERNAL / "calibration.csv").set_index(["weekend", "method"])
    dates = pd.date_range("2024-05-01", periods=31)
    expected_slots = [d + pd.Timedelta(minutes=int(m)) for d in dates for m in model.pilot.MINUTES]
    np.testing.assert_array_equal(study.slot.to_numpy(), pd.DatetimeIndex(expected_slots).to_numpy())
    decisions = []
    for day, group in study.groupby(study.slot.dt.normalize(), sort=True):
        limits = [bands.loc[(day.dayofweek >= 5, method), ["lo", "hi"]].to_numpy()
                  for method in model.METHODS]
        decisions.append(model.decide(group.observed.to_numpy(float),
                                      group.historical.to_numpy(float), *limits))
    cells = pd.concat(decisions, ignore_index=True)
    for col in ("adjusted_sign", "historical_sign"):
        np.testing.assert_array_equal(cells[col], study[col])
    np.testing.assert_allclose(cells.adjusted, study.adjusted, rtol=0, atol=1e-8)

    # Join the count of distinct rides only after all decisions are fixed.
    reference = study.reference_rides
    excess = cells.observed - reference
    affected = excess > 0
    np.testing.assert_array_equal([len(study), affected.sum(), excess.sum()], [1488, 19, 33])
    np.testing.assert_array_equal(sorted(excess[affected]), [1]*10 + [2]*5 + [3]*3 + [4])
    edits = [pd.Series(False, index=cells.index), cells.adjusted_sign.ne(0), cells.agree]
    rows = []
    for name, change in zip(model.POLICIES, edits):
        error = (cells.observed.where(~change, cells.adjusted) - reference).abs()
        rows.append(dict(policy=name, assessed_slots=len(cells), overcount_slots=affected.sum(),
                         edited_slots=change.sum(), edited_overcount_slots=(change & affected).sum(),
                         edited_reference_matching_slots=(change & ~affected).sum(),
                         overcount_slots_improved=(error < excess).sum(), sum_absolute_error=error.sum(),
                         mean_daily_sum_absolute_error=error.sum()/len(dates)))
    pd.testing.assert_frame_equal(pd.DataFrame(rows),
        pd.read_csv(ROOT / "reference_results/divvy_policy_results.csv"),
        check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-9)
    print("PASS: Chicago replay matched 1,488 intervals. Neither rule edited the 19 overcounts.")


if __name__ == "__main__":
    main()
