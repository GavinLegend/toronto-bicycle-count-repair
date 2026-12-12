# Python 3.14
# python -m pip install -r requirements.txt
# python run.py
from pathlib import Path

import pandas as pd

from src import chicago, counts, labels, toronto


def tables(gaps, cells, summary, metadata):
    bloor = cells[(cells.case_id == "3_20260706") & (cells.scenario == "up_3x")]
    morning = bloor.set_index("minute").loc[480:585]
    totals = {}
    for name, values in [("Keep", morning.observed),
                         ("Adjusted", morning.observed.where(~morning.target, morning.adjusted)),
                         ("City", morning.source_reference)]:
        first, second = values.loc[480:525].sum(), values.loc[540:585].sum()
        totals[name] = [first, second, first - second]
    yield pd.DataFrame.from_dict(totals, orient="index", columns=["08:00", "09:00", "Drop"])

    missing = gaps.groupby(["cohort", "estimator"]).absolute_error.mean().unstack()
    missing["Gaps"] = gaps.groupby("cohort").case_id.nunique()
    order = ["primary_28", "additional_2026", "retrospective_2025"]
    yield missing.loc[order, ["Gaps", "historical_mean", "historical_median", "adjusted_median"]]

    problems = ["location_typo", "wrong_valid_location", "wrong_valid_direction"]
    methods = metadata.pivot(index="scenario", columns="method", values="recovered_rows")
    yield methods.loc[problems, labels.METHODS]

    results = summary[summary.population == "all_requested"]
    samples = ["primary_28", "october_2026"]
    changes = ["up_3x", "up_1.5x", "down_2thirds", "down_1third"]
    index = pd.MultiIndex.from_product([samples, changes], names=["cohort", "scenario"])
    errors = results.pivot(index=["cohort", "scenario"], columns="policy", values="mean_after")
    edits = results.pivot(index=["cohort", "scenario"], columns="policy", values="auto_target")
    numeric = errors.loc[index, list(counts.POLICIES)].copy()
    numeric.columns = ["Keep", "Adjusted", "Both"]
    numeric["Days"] = results.groupby(["cohort", "scenario"]).days.first()
    numeric["Adjusted edits"] = edits["replace_adjusted_flags"]
    numeric["Both edits"] = edits["replace_when_both_agree"]
    yield numeric

    controls = results[(results.scenario == "unchanged") &
                       (results.policy == "replace_when_both_agree")].set_index("cohort")
    yield controls.loc[samples, ["requested_bins", "other_alerts", "auto_other", "other_review"]]


def main():
    root = Path(__file__).resolve().parent
    data, out = root / "data", root / "results"
    out.mkdir(exist_ok=True)
    gaps, cells, summary = toronto.run(data, out)
    metadata = labels.run(data, out)
    for i, table in enumerate(tables(gaps, cells, summary, metadata), start=1):
        print(f"\nTable {i}")
        print(table.round(2).to_string())
        table.to_csv(out / f"table{i}.csv")
    print("\nChicago")
    print(chicago.run(data, out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
