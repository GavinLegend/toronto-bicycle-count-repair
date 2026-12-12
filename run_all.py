"""Run the Toronto experiments, verify the report tables and replay Chicago decisions."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import os
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "05_Code"))
import three_error_types_comparison as legacy
import final_selective_repair as final
import verify_final_selective_repair as verify
import final_selective_figures as figures
from rebuild_cases import load_cases


def make_inputs(tables, cases):
    """Simulation constructor. Freeze observable copies and evaluator-only answers separately."""
    refs, clean, numeric = [], [], []
    for case in cases.itertuples():
        row = tables[case.site].loc[pd.Timestamp(case.date)].to_numpy(float)
        for i, minute in enumerate(legacy.old.MINUTES):
            key = dict(cohort=case.cohort, case_id=case.case_id, site=case.site,
                       date=case.date, minute=int(minute))
            refs.append(dict(**key, source_reference=row[i], missing_target=(i==case.missing_index),
                             numeric_target=(i==case.numeric_index)))
            clean.append(dict(**key, observed_count=row[i]))
            for scenario, factor in legacy.old.SCENARIOS.items():
                value = float(np.rint(row[i] * factor)) if i==case.numeric_index else row[i]
                numeric.append(dict(**key, scenario=scenario, observed_count=value))
    for name, rows in [("evaluation_reference_cells",refs), ("unchanged_observed_inputs",clean),
                       ("numeric_observed_inputs",numeric)]:
        pd.DataFrame(rows).to_csv(legacy.OUT / (name+".csv"), index=False)


def validate_reference_outputs():
    jobs = [(legacy.OUT,name) for name in ["missing_summary.csv","numeric_summary.csv","metadata_summary.csv"]]
    jobs += [(final.OUT,"policy_summary.csv")]
    result = {}
    for folder, name in jobs:
        expected = pd.read_csv(ROOT / "reference_results" / name)
        actual = pd.read_csv(folder / name)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                      rtol=1e-10, atol=1e-9)
        result[name] = len(actual)
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O to keep the experiment checks enabled.")
    t = time.perf_counter()
    listed = json.loads((ROOT/"INPUTS.sha256.json").read_text())
    for relative, expected in listed.items():
        with (ROOT/relative).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, relative
    tables = final.load_tables()
    bloor = tables[3].loc['2026-07-01':'2026-09-30']
    assert bloor.size == 4416 and bloor.to_numpy().sum() == 55727, "Bloor directional total"
    cases = load_cases(tables)
    pd.testing.assert_frame_equal(cases, pd.read_csv(legacy.OUT / "selected_cases.csv"))
    print("Reproduced all 366 Toronto site-days and test positions.", flush=True)
    make_inputs(tables, cases)
    print("Recomputing missing values, numeric baselines and metadata...", flush=True)
    legacy.run_counts(tables, cases)
    metadata = legacy.run_metadata()
    print("Recomputing selective repair and independent checks...", flush=True)
    final.run()
    audit = verify.run()
    figures.run()
    print("Recomputing the October follow-up...", flush=True)
    october = final.OUT / "October_Followup"
    subprocess.run([sys.executable, str(october / "run_october.py")], check=True)
    october_table = pd.read_csv(october / "policy_summary.csv")
    october_expected = pd.read_csv(ROOT / "reference_results/october_policy_summary.csv")
    pd.testing.assert_frame_equal(october_table, october_expected, check_dtype=False,
                                  check_exact=False, rtol=1e-10, atol=1e-9)
    checked = validate_reference_outputs()
    checked["october_policy_summary.csv"] = len(october_table)
    october_audit = json.loads((october / "verification.json").read_text())
    subprocess.run([sys.executable, str(ROOT/"verify_tables.py"), str(ROOT)], check=True)
    subprocess.run([sys.executable, str(ROOT/"check_chicago.py")], check=True)
    result = dict(chicago_intervals=1488, sampled_summer_days=len(cases), checked_input_files=len(listed), compared_reference_tables=checked,
                  october_days=october_audit["complete_site_days"], october_evaluation_cells=october_audit["checked_cells"],
                  checked_selective_cells=audit["cell_rows_checked"], checked_metadata_trials=metadata["metadata_method_trials"],
                  elapsed_seconds=round(time.perf_counter()-t,2))
    (ROOT/"reproduction_result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
