# Detecting and Repairing Errors in Toronto Bicycle Counts

A blank, an incorrect direction and an unusual count need different checks. This project tests whether a repair brings a copy of a record closer to the original city file. It also measures what happens to the other records when a program makes changes automatically.

## Reproduce the results

Use Python 3.14 from the project root. The tested environment used Python 3.14.5 and the versions in [requirements.txt](requirements.txt). The commands below work in a macOS or Linux terminal.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

On Windows, create the environment with `py -3.14 -m venv .venv` and use `.venv\Scripts\python.exe` for the next two commands. Use normal Python settings so the checks stay enabled. Allow several minutes. After setup, this run works offline.

The runner verifies [21 input and reference files](INPUTS.sha256.json). It draws the Toronto cases again, recomputes the estimates and decisions, and checks the resulting tables. It also replays the Chicago decisions from interval summaries. A successful run prints two PASS messages and writes `reproduction_result.json`. A mismatch stops the run. Generated files stay separate from the fixed inputs in the list.

## Find a result

The last part of the run prints the 19 rows of Tables 1 to 5. To print just those rows again, run `.venv/bin/python verify_tables.py` after a complete run. The checker recomputes the rows from the trial data before comparing them at the precision used in the report.

| Report | What the check measures | Example result |
| --- | --- | --- |
| Table 1 | How the Bloor edit affects the drop between two morning hours | The drop is 4 with the test count, 39.71 with the estimate and 36 in the city file. |
| Table 2 | Mean absolute error per hidden count | On 28 summer site-days, the adjusted estimate misses by 3.28 bicycles on average. |
| Table 3 | Fully restored directory rows | With the correct sensor ID, the city directory restores all 59 changed directions. |
| Table 4 | Average daily error and edits at the changed position | For tripled summer counts, daily error is 28.50 for Keep, 11.91 for Adjusted and 16.16 for Both. |
| Table 5 | Alerts and edits on unchanged copies | Of 1,344 summer intervals, 9 trigger the adjusted check. Agreement allows 3 edits and leaves 6 counts in place for review. |
| Chicago case | Extra departures caused by repeated trips | Of 1,488 intervals, 19 contain 33 extra departures in total. Neither editing rule changes any of those 19. |

## How the tests work

**Toronto.** The two streams cover eastbound traffic on Bloor Street West and northbound traffic on Sherbourne Street. One site-day means one direction at one site on one date. It contains 48 intervals from 07:00 to 19:00. [Sampling code](05_Code/rebuild_cases.py) reconstructs the 28 main site-days in summer 2026, the remaining 156 that summer and 182 in summer 2025. The [October test](07_Experiment_Outputs/06_Final_Selective_Repair/October_Followup/README.md) uses all 62 site-days in October 2026.

**Test copies.** A missing-count test hides one value. A numeric test selects one count of at least 2 and multiplies it by 3, 1.5, 2/3 or 1/3 on separate copies. An unchanged copy measures unnecessary edits. The program checks every interval without seeing the target position or its original value. The label tests use a separate city directory and include cases where the sensor ID itself is wrong.

**Three decisions.** Keep leaves the observed count alone. Adjusted replaces any count outside its day-adjusted range. Both replaces it only if the historical check also flags it in the same direction. The two editing rules use the same estimate. Each estimate excludes the candidate from the adjustment. A deferred case keeps its recorded value. The experiment gives no credit for a later human correction.

**Score.** For each day, the test adds the absolute differences from the saved city counts over all 48 intervals. The report averages these sums across site-days. This includes the cost of changing other intervals. Toronto scores measure recovery of the original records. Actual bicycle traffic was not independently observed.

## Code and data

- [Toronto inputs and source records](DATA_SOURCES.md) describe the prepared day tables, city directory, fixed October extract and their sources. Reproduction starts from these extracts.
- [Estimates](05_Code/seasonal_window_15min_pilot.py), [count and label comparisons](05_Code/three_error_types_comparison.py), [repair decisions](05_Code/final_selective_repair.py) and [independent checks](05_Code/verify_final_selective_repair.py) contain the main calculations.
- [Experiment folders](07_Experiment_Outputs/) hold the fixed inputs and receive regenerated files. Under folder 05, look for `missing_trials.csv`, `metadata_trials.csv` and `numeric_trials.csv`. Under folder 06 and its October subfolder, look for `cells.csv.gz`, `policy_day_results.csv` and `policy_summary.csv`.
- [Reference summaries](reference_results/) are checkpoints. The runner recomputes each result before comparing the summaries. The two older pilot trial files are also used for consistency checks.

## Chicago test

Run `.venv/bin/python check_chicago.py` to replay just the Chicago decisions. The replay uses a saved historical profile and local calibration limits. It compares departures with distinct trip counts only after each decision. The citywide series measures rental departures. It does not measure bicycle traffic at a particular counter.

To rebuild the aggregates, historical profiles and evaluation counts from the 18 official monthly archives, review the [Divvy terms and data notes](DATA_SOURCES.md) and run this optional command with internet access.

```sh
.venv/bin/python 07_Experiment_Outputs/08_External_Divvy_Counts/run_divvy_counts.py --project . --data-dir .cache/divvy --download --output results/divvy
```

The script checks the archive hashes before processing, then compares the three results with the stored policy summary. It stops if the provider has changed an archive. For an offline rebuild from matching archives already stored as `YYYYMM.zip` in `.cache/divvy`, omit `--download`. Raw archives and generated results stay out of version control.
