# October 2026 temporal follow-up

The November 17 municipal release added October to both existing sensor streams. The original three study cohorts ended in September and retain their published results. A separate protocol fixed the October test before any October model outcomes were computed. It reused the same two estimates, April to June limits, replacement values and decision rules.

All 62 requested site-days were complete, and every one of their 2,976 daytime intervals was assessable. The number of matching earlier-year days ranged from 12 to 33. One copied observation per day was subjected to each of the four fixed changes in separate trials.

| Injected change | Keep observed | Replace every adjusted alert | Replace only on agreement | Target auto-repairs, every alert / agreement |
|---|---:|---:|---:|---:|
| Triple | 25.84 | 14.67 | 17.66 | 42 / 22 |
| Multiply by 1.5 | 6.52 | 13.46 | 9.43 | 6 / 4 |
| Multiply by two-thirds | 4.24 | 11.38 | 7.40 | 0 / 0 |
| Multiply by one-third | 8.68 | 16.14 | 11.92 | 1 / 1 |
| Separate unmodified control copies | 0 | 7.24 | 3.16 | No injected target |

The values are mean daily sums of interval-level absolute deviations from the source counts, measured in bicycles. In the triple-count scenario, the agreement policy sent 20 of 42 detected target errors to review. It reduced changes on unmodified control copies from 42 of 2,976 cells (1.41%) to 19 (0.64%). The 23 remaining control alerts went to review. Keeping a value for review receives no credit for later correction.

This test reproduces the 2026 tradeoff on a later, previously unavailable month. October has different seasonal conditions and uses the same city, sites, injected changes and recorded-value reference. A rare but genuine change in traffic can still trigger an alert. The observed results apply to this later month at these two sites. The separate Chicago test uses a different type of count. Neither test establishes the physical accuracy of a sensor.

## Reproduction

Run the [main script](../../../run_all.py) first. It prepares the calibration table, verifies its checksum and runs the October test. To repeat only the October step, run the following command from the project root.

```sh
.venv/bin/python 07_Experiment_Outputs/06_Final_Selective_Repair/October_Followup/run_october.py
```

The [source manifest](source_manifest.json) identifies the source snapshot. The [protocol](protocol.json) records the sample and decisions. The test checks 14,880 rows across four changes and an untouched copy, then compares 930 daily scores. The outputs in this folder include `verification.json`, `boundary_equality_checks.json` and `policy_summary.csv`. The [saved results](../../../reference_results/october_policy_summary.csv) are available before running the code.

See [data attribution](../../../DATA_SOURCES.md) for the Toronto licence.
