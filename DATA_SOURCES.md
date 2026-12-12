# Data sources and reuse

## City of Toronto

Contains information licensed under the Open Government Licence – Toronto.

The [Permanent Bicycle Counters dataset](https://open.toronto.ca/dataset/permanent-bicycle-counters/) supplies the city directory and the recorded counts. The [City licence](https://www.toronto.ca/city-government/data-research-maps/open-data/open-data-licence/) applies to this information. The City does not endorse the tests or findings.

- The [original source list](01_Data/Original_Copies/toronto_sources.json) gives the public resource links, file sizes and SHA-256 hashes for the directory and four municipal count files. The [location dictionary](01_Data/Original_Copies/cycling_permanent_counts_locations.csv) contains 59 direction IDs.
- The [two prepared series](07_Experiment_Outputs/01_Seasonal_Benchmark_2026_10_15/) arrange complete 15-minute days by local date for IDs 3 and 18. The main calculation selects the 48 intervals starting at 07:00 through 18:45. These tables include the historical days used by the checks. The main run starts here and does not need the full city archive.
- The [October source manifest](07_Experiment_Outputs/06_Final_Selective_Repair/October_Followup/source_manifest.json) identifies the November 17, 2026 update at the same municipal URL. Its bytes differ from those in the earlier release. The local extract preserves 5,952 rows for both sensors, including 2,976 daytime observations. The [protocol](07_Experiment_Outputs/06_Final_Selective_Repair/October_Followup/protocol.json) records how these observations were used.

Changes to counts and labels were made on test copies. They do not identify confirmed faults in the city records. The April through June calibration period is separate from the July through September comparisons and the October follow-up.

## Divvy, Chicago

[Divvy System Data](https://divvybikes.com/system-data) provides [monthly trip archives](https://divvy-tripdata.s3.amazonaws.com/index.html) under the [Divvy Data License Agreement](https://divvybikes.com/data-license-agreement). The [source list](07_Experiment_Outputs/08_External_Divvy_Counts/sources.csv) records 18 official links and SHA-256 hashes. The months cover March through July in 2021, 2022 and 2023, plus April through June 2024.

The files in this noncommercial study contain calculated interval statistics and model outputs. The original trip files and trip identifiers are excluded. The optional script in [the run instructions](README.md#chicago-test) obtains the archives directly from the provider.

The [analysis file](07_Experiment_Outputs/08_External_Divvy_Counts/analysis.csv) contains 1,488 daytime intervals in May 2024. Each row records the time, departure count, historical median, day-adjusted estimate, two alert directions and count of distinct rides. The local limits come from [April through June 2023](07_Experiment_Outputs/08_External_Divvy_Counts/calibration.csv). Repeated IDs across the May and June archives give a reference for duplicate rows. They do not establish the total number of trips that actually occurred.

## File integrity

[INPUTS.sha256.json](INPUTS.sha256.json) covers the included inputs and reference summaries. The runner checks these files before calculating any scores. Keep CSV and JSON files byte-for-byte unchanged. Opening and saving a CSV in a spreadsheet program can change its dates or line endings.
