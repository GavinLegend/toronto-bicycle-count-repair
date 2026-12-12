# Detecting and Repairing Errors in Toronto Bicycle Counts

Run from the project folder with Python 3.14.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

[Results](07_Experiment_Outputs/) · [Data sources](DATA_SOURCES.md)

The run summary is saved in `reproduction_result.json`.

<a name="chicago-test"></a>
<details>
<summary>Rebuild Chicago counts from the Divvy archives (optional)</summary>

```sh
.venv/bin/python 07_Experiment_Outputs/08_External_Divvy_Counts/run_divvy_counts.py --project . --data-dir .cache/divvy --download --output results/divvy
```

</details>
