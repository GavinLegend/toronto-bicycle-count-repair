"""Rebuild the Chicago case from official archives. See the root README for commands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
import pandas as pd

MONTHS = ([f"{year}{month:02d}" for year in (2021, 2022, 2023) for month in range(3, 8)]
          + ["202404", "202405", "202406"])
BASE = "https://divvy-tripdata.s3.amazonaws.com/"
BICYCLES = {"docked_bike", "classic_bike", "electric_bike"}
TEST_MONTH = "2024-05"
CAL_YEAR = 2023
POLICIES = ("keep_observed", "replace_adjusted_flags", "replace_when_both_agree")


def project_root():
    for base in (Path.cwd(), *Path(__file__).resolve().parents):
        for candidate in (base, base / "Bicycle_Counter_Project"):
            if (candidate / "05_Code/final_selective_repair.py").is_file():
                return candidate.resolve()
    raise ValueError("Pass --project with the bicycle project directory.")


def load_archives(data_dir, download):
    data_dir.mkdir(parents=True, exist_ok=True)
    def open_month(month):
        path = data_dir / (month + ".zip")
        url = BASE + month + "-divvy-tripdata.zip"
        if not path.is_file():
            if not download:
                raise FileNotFoundError(str(path) + ". Use --download to retrieve the official archive.")
            scratch = path.with_suffix(".partial")
            with urlopen(url, timeout=150) as source, scratch.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            with ZipFile(scratch) as z:
                assert z.testzip() is None
            scratch.replace(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return month, url, digest
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(open_month, MONTHS))


def aggregate(data_dir):
    counts, test_events = [], []
    for month in MONTHS:
        with ZipFile(data_dir / (month + ".zip")) as z:
            members = [n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n]
            assert len(members) == 1
            with z.open(members[0]) as stream:
                columns = ["ride_id", "started_at", "rideable_type"]
                if month.startswith("2024"):
                    columns += ["ended_at", "start_station_id", "end_station_id"]
                for df in pd.read_csv(stream, usecols=columns, dtype=str, keep_default_na=False, chunksize=150000):
                    df = df[df.rideable_type.isin(BICYCLES)].copy()
                    assert df.ride_id.str.len().gt(0).all()
                    df["slot"] = pd.to_datetime(df.started_at, format="mixed", errors="raise").dt.floor("15min")
                    counts.append(df.groupby("slot").size())
                    if month.startswith("2024"):
                        test_events.append(df[df.started_at.str.startswith(TEST_MONTH)].assign(archive=month))
    raw = pd.concat(counts).groupby(level=0).sum().sort_index()
    return raw, pd.concat(test_events, ignore_index=True)


def score_reference(events):
    # The identifier, matching start bin and additional trip fields are used only after model decisions.
    dup = events[events.duplicated("ride_id", keep=False)]
    groups = dup.groupby("ride_id")
    for col in ("rideable_type", "slot", "start_station_id", "end_station_id"):
        if not groups[col].nunique(dropna=False).eq(1).all():
            raise ValueError("Conflicting same-ID records in " + col + "; inspect before scoring.")
    # One release has subsecond timestamps. Require both endpoints to agree to within one second.
    for col in ("started_at", "ended_at"):
        tt = pd.to_datetime(dup[col], format="mixed").groupby(dup.ride_id)
        assert (tt.max()-tt.min()).dt.total_seconds().le(1).all()
    reference = events.drop_duplicates("ride_id").groupby("slot").size()
    duplicates = events.groupby("slot").size().sub(reference, fill_value=0).astype(int)
    return reference, duplicates, len(groups)


def original_style_calibration(model, pilot, table):
    # Same sample construction and quantiles as model.calibration; 2023 is the preceding April to June.
    by = {(w,m):[] for w in (False, True) for m in model.METHODS}
    for day,row in table.loc[f"{CAL_YEAR}-04-01":f"{CAL_YEAR}-06-30"].iterrows():
        hist,_ = pilot.profile(table,day,model.WINDOW)
        obs = row.to_numpy(float)
        adjusted,_ = pilot.estimate(obs,hist)
        for method, pred in zip(model.METHODS, (hist, adjusted)):
            scores = np.log1p(obs) - np.log1p(pred)
            by[day.dayofweek >= 5, method].extend(scores[np.isfinite(scores)])
    limits = {}
    rows = []
    for (weekend, method), vals in by.items():
        assert len(vals)>=100
        limits[weekend, method]=np.quantile(vals,[(1-model.LEVEL)/2,1-(1-model.LEVEL)/2])
        rows.append(dict(weekend=weekend,method=method,n=len(vals),lo=limits[weekend, method][0],hi=limits[weekend, method][1]))
    return limits,pd.DataFrame(rows)


def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable all verification checks.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--project",type=Path)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[2]/"results"/"divvy")
    parser.add_argument("--download",action="store_true")
    args=parser.parse_args()
    bike=args.project or project_root()
    sys.path.insert(0,str(bike/"05_Code"))
    import final_selective_repair as model
    import seasonal_window_15min_pilot as pilot
    assert model.METHODS==("historical_median","adjusted_median") and model.POLICIES==POLICIES and model.LEVEL==.99 and model.WINDOW=="prior_7d"
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    manifest=load_archives(args.data_dir,args.download)
    saved_manifest = Path(__file__).resolve().parent / "sources.csv"
    if saved_manifest.exists():
        expected = pd.read_csv(saved_manifest, dtype=str)
        actual = pd.DataFrame(manifest, columns=["archive", "official_url", "sha256"])
        if not actual.equals(expected):
            raise ValueError("A public archive differs from the recorded study version. Check before scoring.")
    raw,events=aggregate(args.data_dir)
    table=raw.rename("observed").to_frame()
    table["date"]=table.index.normalize()
    table["minute"]=table.index.hour*60+table.index.minute
    table=table[table.minute.isin(pilot.MINUTES)].pivot(index="date",columns="minute",values="observed").reindex(columns=pilot.MINUTES).dropna()
    assert len(table.loc["2023-04-01":"2023-06-30"])==91 and len(table.loc[TEST_MONTH])==31
    limits,calibration=original_style_calibration(model,pilot,table)
    chunks=[]
    for day,row in table.loc[TEST_MONTH].iterrows():
        hist,hist_days=pilot.profile(table,day,model.WINDOW)
        weekend=day.dayofweek>=5
        decision=model.decide(row.to_numpy(float),hist,limits[weekend,model.METHODS[0]],limits[weekend,model.METHODS[1]])
        decision["history_days"]=len(hist_days)
        decision["slot"]=day+pd.to_timedelta(decision.minute,unit="m")
        chunks.append(decision)
    cells=pd.concat(chunks,ignore_index=True)
    assert len(cells)==31*48 and cells.slot.is_unique and cells.adjusted_valid.all() and cells.historical_valid.all()
    ref,duplicates,n_dup=score_reference(events)
    cells["reference_rides"]=cells.slot.map(ref)
    cells["overcount"]=cells.observed-cells.reference_rides
    assert cells.reference_rides.notna().all() and cells.overcount.ge(0).all()
    assert np.array_equal(cells.overcount.to_numpy(),cells.slot.map(duplicates).to_numpy())
    bad=cells.overcount.gt(0)
    summary=[]
    for name,edit in zip(POLICIES,(pd.Series(False,index=cells.index),cells.adjusted_sign.ne(0),cells.agree)):
        output=cells.observed.where(~edit,cells.adjusted)
        err=output.sub(cells.reference_rides).abs()
        cells[name]=output
        summary.append(dict(policy=name,assessed_slots=len(cells),overcount_slots=int(bad.sum()),
                            edited_slots=int(edit.sum()),edited_overcount_slots=int((edit&bad).sum()),
                            edited_reference_matching_slots=int((edit&~bad).sum()),
                            overcount_slots_improved=int((err<cells.overcount).sum()),
                            sum_absolute_error=float(err.sum()),mean_daily_sum_absolute_error=float(err.sum()/31)))
    pd.testing.assert_frame_equal(pd.DataFrame(summary),
        pd.read_csv(bike/"reference_results/divvy_policy_results.csv"),
        check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-9)
    pd.DataFrame(summary).to_csv(out/"policy_results.csv",index=False)
    cells.to_csv(out/"quarter_hours.csv",index=False,float_format="%.9f")
    calibration.to_csv(out/"calibration.csv",index=False)
    pd.DataFrame(manifest,columns=["archive","official_url","sha256"]).to_csv(out/"sources.csv",index=False)
    audit=dict(data="Divvy bicycle departures, Chicago network",calibration="2023-04-01 to 2023-06-30",test="2024-05-01 to 2024-05-31",days=31,
               test_events_all_hours=len(events),unique_ride_ids_all_hours=events.ride_id.nunique(),
               repeated_ids_all_hours=n_dup,excess_rows_all_hours=int(duplicates.sum()),
               affected_full_day_slots=int(duplicates.gt(0).sum()),raw_daytime=int(cells.observed.sum()),reference_daytime=int(cells.reference_rides.sum()),
               daytime_extra_rows=int(cells.overcount.sum()),daytime_affected_slots=int(bad.sum()),earliest_example={},
               hash_core={n:model.sha(bike/"05_Code"/n) for n in ("seasonal_window_15min_pilot.py","final_selective_repair.py")})
    matching=cells[bad].sort_values("slot")
    if len(matching):
        eg=matching.iloc[0];audit["earliest_example"]=dict(slot=str(eg.slot),observed=int(eg.observed),reference=int(eg.reference_rides),
                                 adjusted_flag=int(eg.adjusted_sign),historical_flag=int(eg.historical_sign),adjusted=float(eg.adjusted))
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit));print(pd.DataFrame(summary).to_string(index=False))

if __name__=="__main__":
    main()
