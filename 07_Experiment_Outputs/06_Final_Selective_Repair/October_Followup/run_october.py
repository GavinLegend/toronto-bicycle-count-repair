"""Run the prespecified October temporal extension. Earlier cohorts and code stay read only."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import shutil
import statistics
import sys
import tempfile
import time
import urllib.request
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT/"05_Code"))
import final_selective_repair as final
import seasonal_window_15min_pilot as pilot

SOURCE_URL = ("https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/ff7e7369-cbba-4545-9e26-e5a5ef6a123c"
              "/resource/941dcb08-fe16-4bd5-8803-8eba5c345c26/download/cycling_permanent_counts_15min_2026_2027.csv")
FULL_DIGEST = "a2bb21d795a349108118a1c93e5ea344b560591786447d980b0aeeec6143d52c"
PROTOCOL_DIGEST = "8001d8e85cac98c5f03ec808dcc41d3d8c8371717f409c18394e230b7cd43e0c"
SEED = 7642026101705
COHORT = "october_2026"
MINUTES = pilot.MINUTES
ARCHIVE = OUT/"october_source_rows.csv"
STAMP = OUT/"source_manifest.json"


def fetch_extract():
    with tempfile.TemporaryDirectory() as scratch:
        raw = Path(scratch)/"raw.csv"
        with urllib.request.urlopen(SOURCE_URL,timeout=45) as r, raw.open("wb") as f:
            shutil.copyfileobj(r,f)
        assert final.sha(raw) == FULL_DIGEST, "The provider has changed its snapshot. Use the pinned local extract."
        with raw.open() as source:
            parts = [x[x.location_dir_id.isin([3,18]) & x.datetime_bin.ge("2026-10-01")
                       & x.datetime_bin.lt("2026-11-01")] for x in
                     pd.read_csv(source, chunksize=200000, usecols=["location_dir_id","datetime_bin","bin_volume"])]
        extract = pd.concat(parts, ignore_index=True).sort_values(["location_dir_id","datetime_bin"])
        extract.to_csv(ARCHIVE,index=False)
        stamp = dict(provider="City of Toronto", dataset="Permanent Bicycle Counters",
                     url=SOURCE_URL, resource_modified="2026-11-17", full_csv_bytes=raw.stat().st_size,
                     full_csv_sha256=FULL_DIGEST, frozen_old_csv_sha256="f67491cc0539fc598f205577d26913497dd6732e1e7d7b3982da2539931ac41d",
                     extract_sha256=final.sha(ARCHIVE), selected_rows=len(extract),
                     transformation="Select IDs 3 and 18, October 2026. Retain original ID, timestamp and count; sort by ID and timestamp.",
                     license="Open Government Licence – Toronto", terms="https://open.toronto.ca/open-data-licence/")
        STAMP.write_text(json.dumps(stamp, indent=2)+"\n")


def fixed_inputs():
    assert final.sha(OUT/"protocol.json") == PROTOCOL_DIGEST
    assert final.sha(final.OUT/"experiment_plan.json") == final.PLAN_HASH
    stamp=json.loads(STAMP.read_text())
    assert stamp["full_csv_sha256"] == FULL_DIGEST
    assert final.sha(ARCHIVE) == stamp["extract_sha256"]
    frozen = json.loads((final.OUT/"independent_checks.json").read_text())["verified_sha256"]
    assert final.sha(final.OUT/"calibration_bands.csv") == frozen["calibration_bands.csv"]
    bands = pd.read_csv(final.OUT/"calibration_bands.csv",float_precision="round_trip").query("year==2026")
    side = {(r.site, bool(r.weekend),r.estimator):(r.lower_score,r.upper_score) for r in bands.itertuples()}
    data=pd.read_csv(ARCHIVE,parse_dates=["datetime_bin"])
    assert not data.duplicated(["location_dir_id","datetime_bin"]).any()
    assert data.bin_volume.ge(0).all() and data.bin_volume.mod(1).eq(0).all()
    data["date"]=data.datetime_bin.dt.normalize()
    data["minute"]=data.datetime_bin.dt.hour*60+data.datetime_bin.dt.minute
    assert data.datetime_bin.dt.second.eq(0).all() and data.minute.mod(15).eq(0).all()
    return data,side


def run():
    start=time.perf_counter()
    data,bands=fixed_inputs()
    tables=final.load_tables()
    inputs=[]; answers=[]; cases=[]
    grouped=data.groupby(["location_dir_id","date"])
    requested=2*31
    assert len(grouped)==requested
    for (site,date), g in grouped:
        row=g.set_index("minute").bin_volume.reindex(np.arange(0,1440,15))
        if len(g)!=96 or row.isna().any(): continue
        reference=row.loc[MINUTES].to_numpy(float)
        day=date.strftime("%Y-%m-%d")
        case_id=f"{site}_{date:%Y%m%d}"
        seed=int(hashlib.sha256(f"{SEED}/{COHORT}/{site}/{day}".encode()).hexdigest()[:16],16)
        rng=np.random.default_rng(seed)
        rng.integers(48)
        numeric=np.flatnonzero(reference>=2)
        target=int(rng.choice(numeric)) if len(numeric) else None
        cases.append(dict(case_id=case_id,site=site,date=day,numeric_target_minute=int(MINUTES[target]) if target is not None else None))
        key=dict(cohort=COHORT,case_id=case_id,site=site,date=day)
        for scenario,factor in {"unchanged":1,**pilot.SCENARIOS}.items():
            if scenario!="unchanged" and target is None: continue
            obs=reference.copy()
            if scenario!="unchanged":
                obs[target]=np.rint(reference[target]*factor)
                assert obs[target] != reference[target]
            inputs.append((key,scenario,obs))
            answers.append(pd.DataFrame(dict(**key,scenario=scenario,minute=MINUTES,source_reference=reference,
                         target=np.arange(48)==(target if scenario!="unchanged" else -1))))
    assert len(inputs)>=len(cases)
    decisions=[]; histories=[]
    for key,scenario,observed in inputs:
        site,day=key["site"],pd.Timestamp(key["date"])
        profile,pool=pilot.profile(tables[site],day,final.WINDOW)
        assert not len(pool) or pool.index.max().year<day.year
        limits=[bands[site,day.dayofweek>=5,m] for m in final.METHODS]
        decision=final.decide(observed,profile,*limits)
        decisions.append(decision.assign(**key,scenario=scenario,history_days=len(pool)))
        histories.append(len(pool))
    answer=pd.concat(answers,ignore_index=True)
    cells=pd.concat(decisions,ignore_index=True).merge(answer,on=final.KEY+["minute"],validate="one_to_one")
    np.testing.assert_array_equal(cells.target, cells.observed.ne(cells.source_reference))
    daily=pd.concat([final.daily(cells,p) for p in final.POLICIES],ignore_index=True)
    summary=final.summaries(daily)
    # Independently reconstruct each branch, using numerical bounds on the original scale and per-day loss.
    keys=final.KEY
    day_index=daily.set_index(keys+["policy"])
    boundary_roundoff=[]
    for key, group in cells.groupby(keys):
        ref=group.source_reference.to_numpy()
        obs=group.observed.to_numpy()
        est=group.adjusted.to_numpy()
        h=np.where(group.observed>group.historical_high,1,np.where(group.observed<group.historical_low,-1,0))
        a=np.where(group.observed>group.adjusted_high,1,np.where(group.observed<group.adjusted_low,-1,0))
        for name, signs in [("historical",h),("adjusted",a)]:
            computed=group[name+"_sign"].to_numpy()
            for ix in np.flatnonzero(signs!=computed):
                slot=group.iloc[ix]
                low,high=slot[name+"_low"],slot[name+"_high"]
                # Inverse-transform rounding can put an integer infinitesimally outside a displayed limit.
                assert min(abs(obs[ix]-low),abs(obs[ix]-high)) < 1e-11
                lo,hi=bands[int(slot.site),pd.Timestamp(slot.date).dayofweek>=5,name+"_median"]
                residual=math.log1p(obs[ix])-math.log1p(float(slot[name]))
                scalar=int(residual>hi)-int(residual<lo)
                assert scalar==computed[ix], (key,name,ix,residual,lo,hi)
                boundary_roundoff.append(dict(site=int(slot.site),date=slot.date,scenario=slot.scenario,
                        minute=int(slot.minute),estimator=name,observed=float(obs[ix]),residual=residual,
                        lower_score=float(lo),upper_score=float(hi),score_decision=scalar))
                signs[ix]=scalar
        auto=a!=0
        agree=auto & (a==h)
        np.testing.assert_array_equal(group.agree,agree)
        for policy, mask in zip(final.POLICIES,[np.zeros(len(obs),dtype=bool),auto,agree]):
            result=day_index.loc[(*key,policy)]
            after=np.where(mask,est,obs)
            final.check_values(result.total_error_after, sum(abs(after-ref)))
            final.check_values(result.collateral_error, sum(abs(after[~group.target]-ref[~group.target])))
            final.check_values(result.auto_target,(mask & group.target.to_numpy()).sum())
        # Spot check the per-candidate exclusion algorithm without relying on the estimator's function.
        hist=group.historical.to_numpy()
        for j in (0,24,47):
            ratios=[x/b for k,(x,b) in enumerate(zip(obs,hist)) if k!=j and np.isfinite(b) and b>0]
            if len(ratios)>=8:
                final.check_values(est[j],hist[j]*statistics.median(ratios))
    for name,frame in [("selected_site_days.csv",pd.DataFrame(cases)),("cells.csv.gz",cells),
                       ("policy_day_results.csv",daily),("policy_summary.csv",summary)]:
        final.save(frame,OUT/name)
    report=dict(site="Toronto IDs 3 and 18",requested_site_days=requested,complete_site_days=len(cases),
                simulated_site_days=sum(c["numeric_target_minute"] is not None for c in cases),
                minimum_history_days=min(histories),maximum_history_days=max(histories),
                checked_cells=len(cells),policy_site_day_rows=len(daily),summary_rows=len(summary),
                inverse_boundary_roundoff_cases=len(boundary_roundoff),
                parent_calibration_sha256=final.sha(final.OUT/"calibration_bands.csv"),
                protocol_sha256=PROTOCOL_DIGEST,source_extract_sha256=final.sha(ARCHIVE),
                elapsed_seconds=round(time.perf_counter()-start,2),
                files={n:final.sha(OUT/n) for n in ["policy_day_results.csv","policy_summary.csv","cells.csv.gz","selected_site_days.csv"]})
    (OUT/"boundary_equality_checks.json").write_text(json.dumps(boundary_roundoff,indent=2)+"\n")
    (OUT/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(summary[summary.population.eq("all_requested")][["scenario","policy","auto_target","auto_other",
                "target_review","other_review","mean_before","mean_after"]].round(2).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true",help="Download full pinned publisher snapshot and make the local October extract.")
    args=parser.parse_args()
    if args.fetch:fetch_extract()
    run()
