"""Replay the original sampling steps from the prepared Toronto days."""
import hashlib

import numpy as np
import pandas as pd
from seasonal_window_15min_pilot import MINUTES

SEED = 76420261017
EXTENSION_SEED = 7642026101705

def select_cases(tables):
    rng = np.random.default_rng(SEED)
    cases=[]
    # 14 dates per site: 10 weekdays, 4 weekend dates, spread over three months.
    allocation = {7:(3,1), 8:(4,1), 9:(3,2)}
    for site, table in tables.items():
        pool=table.loc['2026-07-01':'2026-09-30']
        dates=[]
        for month,(weekdays,weekends) in allocation.items():
            for weekend,n in [(False,weekdays),(True,weekends)]:
                eligible=pool.index[(pool.index.month==month)&((pool.index.dayofweek>=5)==weekend)]
                dates.extend(rng.choice(eligible.to_numpy(),size=n,replace=False))
        for date in sorted(pd.to_datetime(dates)):
            row=table.loc[date].to_numpy(float)
            missing=int(rng.integers(48))  # legitimate zeros remain eligible for masking
            eligible=np.flatnonzero(row>=2)
            numeric=int(rng.choice(eligible)) if len(eligible) else None
            cases.append(dict(case_id=f'{site}_{date:%Y%m%d}',site=site,date=str(date.date()),
                weekend=bool(date.dayofweek>=5),missing_index=missing,missing_minute=int(MINUTES[missing]),
                missing_reference=float(row[missing]),numeric_index=numeric,
                numeric_minute=int(MINUTES[numeric]) if numeric is not None else None,
                numeric_reference=float(row[numeric]) if numeric is not None else None,
                all_zero_day=bool(row.sum()==0)))
    return pd.DataFrame(cases)


def load_cases(tables):
 primary=select_cases(tables)
 cases=[];used=set()
 for r in primary.to_dict('records'):
  cases.append(dict(cohort='primary_28',case_id=r['case_id'],site=int(r['site']),date=r['date'],
                    missing_index=int(r['missing_index']),numeric_index=int(r['numeric_index'])))
  used.add((int(r['site']),r['date']))
 for year,cohort in [(2026,'additional_2026'),(2025,'retrospective_2025')]:
  for site,t in tables.items():
   for date,row in t.loc[f'{year}-07-01':f'{year}-09-30'].iterrows():
    ds=str(date.date())
    if (site,ds) in used:continue
    seed=int(hashlib.sha256(f'{EXTENSION_SEED}/{cohort}/{site}/{ds}'.encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed);eligible=np.flatnonzero(row.to_numpy()>=2)
    if not len(eligible):continue
    cases.append(dict(cohort=cohort,case_id=f'{site}_{date:%Y%m%d}',site=site,date=ds,
                      missing_index=int(rng.integers(48)),numeric_index=int(rng.choice(eligible))))
 cases=pd.DataFrame(cases);cases['year']=pd.to_datetime(cases.date).dt.year.astype("int64")
 cases['weekend']=pd.to_datetime(cases.date).dt.dayofweek>=5
 assert not cases.duplicated(['site','date']).any()
 return cases
