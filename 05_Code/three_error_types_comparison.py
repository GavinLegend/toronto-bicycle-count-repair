"""The frozen three-error comparison. Method functions are identical to the October implementation."""
import difflib
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import seasonal_window_15min_pilot as old
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '07_Experiment_Outputs/05_Three_Error_Types_Comparison_2026_10_17'
SOURCE = old.SOURCE
WINDOWS = ['recent_56d','prior_28d','prior_7d']
ESTIMATORS = ['historical_mean','historical_median','adjusted_median']
LEVELS = [.99,.95]
FIELDS = ['location_dir_id','location_name','direction']
SEED = 7642026101705
ABBREVIATIONS = {'st':'street','rd':'road','ave':'avenue','blvd':'boulevard','pkwy':'parkway','trl':'trail','dr':'drive','cres':'crescent'}


def estimate(observed,base,estimator):
 if estimator!='adjusted_median':return base.copy()
 return old.estimate(observed,base)[0]


def run_counts(tables,cases):
 profiles={};history=[];cal=[];bands={}
 def get_profile(site,date,window,estimator):
  key=(site,str(date.date()),window)
  if key not in profiles:
   med,hist=old.profile(tables[site],date,window)
   mean=hist.mean().to_numpy(float) if len(hist)>=8 else np.full(48,np.nan)
   profiles[key]=(med,mean,len(hist),hist.index.min() if len(hist) else None,hist.index.max() if len(hist) else None)
  med,mean,n,first,last=profiles[key]
  return (mean if estimator=='historical_mean' else med),n,first,last
 for site,t in tables.items():
  for year in [2025,2026]:
   for window in WINDOWS:
    for estimator in ESTIMATORS:
     byday={False:[],True:[]}
     for date,row in t.loc[f'{year}-04-01':f'{year}-06-30'].iterrows():
      base,n,_,_=get_profile(site,date,window,estimator)
      pred=estimate(row.to_numpy(float),base,estimator)
      score=np.log1p(row.to_numpy(float))-np.log1p(pred)
      byday[date.dayofweek>=5].extend(score[np.isfinite(score)])
     for weekend,scores in byday.items():
      for level in LEVELS:
       lo,hi=np.quantile(scores,[(1-level)/2,1-(1-level)/2]) if len(scores)>=100 else (np.nan,np.nan)
       bands[(site,year,window,estimator,weekend,level)]=(lo,hi)
       cal.append(dict(site=site,year=year,window=window,estimator=estimator,weekend=weekend,level=level,
                       calibration_scores=len(scores),lower_score=lo,upper_score=hi))
 pd.DataFrame(cal).to_csv(OUT/'calibration_bands.csv',index=False)
 missing=[];numeric=[];controls=[];examples=[];reproduced=[]
 prev_m=pd.read_csv(old.OUT/'missing_trials.csv')
 prev_n=pd.read_csv(old.OUT/'numeric_trials.csv')
 selected_examples=set(cases[cases.cohort=='primary_28'].groupby('site').first().case_id)
 for c in cases.itertuples():
  date=pd.Timestamp(c.date);reference=tables[c.site].loc[date].to_numpy(float)
  ident=dict(cohort=c.cohort,case_id=c.case_id,site=c.site,date=c.date,year=c.year,weekend=c.weekend)
  for window in WINDOWS:
   for estimator in ESTIMATORS:
    base,n,first,last=get_profile(c.site,date,window,estimator)
    assert first is None or last<date
    history.append(dict(**ident,window=window,estimator=estimator,history_days=n,
                        first_history=str(first.date()) if first is not None else '',last_history=str(last.date()) if last is not None else ''))
    j=c.missing_index;obs=reference.copy();obs[j]=np.nan
    pred=estimate(obs,base,estimator);clean=estimate(reference,base,estimator)
    np.testing.assert_allclose(pred[j],clean[j],equal_nan=True,atol=1e-10)
    missing.append(dict(**ident,window=window,estimator=estimator,target_minute=int(old.MINUTES[j]),reference=reference[j],
                        prediction=pred[j],estimated=bool(np.isfinite(pred[j])),absolute_error=abs(pred[j]-reference[j])))
    if c.cohort=='primary_28' and estimator=='adjusted_median':
     saved=prev_m[(prev_m.case_id==c.case_id)&(prev_m.method==window)].iloc[0]
     np.testing.assert_allclose(pred[j],saved.prediction,atol=1e-9)
     reproduced.append(('missing',c.case_id,window))
    for level in LEVELS:
     lo,hi=bands[(c.site,c.year,window,estimator,c.weekend,level)]
     score=np.log1p(reference)-np.log1p(clean);valid=np.isfinite(score)&np.isfinite(lo)&np.isfinite(hi)
     flags=valid&((score<lo)|(score>hi))
     controls.append(dict(**ident,window=window,estimator=estimator,level=level,assessed=int(valid.sum()),
                          requested=48,flags=int(flags.sum())))
    j=c.numeric_index;other=np.arange(48)!=j
    for scenario,factor in old.SCENARIOS.items():
     obs=reference.copy();obs[j]=np.rint(reference[j]*factor)
     assert obs[j]!=reference[j]
     pred=estimate(obs,base,estimator)
     np.testing.assert_allclose(pred[j],clean[j],equal_nan=True,atol=1e-10)
     for level in LEVELS:
      lo,hi=bands[(c.site,c.year,window,estimator,c.weekend,level)]
      score=np.log1p(obs)-np.log1p(pred);valid=np.isfinite(score)&np.isfinite(lo)&np.isfinite(hi)
      flags=valid&((score<lo)|(score>hi));repaired=obs.copy();repaired[flags]=pred[flags]
      before=float(np.abs(obs-reference).sum());after=float(np.abs(repaired-reference).sum())
      target=float(abs(repaired[j]-reference[j]));collateral=float(np.abs(repaired[other]-reference[other]).sum())
      assert np.isclose(after,target+collateral)
      low,high=old.bounds(pred,lo,hi)
      result=dict(**ident,window=window,estimator=estimator,scenario=scenario,level=level,target_minute=int(old.MINUTES[j]),
                  reference=reference[j],observed=obs[j],prediction=pred[j],lower=low[j],upper=high[j],
                  target_assessed=bool(valid[j]),detected=bool(flags[j]),false_positives=int(flags[other].sum()),
                  unchanged_assessed=int(valid[other].sum()),before_error=before,target_error_after=target,
                  collateral_error=collateral,total_error_after=after,improved=bool(after<before-1e-9),worsened=bool(after>before+1e-9))
      numeric.append(result)
      if c.cohort=='primary_28' and estimator=='adjusted_median' and level==.99:
       saved=prev_n[(prev_n.case_id==c.case_id)&(prev_n.method==window)&(prev_n.scenario==scenario)].iloc[0]
       np.testing.assert_allclose([pred[j],int(flags[j]),after],[saved.prediction,saved.detected,saved.total_error_after],atol=1e-9)
       reproduced.append(('numeric',c.case_id,window,scenario))
      wanted='up_3x' if c.site==3 else 'down_1third'
      if c.case_id in selected_examples and window=='prior_7d' and scenario==wanted:
       for k in range(48):examples.append(dict(**ident,estimator=estimator,scenario=scenario,level=level,minute=int(old.MINUTES[k]),
           reference=reference[k],observed=obs[k],prediction=pred[k],lower=low[k],upper=high[k],flagged=bool(flags[k]),target=bool(k==j)))
 m=pd.DataFrame(missing);n=pd.DataFrame(numeric);c=pd.DataFrame(controls)
 m.to_csv(OUT/'missing_trials.csv',index=False);n.to_csv(OUT/'numeric_trials.csv',index=False);c.to_csv(OUT/'unchanged_controls.csv',index=False)
 pd.DataFrame(history).to_csv(OUT/'history_matches.csv',index=False);pd.DataFrame(examples).to_csv(OUT/'numeric_example_cells.csv',index=False)
 for bysite in [False,True]:
  keys=['cohort','window','estimator']+(['site'] if bysite else [])
  rows=[]
  for key,g in m.groupby(keys):
   valid=g[g.estimated];e=valid.absolute_error
   rows.append(dict(zip(keys,key),trials=len(g),estimated=len(valid),coverage=len(valid)/len(g),MAE=e.mean(),median_absolute_error=e.median(),
                    max_absolute_error=e.max(),RMSE=np.sqrt(np.mean(e**2))))
  pd.DataFrame(rows).to_csv(OUT/('missing_by_site.csv' if bysite else 'missing_summary.csv'),index=False)
  rows=[]
  for key,g in n.groupby(keys+['level','scenario']):
   tp=int(g.detected.sum());fp=int(g.false_positives.sum());den=int(g.unchanged_assessed.sum())
   rows.append(dict(zip(keys+['level','scenario'],key),trials=len(g),assessed=int(g.target_assessed.sum()),TP=tp,FN=len(g)-tp,FP=fp,
     recall=tp/len(g),precision=tp/(tp+fp) if tp+fp else np.nan,false_positive_rate=fp/den if den else np.nan,
     mean_error_before=g.before_error.mean(),mean_total_error_after=g.total_error_after.mean(),mean_target_error_after=g.target_error_after.mean(),
     mean_collateral_error=g.collateral_error.mean(),improved=int(g.improved.sum()),worsened=int(g.worsened.sum())))
  pd.DataFrame(rows).to_csv(OUT/('numeric_by_site.csv' if bysite else 'numeric_summary.csv'),index=False)
  rows=[]
  for key,g in c.groupby(keys+['level']):
   den=int(g.assessed.sum());flags=int(g['flags'].sum())
   rows.append(dict(zip(keys+['level'],key),requested=int(g.requested.sum()),assessed=den,coverage=den/g.requested.sum(),flags=flags,
                    false_alarm_rate=flags/den if den else np.nan))
  pd.DataFrame(rows).to_csv(OUT/('controls_by_site.csv' if bysite else 'controls_summary.csv'),index=False)
 # Paired error differences, never comparing disjoint successfully predicted subsets.
 paired=[]
 for (cohort,window),g in m.groupby(['cohort','window']):
  z=g.pivot(index='case_id',columns='estimator',values='absolute_error')
  for baseline in ['historical_mean','historical_median']:
   a=z[['adjusted_median',baseline]].dropna();d=a.adjusted_median-a[baseline]
   paired.append(dict(cohort=cohort,window=window,baseline=baseline,common_cases=len(a),requested=len(z),
                      mean_MAE_difference=float(d.mean()),median_error_difference=float(d.median()),
                      adjusted_better=int((d<-1e-9).sum()),adjusted_worse=int((d>1e-9).sum()),ties=int((abs(d)<=1e-9).sum())))
 pd.DataFrame(paired).to_csv(OUT/'missing_paired_comparisons.csv',index=False)
 return dict(missing_trials=len(m),numeric_trials=len(n),control_day_trials=len(c),
             old_missing_reproduced=sum(r[0]=='missing' for r in reproduced),old_numeric_reproduced=sum(r[0]=='numeric' for r in reproduced),
             own_target_excluded=True,additive_error_decomposition=True)


def normalize(text):
 words=re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKC',str(text)).casefold())
 return ' '.join(w if w=='st' and i+1<len(words) and words[i+1]=='clair' else ABBREVIATIONS.get(w,w) for i,w in enumerate(words))


def sem(row,field):return str(int(row[field])) if field=='location_dir_id' else normalize(row[field])


def metadata_method(observed,master,method):
 result=dict(observed);flags=set();abstain=False;scores={}
 domains={field:sorted({normalize(row[field]) for row in master.values()}) for field in ['location_name','direction']}
 if method=='trusted_id_lookup':
  if observed['location_dir_id'] not in master:
   return result,{'location_dir_id'},True,scores
  ref=master[observed['location_dir_id']]
  for field in ['location_name','direction']:
   if normalize(observed[field])!=normalize(ref[field]):flags.add(field);result[field]=ref[field]
  return result,flags,False,scores
 for field in ['location_name','direction']:
  x=normalize(observed[field]);result[field]=x
  if x not in domains[field]:
   flags.add(field)
   if method=='fuzzy_domain_lookup':
    ranked=sorted([(difflib.SequenceMatcher(None,x,y,autojunk=False).ratio(),y) for y in domains[field]],key=lambda a:(-a[0],a[1]))
    best,name=ranked[0];gap=best-ranked[1][0] if len(ranked)>1 else best
    scores[field]={'best':best,'gap':gap}
    if best>=.85 and gap>=.03:result[field]=name
    else:abstain=True
 return result,flags,abstain,scores


def run_metadata():
 frame=pd.read_csv(ROOT/'01_Data/Original_Copies/cycling_permanent_counts_locations.csv')
 assert not frame.location_dir_id.duplicated().any() and frame[['location_name','direction']].notna().all().all()
 master={int(r.location_dir_id):dict(location_dir_id=int(r.location_dir_id),location_name=r.location_name,direction=r.direction) for r in frame.itertuples()}
 with (OUT/'trusted_location_reference.json').open('w') as f:json.dump(master,f,indent=2)
 ids=sorted(master);cases=[]
 opposite={'Eastbound':'Westbound','Westbound':'Eastbound','Northbound':'Southbound','Southbound':'Northbound'}
 for id in ids:
  gold=master[id]
  for scenario in ['clean','format_only','location_typo','wrong_valid_location','wrong_valid_direction','stress_unknown_id','stress_swapped_id']:
   obs=dict(gold);truth=set()
   if scenario=='format_only':
    obs['location_name']='  '+re.sub(r'\bSt\b(?!\s+Clair)','Street',gold['location_name']).upper().replace(' ','  ')+' '
    obs['direction']=' '+gold['direction'].upper()+' '
   elif scenario=='location_typo':
    name=gold['location_name'];word=next(w for w in name.split() if len(w)>=5)
    changed=word[:2]+word[3:];obs['location_name']=name.replace(word,changed,1);truth={'location_name'}
    assert normalize(obs['location_name']) not in {normalize(x['location_name']) for x in master.values()}
   elif scenario=='wrong_valid_location':
    core=lambda name: normalize(re.sub(r'\([^)]*\)', '', name))
    choices=sorted({x['location_name'] for x in master.values() if core(x['location_name'])!=core(gold['location_name'])})
    obs['location_name']=max(choices,key=lambda x:(difflib.SequenceMatcher(None,normalize(gold['location_name']),normalize(x),autojunk=False).ratio(),x));truth={'location_name'}
   elif scenario=='wrong_valid_direction':obs['direction']=opposite[gold['direction']];truth={'direction'}
   elif scenario=='stress_unknown_id':obs['location_dir_id']=999999+id;truth={'location_dir_id'}
   elif scenario=='stress_swapped_id':
    choices=[x for x in ids if x!=id and master[x]['location_name']==gold['location_name'] and master[x]['direction']!=gold['direction']]
    obs['location_dir_id']=choices[0] if choices else next(x for x in ids if x!=id);truth={'location_dir_id'}
   for field in FIELDS:assert (sem(obs,field)!=sem(gold,field))==(field in truth)
   cases.append(dict(case_id=hashlib.sha256(f'metadata/{SEED}/{id}/{scenario}'.encode()).hexdigest()[:16],scenario=scenario,cohort='stress' if scenario.startswith('stress') else 'main',
                     gold=gold,observed=obs,truth=sorted(truth)))
 # Inputs and scoring references are deliberately separate.
 with (OUT/'metadata_observed_cases.json').open('w') as f:json.dump([{'case_id':c['case_id'],'observed':c['observed']} for c in cases],f,indent=2)
 with (OUT/'metadata_evaluation_references.json').open('w') as f:json.dump([{k:c[k] for k in ['case_id','scenario','cohort','gold','truth']} for c in cases],f,indent=2)
 rows=[]
 for c in cases:
  gold,obs,truth=c['gold'],c['observed'],set(c['truth'])
  for method in ['normalize_and_validate','fuzzy_domain_lookup','trusted_id_lookup']:
   repaired,flags,abstain,scores=metadata_method(obs,master,method)
   before=sum(sem(obs,f)!=sem(gold,f) for f in FIELDS);after=sum(sem(repaired,f)!=sem(gold,f) for f in FIELDS)
   damage=sum(sem(obs,f)==sem(gold,f) and sem(repaired,f)!=sem(gold,f) for f in FIELDS)
   rows.append(dict(cohort=c['cohort'],case_id=c['case_id'],original_id=gold['location_dir_id'],observed_id=obs['location_dir_id'],scenario=c['scenario'],method=method,
       has_error=bool(truth),flagged=bool(flags),true_positive_fields=len(flags&truth),false_positive_fields=len(flags-truth),
       error_fields_before=before,error_fields_after=after,full_recovery=after==0,collateral_fields=damage,abstained=abstain,
       observed_name=obs['location_name'],observed_direction=obs['direction'],repaired_name=repaired['location_name'],repaired_direction=repaired['direction'],
       source_name=gold['location_name'],source_direction=gold['direction'],flagged_fields='|'.join(sorted(flags)),similarity_details=json.dumps(scores)))
 data=pd.DataFrame(rows);data.to_csv(OUT/'metadata_trials.csv',index=False)
 summary=[]
 for key,g in data.groupby(['cohort','scenario','method']):
  dirty=g.has_error;flag=g.flagged;tp=int((dirty&flag).sum());fp=int((~dirty&flag).sum())
  summary.append(dict(zip(['cohort','scenario','method'],key),rows=len(g),error_rows=int(dirty.sum()),flagged_rows=int(flag.sum()),
      row_recall=tp/dirty.sum() if dirty.sum() else np.nan,row_precision=tp/flag.sum() if flag.sum() else np.nan,
      control_false_alarm_rate=fp/(~dirty).sum() if (~dirty).sum() else np.nan,
      recovered_rows=int(g.full_recovery.sum()),full_recovery_rate=g.full_recovery.mean(),
      field_recall=g.true_positive_fields.sum()/g.error_fields_before.sum() if g.error_fields_before.sum() else np.nan,
      field_precision=g.true_positive_fields.sum()/(g.true_positive_fields.sum()+g.false_positive_fields.sum()) if g.true_positive_fields.sum()+g.false_positive_fields.sum() else np.nan,
      error_fields_before=int(g.error_fields_before.sum()),error_fields_after=int(g.error_fields_after.sum()),
      collateral_fields=int(g.collateral_fields.sum()),abstained_rows=int(g.abstained.sum())))
 pd.DataFrame(summary).to_csv(OUT/'metadata_summary.csv',index=False)
 return {'official_rows':len(master),'unique_ids':len(master),'ID_to_name_and_direction_holds_in_snapshot':True,
         'count_CSV_has_name_or_direction':False,'metadata_cases':len(cases),'metadata_method_trials':len(rows),
         'reference_assumption':'Lookup repairs assume correct ID and correct dictionary. Not an independent proof of real-world correctness.'}
