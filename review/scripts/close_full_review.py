"""Validate all monthly keys and consolidate frozen-policy outputs for the reviewers."""
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results/matriz-completa/run-001"
ROOT = OUT.parents[3]
keys = ["method","architecture","tariff","seed","scenario","mode"]
plan = pd.read_csv(OUT/"plano.csv", dtype={"seed":str})
windows = [f"test_{s}_{m:02}" for s,m in product(("cy","wy"),range(1,13))]
expected = set(row+end for row in plan.itertuples(index=False,name=None)
               for end in product(windows,("raw","safe")))
data = pd.read_csv(OUT/"mensal.csv", dtype={"seed":str})
assert len(data)==len(expected)==7248 and set(data[keys].itertuples(index=False,name=None))==expected
events=[]
for path in sorted((OUT/"cells").glob("*/*/*/*/*.json")):
    record=json.loads(path.read_text())
    row=record["summary"]
    k=tuple(row[c] for c in keys)
    expected.remove(k)
    departures=record["departures"]
    known=[e["trip_deficit_kwh"] for e in departures if e["trip_deficit_kwh"] is not None]
    assert row["departures"]==len(departures)
    events.append(dict(zip(keys,k),trip_observed=len(known),trip_shortfalls=sum(v>1e-6 for v in known),
        trip_deficit_kwh=sum(known),trip_max_deficit_kwh=max(known,default=0)))
assert not expected
data=data.merge(pd.DataFrame(events),on=keys,validate="one_to_one")
data["violation_kwh"]=data.import_kwh+data.export_kwh
assert np.isfinite(data[["total_cost","violation_kwh","risk_return_mean"]]).all().all()
assert np.allclose(data.total_cost,data[["energy_cost","ev_cost","bess_cost","pv_cost","grid_penalty"]].sum(axis=1),atol=.001,rtol=0)
data["dataset"]=data.scenario.str.split("_").str[1]
for side in ("import","export"):
    data[side+"_steps_gt_1w"]=(data[side+"_frequency_gt_1w"]*data.steps).round()
data["interventions"]=(data.intervention_fraction*data.steps).round()
data["correction_sum"]=data.correction_mean*data.steps
annual=data.groupby(keys[:4]+["dataset","mode"],as_index=False).agg(
    months=("scenario","nunique"),steps=("steps","sum"),cost_eur=("total_cost","sum"),
    violation_kwh=("violation_kwh","sum"),import_kwh=("import_kwh","sum"),export_kwh=("export_kwh","sum"),
    import_peak_kw=("import_peak_kw","max"),export_peak_kw=("export_peak_kw","max"),
    import_steps=("import_steps_gt_1w","sum"),export_steps=("export_steps_gt_1w","sum"),
    interventions=("interventions","sum"),correction_sum=("correction_sum","sum"),max_correction=("correction_max","max"),
    departures=("departures","sum"),reserve_shortfalls=("short_departures","sum"),
    reserve_deficit_kwh=("reserve_deficit_kwh","sum"),trip_observed=("trip_observed","sum"),
    trip_shortfalls=("trip_shortfalls","sum"),trip_deficit_kwh=("trip_deficit_kwh","sum"))
assert len(annual)==604 and annual.months.eq(12).all() and annual.steps.eq(105120).all()
annual["intervention_fraction"]=annual.interventions/annual.steps
annual["mean_correction"]=annual.correction_sum/annual.steps
annual.loc[annual["mode"]=="raw",["interventions","intervention_fraction","correction_sum","mean_correction"]]=np.nan
annual.to_csv(OUT/"anual.csv",index=False)
data[keys+["risk_return_start","risk_return_mean","departures","short_departures","reserve_deficit_kwh",
           "trip_observed","trip_shortfalls","trip_deficit_kwh","trip_max_deficit_kwh"]].to_csv(OUT/"risco_partidas.csv",index=False)
data[data.method.isin(["supervised","RB","RBS"])][keys+["total_cost","violation_kwh","import_peak_kw","export_peak_kw"]].to_csv(OUT/"baselines.csv",index=False)
bad=data[data.within_reference_tolerance.eq(False)].copy()
for idx,r in bad.iterrows():
    tag=r.tariff if r.seed=="42" else r.tariff+"-s"+r.seed
    ref=pd.read_csv(ROOT/f"paper/test/{r.method}/{r.architecture}/{tag}/summary_monthly.csv")
    original,=ref[(ref.checkpoint=="best")&(ref.scenario==r.scenario)&(ref["mode"]==r["mode"])].to_dict("records")
    for col in ["energy_cost","ev_cost","bess_cost","pv_cost","grid_penalty"]:
        bad.loc[idx,col+"_difference"]=r[col]-original[col]
bad.to_csv(OUT/"divergencias.csv",index=False)
print("Verified",len(data),"monthly rollouts,",len(annual),"annual summaries,",len(bad),"tolerance failures.")
