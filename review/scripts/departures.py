"""Check departure requirements against simulated energy and a MILP upper bound."""
import argparse
import json
import bisect

from frozen import ROOT, PARAMS, SCENARIOS, TARIFF, pd, np, read
from run_review import directory, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="run-001")
    run_id = parser.parse_args().run
    params = read(PARAMS)
    ev = params["EV"]
    cap = ev["Emax"]
    dt = params["general"]["timestep"]/60
    hold = 1 - ev["β"] * dt
    inputs = {PARAMS, ROOT/"opt/__init__.py", ROOT/"review/scripts/departures.py"}
    milp_ref = ROOT / f"paper/ablation/test/baselines/MILP/{TARIFF}/summary_overall.json"
    inputs.add(milp_ref)
    archived = set(read(milp_ref)[0]["infeasible_windows"])
    proofs, windows, targets = [], [], {}
    for ds in sorted({r["dataset"] for r in SCENARIOS.values()}):
        inputs.add(ROOT / ds)
        df = pd.read_csv(ROOT / ds, sep=";", parse_dates=["timestamp"], dayfirst=True,
                         index_col="timestamp")
        for name, run in SCENARIOS.items():
            if run["dataset"] != ds:
                continue
            start = pd.Timestamp(run["date"])
            month = df.loc[(df.index >= start) & (df.index < start + pd.Timedelta(days=run["days"]))]
            conn = month.ev_conn.to_numpy()
            trips = month.ev_arrival.to_numpy()
            dep = month.ev_departure.to_numpy()
            arrivals = np.flatnonzero((conn > 0) & (np.r_[0,conn[:-1]] == 0))
            upper = cap
            violations = []
            for i, status in enumerate(conn):
                if i > 0 and status != 0:
                    if conn[i-1] == 0:
                        upper -= cap * trips[i]
                    elif status == 2:
                        upper *= hold
                    else:
                        upper = min(cap, hold * upper + ev["Pmax_c"] * ev["η"] * dt)
                if status == 2:
                    j = bisect.bisect_right(arrivals, i)
                    next_trip = trips[arrivals[j]] if j < len(arrivals) else np.nan
                    target = max(dep[i], min(1, next_trip + ev["soc_min"])) if np.isfinite(next_trip) else dep[i]
                    targets[(name, month.index[i])] = (dep[i]*cap, target*cap, next_trip*cap)
                    if target * cap > upper + 1e-6:
                        violations.append(i)
                        proofs.append({"scenario":name, "time":month.index[i],"upper_kwh":upper,
                                       "required_kwh":target*cap, "gap_kwh":target*cap-upper})
            windows.append({"scenario":name,"archive_infeasible":name in archived,
                            "departure_contradictions":len(violations)})
    dst = directory("T15-teacher",run_id)
    if (dst/"bounds_manifest.json").exists():
        raise FileExistsError(dst)
    pd.DataFrame(windows).to_csv(dst/"janelas.csv", index=False)
    pd.DataFrame(proofs, columns=["scenario","time","upper_kwh","required_kwh","gap_kwh"]).to_csv(
        dst/"contradicoes.csv",index=False)
    base_hashes = {p.relative_to(ROOT).as_posix():fingerprint(p) for p in sorted(inputs)}
    (dst/"bounds_manifest.json").write_text(json.dumps(base_hashes,indent=2),encoding="utf-8")

    events = []
    refs = {}
    for task in ("T11-piloto","T12-rede","T14-referencias"):
        folder = directory(task, run_id)
        meta = folder/"manifest.json"
        refs[task] = fingerprint(meta)
        for entry in read(meta)["outputs"]:
            path = folder / entry["trace"]
            if fingerprint(path) != entry["sha256"]:
                raise ValueError(path)
            trace = pd.read_csv(path).dropna(subset=["deficit_kwh"])
            for row in trace.itertuples():
                base, target, trip = targets[entry["scenario"],pd.Timestamp(row.time)]
                available = row.ev_end * cap
                events.append({"method":entry["method"],"scenario":entry["scenario"],"mode":entry["mode"],
                    "time":row.time,"available_kwh":available,"shortfall_reserve_kwh":row.deficit_kwh,
                    "shortfall_profile_kwh":max(0,base-available),
                    "shortfall_teacher_kwh":max(0,target-available),"next_trip_kwh":trip,
                    "shortfall_trip_kwh":max(0,trip-available) if np.isfinite(trip) else np.nan})
    dst = directory("T13-risco-EV",run_id)
    out = dst/"partidas.csv"
    pd.DataFrame(events).to_csv(out,index=False)
    (dst/"departures_manifest.json").write_text(json.dumps({"inputs":base_hashes,"traces":refs,
        "output_sha256":fingerprint(out)},indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
