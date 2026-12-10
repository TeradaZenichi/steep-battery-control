"""Re-evaluate every available best-validation controller on the 24 original windows."""
import argparse
from collections import deque
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from frozen import (ROOT, PARAMS, SCENARIOS, read, SmartHomeEnv, SafetyLayer,
                    Battery, EV, _load_actor, np, pd, torch)

OUT = ROOT / "review/results/matriz-completa/run-001"
TARIFFS = ("tar_flat", "tar_s", "tar_w", "tar_sw", "tar_tou")
ARCHS = ("GRU", "MHA", "TCN")
METHODS = ("u_cmdp", "u_cmdp_ft", "u_penalty", "u_cmdp_shaped", "u_cmdp_droq", "u_cmdp_redq")


def cells():
    for tariff in TARIFFS:
        for method in ("RB", "RBS"):
            yield method, "rule", tariff, "rule"
        for arch in ARCHS:
            yield "supervised", arch, tariff, "42"
            for method in METHODS:
                for seed in (("42", "7", "13") if tariff == "tar_sw" else ("42",)):
                    yield method, arch, tariff, seed


def monthly(env, actor, safety, run, mode, history_len, gamma):
    obs, _ = env.reset(options={"start":run["date"], "days":run["days"], "bess_soc":run["soc"]})
    start = env.sim.t_idx
    limit = env.sim.end_idx - start
    history = deque([obs] * history_len, maxlen=history_len)
    metrics = np.zeros((limit, 10), dtype=np.float64)
    events = []
    costs = np.zeros(5)
    for i in range(limit):
        state = torch.from_numpy(np.stack(history))[None]
        proposal = actor.act(state, deterministic=True)
        action = proposal
        if mode == "safe":
            action, excess = safety.project(state, proposal)
            diff = (action - proposal).abs()
            metrics[i,5:8] = excess.item(), diff.mean().item(), diff.max().item()
        risk = obs[14] * max(0., .5 - float(obs[13])) / max(.05, float(obs[26]))
        obs, reward, done, truncated, info = env.step(action[0].numpy())
        p = float(info["pgrid"])
        metrics[i,:5] = (-float(reward), max(0., p-env.grid.Pmax), max(0., env.grid.Pmin-p),
                         risk, p)
        metrics[i,8:] = float(info["pbess"]), float(info["pev"])
        costs += [info[c] for c in ("energy_cost","bess_cost","ev_cost","pv_cost","penalty")]
        if env.ev.status == "departing":
            idx = start+i
            next_idx = idx+1
            while next_idx < len(env.ev.ev_conn_arr) and env.ev.ev_conn_arr[next_idx] == 0:
                next_idx += 1
            E = float(env.ev.E)
            trip = (float(env.ev.ev_arrival_arr[next_idx])*env.ev.Emax
                    if next_idx < len(env.ev.ev_conn_arr) else None)
            events.append({"time":str(info["timestep"]),"energy_kwh":E,
                           "reserve_deficit_kwh":max(0.,env.ev.Emax*env.ev.soc_min-E),
                           "trip_deficit_kwh":None if trip is None else max(0.,trip-E)})
        history.append(obs)
    assert done or truncated
    dt = env.sim.Δt
    row = dict(steps=limit, total_cost=metrics[:,0].sum(), departures=len(events),
               short_departures=sum(e["reserve_deficit_kwh"]>1e-6 for e in events),
               reserve_deficit_kwh=sum(e["reserve_deficit_kwh"] for e in events))
    row.update(dict(zip(("energy_cost","bess_cost","ev_cost","pv_cost","grid_penalty"), costs)))
    row["cost_excluding_grid_penalty"] = row["total_cost"] - row["grid_penalty"]
    for side,column in (("import",1),("export",2)):
        excess = metrics[:,column]
        row[side+"_kwh"] = excess.sum()*dt
        row[side+"_peak_kw"] = excess.max()
        row[side+"_frequency_gt_1w"] = (excess>.001).mean()
    discounts = gamma ** np.arange(limit)
    risk = metrics[:,3]
    row["risk_return_start"] = np.dot(risk, discounts)
    row["risk_return_mean"] = np.dot(risk, (1-gamma*discounts)/(1-gamma))/limit
    if mode == "safe":
        row.update(proposal_excess_kwh=metrics[:,5].sum()*dt,
                   correction_mean=metrics[:,6].mean(), correction_max=metrics[:,7].max(),
                   intervention_fraction=(metrics[:,7]>.001).mean(),
                   proposal_fraction_gt_1w=(metrics[:,5]>.001).mean())
    return row, events


def atomic(path, obj):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    os.replace(temp,path)


@torch.inference_mode()
def evaluate_cell(cell, *, checkpoint=None, destination=None, progress=None, parameters_path=None, modes=("raw","safe")):
    method, arch, tariff, seed = cell
    dst = destination or OUT / "cells" / method / arch / tariff / seed
    dst.mkdir(parents=True,exist_ok=True)
    tag = tariff if seed in ("42","rule") else tariff+"-s"+seed
    parameters_path = parameters_path or PARAMS
    params = read(parameters_path)
    dt = params["general"]["timestep"]/60
    safety = SafetyLayer(Battery(params["BESS"],dt),EV(params["EV"],dt),params).eval()
    history = 96
    if arch == "rule":
        actor = importlib.import_module(f"baselines.{method}.model").load_actor({}).eval()
        weights = None
        reference = ROOT/f"paper/ablation/test/baselines/{method}/{tariff}/summary_monthly.csv"
    else:
        path = checkpoint or ROOT/f"paper/train/{method}/{arch}/{tag}/best.pt"
        actor, _ = _load_actor(arch,path,read(ROOT/f"models/{arch}/model.json"),parameters_path)
        weights = hashlib.sha256(path.read_bytes()).hexdigest()
        if method == "supervised":
            history = read(path.parent/"actor_cfg.json")["history_len"]
        reference = ROOT/f"paper/test/{method}/{arch}/{tag}/summary_monthly.csv"
    ref = pd.read_csv(reference) if checkpoint is None and reference.is_file() else None
    dataset = None
    for run in SCENARIOS.values():
        for mode in modes:
            output = dst / (run["name"]+"_"+mode+".json")
            if output.exists():
                if progress is not None:
                    progress.update()
                continue
            if dataset != run["dataset"]:
                dataset = run["dataset"]
                df = pd.read_csv(ROOT/dataset,sep=";",parse_dates=["timestamp"],dayfirst=True,index_col="timestamp")
                env = SmartHomeEnv(df,params,pd.Timestamp(run["date"]),run["days"],run["soc"],tariff,track_operation=False)
            row, events = monthly(env,actor,safety,run,mode,history,.999)
            row.update(method=method, architecture=arch, tariff=tariff, seed=seed,
                       scenario=run["name"], mode=mode, checkpoint_sha256=weights)
            if ref is not None and (arch != "rule" or mode == "safe"):
                selection = ref[(ref["mode"]==mode)&(ref.scenario==run["name"])]
                if arch != "rule":
                    selection = selection[selection.checkpoint=="best"]
                assert len(selection)==1
                old = selection.iloc[0]
                row["cost_difference_eur"] = row["total_cost"]+float(old.reward)
                if arch != "rule":
                    row["violation_difference_kwh"] = row["import_kwh"]+row["export_kwh"]-old.grid_violation_kwh
                    assert row["steps"] == old.steps
                row["within_reference_tolerance"] = bool(abs(row["cost_difference_eur"])<=.01 and
                    abs(row.get("violation_difference_kwh",0))<=.001)
            atomic(output,{"summary":row,"departures":events})
            if progress is not None:
                progress.update()


def launch(group):
    subprocess.run([sys.executable,str(Path(__file__).resolve()),"--shard",str(group[0]),
                    "--workers",str(group[1])],check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--shard",type=int)
    p.add_argument("--summarize",action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    jobs = list(cells())
    assert len(jobs)==151
    if args.summarize:
        rows = [read(f)["summary"] for f in sorted((OUT/"cells").glob("*/*/*/*/*.json"))]
        if rows:
            pd.DataFrame(rows).to_csv(OUT/"mensal.csv",index=False)
        print(f"{len(rows)}/{len(jobs)*48} trajectories")
    elif args.shard is not None:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        for job in jobs[args.shard::args.workers]:
            evaluate_cell(job)
    else:
        pd.DataFrame(jobs,columns=["method","architecture","tariff","seed"]).to_csv(OUT/"plano.csv",index=False)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(launch,[(i,args.workers) for i in range(args.workers)]))
        subprocess.run([sys.executable,__file__,"--summarize"],check=True)


if __name__ == "__main__":
    main()
