"""Ablação R1.7: treinar, avaliar e comparar alvos de entropia fixo e adaptativo."""
import argparse
import json
import os
import sys

from filelock import FileLock
from run_t32 import ROOT, CONFIG, save

sys.path.insert(0, str(ROOT))
OUT = ROOT / "review/results/R1.7-entropia/run-001"
ARMS = ("fixed", "active")


def config(arm):
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    cfg["review"] = {"entropy_ablation":arm}
    return cfg


def run():
    import pandas as pd
    import torch
    from full_review import SCENARIOS, evaluate_cell, read
    from sac.common.trainer import train_tariff
    from tqdm import tqdm

    os.environ["RUN_SEED"] = "42"
    curves = []
    for arm in ARMS:
        folder = OUT/arm
        folder.mkdir(exist_ok=True)
        cfg = config(arm)
        path = folder/"config.json"
        if path.exists() and read(path)!=cfg:
            raise ValueError(f"Configuração alterada: {folder}")
        save(path,cfg)
        print(f"{arm}: CMDP-GRU, seed 42, tar_sw, 80 episódios",flush=True)
        if not (folder/"treino/.train_done").exists():
            train_tariff(folder,"GRU",arm,"tar_sw",out_dir=folder/"treino",audit_every=1,resumable=True)
        curve = pd.read_csv(folder/"treino/audit_training.csv")
        if list(curve.episode)!=list(range(80)):
            raise ValueError(f"Validação incompleta em {arm}")
        observed = curve[[f"active{k}_samples" for k in range(3)]].sum(axis=1)
        if not observed.eq(curve.n_actor_updates*cfg["train"]["batch_size"]).all():
            raise ValueError(f"Contagem de amostras de entropia inconsistente em {arm}")
        curves.append(curve.assign(arm=arm))

    curves = pd.concat(curves,ignore_index=True)
    curves.to_csv(OUT/"curvas.csv",index=False)
    diagnostics = []
    for arm,curve in curves.groupby("arm"):
        trained = curve[curve.n_actor_updates>0]
        for k in range(3):
            prefix = f"active{k}_"
            counts = trained[prefix+"samples"]
            n = counts.sum()
            row = dict(arm=arm,active=k,samples=int(n),fraction=n/(trained.n_actor_updates.sum()*cfg["train"]["batch_size"]))
            for metric in ("entropy","entropy_minus_target","mean_span"):
                if n and prefix+metric in trained:
                    row[metric]=(counts*trained[prefix+metric]).sum()/n
            diagnostics.append(row)
    pd.DataFrame(diagnostics).to_csv(OUT/"entropia_por_dimensao.csv",index=False)

    torch.set_num_threads(1)
    frames = {}
    summary = {}
    keys = ["scenario","mode"]
    expected = {(s,m) for s in SCENARIOS for m in ("raw","safe")}
    for arm in ARMS:
        folder = OUT/arm
        dest = folder/"janelas"
        with tqdm(total=len(expected),desc=f"{arm}: teste mensal") as progress:
            evaluate_cell(("u_cmdp","GRU","tar_sw","42"),checkpoint=folder/"treino/best.pt",
                          destination=dest,progress=progress)
        rows = []
        for f in sorted(dest.glob("*.json")):
            record = read(f)
            row = record["summary"]
            trips = [e["trip_deficit_kwh"] for e in record["departures"] if e["trip_deficit_kwh"] is not None]
            row.update(trips_observed=len(trips),trip_shortfalls=sum(v>1e-6 for v in trips))
            rows.append(row)
        frame = pd.DataFrame(rows)
        if len(frame)!=48 or set(frame[keys].itertuples(index=False,name=None))!=expected:
            raise ValueError(f"Janelas incompletas em {arm}")
        frame["violation_kwh"] = frame.import_kwh+frame.export_kwh
        frame.to_csv(folder/"mensal.csv",index=False)
        frames[arm] = frame.set_index(keys).sort_index()
        curve = curves[curves.arm==arm]
        safe = frame[frame["mode"]=="safe"]
        summary[arm] = dict(best_episode=int(read(folder/"treino/best_meta.json")["episode"]),
                            last10_validation=float(curve.eval_mean_reward.tail(10).mean()),
                            alpha_floor_fraction=float((curve.n_actor_updates*curve.alpha_floor_fraction).sum()/curve.n_actor_updates.sum()),
                            safe_cost_eur=float(safe.total_cost.mean()),
                            raw_violation_kwh=float(frame.loc[frame["mode"]=="raw","violation_kwh"].mean()),
                            safe_risk_start=float(safe.risk_return_start.mean()),
                            safe_reserve_shortfalls=int(safe.short_departures.sum()),
                            safe_departures=int(safe.departures.sum()))
    metrics = ["total_cost","violation_kwh","risk_return_start","risk_return_mean","short_departures",
               "reserve_deficit_kwh","trip_shortfalls","intervention_fraction"]
    pairs = frames["fixed"][metrics].add_suffix("_fixed").join(frames["active"][metrics].add_suffix("_active"))
    for metric in metrics:
        pairs[metric+"_delta"] = pairs[metric+"_active"]-pairs[metric+"_fixed"]
    pairs.to_csv(OUT/"pares.csv")
    save(OUT/"resumo.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plano",action="store_true",help="conferir os braços sem treinar")
    if parser.parse_args().plano:
        for arm in ARMS:
            cfg = config(arm)
            print(arm, cfg["train"]["train_episodes"], "episódios | seed", cfg["train"]["seed"], "| tar_sw | GRU")
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        with FileLock(OUT/"run.lock",timeout=0):
            run()
