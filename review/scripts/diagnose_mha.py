"""Replay the worst MHA discrepancy with explicit CPU inference settings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "review/results/MHA-reproducibility/run-001"
SETTINGS = {"default": {}, "unfused": {}, "avx2": {"ATEN_CPU_CAPABILITY":"avx2"},
            "mkl_compatible": {"MKL_CBWR":"COMPATIBLE"}, "mkldnn_off": {}}


def replay(setting,case):
    import pandas as pd
    import torch
    sys.path.insert(0,str(ROOT))
    from reinforcement.sac_cmdp.utils.test_eval import _default_monthly_runs, _eval_run, _load_actor
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if setting=="unfused":
        torch.backends.mha.set_fastpath_enabled(False)
    if setting=="mkldnn_off":
        torch.backends.mkldnn.enabled=False
    method,window = ("u_cmdp_shaped","test_wy_02") if case=="large" else ("u_cmdp","test_cy_04")
    path = ROOT/f"paper/train/{method}/MHA/tar_tou/best.pt"
    params = ROOT/"data/parameters.json"
    actor,_ = _load_actor("MHA",path,json.loads((ROOT/"models/MHA/model.json").read_text()),params)
    scenario = next(r for r in _default_monthly_runs() if r["name"]==window)
    metrics,rows = _eval_run(scenario,"tar_tou",actor,96,json.loads(params.read_text(encoding="utf8")),"raw",save_operation=True)
    base = ROOT/f"paper/test/{method}/MHA/tar_tou"
    old = pd.read_csv(base/f"operations/{window}_best_raw.csv.gz",index_col="timestamp")
    trace = pd.DataFrame(rows).set_index("timestamp")
    trace.index = pd.to_datetime(trace.index)
    old.index = pd.to_datetime(old.index)
    diff = trace.loc[old.index,old.columns]-old
    summary = pd.read_csv(base/"summary_monthly.csv").query("checkpoint=='best' and scenario==@window and mode=='raw'").iloc[0]
    metrics.update(archived_cost=float(summary.total_cost),cost_delta=metrics["total_cost"]-float(summary.total_cost),
                   torch_version=torch.__version__,cpu=torch.backends.cpu.get_cpu_capability(),
                   checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   weekly_steps=len(diff),first_ev_cmd_abs_delta=abs(diff.raw_ev_cmd.iloc[0]),
                   weekly_max_ev_cmd_abs_delta=diff.raw_ev_cmd.abs().max())
    prefix = "" if case=="large" else "small_"
    (OUT/f"{prefix}{setting}.json").write_text(json.dumps(metrics,indent=2))
    trace.to_csv(OUT/f"{prefix}{setting}.csv.gz")


def launch(setting):
    subprocess.run([sys.executable,__file__,"--setting",setting,"--case",args.case],
                   env=dict(os.environ,**SETTINGS[setting]),check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting",choices=SETTINGS)
    parser.add_argument("--case",choices=["large","small"],default="large")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.setting:
        replay(args.setting,args.case)
    else:
        with ThreadPoolExecutor(max_workers=len(SETTINGS)) as pool:
            list(pool.map(launch,SETTINGS))
