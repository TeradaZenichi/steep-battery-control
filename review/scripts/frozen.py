"""Deterministic monthly review rollout. Run via run_review.py from the repo root."""
from collections import deque
from pathlib import Path
import importlib
import json
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from environment import SmartHomeEnv
from models._physics import Battery, EV
from reinforcement.sac_cmdp.utils.cmdp import ev_deficit_cost
from reinforcement.sac_cmdp.utils.safety import SafetyLayer
from reinforcement.sac_cmdp.utils.test_eval import _load_actor, _default_monthly_runs

TARIFF = "tar_sw"
MODEL = "GRU"
SCENARIOS = {r["name"]: r for r in _default_monthly_runs()}
PARAMS = ROOT / "data/parameters.json"
METHODS = ("u_cmdp", "u_cmdp_ft")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(method):
    return ROOT / "paper/train" / method / MODEL / TARIFF / "best.pt"


def shorten_connections(df, slots):
    """Delay each arrival, retaining its trip debit and at least one connected slot."""
    conn = df.ev_conn.to_numpy(copy=True)
    trip = df.ev_arrival.to_numpy(copy=True)
    starts = np.flatnonzero((conn == 1) & (np.r_[0, conn[:-1]] == 0))
    for start in starts:
        end = start
        while end < len(conn) and conn[end] == 1:
            end += 1
        delay = min(slots, end - start - 1)
        if delay > 0:
            conn[start:start + delay] = 0
            trip[start + delay] = trip[start]
            trip[start] = 0
    return df.assign(ev_conn=conn, ev_arrival=trip)


@torch.inference_mode()
def rollout(job):
    method, scenario, mode, condition = job
    torch.set_num_threads(1)
    cfg_method = method if method in METHODS else "u_cmdp"
    train = read(ROOT / f"sac/{cfg_method}/{MODEL}/config.json")["train"]
    risk_cfg = train["cmdp"]["costs"]["ev"]
    params = read(PARAMS)
    grid = params["Grid"]
    if condition == "tight_grid":
        for limit in ("Pmax_import", "Pmax_export"):
            grid[limit] *= 0.75
    if method in ("RB", "RBS"):
        actor = importlib.import_module(f"baselines.{method}.model").load_actor({}).eval()
    else:
        model_cfg = read(ROOT / f"models/{MODEL}/model.json")
        actor, _ = _load_actor(MODEL, checkpoint(method), model_cfg, PARAMS)
        actor.gmin.fill_(-grid["Pmax_export"])
    run = SCENARIOS[scenario]
    df = pd.read_csv(ROOT / run["dataset"], sep=";", parse_dates=["timestamp"],
                     dayfirst=True, index_col="timestamp")
    dt = params["general"]["timestep"] / 60
    if condition == "short_ev":
        df = shorten_connections(df, round(1 / dt))
    days = 60 if condition == "linked_jan_feb" else run["days"]
    env = SmartHomeEnv(df, params, pd.Timestamp(run["date"]), days, run["soc"],
                       TARIFF, track_operation=False)
    safety = SafetyLayer(Battery(params["BESS"], dt), EV(params["EV"], dt), params).eval()
    obs, _ = env.reset()
    history = deque([obs.copy()] * train["history_len"], maxlen=train["history_len"])
    records = []
    while True:
        state = torch.from_numpy(np.stack(history)).unsqueeze(0)
        proposal = actor.act(state, deterministic=True)
        if condition == "full_pv":
            proposal[:, 2] = 0
        action = proposal
        pre_kw = np.nan
        if mode == "safe":
            action, excess = safety.project(state, proposal)
            pre_kw = excess.item()
        cost = ev_deficit_cost(state, risk_cfg["target_soc"], risk_cfg["t_remain_floor"]).item()
        before_bess, before_ev = env.bess.soc, env.ev.soc
        obs, reward, done, truncated, info = env.step(action[0].numpy())
        depart = env.ev.status == "departing"
        deficit = max(0., env.ev.Emax * env.ev.soc_min - env.ev.E) if depart else np.nan
        delta = (action - proposal).abs()
        records.append((info["timestep"], -float(reward), float(info["pgrid"]), pre_kw,
                        delta.mean().item(), delta.max().item(), cost, deficit,
                        before_bess, before_ev, env.bess.soc, env.ev.soc,
                        *(float(info[k]) for k in ("energy_cost", "bess_cost", "ev_cost",
                                                  "pv_cost", "penalty", "pbess", "pev"))))
        history.append(obs.copy())
        if done or truncated:
            break
    env.close()
    trace = pd.DataFrame(records, columns=("time cost grid_kw proposal_excess_kw delta_mean "
                         "delta_max risk deficit_kwh bess_start ev_start bess_end ev_end "
                         "energy_eur bess_eur ev_eur pv_eur penalty_eur bess_kw ev_kw").split())
    assert len(trace) == round(days * 24 / dt)
    return trace
