"""Solve the MILP teacher on the 24 test windows (attainable-SoC departure cap in opt/) and replay it.

The replay executes the teacher actions open-loop in SmartHomeEnv through the grid safety projection.
Writes review/results/T15-teacher/<run>/janelas.csv and resumo.csv. Requires Gurobi, as in the paper.
"""
import argparse
import time

import pyomo.environ as pyo
from pyomo.opt import TerminationCondition

from frozen import ROOT, PARAMS, SCENARIOS, read, SmartHomeEnv, SafetyLayer, Battery, EV, np, pd, torch
from opt import Teacher


@torch.inference_mode()
def replay(df, params, run, tariff, teacher, days):
    env = SmartHomeEnv(df, params, pd.Timestamp(run["date"]).to_pydatetime(), days, float(run["soc"]), tariff,
                       track_operation=False)
    dt = params["general"]["timestep"] / 60
    safety = SafetyLayer(Battery(params["BESS"], dt), EV(params["EV"], dt), params).eval()
    obs, _ = env.reset()
    cost = viol = 0.0
    below = departures = steps = 0
    for t in teacher.model.Ωt:
        raw = torch.as_tensor(np.asarray(teacher.get_actions(t), dtype=np.float32))[None]
        action, _ = safety.project(torch.as_tensor(obs, dtype=torch.float32)[None, None], raw)
        obs, reward, done, truncated, info = env.step(action[0].numpy())
        cost -= float(reward)
        p = float(info["pgrid"])
        viol += (max(0., p - env.grid.Pmax) + max(0., env.grid.Pmin - p)) * dt
        if env.ev.status == "departing":
            departures += 1
            below += env.ev.soc < env.ev.soc_min - 1e-6
        steps += 1
        if done or truncated:
            break
    return dict(replay_cost_eur=cost, replay_violation_kwh=viol, steps=steps,
                departures=departures, below_reserve=int(below))


def solve(run, tariff, solver, params):
    df = pd.read_csv(ROOT / run["dataset"], sep=";", parse_dates=["timestamp"], dayfirst=True, index_col="timestamp")
    start = pd.Timestamp(run["date"]).to_pydatetime()
    step = pd.Timedelta(minutes=params["general"]["timestep"])
    days = min(int(run["days"]), int((df.index[-1] + step - pd.Timestamp(start)).total_seconds() // 86400))
    teacher = Teacher(df, params, start, days, float(run["soc"]), tariff)
    teacher.build()
    t0 = time.time()
    teacher.results = pyo.SolverFactory(solver).solve(teacher.model, tee=False)
    cond = teacher.results.solver.termination_condition
    row = dict(scenario=run["name"], tariff=tariff, days=days, termination=str(cond), solve_s=time.time() - t0)
    if cond == TerminationCondition.optimal:
        teacher.get_operation()
        row["objective_eur"] = float(pyo.value(teacher.model.objective))
        row.update(replay(df, params, run, tariff, teacher, days))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="run-002")
    p.add_argument("--tariffs", nargs="+", default=["tar_sw"])
    p.add_argument("--solver", default="gurobi")
    p.add_argument("--windows", nargs="+", default=list(SCENARIOS))
    a = p.parse_args()
    params = read(PARAMS)
    out = ROOT / "review/results/T15-teacher" / a.run
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for tariff in a.tariffs:
        for name in a.windows:
            rows.append(solve(SCENARIOS[name], tariff, a.solver, params))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out / "janelas.csv", index=False)
    d = pd.DataFrame(rows)
    ok = d[d.termination == "optimal"]
    s = ok.groupby("tariff").agg(feasible=("scenario", "size"), objective_cost=("objective_eur", "mean"),
                                  replay_cost=("replay_cost_eur", "mean"),
                                  replay_violation_kwh=("replay_violation_kwh", "mean"),
                                  below_reserve=("below_reserve", "sum"))
    s["infeasible"] = d.groupby("tariff").size() - s["feasible"]
    s["replay_minus_objective"] = s.replay_cost - s.objective_cost
    s.to_csv(out / "resumo.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
