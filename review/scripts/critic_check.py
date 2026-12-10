"""Pair saved EV cost-critic estimates with realized returns on raw test paths."""
import argparse
import json
from collections import deque

from frozen import (ROOT, MODEL, PARAMS, SCENARIOS, TARIFF, SmartHomeEnv, checkpoint,
                    _load_actor, read, pd, np, torch)
from models.GRU.model import load_critic
from reinforcement.sac_cmdp.utils.cmdp import ev_deficit_cost
from run_review import directory, fingerprint


@torch.inference_mode()
def sample(entry, trace):
    method = entry["method"]
    run = SCENARIOS[entry["scenario"]]
    cfg = read(ROOT / f"sac/{method}/GRU/config.json")["train"]
    model = read(ROOT / "models/GRU/model.json")
    params = read(PARAMS)
    actor, _ = _load_actor(MODEL, checkpoint(method), model, PARAMS)
    critic = load_critic(model["critic"]).eval()
    critic.load_state_dict(torch.load(checkpoint(method), map_location="cpu")["cost_critics"]["ev"])
    risk = cfg["cmdp"]["costs"]["ev"]
    horizon = cfg["history_len"]
    df = pd.read_csv(ROOT / run["dataset"], sep=";", parse_dates=["timestamp"],
                     dayfirst=True, index_col="timestamp")
    env = SmartHomeEnv(df, params, pd.Timestamp(run["date"]), run["days"], run["soc"],
                       TARIFF, track_operation=False)
    obs, _ = env.reset()
    start_idx = env.sim.t_idx
    rows = []
    steps_day = env.sim.steps_per_day
    for i in range(0, len(trace) - steps_day * 7, steps_day):
        history = deque([obs] * horizon, maxlen=horizon)
        for t in range(max(0, i - horizon + 1), i + 1):
            idx = start_idx + t
            env.sim.t_idx, env.sim.step = idx, env.timestamps[idx]
            env.bess.soc = trace.bess_start.iat[t]
            env.ev.soc = trace.ev_start.iat[t]
            env.ev.prev_conn = env.ev.ev_conn_arr[idx-1] if t else 0
            history.append(env._get_observation())
        state = torch.from_numpy(np.stack(history)).unsqueeze(0)
        reconstructed = ev_deficit_cost(state, risk["target_soc"], risk["t_remain_floor"]).item()
        assert np.isclose(reconstructed, trace.risk.iat[i], rtol=1e-5, atol=1e-6)
        q1, q2 = (float(q.item()) for q in critic(state, actor.act(state, deterministic=True)))
        remaining = trace.risk.to_numpy()[i:]
        realized = np.dot(remaining, cfg["gamma"] ** np.arange(len(remaining)))
        rows.append({"method":method,"scenario":entry["scenario"],"timestamp":trace.time.iat[i],
                     "q1":q1,"q2":q2,"q_min":min(q1,q2),"q_max":max(q1,q2),
                     "realized_to_month_end":realized,"remaining_steps":len(remaining),
                     "gamma":cfg["gamma"],"nominal_budget":risk["budget"]})
    env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="run-001")
    run = parser.parse_args().run
    torch.set_num_threads(1)
    dst = directory("T13-risco-EV", run)
    if (dst/"critic_manifest.json").exists():
        raise FileExistsError(dst)
    rows, refs = [], {}
    for task in ("T11-piloto","T12-rede"):
        folder = directory(task, run)
        meta = folder / "manifest.json"
        refs[meta.relative_to(ROOT).as_posix()] = fingerprint(meta)
        for entry in read(meta)["outputs"]:
            if entry["mode"] == "raw":
                path = folder / entry["trace"]
                assert fingerprint(path) == entry["sha256"]
                rows.extend(sample(entry, pd.read_csv(path)))
    out = dst / "critics_raw.csv"
    pd.DataFrame(rows).to_csv(out,index=False)
    (dst/"critic_manifest.json").write_text(json.dumps({
        "source_manifests":refs, "script_sha256":fingerprint(ROOT/"review/scripts/critic_check.py"),
        "summary_sha256":fingerprint(dst/"summary.csv"),"critics_sha256":fingerprint(out)},
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
