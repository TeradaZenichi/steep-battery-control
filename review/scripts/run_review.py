"""Run bounded frozen-policy tests. See review/docs/protocolos.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import platform
import subprocess
import time

from frozen import (ROOT, PARAMS, SCENARIOS, METHODS, MODEL, TARIFF, checkpoint,
                    read, rollout, np, pd, torch)

CASES = ("test_cy_01", "test_wy_07")
MODES = ("raw", "safe")
KEYS = ["method", "scenario", "mode", "condition"]
RESULTS = ROOT / "review/results"
KW_EPS = 0.001
ACTION_EPS = 0.001


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(payload):
    job, directory = payload
    started = time.perf_counter()
    trace = rollout(job)
    path = directory / ("_".join(job) + ".csv.gz")
    trace.to_csv(path, index=False, compression={"method": "gzip", "compresslevel": 2, "mtime": 0})
    return {"trace": path.name, "sha256": fingerprint(path),
            "seconds": round(time.perf_counter() - started, 2), **dict(zip(KEYS, job))}


def summarize(trace, job):
    method, scenario, mode, condition = job
    params = read(PARAMS)
    dt = params["general"]["timestep"] / 60
    grid = params["Grid"]
    factor = 0.75 if condition == "tight_grid" else 1.
    row = dict(zip(KEYS, job))
    row.update(steps=len(trace), total_cost_eur=trace.cost.sum())
    for direction, excess in (("import", trace.grid_kw - grid["Pmax_import"] * factor),
                              ("export", -trace.grid_kw - grid["Pmax_export"] * factor)):
        excess = excess.clip(lower=0)
        row.update({direction + "_kwh": excess.sum() * dt, direction + "_peak_kw": excess.max(),
                    direction + "_fraction_gt_1w": (excess > KW_EPS).mean()})
    row["violation_kwh"] = row["import_kwh"] + row["export_kwh"]
    if mode == "safe":
        row.update(proposal_excess_kwh=trace.proposal_excess_kw.sum() * dt,
                   proposal_fraction_gt_1w=(trace.proposal_excess_kw > KW_EPS).mean(),
                   intervention_fraction=(trace.delta_max > ACTION_EPS).mean(),
                   correction_mean=trace.delta_mean.mean(), correction_max=trace.delta_max.max())
    cfg = read(ROOT / f"sac/{method if method in METHODS else 'u_cmdp'}/{MODEL}/config.json")
    gamma = cfg["train"]["gamma"]
    returns = np.zeros(len(trace) + 1)
    for i in range(len(trace) - 1, -1, -1):
        returns[i] = trace.risk.iat[i] + gamma * returns[i + 1]
    events = trace.deficit_kwh.dropna()
    row.update(risk_return_start=returns[0], risk_return_mean=returns[:-1].mean(),
               departures=len(events), short_departures=int((events > 1e-6).sum()),
               deficit_sum_kwh=events.sum(), deficit_peak_kwh=events.max(),
               initial_bess_soc=trace.bess_start.iat[0], final_bess_soc=trace.bess_end.iat[-1],
               initial_ev_soc=trace.ev_start.iat[0], final_ev_soc=trace.ev_end.iat[-1])
    for col in ("energy_eur", "bess_eur", "ev_eur", "pv_eur", "penalty_eur"):
        row[col] = trace[col].sum()
    row["bess_throughput_kwh"] = trace.bess_kw.abs().sum() * dt
    row["ev_throughput_kwh"] = trace.ev_kw.abs().sum() * dt
    row["ev_v2g_kwh"] = (-trace.ev_kw).clip(lower=0).sum() * dt
    if not np.isclose(sum(row[k] for k in ("energy_eur","bess_eur","ev_eur","pv_eur","penalty_eur")),
                      row["total_cost_eur"], atol=0.001, rtol=0):
        raise ValueError("Cost components differ from total")
    return row


def directory(task, run):
    path = RESULTS / task / run
    path.mkdir(parents=True, exist_ok=True)
    return path


def table(task, run, rows):
    pd.DataFrame(rows).to_csv(directory(task, run) / "summary.csv", index=False)


def batch(task, jobs, args):
    dst = directory(task, args.run)
    if (dst / "manifest.json").exists():
        raise FileExistsError(f"Completed batch {dst}. Choose a new --run.")
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        entries = list(pool.map(execute, ((job, dst) for job in jobs)))
    inputs = {PARAMS, ROOT / "models/GRU/model.json", ROOT / "environment/__init__.py",
              ROOT / "models/GRU/model.py", ROOT / "models/_physics.py",
              ROOT / "reinforcement/sac_cmdp/utils/safety.py",
              ROOT / "reinforcement/sac_cmdp/utils/test_eval.py",
              ROOT / "reinforcement/sac_cmdp/utils/cmdp.py",
              ROOT / "review/scripts/frozen.py", ROOT / "review/scripts/run_review.py"}
    for method, scenario, _, _ in jobs:
        inputs.add(ROOT / SCENARIOS[scenario]["dataset"])
        inputs.add(ROOT / f"sac/{method if method in METHODS else 'u_cmdp'}/GRU/config.json")
        if method in ("RB", "RBS"):
            inputs.add(ROOT / f"baselines/{method}/model.py")
        else:
            inputs.add(checkpoint(method))
        if method in METHODS:
            inputs.add(ROOT / f"paper/test/{method}/GRU/{TARIFF}/summary_monthly.csv")
    metadata = {"git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "pandas": pd.__version__, "tariff": TARIFF,
                "inputs_sha256": {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in sorted(inputs)},
                "outputs": entries}
    (dst / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return entries


def load_rows(task, run):
    dst = directory(task, run)
    out = []
    for entry in read(dst / "manifest.json")["outputs"]:
        path = dst / entry["trace"]
        if fingerprint(path) != entry["sha256"]:
            raise ValueError(f"Trace checksum mismatch: {path}")
        df = pd.read_csv(path)
        if entry["condition"] == "linked_jan_feb":
            df = df[df.time.str.startswith("2000-02")]
        out.append(summarize(df, [entry[k] for k in KEYS]))
    return out


def check_reference(rows):
    checks = []
    for row in rows:
        ref = pd.read_csv(ROOT / f"paper/test/{row['method']}/GRU/{TARIFF}/summary_monthly.csv")
        sel = ref[(ref.checkpoint == "best") & (ref.scenario == row["scenario"]) & (ref["mode"] == row["mode"])]
        if len(sel) != 1:
            raise ValueError("Expected exactly one matching reference")
        for metric, original, tolerance in (("total_cost_eur", "total_cost", .01),
                                             ("violation_kwh", "grid_violation_kwh", .001),
                                             ("steps", "steps", 0)):
            expected = sel.iloc[0][original]
            difference = row[metric] - expected
            checks.append({**{k: row[k] for k in KEYS}, "metric": metric, "original": expected,
                           "observed": row[metric], "difference": difference,
                           "tolerance": tolerance, "pass": abs(difference) <= tolerance})
    return checks


def jobs(methods, cases, modes, condition="original"):
    return [(m, s, mode, condition) for m in methods for s in cases for mode in modes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "core", "baselines", "stress"])
    parser.add_argument("--run", default="run-001")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    pilot = jobs(METHODS[:1], CASES[:1], MODES)
    if args.stage == "pilot":
        batch("T11-piloto", pilot, args)
        checks = check_reference(load_rows("T11-piloto", args.run))
        table("T11-piloto", args.run, checks)
        if not all(r["pass"] for r in checks):
            raise ValueError("Pilot failed reference tolerances")
        return
    checks = check_reference(load_rows("T11-piloto", args.run))
    if not all(r["pass"] for r in checks):
        raise ValueError("Pilot failed reference tolerances")
    if args.stage == "core":
        batch("T12-rede", [j for j in jobs(METHODS, CASES, MODES) if j not in pilot], args)
        rows = load_rows("T11-piloto", args.run) + load_rows("T12-rede", args.run)
        table("T12-rede", args.run, rows)
        table("T13-risco-EV", args.run, [{k:v for k,v in r.items() if k in KEYS or
              k.startswith(("risk_", "departures", "short_departures", "deficit_"))} for r in rows])
        comparisons = check_reference(rows)
        pd.DataFrame(comparisons).to_csv(directory("T12-rede", args.run) / "reference.csv", index=False)
    elif args.stage == "baselines":
        batch("T14-referencias", jobs(("supervised","RB","RBS"), CASES, MODES), args)
        table("T14-referencias", args.run, load_rows("T14-referencias", args.run))
    else:
        base = load_rows("T11-piloto", args.run) + load_rows("T12-rede", args.run)
        for task, condition in (("T16-PV","full_pv"), ("T17-rede-restrita","tight_grid"),
                                ("T18-conexao-EV","short_ev")):
            cases = CASES if condition == "tight_grid" else CASES[1:]
            batch(task, jobs(METHODS, cases, MODES, condition), args)
            table(task, args.run, [r for r in base if r["scenario"] in cases] + load_rows(task, args.run))
        task = "T20-meses-continuos"
        pairs = jobs(METHODS[:1], ["test_cy_02"], ["safe"]) + jobs(
            METHODS[:1], ["test_cy_01"], ["safe"], "linked_jan_feb")
        batch(task, pairs, args)
        table(task, args.run, load_rows(task, args.run))


if __name__ == "__main__":
    main()
