"""Tabulate saved tests and logs without rerunning policies or the teacher."""
import argparse
import json

from run_review import ROOT, PARAMS, directory, fingerprint, read, pd, np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="run-001")
    run = parser.parse_args().run
    outputs = {}
    sources = {}

    def save(task, name, frame, paths):
        dst = directory(task, run)
        if (dst / "manifest.json").exists():
            raise FileExistsError(dst)
        path = dst / name
        frame.to_csv(path, index=False)
        outputs.setdefault(task, {})[name] = fingerprint(path)
        sources.setdefault(task, set()).update(paths)

    files = sorted((ROOT / "paper/test").glob("u_*/*/*/summary_monthly.csv"))
    rows = []
    for path in files:
        frame = pd.read_csv(path)
        frame = frame.loc[frame.checkpoint == "best"].copy()
        method, arch, tag = path.relative_to(ROOT / "paper/test").parts[:3]
        tariff, _, seed = tag.partition("-s")
        assert set(frame.tariff) == {tariff} and set(frame.architecture) == {arch}
        assert len(frame) == 48 and not frame.duplicated(["scenario", "mode"]).any()
        rows.append(frame.assign(method=method, seed=int(seed or 42)))
    data = pd.concat(rows, ignore_index=True)
    keys = ["architecture", "tariff", "seed", "scenario", "mode"]
    cols = ["total_cost", "grid_violation_kwh"]
    base = data.loc[data.method == "u_cmdp", keys + cols]
    paired = data.merge(base, on=keys, suffixes=("", "_cmdp"), validate="many_to_one")
    assert len(paired) == len(data)
    for col in cols:
        paired[col + "_delta"] = paired[col] - paired[col + "_cmdp"]
    save("T08-pares", "mensal.csv", paired[keys + ["method"] + cols +
         [c + "_delta" for c in cols]], files)
    groups = ["method","architecture","tariff","mode"]
    per_seed = paired.groupby(groups + ["seed"])[cols + ["total_cost_delta"]].agg(["mean","std","min","max"])
    per_seed.columns = ["_".join(c) for c in per_seed.columns]
    save("T08-pares", "por_seed.csv", per_seed.reset_index(), files)
    across = per_seed.reset_index().groupby(groups).agg(
        seeds=("seed","size"), mean_cost=("total_cost_mean","mean"),
        sd_seed_cost=("total_cost_mean","std"), sd_seed_violation=("grid_violation_kwh_mean","std"))
    save("T08-pares", "entre_seeds.csv", across.reset_index(), files)

    keys += ["method"]
    costcols = ["energy_cost","bess_cost","ev_cost","pv_cost","grid_penalty"]
    if not np.allclose(data.total_cost, data[costcols].sum(axis=1), rtol=0, atol=0.001):
        raise ValueError("Monthly cost accounting mismatch")
    data["bess_kwh"] = data.bess_charge_kwh + data.bess_discharge_kwh
    data["ev_kwh"] = data.ev_charge_kwh + data.ev_discharge_kwh
    data["v2g_pct_of_charge"] = 100 * data.ev_discharge_kwh / data.ev_charge_kwh.replace(0, np.nan)
    params = read(PARAMS)
    for name in ("BESS", "EV"):
        p = params[name]
        rate = p.get("capex_per_kwh", p["capex"] / p["Emax"]) / p["ncycles"]
        data[name.lower() + "_wear_eur"] = data[name.lower() + "_kwh"] * rate
    save("T10-custos", "mensal.csv", data[keys + ["total_cost", *costcols, "bess_kwh","ev_kwh",
         "ev_charge_kwh","ev_discharge_kwh","v2g_pct_of_charge","bess_wear_eur","ev_wear_eur"]], files+[PARAMS])
    price = []
    for bess_scale, ev_scale in ((1,1),(.5,1),(1.5,1),(1,.5),(1,1.5)):
        price.append(data[keys].assign(bess_scale=bess_scale, ev_scale=ev_scale,
            original_eur=data.total_cost, adjusted_eur=data.total_cost +
            (bess_scale-1)*data.bess_wear_eur + (ev_scale-1)*data.ev_wear_eur))
    save("T21-degradacao", "mensal.csv", pd.concat(price), files+[PARAMS])

    logs = sorted((ROOT / "paper/train").glob("u_*/*/tar_sw/audit_training.csv"))
    stats = []
    for path in logs:
        frame = pd.read_csv(path)
        fields = [c for c in ("episode","alpha","logp_mean","ev_lambda_value") if c in frame]
        frame = frame[fields].copy()
        frame["entropy_estimate"] = -frame["logp_mean"]
        stats.append(frame.assign(method=path.parents[2].name, architecture=path.parents[1].name))
    save("T09-entropia", "training.csv", pd.concat(stats), logs)
    milp = sorted((ROOT / "paper/ablation/test/baselines/MILP").glob("*/summary_overall.json"))
    rows = []
    for path in milp:
        item, = read(path)
        rows.append(dict(tariff=item["tariff"], feasible=item["months"],
            infeasible=item["n_infeasible"], windows="|".join(item["infeasible_windows"]),
            objective_cost=-item["mean_reward"], replay_cost=-item["openloop_replay_mean"],
            replay_minus_objective=item["mean_reward"]-item["openloop_replay_mean"]))
    save("T15-teacher", "arquivo.csv", pd.DataFrame(rows), milp)
    profiles = sorted((ROOT / "data").glob("Simulation*.csv"))
    save("T19-perfis", "inventario.csv", pd.DataFrame([
        {"dataset":p.name,"role":"test" if "_Fut_" in p.name else "train_validation",
         "configuration":p.stem.split("_",3)[-1]} for p in profiles]), profiles)
    cache = {}
    for task, paths in sources.items():
        inputs = {}
        for p in sorted(paths | {ROOT/"review/scripts/archived.py"}):
            if p not in cache:
                cache[p] = fingerprint(p)
            inputs[p.relative_to(ROOT).as_posix()] = cache[p]
        (directory(task, run) / "manifest.json").write_text(json.dumps({
            "inputs_sha256": inputs, "outputs_sha256": outputs[task]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
