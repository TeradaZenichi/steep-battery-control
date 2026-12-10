"""Grid-feasibility table per method and encoder (tar_sw, seed 42) with 1 W thresholds.

Safe trajectories are re-evaluated to obtain proposal_fraction_gt_1w; raw metrics come from
matriz-completa/run-001 (same weights, checked by SHA-256). Writes review/results/tabela-rede/<run>.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

from full_review import ARCHS, METHODS, evaluate_cell
from frozen import ROOT, read, pd, torch

MATRIX = ROOT / "review/results/matriz-completa/run-001/mensal.csv"
CELLS = ([(m, "rule", "tar_sw", "rule") for m in ("RB", "RBS")]
         + [("supervised", a, "tar_sw", "42") for a in ARCHS]
         + [(m, a, "tar_sw", "42") for m in METHODS for a in ARCHS])


def work(args):
    cell, out = args
    torch.set_num_threads(1)
    evaluate_cell(cell, destination=out / "cells" / "/".join(cell), modes=("safe",))
    return cell


def summarize(out):
    safe = pd.DataFrame([read(f)["summary"] for f in sorted((out / "cells").glob("*/*/*/*/*.json"))])
    if len(safe) != len(CELLS) * 24:
        raise ValueError(f"{len(safe)}/{len(CELLS)*24} trajetórias safe")
    keys = ["method", "architecture", "scenario"]
    raw = pd.read_csv(MATRIX, dtype={"seed": str}).query("tariff=='tar_sw' and seed in ('42','rule')")
    old_safe = raw[raw["mode"] == "safe"]
    raw = raw[raw["mode"] == "raw"]
    check = safe.merge(old_safe[keys + ["checkpoint_sha256", "total_cost"]], on=keys, suffixes=("", "_m"))
    if len(check) != len(safe) or (check.checkpoint_sha256.fillna("") != check.checkpoint_sha256_m.fillna("")).any():
        raise ValueError("Pesos diferem da matriz run-001")
    safe = check.assign(cost_vs_matrix_eur=check.total_cost - check.total_cost_m)
    cols = ["import_kwh", "export_kwh", "import_peak_kw", "export_peak_kw",
            "import_frequency_gt_1w", "export_frequency_gt_1w", "total_cost"]
    r = raw[keys + cols].rename(columns={c: "raw_" + c for c in cols})
    s = safe[keys + ["total_cost", "import_kwh", "export_kwh", "proposal_excess_kwh",
                     "proposal_fraction_gt_1w", "intervention_fraction", "cost_vs_matrix_eur"]]
    s = s.rename(columns={"total_cost": "safe_total_cost", "import_kwh": "safe_import_kwh",
                          "export_kwh": "safe_export_kwh"})
    monthly = r.merge(s, on=keys, validate="one_to_one")
    monthly.to_csv(out / "mensal.csv", index=False)
    agg = {c: "mean" for c in monthly.columns if c not in keys}
    agg.update(raw_import_peak_kw="max", raw_export_peak_kw="max")
    table = monthly.groupby(["method", "architecture"]).agg(agg).reset_index()
    table.to_csv(out / "tabela.csv", index=False)
    print(table.round(4).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="run-002")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    out = ROOT / "review/results/tabela-rede" / a.run
    out.mkdir(parents=True, exist_ok=True)
    if not a.summarize:
        with ProcessPoolExecutor(a.workers) as pool:
            for cell in pool.map(work, [(c, out) for c in CELLS]):
                print("ok", *cell, flush=True)
    summarize(out)


if __name__ == "__main__":
    main()
