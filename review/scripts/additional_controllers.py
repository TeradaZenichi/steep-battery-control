"""Extend the paired GRU / tar_sw cases to all six learned SAC methods."""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import frozen
from run_review import CASES, MODES, ROOT, check_reference, fingerprint, pd, summarize

ADDITIONAL = ("u_penalty", "u_cmdp_shaped", "u_cmdp_droq", "u_cmdp_redq")
OUT = ROOT / "review/results/T12-T13-seis-metodos/run-001"


def evaluate(method):
    frozen.METHODS = (*frozen.METHODS, method)
    cfg = frozen.read(ROOT / f"sac/{method}/GRU/config.json")["train"]
    reference = frozen.read(ROOT / "sac/u_cmdp/GRU/config.json")["train"]
    for key in ("history_len", "gamma"):
        assert cfg[key] == reference[key]
    for key in ("target_soc", "t_remain_floor"):
        assert cfg["cmdp"]["costs"]["ev"].get(key, reference["cmdp"]["costs"]["ev"][key]) == reference["cmdp"]["costs"]["ev"][key]
    rows = []
    for scenario in CASES:
        for mode in MODES:
            job = (method, scenario, mode, "original")
            trace = frozen.rollout(job)
            row = summarize(trace, job)
            row["checkpoint_sha256"] = fingerprint(frozen.checkpoint(method))
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / f"{method}.csv", index=False)


def worker(method):
    subprocess.run([sys.executable, str(Path(__file__).resolve()), method], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", nargs="?", choices=ADDITIONAL)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.method:
        evaluate(args.method)
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, ADDITIONAL))
    inputs = [ROOT / "review/results/T12-rede/run-001/summary.csv"] + [OUT/f"{m}.csv" for m in ADDITIONAL]
    rows = pd.concat([pd.read_csv(p) for p in inputs], ignore_index=True)
    checks = pd.DataFrame(check_reference(rows.to_dict("records")))
    checks.to_csv(OUT / "referencias.csv", index=False)
    assert len(checks) == 72 and checks["pass"].all()
    rows.to_csv(OUT / "resumo.csv", index=False)


if __name__ == "__main__":
    main()
