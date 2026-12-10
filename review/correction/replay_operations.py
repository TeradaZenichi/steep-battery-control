"""Recover the 24 monthly operating summaries for the affected policy."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))


def evaluate(window):
    import torch
    from reinforcement.sac_cmdp.utils.test_eval import _eval_run, _load_actor

    torch.set_num_threads(1)
    params = ROOT / "data/parameters.json"
    weights = ROOT / "paper/train/u_cmdp_shaped/MHA/tar_tou/best.pt"
    actor, _ = _load_actor("MHA", weights, json.loads((ROOT / "models/MHA/model.json").read_text()), params)
    with torch.inference_mode():
        metrics, _ = _eval_run(window, "tar_tou", actor, 96, json.loads(params.read_text(encoding="utf8")), "safe", save_operation=False)
    return dict(scenario=window["name"], checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), **metrics)


if __name__ == "__main__":
    from reinforcement.sac_cmdp.utils.test_eval import _default_monthly_runs
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate, _default_monthly_runs()))
    pd.DataFrame(rows).to_csv(OUT / "safe_monthly_replay.csv", index=False)
