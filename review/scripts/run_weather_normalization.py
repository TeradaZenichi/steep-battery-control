"""R1.2: retrain one CMDP-GRU policy with weather bounds fitted on training rows."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from tqdm import tqdm

from run_t32 import ROOT, CONFIG, MONTHLY, save

sys.path.insert(0, str(ROOT))
from reinforcement.sac_cmdp.utils.episode import EpisodeGen
from sac.common.trainer import train_tariff
from full_review import evaluate_cell, SCENARIOS

OUT = ROOT / "review/results/weather-normalization/run-001"
CELL = ("u_cmdp", "GRU", "tar_sw", "42")


def freeze(name, value):
    path = OUT / name
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != value:
        raise ValueError(f"Existing run has different {name}")
    save(path, value)
    return path


def prepare():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    params = json.loads((ROOT / "data/parameters.json").read_text(encoding="utf8"))
    bounds = params["general"]["state_normalization"]
    generator = EpisodeGen(cfg, ROOT / "data", seed=42)
    frames, counts = [], {}
    for key, df in (("cy", generator.df_cy), ("wy", generator.df_wy)):
        starts = generator._valid(key)
        edges = np.zeros(len(df) + 1, dtype=int)
        np.add.at(edges, df.index.searchsorted(starts), 1)
        np.add.at(edges, df.index.searchsorted(starts + generator.duration), -1)
        selected = df.loc[edges.cumsum()[:-1] > 0, list(bounds)]
        for start, end in generator.eval_windows[key]:
            assert not ((selected.index >= start) & (selected.index < end)).any()
        if selected.empty or selected.isna().any().any():
            raise ValueError(f"Invalid weather observations in {key}")
        frames.append(selected)
        counts[key] = len(selected)
    data = pd.concat(frames)
    for key in bounds:
        scale = 10 if key in ("drybulb_C", "dni_Wm2", "dhi_Wm2", "Global Horizontal Radiation") else 1
        bounds[key] = dict(min=math.floor(data[key].min()*scale)/scale,
                           max=math.ceil(data[key].max()*scale)/scale)
    parameters = freeze("parameters.json", params)
    cfg["review"] = {"weather_parameters_sha256": hashlib.sha256(parameters.read_bytes()).hexdigest()}
    freeze("config.json", cfg)
    freeze("fit.json", dict(rows=counts, minimum=data.min().to_dict(), maximum=data.max().to_dict(), bounds=bounds))
    return parameters


def run():
    parameters = prepare()
    os.environ["RUN_SEED"] = "42"
    train = OUT / "training"
    if not (train / ".train_done").exists():
        print("Training CMDP-GRU, seed 42, tar_sw on", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU", flush=True)
        train_tariff(OUT, "GRU", "u_cmdp", "tar_sw", out_dir=train, resumable=True,
                     audit_every=1, parameters_path=parameters)
    torch.set_num_threads(1)
    with tqdm(total=48, desc="Frozen monthly tests") as bar:
        evaluate_cell(CELL, checkpoint=train/"best.pt", destination=OUT/"windows", progress=bar,
                      parameters_path=parameters)
    rows = [json.loads(p.read_text())["summary"] for p in (OUT/"windows").glob("*.json")]
    current = pd.DataFrame(rows)
    original = pd.read_csv(MONTHLY).query("method=='u_cmdp' and architecture=='GRU' and tariff=='tar_sw' and seed=='42'").copy()
    keys = ["scenario", "mode"]
    metrics = ["total_cost", "violation_kwh", "short_departures"]
    for frame in (current, original):
        frame["violation_kwh"] = frame.import_kwh + frame.export_kwh
        assert len(frame) == 48 and set(frame[keys].itertuples(index=False,name=None)) == {
            (scenario,mode) for scenario in SCENARIOS for mode in ("raw","safe")}
    assert set(current.checkpoint_sha256) == {hashlib.sha256((train/"best.pt").read_bytes()).hexdigest()}
    pairs = original[keys+metrics].merge(current[keys+metrics], on=keys, validate="one_to_one",
                                         suffixes=("_original","_training_only"))
    for metric in metrics:
        pairs[metric+"_difference"] = pairs[metric+"_training_only"] - pairs[metric+"_original"]
    pairs.to_csv(OUT/"paired_months.csv", index=False)
    pairs.groupby("mode").mean(numeric_only=True).to_csv(OUT/"summary.csv")
    print("Completed. Results in", OUT, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT/"run.lock", timeout=0):
        run()
