"""CMDP ablations trained from scratch (run-002). Without --executar it only prints the plan.

Each arm uses the base CMDP-GRU configuration (tar_sw, seed 42, 80 episodes) with one change and
writes to review/results/campanha-completa/run-002/<arm>/. Before the monthly test, the evaluated
best.pt must differ by SHA-256 from the parent checkpoint and from every other arm.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "review/results/campanha-completa/run-002"
PARENT = ROOT / "paper/train/u_cmdp/GRU/tar_sw/best.pt"
RUN001 = ROOT / "review/results/campanha-completa/run-001"
HIGHER_BUDGET = 1.9836852058531746  # value used by run-001/T25 (higher-budget)
ARMS = {  # arm: (priority, change)
    "control": ("recomendado", {}),
    "fixed-multiplier": ("1", {"review.fixed_lambda": True, "train.cmdp.costs.ev.lambda_init": 10.0}),
    "higher-budget": ("2", {"train.cmdp.costs.ev.budget": HIGHER_BUDGET}),
    "conservative-risk": ("opcional", {"review.max_cost_critics": True}),
    "cmdp-no-grid-penalty": ("opcional", {"review.remove_grid_penalty": True}),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(arm):
    cfg = json.loads((ROOT / "sac/u_cmdp/GRU/config.json").read_text(encoding="utf8"))
    cfg["review"] = {}
    for key, value in ARMS[arm][1].items():
        node = cfg
        *path, last = key.split(".")
        for k in path:
            node = node[k]
        node[last] = value
    return cfg


def check_distinct(arm, best):
    digest = sha(best)
    if arm != "control" and digest == sha(PARENT):
        raise ValueError(f"{arm}: best.pt é o checkpoint-pai {digest[:12]}")
    others = {a: OUT / a / "treino/best.pt" for a in ARMS if a != arm}
    others.update({f"run-001/{p.parent.parent.name}": p for p in RUN001.glob("T2[4-7]/treino/best.pt")})
    for name, path in others.items():
        if path.is_file() and sha(path) == digest and not (arm == "control" and digest == sha(PARENT)):
            raise ValueError(f"{arm}: best.pt idêntico ao de {name} ({digest[:12]})")
    return digest


def run_arm(arm):
    from run_t32 import save
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=True)
    cfg = configuration(arm)
    if (folder / "config.json").exists() and json.loads((folder / "config.json").read_text()) != cfg:
        raise ValueError(f"{arm}: configuração mudou")
    save(folder / "config.json", cfg)
    if not (folder / "treino/.train_done").exists():
        from sac.common.trainer import train_tariff
        os.environ["RUN_SEED"] = str(cfg["train"]["seed"])
        train_tariff(folder, "GRU", arm, "tar_sw", out_dir=folder / "treino", audit_every=1, resumable=True)
    best = folder / "treino/best.pt"
    digest = check_distinct(arm, best)
    save(folder / "estado.json", {"estado": "avaliando", "best_sha256": digest,
                                  "igual_ao_pai": digest == sha(PARENT)})
    import pandas as pd
    from tqdm import tqdm
    from full_review import evaluate_cell
    from frozen import read
    with tqdm(total=48, desc=f"{arm} teste raw/safe", unit="traj") as bar:
        evaluate_cell(("u_cmdp", "GRU", "tar_sw", "42"), checkpoint=best, destination=folder / "janelas", progress=bar)
    rows = [read(f)["summary"] for f in sorted((folder / "janelas").glob("*.json"))]
    if len(rows) != 48:
        raise ValueError("Faltam trajetórias mensais")
    pd.DataFrame(rows).to_csv(folder / "mensal.csv", index=False)
    save(folder / "estado.json", {"estado": "concluido", "best_sha256": digest, "igual_ao_pai": digest == sha(PARENT)})


def plan():
    base = configuration("control")
    for arm, (prio, change) in ARMS.items():
        cfg = configuration(arm)
        t = cfg["train"]
        print(f"{arm:22s} prioridade={prio:11s} episódios={t['train_episodes']} warmup={t['warmup_episodes']} "
              f"seed={t['seed']} safety={t['safety']} | mudança={change or 'nenhuma (retreino do base)'} "
              f"| saída={(OUT / arm / 'treino').relative_to(ROOT)}")
        assert cfg["train"]["train_episodes"] == 80 and "initial_checkpoint" not in cfg["review"]
        assert set(json.dumps(cfg, sort_keys=True)) and (arm == "control") == (cfg == base)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executar", nargs="+", choices=list(ARMS), help="braços a treinar (exige aprovação)")
    a = p.parse_args()
    if not a.executar:
        plan()
        return
    for arm in a.executar:
        print(f"== {arm}", flush=True)
        run_arm(arm)


if __name__ == "__main__":
    main()
