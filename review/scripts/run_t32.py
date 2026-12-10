"""Run the reduced T32 protocol and compare seed 7 with the archived seed 42."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "review/results/T32-contingencia"
CONFIG = ROOT / "sac/u_cmdp/GRU/config.json"
REFERENCE = ROOT / "paper/train/u_cmdp/GRU/tar_tou/audit_training.csv"
MONTHLY = ROOT / "review/results/matriz-completa/run-001/mensal.csv"
EPISODES = {"curto": 20, "completo": 80}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def train(folder, *, resumable=False):
    sys.path.insert(0, str(ROOT))
    import torch
    from sac.common.trainer import train_tariff

    os.environ["RUN_SEED"] = "7"
    print("Dispositivo:", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU", flush=True)
    train_tariff(folder, "GRU", "u_cmdp", "tar_tou", out_dir=folder/"treino",
                 audit_every=1, resumable=resumable)


def compare_validation(folder, episodes):
    import pandas as pd

    columns = ["episode", "eval_mean_reward"]
    reference = pd.read_csv(REFERENCE, usecols=columns).set_index("episode")
    current = pd.read_csv(folder/"treino/audit_training.csv", usecols=columns).set_index("episode")
    paired = pd.concat([reference.eval_mean_reward.rename("seed42"),
                        current.eval_mean_reward.rename("seed7")], axis=1).reindex(range(episodes))
    if paired.isna().any().any() or set(current.index) != set(range(episodes)):
        raise ValueError("Validações incompletas; confira audit_training.csv.")
    paired["delta_7_menos_42"] = paired.seed7 - paired.seed42
    paired.to_csv(folder/"validacao.csv")
    return paired.loc[15:19].mean().to_dict()


def compare_months(folder):
    import pandas as pd
    import torch
    from tqdm import tqdm
    from full_review import evaluate_cell, SCENARIOS

    torch.set_num_threads(1)
    keys = ["scenario", "mode"]
    ref = pd.read_csv(MONTHLY, dtype={"seed": str})
    ref = ref.query("method == 'u_cmdp' and architecture == 'GRU' and tariff == 'tar_tou' and seed == '42'")
    dst = folder/"mensal-seed7"
    with tqdm(total=2*len(SCENARIOS), desc="Teste mensal da seed 7", unit="traj") as bar:
        evaluate_cell(("u_cmdp","GRU","tar_tou","7"), checkpoint=folder/"treino/best.pt",
                      destination=dst, progress=bar)
    new = pd.DataFrame([json.loads(f.read_text())["summary"] for f in dst.glob("*.json")])
    cols = ["total_cost", "import_kwh", "export_kwh", "steps"]
    paired = ref[keys+cols].merge(new[keys+cols], on=keys, validate="one_to_one",
                                  suffixes=("_42","_7"), how="outer")
    expected = {(s,m) for s in SCENARIOS for m in ("raw","safe")}
    if (set(paired[keys].itertuples(index=False,name=None)) != expected or
            paired.isna().any().any() or not paired.steps_7.eq(paired.steps_42).all()):
        raise ValueError("Janelas incompatíveis entre as seeds.")
    for seed in ("42","7"):
        paired[f"violacao_kwh_{seed}"] = paired[f"import_kwh_{seed}"] + paired[f"export_kwh_{seed}"]
    for metric in ("total_cost","violacao_kwh"):
        paired[f"{metric}_delta"] = paired[f"{metric}_7"] - paired[f"{metric}_42"]
    paired.to_csv(folder/"teste_pareado.csv", index=False)
    return {key: paired.loc[paired["mode"]==mode,[f"{metric}_{s}" for s in ("42","7","delta")]].mean().to_dict()
            for mode,metric,key in [("safe","total_cost","custo_safe_eur_medio_mensal"),
                                    ("raw","violacao_kwh","violacao_raw_kwh_media_mensal")]}


def stop_tree(proc):
    if os.name == "nt":
        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"], check=proc.poll() is None)
    else:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def main():
    parser = argparse.ArgumentParser(description="T32: CMDP–GRU, tar_tou, seed 7 versus 42.")
    parser.add_argument("--modo", choices=EPISODES, default="curto",
                        help="curto: 20 episódios e teto de 1 h (padrão); completo: 80 e teste mensal")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        train(args.worker)
        return 0
    mode = args.modo
    episodes = EPISODES[mode]
    for path in [CONFIG, REFERENCE] + ([MONTHLY] if mode == "completo" else []):
        if not path.is_file():
            parser.error(f"Arquivo necessário ausente: {path}")
    folder = RESULTS / (datetime.now().strftime("%Y%m%d-%H%M%S-%f")+"-"+mode)
    folder.mkdir(parents=True)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    cfg["train"].update(seed=7, train_episodes=episodes)
    save(folder/"config.json",cfg)
    print(f"T32 {mode} | {episodes} episódios | seed 7 | referência 42\nSaída: {folder}", flush=True)
    started = time.monotonic()
    status = {"modo":mode, "estado":"em_execucao", "episodios_previstos":episodes}
    save(folder/"estado.json",status)
    kwargs = {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=="nt" else {"start_new_session":True}
    proc = subprocess.Popen([sys.executable,"-u",__file__,"--worker",str(folder)], cwd=ROOT, **kwargs)
    try:
        code = proc.wait(timeout=3600 if mode=="curto" else None)
        if code:
            raise RuntimeError(f"O treinador encerrou com código {code}.")
        summary = {"media_validacao_ep15_19":compare_validation(folder,episodes)}
        if mode == "completo":
            summary.update(compare_months(folder))
        save(folder/"resumo.json",summary)
        print(json.dumps(summary, indent=2), flush=True)
        status["estado"] = "concluido"
        return 0
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        if proc.poll() is None:
            stop_tree(proc)
        status["estado"] = "limite_1h" if isinstance(exc,subprocess.TimeoutExpired) else "interrompido"
        return 124 if status["estado"] == "limite_1h" else 130
    except Exception as exc:
        status.update(estado="falhou", erro=str(exc))
        raise
    finally:
        status["segundos"] = round(time.monotonic()-started,1)
        last = folder/"treino/last_meta.json"
        if last.exists():
            try:
                status["ultimo_episodio_validado"] = json.loads(last.read_text())["episode"]
            except (ValueError, KeyError):
                pass  # Interruption during checkpoint write.
        save(folder/"estado.json",status)
        print(f"{status['estado']} | {status['segundos']} s | {folder}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
