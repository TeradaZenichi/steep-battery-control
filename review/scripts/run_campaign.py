"""Sequential, restartable training and evaluation of review tasks T23 to T32."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time

from filelock import FileLock
from run_t32 import compare_validation, save, stop_tree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "review/results/campanha-completa/run-001"
MATRIX = ROOT / "review/results/matriz-completa/run-001/mensal.csv"
SOURCE = Path("paper/train/u_cmdp/GRU/tar_sw/best.pt")
TASKS = [f"T{i}" for i in range(23,33)]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def configuration(task):
    method = {"T28":"u_cmdp_ft","T31":"u_penalty"}.get(task,"u_cmdp")
    cfg = read(ROOT / "sac" / method / "GRU/config.json")
    train = cfg["train"]
    review = cfg["review"] = {}
    tariff = "tar_tou" if task=="T32" else "tar_sw"
    if task in TASKS[:5]:
        train.update(train_episodes=10, warmup_episodes=1, actor_update_start_episode=1)
        source = ROOT / SOURCE
        review.update(initial_checkpoint=SOURCE.as_posix(), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        cost = train["cmdp"]["costs"]["ev"]
        if task=="T24":
            review["fixed_lambda"] = True
        if task=="T25":
            ep = read(source.with_name("best_meta.json"))["episode"]
            with source.with_name("audit_training.csv").open() as f:
                estimates = [float(r["ev_q_cost_pi_pos_mean"]) for r in csv.DictReader(f)
                             if ep-4 <= int(r["episode"]) <= ep]
            if len(estimates) != 5:
                raise ValueError("Calibração requer cinco episódios de treinamento.")
            cost["budget"] = statistics.median(estimates)
        if task=="T26":
            cost["lambda_max"] = 20.0
        if task=="T27":
            review["max_cost_critics"] = True
    elif task=="T28":
        train["bc_init"] = None
    elif task=="T29":
        bc = Path("paper/train/supervised/GRU/tar_sw/best.pt")
        train["bc_init"] = bc.as_posix()
        review["bc_sha256"] = hashlib.sha256((ROOT/bc).read_bytes()).hexdigest()
    elif task=="T30":
        train["n_step"] = 1
    elif task=="T31":
        review["remove_grid_penalty"] = True
    elif task=="T32":
        train.update(seed=7, train_episodes=20)
    return cfg, method, tariff


def clock_t32(folder, stop):
    """Reserve small blocks before using them, including across abrupt restarts."""
    path = folder/"relogio.json"
    used = read(path)["segundos"] if path.exists() else 0
    while used < 3600:
        block = min(5,3600-used)
        start = time.monotonic()
        save(path, {"segundos":used+block})
        if stop.wait(block):
            save(path, {"segundos":min(3600,used+time.monotonic()-start)})
            return
        used += block
    print("T32: limite acumulado de uma hora atingido.", flush=True)
    if os.name == "nt":
        subprocess.run(["taskkill","/PID",str(os.getpid()),"/T","/F"])
    else:
        os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(124)


def monthly(task, folder, method):
    import pandas as pd
    import torch
    from tqdm import tqdm
    from full_review import SCENARIOS, evaluate_cell

    torch.set_num_threads(1)
    dst = folder/"janelas"
    with tqdm(total=48, desc=f"{task} teste raw/safe", unit="traj") as bar:
        evaluate_cell((method,"GRU","tar_sw","42"), checkpoint=folder/"treino/best.pt",
                      destination=dst,progress=bar)
    data = pd.DataFrame([read(f)["summary"] for f in sorted(dst.glob("*.json"))])
    keys = ["scenario","mode"]
    expected = {(s,m) for s in SCENARIOS for m in ("raw","safe")}
    if len(data)!=48 or set(data[keys].itertuples(index=False,name=None))!=expected:
        raise ValueError("Faltam trajetórias mensais.")
    data.to_csv(folder/"mensal.csv",index=False)
    if task in TASKS[1:5]:
        controls = {"T23":pd.read_csv(OUT/"T23/mensal.csv")}
    else:
        archive = pd.read_csv(MATRIX, dtype={"seed":str})
        archive = archive.query("architecture=='GRU' and tariff=='tar_sw' and seed=='42'")
        methods = ["u_cmdp","u_cmdp_ft"] if task in ("T28","T29") else [method]
        controls = {m:archive[archive.method==m] for m in methods}
    metrics = ["total_cost","import_kwh","export_kwh","risk_return_start","short_departures",
               "reserve_deficit_kwh","intervention_fraction"]
    pairs = []
    for name,control in controls.items():
        frame = data[keys+metrics].merge(control[keys+metrics],on=keys,how="left",
                                         validate="one_to_one",suffixes=("","_controle"))
        if frame["total_cost_controle"].isna().any():
            raise ValueError(f"Controle incompleto: {name}")
        for metric in metrics:
            frame[metric+"_delta"] = frame[metric]-frame[metric+"_controle"]
        frame["controle"] = name
        pairs.append(frame)
    pd.concat(pairs).to_csv(folder/"pares.csv",index=False)


def run_task(task):
    folder = OUT/task
    folder.mkdir(exist_ok=True,parents=True)
    cfg, method, tariff = configuration(task)
    config_file = folder/"config.json"
    if config_file.exists() and read(config_file)!=cfg:
        raise ValueError(f"{task}: configuração mudou desde a primeira execução.")
    save(config_file,cfg)
    if (folder/"estado.json").exists() and read(folder/"estado.json")["estado"] in ("concluido","limite_1h"):
        print(f"{task}: já encerrada.",flush=True)
        return
    save(folder/"estado.json", {"estado":"treinando"})
    if not (folder/"treino/.train_done").exists():
        stop = threading.Event()
        timer = None
        if task=="T32":
            timer = threading.Thread(target=clock_t32,args=(folder,stop),daemon=True)
            timer.start()
        try:
            from sac.common.trainer import train_tariff
            os.environ["RUN_SEED"] = str(cfg["train"]["seed"])
            train_tariff(folder,"GRU",task,tariff,out_dir=folder/"treino",audit_every=1,resumable=True)
        finally:
            stop.set()
            if timer:
                timer.join()
    save(folder/"estado.json", {"estado":"avaliando"})
    if task=="T32":
        save(folder/"resumo.json", compare_validation(folder,20))
    else:
        monthly(task,folder,method)
    save(folder/"estado.json", {"estado":"concluido"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plano",action="store_true",help="mostrar configurações sem iniciar a GPU")
    parser.add_argument("--worker",choices=TASKS,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.plano:
        for task in TASKS:
            cfg, method, tariff = configuration(task)
            print(task,method,"GRU",tariff,"seed",cfg["train"]["seed"],"|",cfg["train"]["train_episodes"],"episódios")
        return
    OUT.mkdir(parents=True,exist_ok=True)
    if args.worker:
        with FileLock(OUT/"worker.lock",timeout=0):
            run_task(args.worker)
        return
    with FileLock(OUT/"campaign.lock",timeout=0):
        # Validate dependencies before spending GPU hours on the first arm.
        if not MATRIX.is_file():
            raise FileNotFoundError(MATRIX)
        from run_t32 import REFERENCE
        if not REFERENCE.is_file():
            raise FileNotFoundError(REFERENCE)
        for task in TASKS:
            configuration(task)
        print(f"Campanha T23–T32 | saída: {OUT}",flush=True)
        for i,task in enumerate(TASKS,1):
            print(f"[{i}/{len(TASKS)}] {task}",flush=True)
            folder = OUT/task
            timer = folder/"relogio.json"
            limit = None
            if task=="T32" and not (folder/"treino/.train_done").exists():
                remaining = 3600-(read(timer)["segundos"] if timer.exists() else 0)
                if remaining<=0:
                    save(folder/"estado.json",{"estado":"limite_1h"})
                    print("T32 parcial: orçamento já consumido.",flush=True)
                    continue
                limit = remaining
            kwargs = {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=="nt" else {"start_new_session":True}
            proc = subprocess.Popen([sys.executable,"-u",__file__,"--worker",task],cwd=ROOT,**kwargs)
            try:
                code = proc.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                if (folder/"treino/.train_done").exists():
                    code = proc.wait()  # Only the paired CSV remains.
                else:
                    stop_tree(proc)
                    save(timer,{"segundos":3600})
                    code = 124
            except KeyboardInterrupt:
                if proc.poll() is None:
                    stop_tree(proc)
                raise
            if code and task=="T32" and timer.exists() and read(timer)["segundos"]>=3600 and not (OUT/task/"treino/.train_done").exists():
                save(OUT/task/"estado.json",{"estado":"limite_1h"})
                print("T32 parcial: teto de treino atingido.",flush=True)
            elif code:
                raise SystemExit(f"{task} saiu com código {code}. Corrija a falha e repita o comando para retomar.")
        print("Fim da campanha. Consulte estado.json em cada tarefa.",flush=True)


if __name__=="__main__":
    main()
