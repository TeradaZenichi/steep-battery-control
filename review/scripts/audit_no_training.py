"""Build submission, split, numerical and paper-table evidence without fitting models."""
import difflib
import hashlib
import json
import os
import platform
import subprocess
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from frozen import ROOT, PARAMS, SCENARIOS, read, np, pd, torch
from reinforcement.sac_cmdp.utils.episode import EpisodeGen
from reinforcement.sac_cmdp.utils.replay import _Shard
from reinforcement.sac_cmdp.utils.cmdp import ev_deficit_cost
from models.GRU.model import load_actor

OUT = ROOT / "review/results/auditoria-sem-treino/run-001"
PACKAGE = ROOT / ".old/paper-first-version/paper-results"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT/name,index=False)


def inventory():
    rows = []
    for r in pd.read_csv(PACKAGE/"PACKAGE_MANIFEST.csv").itertuples():
        p = PACKAGE/r.filename
        digest = sha(p) if p.exists() else None
        rows.append(dict(file=r.filename, expected_sha256=r.sha256, local_sha256=digest,
                         matched=digest==r.sha256, present=p.exists()))
    save("pacotes.csv",rows)
    manifest = pd.read_csv(PACKAGE/"SOURCE_MANIFEST.csv")
    rows = []
    for r in manifest[manifest.role=="model_weights"].itertuples():
        path = ROOT/r.source_path
        rows.append(dict(path=r.source_path,sha256=sha(path),expected=r.sha256))
    assert len(rows)==141 and all(r["sha256"]==r["expected"] for r in rows)
    save("checkpoints.csv",rows)
    with ZipFile(PACKAGE/"manuscript-source.zip") as z:
        archived = z.read("main_short.tex").decode("utf-8-sig").splitlines(keepends=True)
    current = (ROOT/"review/paper.tex").read_text(encoding="utf-8-sig").splitlines(keepends=True)
    (OUT/"manuscrito.diff").write_text("".join(difflib.unified_diff(
        [s.rstrip("\r\n")+"\n" for s in archived],current,"main_short.tex","review/paper.tex")),encoding="utf8")
    snap = torch.load(ROOT/rows[0]["path"],map_location="cpu")
    rl = torch.load(ROOT/"paper/train/u_cmdp/GRU/tar_sw/best.pt",map_location="cpu")
    info = dict(head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                tag_verified_via_github="560a39a53a0fae676488cb613b16bfa85bcb1292",
                cpu_logical=os.cpu_count(), platform=platform.platform(), python=platform.python_version(),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                checkpoint_rl_keys=list(rl),bc_top_level_count=len(snap),
                audits=len(list((ROOT/"paper/train").rglob("audit_training.csv"))),
                configs=len(list((ROOT/"sac").glob("u_*/*/config.json"))))
    (OUT/"inventario.json").write_text(json.dumps(info,indent=2),encoding="utf8")


def splits():
    cfg = read(ROOT/"sac/u_cmdp/GRU/config.json")
    generator = EpisodeGen(cfg, ROOT/"data")
    frames, extrema, windows, candidates, identical = {}, [], [], [], []
    step = pd.Timedelta(minutes=5)
    for archcfg in (ROOT/"sac").glob("u_*/*/config.json"):
        other = read(archcfg)
        assert (other["val"],other["test"],other["train"]["days"]) == (cfg["val"],[],7)
    for path in sorted((ROOT/"data").glob("Simulation*.csv")):
        df = pd.read_csv(path,sep=";",parse_dates=["timestamp"],dayfirst=True,index_col="timestamp")
        assert df.index.is_unique and (df.index.to_series().diff().dropna()==step).all()
        frames[path.stem] = df
        for col, limits in read(PARAMS)["general"]["state_normalization"].items():
            extrema.append(dict(dataset=path.name,feature=col,minimum=df[col].min(),
                                maximum=df[col].max(),fixed_min=limits["min"],fixed_max=limits["max"]))
        key = path.name.split("_")[1].lower()
        if "_Cur_" in path.name:
            starts = generator._valid(key)
            active = np.ones(len(starts),dtype=bool)
            history = np.zeros(len(starts),dtype=bool)
            for lo,hi in generator.eval_windows[key]:
                active &= ~((starts<hi)&(starts+generator.duration>lo))
                # Any 7-day lag referenced by any step of this training episode.
                lagstart = starts - pd.Timedelta(days=7)
                history |= ((lagstart<hi)&(lagstart+generator.duration>lo))
            assert active.all()
            candidates.append(dict(stream=key, candidates=len(starts),overlap_episode=int((~active).sum()),
                                   overlap_lag7=int(history.sum()),first_start=starts.min(),last_start=starts.max()))
        runs = cfg["val"] if "_Cur_" in path.name else SCENARIOS.values()
        for run in runs:
            if Path(run["dataset"]).name != path.name:
                continue
            lo=pd.Timestamp(run["date"])
            times=df.loc[(df.index>=lo)&(df.index<lo+pd.Timedelta(days=run["days"]))].index
            windows.append(dict(role="validation" if "_Cur_" in path.name else "test",dataset=path.name,
                                scenario=run["name"],first=times.min(),last=times.max(),steps=len(times),
                                soc_bess=run["soc"],nominal_days=run["days"]))
    for a,b in combinations(frames,2):
        for col in frames[a]:
            left,right=frames[a][col],frames[b][col]
            same=(left.eq(right)|(left.isna()&right.isna())).sum()
            identical.append(dict(first=a,second=b,feature=col,matching_steps=int(same),steps=len(left)))
    save("janelas.csv",windows)
    save("amostragem.csv",candidates)
    save("normalizacao.csv",extrema)
    save("comparacao_entradas.csv",identical)


def numerical():
    rows=[]
    def check(name, observed, expected):
        passed=bool(np.allclose(observed,expected,rtol=1e-5,atol=1e-6))
        rows.append(dict(test=name,observed=str(observed),expected=str(expected),passed=passed))
        assert passed,name
    shard=_Shard(200,1,1,"cpu",4,36,.999,["ev"])
    for i in range(45):
        shard.add([i],[0],1,[i+1],i==44,{"ev":2})
    check("36-step reward",shard.rews[0,0],sum(.999**i for i in range(36)))
    check("36-step risk",shard.costs["ev"][0,0],2*shard.rews[0,0])
    check("nonterminal bootstrap discount",shard.gamma_pows[0,0]*(1-shard.dones[0,0]),.999**36)
    check("terminal bootstrap discount",shard.gamma_pows[44,0]*(1-shard.dones[44,0]),0)
    check("terminal return",shard.rews[44,0],1)
    check("first bootstrap history",shard._seq([0],True).flatten(),[36]*4)
    check("last bootstrap history",shard._seq([44],True).flatten(),[45]*4)
    config=read(ROOT/"models/GRU/model.json")["actor"]
    config["parameters"]=str(PARAMS)
    actor=load_actor(config).eval()
    obs=torch.zeros(2,1,34)
    obs[:,:,12]=.5
    obs[:,:,13]=.4
    obs[1,:,14]=1
    obs[:,:,26]=.1
    with torch.inference_mode():
        lo,hi=actor._box(obs)
        check("active dimensions disconnected vs connected",((hi-lo)>1e-3).sum(-1).numpy(),[1,2])
        check("EV risk disconnected vs connected",ev_deficit_cost(obs).flatten().numpy(),[0,1])
        obs[:,:,11]=.5
        cmd=actor._pv_curtailment(obs,torch.zeros(2,2))
        # zero load, 5 kW PV, no storage: retain 2 kW for export.
        check("physical PV rule",cmd.flatten().numpy(),[.6,.6])
    save("verificacoes_numericas.csv",rows)


def tables():
    root=ROOT/"review/results"
    data=pd.read_csv(root/"T08-pares/run-001/mensal.csv")
    data["dataset"]=data.scenario.str.split("_").str[1]
    keys=["method","architecture","seed","tariff","mode","dataset"]
    annual=data.groupby(keys).agg(months=("scenario","nunique"),annual_cost=("total_cost","sum"),
        annual_violation_kwh=("grid_violation_kwh","sum"),monthly_mean_kwh=("grid_violation_kwh","mean"),
        worst_month_kwh=("grid_violation_kwh","max")).reset_index()
    assert annual.months.eq(12).all() and len(annual)==504
    save("totais_365_dias.csv",annual)
    costs=pd.read_csv(root/"T10-custos/run-001/mensal.csv")
    costs["cost_without_grid_penalty"]=costs.total_cost-costs.grid_penalty
    save("custos_com_sem_multa.csv",costs[["method","architecture","tariff","seed","scenario","mode",
        "total_cost","grid_penalty","cost_without_grid_penalty"]])


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    inventory()
    splits()
    numerical()
    tables()
