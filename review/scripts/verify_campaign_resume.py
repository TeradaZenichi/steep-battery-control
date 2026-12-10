"""Interrupt after an actor update and compare a resumed T27 pilot against a continuous one."""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def worker(folder, cut):
    from run_campaign import configuration, save
    from sac.common.trainer import train_tariff
    cfg, _, tariff = configuration("T27")
    cfg["train"].update(days=1,train_episodes=3,eval_workers=1,buffer_size=2048,batch_size=32,
                        update_every_steps=32,actor_update_every=64)
    cfg["val"] = [dict(cfg["val"][0],days=1)]
    save(folder/"config.json",cfg)
    if cut:
        original = Path.replace
        def interrupt(self, target):
            result = original(self,target)
            if Path(target).name == "resume.pt" and len((folder/"treino/audit_training.csv").read_text().splitlines())==3:
                print("INTERRUPTION",flush=True)
                raise SystemExit(77)
            return result
        Path.replace = interrupt
    os.environ["RUN_SEED"]="42"
    train_tariff(folder,"GRU","T27",tariff,out_dir=folder/"treino",audit_every=1,resumable=True)


if __name__=="__main__":
    if len(sys.argv)>1:
        worker(Path(sys.argv[1]),len(sys.argv)>2)
    else:
        import pandas as pd
        import torch
        from run_campaign import ROOT
        with TemporaryDirectory(dir=ROOT/"review/results") as temp:
            base=Path(temp)
            for name,cut in [("retomado",True),("retomado",False),("continuo",False)]:
                p=base/name
                p.mkdir(exist_ok=True)
                code=subprocess.call([sys.executable,__file__,str(p)]+(["cut"] if cut else []))
                assert code == (77 if cut else 0),code
            for name in ("retomado","continuo"):
                p=base/name/"treino"
                df=pd.read_csv(p/"audit_training.csv")
                assert list(df.episode)==[0,1,2] and df.n_actor_updates.iloc[-1]>0
            a,b=[torch.load(base/n/"treino/last.pt",map_location="cpu",weights_only=True) for n in ("retomado","continuo")]
            diff=max((a["actor"][k]-v).abs().max().item() for k,v in b["actor"].items() if v.is_floating_point())
            print("MAX_ACTOR_DIFF",diff)
            assert diff<1e-5
