"""Treino independente de 80 episódios do CMDP–GRU em tar_tou, seed 7."""
import json
from filelock import FileLock
from run_t32 import CONFIG, MONTHLY, REFERENCE, ROOT, compare_months, compare_validation, save, train

OUTPUT = ROOT / "review/results/T32-completo/run-001"


def main():
    for path in (CONFIG, MONTHLY, REFERENCE):
        if not path.is_file():
            raise FileNotFoundError(path)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    cfg["train"].update(seed=7, train_episodes=80, bc_init=None)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with FileLock(OUTPUT/"run.lock", timeout=0):
        config_file = OUTPUT/"config.json"
        if config_file.exists() and json.loads(config_file.read_text(encoding="utf8")) != cfg:
            raise ValueError("A configuração salva difere da configuração atual.")
        save(config_file, cfg)
        result = OUTPUT/"resumo.json"
        print(f"CMDP–GRU | tar_tou | seed 7 | 80 episódios\nSaída: {OUTPUT}", flush=True)
        if not result.exists():
            if not (OUTPUT/"treino/.train_done").exists():
                train(OUTPUT, resumable=True)
            summary = {"media_validacao_ep15_19": compare_validation(OUTPUT, 80)}
            summary.update(compare_months(OUTPUT))
            save(result, summary)
        print(result.read_text(encoding="utf8"), flush=True)


if __name__ == "__main__":
    main()
