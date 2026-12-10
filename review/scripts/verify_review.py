"""Verify source manifests, pilot and baseline references, and linked-month control."""
import argparse
import json

from run_review import ROOT, RESULTS, directory, fingerprint, pd, np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="run-001")
    run = parser.parse_args().run
    hashes = {}

    def digest(path):
        if path not in hashes:
            hashes[path] = fingerprint(path)
        return hashes[path]

    traces = 0
    manifests = sorted(RESULTS.glob(f"T*/{run}/manifest.json"))
    assert len(manifests) == 13
    for manifest in manifests:
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        for name, value in meta["inputs_sha256"].items():
            assert digest(ROOT/name) == value, name
        for name, value in meta.get("outputs_sha256", {}).items():
            assert digest(manifest.parent/name) == value, name
        for entry in meta.get("outputs", []):
            assert digest(manifest.parent/entry["trace"]) == entry["sha256"]
            traces += 1
    assert traces == 38
    paths = {p.parent.parent.name:p.parent for p in manifests}
    core = pd.read_csv(paths["T12-rede"]/"reference.csv")
    assert len(core) == 24 and core["pass"].all()
    assert pd.read_csv(paths["T11-piloto"]/"summary.csv")["pass"].all()
    refs = pd.read_csv(paths["T14-referencias"]/"summary.csv")
    checks = []
    for row in refs.itertuples():
        if row.method not in ("RB","RBS") or row.mode != "safe":
            continue
        source = ROOT/f"paper/ablation/test/baselines/{row.method}/tar_sw/summary_monthly.csv"
        original = pd.read_csv(source).set_index("scenario").loc[row.scenario]
        delta = row.total_cost_eur + original.reward
        checks.append({"method":row.method,"scenario":row.scenario,"delta_eur":delta,
                       "tolerance_eur":0.01,"pass":abs(delta)<=0.01,"reference_sha256":digest(source)})
    assert len(checks) == 4 and all(r["pass"] for r in checks)
    pd.DataFrame(checks).to_csv(paths["T14-referencias"]/"reference.csv", index=False)
    base = pd.read_csv(paths["T11-piloto"]/"u_cmdp_test_cy_01_safe_original.csv.gz")
    linked = pd.read_csv(paths["T20-meses-continuos"]/"u_cmdp_test_cy_01_safe_linked_jan_feb.csv.gz")
    january = linked[linked.time.str.startswith("2000-01")]
    pd.testing.assert_frame_equal(january.reset_index(drop=True), base, check_exact=True)
    assert linked.time.str.startswith("2000-02").sum() == 29*288
    fixed = pd.read_csv(paths["T15-teacher"]/"janelas.csv")
    assert (fixed.archive_infeasible == (fixed.departure_contradictions > 0)).all()
    archive = pd.read_csv(paths["T08-pares"]/"mensal.csv")
    assert len(archive) == 6048 and archive.seed.nunique() == 3
    for name, expected in [("T12-rede",8),("T14-referencias",12),("T16-PV",8),
                           ("T17-rede-restrita",16),("T18-conexao-EV",8),("T20-meses-continuos",2)]:
        data = pd.read_csv(paths[name]/"summary.csv")
        assert len(data) == expected and np.isfinite(data.total_cost_eur).all()
    ev = directory("T13-risco-EV",run)
    critics = json.loads((ev/"critic_manifest.json").read_text())
    for k, name in [("summary_sha256","summary.csv"),("critics_sha256","critics_raw.csv")]:
        assert digest(ev/name) == critics[k]
    assert digest(ev/"partidas.csv") == json.loads((ev/"departures_manifest.json").read_text())["output_sha256"]
    print(f"{traces} trajectories, {len(core)} SAC checks, 4 rule checks, identical January prefix.")


if __name__ == "__main__":
    main()
