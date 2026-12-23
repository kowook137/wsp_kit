"""Acceptance 1 (BRIEF §11.4): reproduce the C10 agent-B repair with the kit. Same base + same patch -> identical
tensors, and identical per-episode holdout outcomes (testbed, holdout r1/r5/r10, n=200) as the original evaluation.
usage: python scripts/accept_reproduce_c10b.py [--n 200]   (reads wap_pih / wap_repair_ws read-only)"""
import argparse, json, pathlib, shutil, sys, os
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch

WAP = pathlib.Path("/home/wook/Airlab/weight_as_policy/wap_pih")
BASE = WAP / "runs/c/models_dagger/ode_r1_n20_dag_seed4/final.pt"
PATCH = WAP / "runs/p3/cell_9ea81c/patch_v13.py"
FINAL = WAP / "runs/p3/cell_9ea81c/FINAL.pt"
WS = pathlib.Path("/home/wook/Airlab/weight_as_policy/wap_repair_ws/cell_9ea81c")     # the patch imports its helper scripts
ORIG = WAP / "runs/c/eval_c2_local/agentB.json"
ORIG_BASE = WAP / "runs/c/eval_c2_local/base.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); a = ap.parse_args()
    from wsp_kit.core.adapter import get_adapter
    from wsp_kit.core.store import ModelStore
    from wsp_kit.core.episode import Layout
    from testbed.pih_sim.cell import LAYOUT
    out = ROOT / "runs" / "accept1"; out.mkdir(parents=True, exist_ok=True)
    rep = {}
    ad = get_adapter("ode")
    sd, meta = ad.import_checkpoint(BASE, layout=Layout.from_json(LAYOUT), strip_stats=True)
    if not (out / "store").exists():
        st = ModelStore.create(out / "store", sd, meta)
        ws = out / "ws_copy"; shutil.copytree(WS, ws, ignore=shutil.ignore_patterns("probes", "renders", "models", "evals"))
        for p in ws.rglob("*"):
            os.chmod(p, 0o755 if p.is_dir() else 0o644)
        st.apply_patch(PATCH, "base", "v13", cap=ad.ext_cap(sd), cwd=ws)
    st = ModelStore(out / "store")
    F = torch.load(FINAL, weights_only=True); v = st.load("v13")
    rep["tensors_identical"] = set(F) == set(v) and all(torch.equal(F[k], v[k]) for k in F)
    rep["n_tensors"] = len(F); rep["added_params"] = st.record("v13")["check"]["added_params"]
    print("tensors identical:", rep["tensors_identical"], flush=True)
    jf = out / "judge.json"
    from testbed.pih_sim import judge
    judge.main(["--store", str(out / "store"), "--models", "base,v13", "--scenarios", "r1,r5,r10", "--n", str(a.n), "--out", str(jf)])
    J = json.loads(jf.read_text()); O = json.load(open(ORIG)); OB = json.load(open(ORIG_BASE))
    for ring in ("r1", "r5", "r10"):
        for m, ref in (("v13", O), ("base", OB)):
            mine = [p[1] for p in J[f"{m}|{ring}|holdout|0:{a.n}"]["per"]]
            orig = [p[0] for p in ref[f"holdout/{ring}|200"]["per"]][:a.n]
            rep[f"{m}/{ring}"] = dict(success=sum(o == "success" for o in mine) / a.n, orig_success=sum(o == "success" for o in orig) / a.n,
                                      same_outcomes=sum(x == y for x, y in zip(mine, orig)), n=a.n)
            print(m, ring, rep[f"{m}/{ring}"], flush=True)
    (out / "REPORT.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
