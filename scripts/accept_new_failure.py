"""Acceptance 2 (BRIEF §11.4/11.8): judge a finished real-environment-emulation job on held-out episodes (the role of
humans / operating metrics) and assemble its report: target cell success + takt, retention in the original cell,
cost (episodes, batches, $, human), KB usage, the agent's diagnosis and the KB draft.
usage: python scripts/accept_new_failure.py <job> --scenario r1+z=-0.02 [--n 100]"""
import argparse, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("job"); ap.add_argument("--scenario", required=True); ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    from wsp_kit.runner.jobcli import collect
    from wsp_kit.core.requests import RequestQueue
    from testbed.pih_sim import judge
    jd = ROOT / "runs" / "jobs" / a.job
    col = collect(a.job); sub = col["submitted"] or "base"
    models = "base" if sub == "base" else f"base,{sub}"
    jf = jd / "judge.json"
    judge.main(["--store", str(jd / "store"), "--models", models, "--scenarios", f"{a.scenario},r1", "--n", str(a.n), "--out", str(jf)])
    J = json.loads(jf.read_text())
    from wsp_kit.core.metrics import summarize, paired
    res = {}
    for sc in (a.scenario, "r1"):
        for m in models.split(","):
            per = J[f"{m}|{sc}|holdout|0:{a.n}"]["per"]; res[f"{m}|{sc}"] = summarize([p[1] for p in per], [p[2] for p in per])
        if sub != "base":
            c = [p[1] for p in J[f"{sub}|{sc}|holdout|0:{a.n}"]["per"]]; b = [p[1] for p in J[f"base|{sc}|holdout|0:{a.n}"]["per"]]
            res[f"delta|{sc}"] = paired(c, b)
    drv = [json.loads(l) for l in (jd / "driver.jsonl").read_text().splitlines()] if (jd / "driver.jsonl").exists() else []
    ds = json.loads((jd / "driver_state.json").read_text()) if (jd / "driver_state.json").exists() else {}
    q = RequestQueue(jd)
    rep = dict(job=a.job, submitted=sub, holdout=res, cost=dict(robot=q.usage(), requests=[{k: r.get(k) for k in ("id", "model", "n", "state", "approved_by", "gate_override")} for r in q.all()],
                                                            llm_usd=round(ds.get("spent", 0.0), 2), llm_calls=len(drv), waited_for_robot_s=round(ds.get("waited_s", 0.0)),
                                                            turns=sum(d.get("num_turns") or 0 for d in drv)),
               kb_usage=col["kb_usage_logged"], kb_pending=col.get("kb_pending"), lineage=json.loads((jd / "store" / "models" / f"{sub}.json").read_text()) if sub != "base" else None)
    (jd / "ACCEPT2.json").write_text(json.dumps(rep, indent=1, default=str)); print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
