"""Operator emulator: plays the human/robot operator of a real cell for kit tests. It claims APPROVED rollout
requests from a job's queue, runs the requested model on the next unused episodes of the cell (dev pool), uploads
standard episode logs and closes the request. The agent never talks to this process; it only sees the logs.
usage: python -m testbed.pih_sim.operator --job runs/jobs/<job> --scenario r1+z=-0.02 [--watch] [--auto_approve]
--auto_approve stands in for the human approval step (gate must pass); without it requests wait in 'pending'."""
import argparse, json, pathlib, time


def serve_once(job, scenario, auto_approve=False, worker="sim-operator", workers=20):
    from wsp_kit.core.requests import RequestQueue
    from wsp_kit.core.store import ModelStore
    from wsp_kit.core.episode import EpisodeLog, Layout
    from .cell import rollout, to_episodes, LAYOUT
    job = pathlib.Path(job); q = RequestQueue(job); st = ModelStore(job / "store"); n_done = 0
    if auto_approve:
        for r in q.all():
            if r["state"] == "pending" and r.get("gate", {}).get("pass"):
                q.approve(r["id"], by="auto (testbed stand-in for human approval)", gate=r["gate"])
    while True:
        r = q.claim(worker)
        if r is None:
            return n_done
        cur = job / "operator_cursor.json"
        c = json.loads(cur.read_text()) if cur.exists() else {"next": 0}
        idxs = list(range(c["next"], c["next"] + r["n"])); c["next"] += r["n"]; cur.write_text(json.dumps(c))
        res = rollout(st.meta["kind"], st.load(r["model"]), st.meta, scenario, "dev", idxs, workers)
        L = EpisodeLog(job / "logs" / r["id"]); L.set_layout(Layout.from_json(LAYOUT))
        for ep in to_episodes(res, r["model"], r["id"], prefix=f"{r['id']}_"):
            L.append(ep)
        q.complete(r["id"], job / "logs" / r["id"], len(res), interventions=0,
                   notes=f"ran {len(res)} episodes; staged={r.get('staged')}")
        n_done += 1


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--job", required=True); ap.add_argument("--scenario", required=True)
    ap.add_argument("--watch", action="store_true"); ap.add_argument("--auto_approve", action="store_true"); ap.add_argument("--poll", type=float, default=10)
    a = ap.parse_args(argv)
    while True:
        n = serve_once(a.job, a.scenario, a.auto_approve)
        if n:
            print(f"{time.strftime('%H:%M:%S')} served {n} request(s)", flush=True)
        if not a.watch:
            break
        if (pathlib.Path(a.job) / "STOP_OPERATOR").exists():
            break
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
