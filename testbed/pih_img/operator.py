"""Operator emulator for IMAGE-policy jobs (kit testing only; BRIEF §13). The simulated cell runs on the lab GPU
server (same MuJoCo build and render scene as the training data), so the "robot" is remote, as a real one would be:
  claim an approved request -> export the model to the training code's checkpoint format -> rsync it to the server ->
  run wap_pih scripts/i_kitlog.py rollout on the next unused dev episodes -> rsync the episode logs back ->
  complete the request. The agent never sees this process; it only sees the logs.
Also the holdout judge: `judge` runs scripts/i_eval.py on the submitted model (n = 200, r1) on the server.
usage: python -m testbed.pih_img.operator serve --job runs/jobs/<job> [--watch] [--auto_approve]
       python -m testbed.pih_img.operator judge --job runs/jobs/<job> [--model NAME] [--n 200]
--auto_approve stands in for the human approval step (the gate must pass), as in testbed/pih_sim."""
import argparse, json, os, pathlib, shlex, subprocess, time

HOST = os.environ.get("WSP_CELL_HOST", "wsp-cell")   # user@host or an ~/.ssh/config alias
HOST_CODE = "/home/compu/kowook/weight_as_policy/wap_pih_ode/code"       # host path of the container's code dir
CODE = "/workspace/weight_as_policy/wap_pih_ode/code"
ENVS = ("MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 "
        "XDG_CACHE_HOME=/workspace/weight_as_policy/.cache/xdg")


def _sh(cmd, timeout=7200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def _remote(inner, timeout=7200):
    return _sh(f"ssh {HOST} {shlex.quote('docker exec kowook bash -lc ' + shlex.quote(f'cd {CODE} && {ENVS} {inner}'))}", timeout)


def _export(job, name):
    from wsp_kit.core.store import ModelStore
    st = ModelStore(job / "store"); tag = f"{job.name}_{name}"
    loc = job / "export" / f"{tag}.pt"; loc.parent.mkdir(exist_ok=True)
    if not loc.exists():
        st.adapter.export_checkpoint(st.load(name), st.meta, loc)
    _remote("mkdir -p runs/k13/models")
    _sh(f"rsync -a {loc} {HOST}:{HOST_CODE}/runs/k13/models/{tag}.pt")
    loc.unlink()                                          # local disk is small; the server copy is kept for the judge
    return f"runs/k13/models/{tag}.pt"


def serve_once(job, auto_approve=False, worker="sim-operator-remote", workers=24):
    from wsp_kit.core.requests import RequestQueue
    job = pathlib.Path(job); q = RequestQueue(job); n_done = 0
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
        start = c["next"]; c["next"] += r["n"]; cur.write_text(json.dumps(c))
        ck = _export(job, r["model"]); out = f"runs/k13/req/{job.name}/{r['id']}"
        _remote(f"rm -rf {out} && mkdir -p runs/k13/req/{job.name} && ../env/bin/python scripts/i_kitlog.py rollout --ckpt {ck} --out {out} "
                f"--pool dev --start {start} --n {r['n']} --model {r['model']} --request {r['id']} --workers {workers} 2>/dev/null | tail -n 1")
        dst = job / "logs" / r["id"]; dst.mkdir(parents=True, exist_ok=True)
        _sh(f"rsync -a {HOST}:{HOST_CODE}/{out}/ {dst}/")
        n = sum(1 for l in (dst / "episodes.jsonl").read_text().splitlines() if l.strip())
        q.complete(r["id"], dst, n, interventions=0, notes=f"ran {n} episodes; staged={r.get('staged')}")
        n_done += 1


def judge(job, model=None, n=200, regions="r1"):
    job = pathlib.Path(job)
    if model is None:
        model = json.loads((job / "state.json").read_text())["submitted"]
    ck = _export(job, model); name = f"{job.name}_{model}"
    _remote(f"../env/bin/python scripts/i_eval.py {name}={ck} --scene nuisanceA --outdir runs/k13/eval --regions {regions} --n {n} --workers 24 "
            f"2>/dev/null | tail -n 3", timeout=4 * 3600)
    loc = job / "judge"; loc.mkdir(exist_ok=True)
    _sh(f"rsync -a {HOST}:{HOST_CODE}/runs/k13/eval/{name}.json {loc}/")
    return json.loads((loc / f"{name}.json").read_text())


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["serve", "judge"]); ap.add_argument("--job", required=True)
    ap.add_argument("--watch", action="store_true"); ap.add_argument("--auto_approve", action="store_true"); ap.add_argument("--poll", type=float, default=15)
    ap.add_argument("--model"); ap.add_argument("--n", type=int, default=200); ap.add_argument("--regions", default="r1")
    a = ap.parse_args(argv)
    if a.mode == "judge":
        res = judge(a.job, a.model, a.n, a.regions)
        print(json.dumps({k: v["metrics"] for k, v in res.items()}, indent=1)); return
    while True:
        n = serve_once(a.job, a.auto_approve)
        if n:
            print(f"{time.strftime('%H:%M:%S')} served {n} request(s)", flush=True)
        if not a.watch or (pathlib.Path(a.job) / "STOP_OPERATOR").exists():
            break
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
