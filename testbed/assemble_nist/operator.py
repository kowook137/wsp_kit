"""Operator emulator for AssembleNIST PPO-actor repair jobs (kit testing only; mirrors testbed/pih_img/operator.py).
The simulated cell (MuJoCo NIST Task Board 1) runs on the lab server, so the "robot" is remote, as a real one would be:
  claim an approved request -> export the model to the AssembleNIST checkpoint format (assembly_policy.evaluate.
  TorchPolicy loads it; extended models through nist_tb1/code/wsp_nist/hook.py) -> rsync it to the server -> run
  nist_kitlog.py rollout (p1_eval.py's episode code, deterministic) on the NEXT UNUSED dev-pool episodes of the job's
  task group -> rsync the kit episode log back -> complete the request. The agent never sees this process.
Also the holdout judge: `judge` runs p1_eval.py (through nist_kitlog.py judge, so extended models load) on
holdout_all.txt restricted to the job's tasks, --deterministic, and returns the per-task JSON.

Per-job cell configuration (operator side only): <job>/cell.json, written by make_job.py:
  {"tasks": ["R4", ...], "repo": null | "<container path of assembly-nist-x>", "base_ckpt": "<server path>",
   "pool": "wspdev", ["ood": {"spec": ..., "tag": ...}]}
B-OOD jobs ("ood" set): every rollout runs under the condition (nist_kitlog.py rollout --ood -> ood_eval._work), the
cursor walks the condition's dev list (list_order), and `judge` runs ood_judge.py (condition holdout + ID l1_eval).
Episode cursor: <job>/operator_cursor.json {"order": [...dev entries, tasks interleaved...], "next": k, "used": [...]}.
Confirmation rollouts never touch wspho/holdout or the repo eval banks (nist_kitlog.py refuses other splits).
usage: python -m testbed.assemble_nist.operator serve --job runs/jobs/<job> [--watch] [--auto_approve]
       python -m testbed.assemble_nist.operator judge --job runs/jobs/<job> [--model NAME]
       python -m testbed.assemble_nist.operator l0score --job runs/jobs/<job> [--model NAME] [--no_closed_loop]   (L0 A1/A2 jobs)"""
import argparse, json, os, pathlib, shlex, subprocess, time

HOST = os.environ.get("WSP_CELL_HOST", "wsp-cell")   # user@host or an ~/.ssh/config alias
HOST_ROOT = "/home/compu/kowook/weight_as_policy/nist_tb1"          # host path of the container's nist_tb1
ROOT = "/workspace/weight_as_policy/nist_tb1"
CODE = f"{ROOT}/code"
ENVS = "PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl"
KIT_FILES = ("wsp_kit/plugins/assemble_nist/netsrc.py", "wsp_kit/plugins/assemble_nist/ext.py", "testbed/assemble_nist/kitlog.py",
             "testbed/assemble_nist/l0spec.py")
KIT = pathlib.Path(__file__).resolve().parent.parent.parent
MAX_PROCS = 8


def _sh(cmd, timeout=7200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def remote(inner, repo=None, timeout=7200):
    env = ENVS + (f" ANIST_REPO={shlex.quote(repo)}" if repo else "")
    return _sh(f"ssh {HOST} {shlex.quote('docker exec kowook bash -lc ' + shlex.quote(f'set -o pipefail; cd {CODE} && export {env} && {inner}'))}", timeout)


def sync_code():
    """The cell runs the kit's own forward/extension/log code (copies in nist_tb1/code/wsp_nist/)."""
    _sh(f"rsync -c {' '.join(str(KIT / f) for f in KIT_FILES)} {HOST}:{HOST_ROOT}/code/wsp_nist/")


def cell(job):
    return json.loads((pathlib.Path(job) / "cell.json").read_text())


def pool_order(tasks, pool="wspdev", n=160, seed=0):
    """Dev entries of a task group in a fixed shuffled order, tasks interleaved (a batch of k covers the tasks evenly).
    The banks are sorted by start-state family (32 entries each), so entry order would serve one family at a time."""
    import numpy as np
    perm = {t: np.random.default_rng([seed, k]).permutation(n).tolist() for k, t in enumerate(tasks)}
    return [f"{t}:{pool}:{perm[t][e]}" for e in range(n) for t in tasks]


def list_order(entries, tasks, seed=0):
    """An episode list (e.g. an OOD condition's dev list) in the same kind of fixed order: each task's entries shuffled
    with rng([seed, k]), tasks interleaved round-robin (a task that runs out is skipped)."""
    import numpy as np
    per = {t: [e for e in entries if e.split(":")[0] == t] for t in tasks}
    per = {t: [v[i] for i in np.random.default_rng([seed, k]).permutation(len(v))] for k, (t, v) in enumerate(per.items())}
    out, i = [], 0
    while any(i < len(v) for v in per.values()):
        out += [v[i] for v in per.values() if i < len(v)]; i += 1
    return out


def take(job, n):
    """Next n unused pool entries (cursor kept in <job>/operator_cursor.json)."""
    job = pathlib.Path(job); cur = job / "operator_cursor.json"; c = json.loads(cur.read_text())
    used = set(c["used"]); out = []
    while len(out) < n:
        if c["next"] >= len(c["order"]):
            raise RuntimeError("dev pool exhausted for this job")
        e = c["order"][c["next"]]; c["next"] += 1
        if e not in used:
            out.append(e); used.add(e)
    c["used"] = sorted(used); cur.write_text(json.dumps(c))
    return out


def export(job, name):
    """Model -> AssembleNIST checkpoint on the server (runs/kit/jobs/<job>/models/<name>.pt); returns its container path."""
    from wsp_kit.core.store import ModelStore
    job = pathlib.Path(job); st = ModelStore(job / "store")
    loc = job / "export" / f"{name}.pt"; loc.parent.mkdir(exist_ok=True)
    st.adapter.export_checkpoint(st.load(name), st.meta, loc)
    rel = f"runs/kit/jobs/{job.name}/models"
    remote(f"mkdir -p ../{rel}")
    _sh(f"rsync -a {loc} {HOST}:{HOST_ROOT}/{rel}/{name}.pt")
    loc.unlink()                                          # local disk is small; the server copy is kept for the judge
    return f"../{rel}/{name}.pt"


def run_rollouts(job, policy, entries, out_rel, model, request, source="robot"):
    """Run entries on the server into ../<out_rel> and rsync the kit log to <job>/logs/<request> (or return the remote dir)."""
    c = cell(job); procs = max(1, min(MAX_PROCS, len(entries) // 4))
    ood = f" --ood {shlex.quote(c['ood']['spec'])}" if c.get("ood") else ""
    remote(f"rm -rf ../{out_rel} ../{out_rel}.map.json && mkdir -p $(dirname ../{out_rel}) && ../env/bin/python nist_kitlog.py rollout "
           f"--policy {policy} --episodes {','.join(entries)} --out ../{out_rel} --model {model} --request {request} --source {source} "
           f"--procs {procs}{ood} 2> ../{out_rel}.err | tail -n 1", repo=c.get("repo"))


def serve_once(job, auto_approve=False, worker="sim-operator-nist"):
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
        try:
            sync_code()
            entries = take(job, r["n"])
            ck = export(job, r["model"]); out = f"runs/kit/jobs/{job.name}/req/{r['id']}"
            run_rollouts(job, ck, entries, out, r["model"], r["id"])
            dst = job / "logs" / r["id"]; dst.mkdir(parents=True, exist_ok=True)
            _sh(f"rsync -a {HOST}:{HOST_ROOT}/{out}/ {dst}/")              # the log only (the entry map stays on the server)
            n = sum(1 for l in (dst / "episodes.jsonl").read_text().splitlines() if l.strip())
            with open(job / "operator_log.jsonl", "a") as f:
                f.write(json.dumps(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), request=r["id"], model=r["model"], entries=entries)) + "\n")
            q.complete(r["id"], dst, n, interventions=0, notes=f"ran {n} episodes; staged={r.get('staged')}")
        except Exception as ex:
            q.update(r["id"], state="failed", operator_notes=f"operator error: {type(ex).__name__}")
            with open(job / "operator_log.jsonl", "a") as f:
                f.write(json.dumps(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), request=r["id"], error=str(ex)[-3000:])) + "\n")
            raise
        n_done += 1


def judge(job, model=None, label=None):
    """Holdout judgement of a model on the job's tasks (holdout_all.txt, deterministic) -> p1_eval summary JSON."""
    job = pathlib.Path(job); c = cell(job)
    if model is None:
        model = json.loads((job / "state.json").read_text())["submitted"]
    sync_code()
    ck = export(job, model)
    if c.get("ood"):                    # B-OOD: condition holdout + ID l1_eval, paired vs base, noise floor (ood_judge.py)
        out = f"runs/kit/jobs/{job.name}/judge/ood_{model}__{job.name}"
        remote(f"mkdir -p ../runs/kit/jobs/{job.name}/judge && ../env/bin/python ood_judge.py --policy {ck} --spec {shlex.quote(c['ood']['spec'])} "
               f"--tag {c['ood']['tag']} --method {shlex.quote(label or f'{job.name}:{model}')} --out ../{out} --procs {MAX_PROCS} "
               f"> ../{out}.log 2>&1", repo=c.get("repo"), timeout=6 * 3600)
        loc = job / "judge"; loc.mkdir(exist_ok=True)
        _sh(f"rsync -a {HOST}:{HOST_ROOT}/{out}.json {HOST}:{HOST_ROOT}/{out}.csv {loc}/")
        return json.loads((loc / f"ood_{model}__{job.name}.json").read_text())
    out = f"runs/kit/jobs/{job.name}/judge/{model}"
    remote(f"mkdir -p ../runs/kit/jobs/{job.name}/judge && ../env/bin/python nist_kitlog.py judge --policy {ck} "
           f"--entries ../seedlists/holdout_all.txt --tasks {'+'.join(c['tasks'])} --deterministic --procs {MAX_PROCS} --threads 1 "
           f"--label {shlex.quote(label or f'{job.name}:{model}')} --out ../{out} 2>/dev/null | tail -n 1", repo=c.get("repo"), timeout=6 * 3600)
    loc = job / "judge"; loc.mkdir(exist_ok=True)
    _sh(f"rsync -a {HOST}:{HOST_ROOT}/{out}.json {HOST}:{HOST_ROOT}/{out}.csv {loc}/")
    return json.loads((loc / f"{model}.json").read_text())


def l0score(job, model=None, closed_loop=True):
    """L0 specification jobs (A1 / A2): score a model with nist_tb1/code/l0_measure.py (open loop on the recorded l1_eval
    states + closed-loop l1_eval paired vs the baseline). Results -> <job>/judge/l0_<model>.json / .csv."""
    job = pathlib.Path(job); c = cell(job); spec = json.loads((job / "job.json").read_text())["spec"]
    if model is None:
        model = json.loads((job / "state.json").read_text())["submitted"]
    sync_code()
    ck = export(job, model); out = f"runs/kit/jobs/{job.name}/judge/l0_{model}__{job.name}"
    remote(f"mkdir -p ../runs/kit/jobs/{job.name}/judge && ../env/bin/python l0_measure.py score --spec {spec} --policy {ck} "
           f"--method {shlex.quote(f'{job.name}:{model}')} --out ../{out} {'' if closed_loop else '--no_closed_loop'} "
           f"> ../{out}.log 2>&1", repo=c.get("repo"), timeout=6 * 3600)
    loc = job / "judge"; loc.mkdir(exist_ok=True)
    _sh(f"rsync -a {HOST}:{HOST_ROOT}/{out}.json {loc}/" + (f" && rsync -a {HOST}:{HOST_ROOT}/{out}.csv {loc}/" if closed_loop else ""))
    return json.loads((loc / f"l0_{model}__{job.name}.json").read_text())


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["serve", "judge", "l0score"]); ap.add_argument("--job", required=True)
    ap.add_argument("--watch", action="store_true"); ap.add_argument("--auto_approve", action="store_true"); ap.add_argument("--poll", type=float, default=15)
    ap.add_argument("--model"); ap.add_argument("--label")
    ap.add_argument("--no_closed_loop", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "l0score":
        res = l0score(a.job, a.model, not a.no_closed_loop)
        print(json.dumps({k: res.get(k) for k in ("in_region", "out_region", "pass_open_loop", "closed_loop", "pass_closed_loop")}, indent=1)); return
    if a.mode == "judge":
        res = judge(a.job, a.model, a.label)
        if "ood" in res:
            print(json.dumps({k: {x: res[k][x] for x in ("base", "cand", "diff", "ci95", "success_to_failure", "failure_to_success")}
                              for k in ("ood", "id")} | dict(pass_=res["pass"]), indent=1)); return
        print(json.dumps(dict(overall=res["overall"], per_task=res["per_task"]), indent=1)); return
    while True:
        n = serve_once(a.job, a.auto_approve)
        if n:
            print(f"{time.strftime('%H:%M:%S')} served {n} request(s)", flush=True)
        if not a.watch or (pathlib.Path(a.job) / "STOP_OPERATOR").exists():
            break
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
