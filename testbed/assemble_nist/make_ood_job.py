"""Create a B-OOD repair job (l0_prereg.md section 2; kit testing, operator side). The agent repairs it12500_obsx from
3 failures recorded under an OOD condition it is not told about.

  * every rollout (initial failures, confirmation rollouts, judge) runs under the job's condition through
    nist_tb1/code/ood.py / ood_eval.py (threads 1, batch >= 4); the logs carry the observed fixture pose (layout with
    fix_p / fix_q, obs 63) so that the kit replays what the policy saw;
  * dev scan: the base on the condition's whole dev list (server only, never shipped), in operator.list_order
    (each task shuffled with seed 0, tasks interleaved); logs/initial = the first 3 failures in that order, from
    different tasks where possible; every entry up to the last chosen failure counts as used;
  * data/train = ID train-bank rollouts (--ood ID: same evaluator path, nominal fixture pose);
  * task.md = task_ood.md (repair template, nothing about the change); the stage / job names are neutral.
The condition appears only in operator-side files (cell.json, job.json note, server stage).

usage: python -m testbed.assemble_nist.make_ood_job --spec 'O1:dy=0.06' --tag O1_dy0p06 [--usd 8]
"""
import argparse, hashlib, json, pathlib, time

from . import operator as OP
from .make_job import MEANING

TASKS8 = ["R4", "R8", "R12", "R16", "P4", "P8", "P12", "P16"]
MEANING = dict(MEANING, fix_p="position of the part's mating fixture (socket block) as observed by the cell, world [m] (point-cloud input)",
               fix_q="orientation quaternion (w, x, y, z) of the mating fixture as observed (point-cloud input)")


def task_md(out):
    from wsp_kit.plugins.assemble_nist import netsrc as N
    rows = "\n".join(f"| {g} | {k} | {MEANING[g]} |" for g, k in N.obs_groups(39, True))
    src = (pathlib.Path(__file__).parent / "task_ood.md").read_text()
    out.write_text(src % dict(TASKS=", ".join(TASKS8), D=N.obs_dim(39, True), F=39, OBS_TABLE=rows))
    return out


def pick_failures(order, outcome, n=3):
    """First n failures in `order`, preferring tasks not chosen yet; returns (chosen, index of the last chosen)."""
    fails = [(i, e) for i, e in enumerate(order) if outcome[e] != "success"]
    chosen, tasks = [], set()
    for i, e in fails:
        if e.split(":")[0] not in tasks:
            chosen.append((i, e)); tasks.add(e.split(":")[0])
        if len(chosen) == n:
            break
    for i, e in fails:                                     # fewer distinct failing tasks than n: fill in order
        if len(chosen) == n:
            break
        if (i, e) not in chosen:
            chosen.append((i, e))
    chosen.sort()
    if len(chosen) < n:
        raise SystemExit(f"only {len(chosen)} failures on the dev list")
    return [e for _, e in chosen], chosen[-1][0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="runs/obsx/it12500_obsx.pt"); ap.add_argument("--repo", default="assembly-nist-x")
    ap.add_argument("--n_fail", type=int, default=3); ap.add_argument("--train_per_task", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=20); ap.add_argument("--batches", type=int, default=3); ap.add_argument("--usd", type=float, default=8.0)
    ap.add_argument("--cap_frac", type=float, default=0.25); ap.add_argument("--ws_root")
    from testbed.assemble_nist.kbcheck import add_args as _kb_args; _kb_args(ap)
    a = ap.parse_args(argv)
    from wsp_kit.core.adapter import get_adapter
    from wsp_kit.plugins.assemble_nist.adapter import default_layout
    from wsp_kit.runner.workspace import create_job, INTRO_SHIFT_RL, KIT
    repo = f"{OP.ROOT}/{a.repo}"
    neutral = "cell_" + hashlib.sha256(f"{a.spec}/{time.time()}".encode()).hexdigest()[:8]
    st = KIT / "runs" / "nist_cells" / neutral; st.mkdir(parents=True); rs = f"runs/kit/cells/{neutral}"
    OP.sync_code(); OP.remote(f"mkdir -p ../{rs}")
    spec_q = OP.shlex.quote(a.spec)
    # 1. bundle (with nominal fixture poses)
    OP.remote(f"../env/bin/python nist_kitlog.py bundle --ckpt ../{a.ckpt} --out ../{rs}/bundle.pt", repo=repo)
    OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{rs}/bundle.pt {st}/")
    ad = get_adapter("assemble_nist"); sd, meta = ad.import_checkpoint(str(st / "bundle.pt"), layout=default_layout(39, True))
    # 2. dev scan under the condition (server-side reference; never shipped)
    dev = OP.remote(f"cat ../seedlists/ood/{a.tag}_dev.txt").split()
    order = OP.list_order(dev, TASKS8)
    OP.remote(f"../env/bin/python nist_kitlog.py rollout --policy ../{a.ckpt} --entries ../seedlists/ood/{a.tag}_dev.txt --out ../{rs}/devscan "
              f"--request scan --procs {OP.MAX_PROCS} --ood {spec_q} 2> ../{rs}/rollout.err | tail -n 1", repo=repo)
    mp = json.loads(OP.remote(f"cat ../{rs}/devscan.map.json"))
    outcome = {r["episode"]: r["outcome"] for r in mp["rows"]}
    fails, last = pick_failures(order, outcome, a.n_fail)
    # 3. initial = the chosen failures, 4. ID train-bank reference
    OP.remote(f"../env/bin/python nist_kitlog.py rollout --policy ../{a.ckpt} --episodes {','.join(fails)} --out ../{rs}/initial "
              f"--request initial --procs 1 --ood {spec_q} 2> ../{rs}/rollout.err | tail -n 1", repo=repo)
    import numpy as np
    train = [f"{t}:train:{i}" for k, t in enumerate(TASKS8) for i in sorted(np.random.default_rng([1, k]).choice(3200, a.train_per_task, replace=False).tolist())]
    OP.remote(f"../env/bin/python nist_kitlog.py rollout --policy ../{a.ckpt} --episodes {','.join(train)} --out ../{rs}/train "
              f"--request train --source dataset --procs {OP.MAX_PROCS} --ood ID 2> ../{rs}/rollout.err | tail -n 1", repo=repo)
    for d in ("initial", "train"):
        OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{rs}/{d}/ {st}/{d}/")
    init_out = [json.loads(l)["outcome"] for l in (st / "initial" / "episodes.jsonl").read_text().splitlines() if l.strip()]
    assert all(o != "success" for o in init_out), init_out
    # 5. job
    tmd = task_md(st / "task.md")
    jid, ws = create_job(sd, meta, str(st / "train"), [str(st / "initial")], str(tmd), a.episodes, a.batches, a.usd, a.kb_mode, a.kb_exclude,
                         a.cap_frac, a.ws_root, (), f"B-OOD {a.spec} ({a.tag}) on {pathlib.Path(a.ckpt).name}", intro=INTRO_SHIFT_RL)
    jd = KIT / "runs" / "jobs" / jid
    from testbed.assemble_nist.kbcheck import record_kb_view
    record_kb_view(jd, pathlib.Path(ws), a.kb_mode, a.kb_exclude)
    import re
    from testbed.assemble_nist.regcheck import disable_fitting_tools, RULES_MD
    _ws = pathlib.Path(ws); disable_fitting_tools(_ws)
    _t = _ws / "TASK.md"; _t.chmod(0o644); _t.write_text(_t.read_text().rstrip("\n") + "\n" + RULES_MD); _t.chmod(0o444)
    from testbed.assemble_nist.leakcheck import record_leak_check
    record_leak_check(jd, pathlib.Path(ws), [float(x) for x in re.findall(r'=([-0-9.]+)', a.spec)])
    (jd / "cell.json").write_text(json.dumps(dict(tasks=TASKS8, repo=repo, base_ckpt=f"{OP.ROOT}/{a.ckpt}", pool="ood_dev", stage=str(st),
                                                  server_stage=f"{OP.ROOT}/{rs}", ood=dict(spec=a.spec, tag=a.tag), initial=fails,
                                                  scanned=last + 1, devscan=f"{OP.ROOT}/{rs}/devscan.map.json"), indent=1))
    (jd / "operator_cursor.json").write_text(json.dumps(dict(order=order, next=0, used=sorted(order[:last + 1]))))
    print(json.dumps(dict(job=jid, workspace=str(ws), spec=a.spec, initial_failures=fails, initial_outcomes=init_out, scanned=last + 1,
                          dev_list=len(dev), dev_base_success=round(sum(v == "success" for v in outcome.values()) / len(outcome), 4)), indent=1))


if __name__ == "__main__":
    main()
