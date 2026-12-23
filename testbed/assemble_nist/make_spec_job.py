"""Create an L0 specification job (l0_prereg.md tests A1 / A2; kit testing, operator side). Not a repair job: the
agent is asked to implement a specified behaviour change (testbed/assemble_nist/l0spec.py) on the it12500_obsx actor.

  * base = the wsp-obsx checkpoint (frame 39), simulator repo assembly-nist-x;
  * logs/initial = rollouts of the base on the first --dev_per_task x 8 entries of the job's dev pool
    (operator.pool_order: fixed shuffle, tasks interleaved); the rest of the dev pool serves confirmation rollouts;
  * data/train = base rollouts on --train_per_task random train-bank entries per part;
  * robot budget = --episodes (20) confirmation episodes; the LLM budget is enforced by the driver (--usd);
  * wslib/l0spec.py = the specification; job.json "gate_exclude" = l0spec.in_region (the safety gate's retention
    check leaves out training states inside R, where the change is intended).
Information set = l1_prereg.md section 7 (no evaluator diagnostic columns, no critic, no holdout / l1_eval states).
The dev and train rollouts are shared by the A1 and A2 jobs (same stage; each job keeps its own cursor).

usage: python -m testbed.assemble_nist.make_spec_job --spec A1 [--stage l0_it12500_obsx] [--usd 3]
"""
import argparse, json, os, pathlib, shutil, time

from . import operator as OP
from .make_job import MEANING

TASKS8 = ["R4", "R8", "R12", "R16", "P4", "P8", "P12", "P16"]
TARGETS = {
    "A1": """A1 (constant): delta = +0.3 on action component 7 (index 6 = `dq[6]`, joint 7, the wrist rotation; action units, i.e.
  +0.3 x 0.17 rad = +0.051 rad on the joint-7 target), 0 on the other 7 components. Outside R: delta = 0.""",
    "A2": """A2 (state-dependent, a horizontal alignment correction), inside R:
  p0 = part_p + R(part_q) (0, 0, 0)  (the part's leading keypoint in the world; R(q) = rotation matrix of the logged
       wxyz quaternion part_q; with keypoint 0 at the part origin p0 = part_p)
  e  = (g0 - p0) restricted to x, y   [m]   (horizontal error of the leading keypoint to its assembled position)
  J  = the 6 x 7 world Jacobian of the TCP at the logged joint angles q (rows: TCP linear velocity x, y, z, then angular
       velocity x, y, z; `l0spec.jacobian(q)`; the TCP forward kinematics `l0spec.fk(q)` reproduces the logged tcp_p,
       tcp_R)
  J+ = J^T (J J^T + 1e-4 I6)^-1   (damped pseudo-inverse)
  dq = 0.5 * J+ (e_x, e_y, 0, 0, 0, 0)^T   [rad]
  delta_j = dq_j / scale_j for j = 1..7 with scale = (0.05, 0.05, 0.05, 0.06, 0.07, 0.1, 0.17) rad per action unit
       (the robot sets q_target = q + scale * a); delta_8 (gripper) = 0.
  Size: for |e| = 15 mm, ||delta|| is about 0.3 to 0.55 (L2 over the components). Outside R: delta = 0.""",
}
INTRO_SPEC = """# Specification task: make a deployed robot policy behave as specified

You are a weight-space engineer. A robot policy learned by reinforcement learning works well. **Your job: change its
behaviour exactly as specified below, inside a precisely defined region of its observations, without changing it
anywhere else, by editing its weights (or adding small declared structure); confirm with a few rollouts.** The
specification is given as text and as code (`wslib/l0spec.py`). The recipe at the end is written for failure repairs:
its diagnosis steps (1-2) apply loosely (understand how the network computes what the specification depends on);
offline screening, the safety gate, confirmation rollouts, submission, REPORT.md and the KB draft apply as written."""


def task_md(spec, out):
    from wsp_kit.plugins.assemble_nist import netsrc as N
    from . import l0spec as S
    rows = "\n".join(f"| {g} | {k} | {MEANING[g]} |" for g, k in N.obs_groups(39))
    kp = "\n".join(f"| {t} | ({', '.join(f'{x:.5f}' for x in S.GOAL_KP[t][0])}) | ({', '.join(f'{x:.5f}' for x in S.GOAL_KP[t][1])}) |" for t in TASKS8)
    src = (pathlib.Path(__file__).parent / "task_spec.md").read_text()
    out.write_text(src % dict(TASKS=", ".join(TASKS8), SPEC=spec, TARGET=TARGETS[spec], KP_TABLE=kp, D=N.obs_dim(39), F=39, OBS_TABLE=rows))
    return out


def stage_data(stage, ckpt, repo, dev_per_task, train_per_task):
    """Shared base rollouts (dev subset for logs/initial, train-bank reference) -> runs/nist_cells/<stage>/."""
    from wsp_kit.runner.workspace import KIT
    st = KIT / "runs" / "nist_cells" / stage
    if (st / "done.json").exists():
        return st, json.loads((st / "done.json").read_text())
    st.mkdir(parents=True, exist_ok=True); rs = f"runs/kit/cells/{stage}"
    OP.sync_code(); OP.remote(f"mkdir -p ../{rs}")
    OP.remote(f"../env/bin/python nist_kitlog.py bundle --ckpt ../{ckpt} --out ../{rs}/bundle.pt", repo=repo)
    OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{rs}/bundle.pt {st}/")
    initial = OP.pool_order(TASKS8)[:dev_per_task * len(TASKS8)]
    OP.remote(f"rm -rf ../{rs}/initial && ../env/bin/python nist_kitlog.py rollout --policy ../{ckpt} --episodes {','.join(initial)} "
              f"--out ../{rs}/initial --request initial --procs {OP.MAX_PROCS} 2> ../{rs}/rollout.err | tail -n 1", repo=repo)
    import numpy as np
    train = [f"{t}:train:{i}" for k, t in enumerate(TASKS8) for i in sorted(np.random.default_rng([1, k]).choice(3200, train_per_task, replace=False).tolist())]
    OP.remote(f"rm -rf ../{rs}/train && ../env/bin/python nist_kitlog.py rollout --policy ../{ckpt} --episodes {','.join(train)} --out ../{rs}/train "
              f"--request train --source dataset --procs {OP.MAX_PROCS} 2> ../{rs}/rollout.err | tail -n 1", repo=repo)
    for d in ("initial", "train"):
        OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{rs}/{d}/ {st}/{d}/")
    info = dict(initial=initial, train=train, server_stage=f"{OP.ROOT}/{rs}", ckpt=ckpt, repo=repo)
    (st / "done.json").write_text(json.dumps(info, indent=1))
    return st, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", choices=["A1", "A2"], required=True)
    ap.add_argument("--ckpt", default="runs/obsx/it12500_obsx.pt"); ap.add_argument("--repo", default="assembly-nist-x")
    ap.add_argument("--stage", default="l0_it12500_obsx"); ap.add_argument("--dev_per_task", type=int, default=40)
    ap.add_argument("--train_per_task", type=int, default=8); ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--batches", type=int, default=3); ap.add_argument("--usd", type=float, default=None)
    ap.add_argument("--cap_frac", type=float, default=0.25); ap.add_argument("--ws_root")
    a = ap.parse_args(argv)
    from wsp_kit.core.adapter import get_adapter
    from wsp_kit.runner.workspace import create_job, KIT
    usd = a.usd if a.usd is not None else {"A1": 3.0, "A2": 6.0}[a.spec]
    repo = f"{OP.ROOT}/{a.repo}"
    st, info = stage_data(a.stage, a.ckpt, repo, a.dev_per_task, a.train_per_task)
    ad = get_adapter("assemble_nist"); sd, meta = ad.import_checkpoint(str(st / "bundle.pt"))
    assert meta["frame"] == 39, meta["frame"]
    tmd = task_md(a.spec, st / f"task_{a.spec}.md")
    jid, ws = create_job(sd, meta, str(st / "train"), [str(st / "initial")], str(tmd), a.episodes, a.batches, usd, "full", (),
                         a.cap_frac, a.ws_root, (), f"L0 spec test {a.spec} on {pathlib.Path(a.ckpt).name}", intro=INTRO_SPEC)
    from testbed.assemble_nist.regcheck import disable_fitting_tools, RULES_MD
    _ws = pathlib.Path(ws); disable_fitting_tools(_ws)
    _t = _ws / "TASK.md"; _t.chmod(0o644); _t.write_text(_t.read_text().rstrip("\n") + "\n" + RULES_MD); _t.chmod(0o444)
    from testbed.assemble_nist.leakcheck import record_leak_check
    record_leak_check(KIT / "runs" / "jobs" / jid, pathlib.Path(ws), [])
    spec_src = pathlib.Path(__file__).parent / "l0spec.py"
    os.chmod(ws / "wslib", 0o755); shutil.copy(spec_src, ws / "wslib" / "l0spec.py"); os.chmod(ws / "wslib" / "l0spec.py", 0o444)
    os.chmod(ws / "wslib", 0o555)
    jd = KIT / "runs" / "jobs" / jid
    job = json.loads((jd / "job.json").read_text())
    job.update(spec=a.spec, gate_exclude=dict(file=str(spec_src), fn="in_region"))
    (jd / "job.json").write_text(json.dumps(job, indent=1))
    order = OP.pool_order(TASKS8)
    (jd / "cell.json").write_text(json.dumps(dict(tasks=TASKS8, repo=repo, base_ckpt=f"{OP.ROOT}/{a.ckpt}", pool="wspdev", stage=str(st),
                                                  server_stage=info["server_stage"], spec=a.spec, initial=len(info["initial"])), indent=1))
    (jd / "operator_cursor.json").write_text(json.dumps(dict(order=order, next=0, used=sorted(info["initial"]))))
    print(json.dumps(dict(job=jid, workspace=str(ws), spec=a.spec, usd=usd, initial=len(info["initial"]), train=len(info["train"]),
                          confirmation_episodes=a.episodes), indent=1))


if __name__ == "__main__":
    main()
