"""Create an AssembleNIST PPO-actor repair job (kit testing; operator side).

  1. bundle the checkpoint on the cell (actor + point tables, no critic) and import it into a kit store;
  2. initial logs = the first N failures of the job's dev pool (operator.pool_order: fixed shuffle, tasks interleaved), taken either from
     saved p1_eval failure trajectories (--traj_dir + --csv, converted on the server) or from live base rollouts;
     every pool entry scanned up to the N-th failure counts as used (an operator who stops after N failures);
  3. data/train = base-policy rollouts on the training reset bank (split "train", --train_per_task random entries per
     part, seeded);
  4. wsp_kit job (workspace with TASK.md, models/base.pt, wslib), cell.json and the operator cursor.
Staged inputs live in runs/nist_cells/<tag>/ (kit side); large server files stay on the server.

usage: python -m testbed.assemble_nist.make_job --ckpt assembly-nist/checkpoints/e8192_it2500.pt --group J-R \
          --traj_dir runs/p1a/B0_it2500_dev_traj --csv runs/p1a/B0_it2500_dev.csv [--n_fail 3 --train_per_task 8]
       (--ckpt / --traj_dir / --csv are relative to the server's nist_tb1/; --repo assembly-nist-x for wsp-obsx models)
"""
import argparse, csv, io, json, pathlib, shutil, sys, time

from . import operator as OP

GROUPS = {"J-R": ["R4", "R8", "R12", "R16"], "J-P": ["P4", "P8", "P12", "P16"], "J-C": ["RJ45", "USB"],
          "J-N": ["N4", "N8", "N16"], "J-N5": ["N4", "N8", "N12", "N16"]}
MEANING = {"tcp_p": "tool centre point position, world [m]", "tcp_quat": "TCP orientation quaternion (w, x, y, z), sign fixed by x >= 0",
           "tcp_lin": "TCP linear velocity, world [m/s]", "tcp_ang": "TCP angular velocity, world [rad/s]",
           "q": "arm joint angles [rad]", "finger": "finger opening, per finger [m]",
           "prev_action": "the previous step's action (8), 0 at the episode start",
           "ft_force": "wrist force/torque sensor at the hand mount: force [N] (sensor frame), mean over the last step, 0 at the start",
           "ft_torque": "wrist F/T torque [Nm] (sensor frame), mean over the last step, 0 at the start",
           "grip_cmd": "current (latched) gripper target [m per finger]", "finger_vel": "finger velocities [m/s]",
           "tcp_R": "TCP rotation matrix, row-major (point-cloud input)", "part_p": "part position, world [m] (point-cloud input)",
           "part_q": "part orientation quaternion (w, x, y, z) (point-cloud input)",
           "task": "part index in (" + ", ".join(__import__("wsp_kit.plugins.assemble_nist.netsrc", fromlist=["x"]).TASKS) + ") (point-cloud input)"}


def task_md(tasks, frame, out):
    from wsp_kit.plugins.assemble_nist import netsrc as N
    rows = "\n".join(f"| {g} | {k} | {MEANING[g]} |" for g, k in N.obs_groups(frame))
    src = (pathlib.Path(__file__).parent / "task.md").read_text()
    out.write_text(src % dict(TASKS=", ".join(tasks), D=N.obs_dim(frame), F=frame, OBS_TABLE=rows))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--repo", default=None, help="assembly-nist-x for wsp-obsx (relative to nist_tb1)")
    ap.add_argument("--group", default="J-R"); ap.add_argument("--tasks", default=""); ap.add_argument("--n_fail", type=int, default=3)
    ap.add_argument("--traj_dir"); ap.add_argument("--csv"); ap.add_argument("--train_per_task", type=int, default=8)
    ap.add_argument("--train_bank", type=int, default=3200, help="entries per task in the train bank")
    ap.add_argument("--episodes", type=int, default=50); ap.add_argument("--batches", type=int, default=3); ap.add_argument("--usd", type=float, default=15.0)
    ap.add_argument("--cap_frac", type=float, default=0.25); ap.add_argument("--note", default="")
    from testbed.assemble_nist.kbcheck import add_args as _kb_args; _kb_args(ap)
    ap.add_argument("--ws_root"); ap.add_argument("--tag")
    a = ap.parse_args(argv)
    from wsp_kit.core.adapter import get_adapter
    from wsp_kit.runner.workspace import create_job, INTRO_SHIFT_RL, KIT
    tasks = a.tasks.split("+") if a.tasks else GROUPS[a.group]
    repo = f"{OP.ROOT}/{a.repo}" if a.repo else None
    tag = a.tag or f"{pathlib.Path(a.ckpt).stem}_{a.group if not a.tasks else '+'.join(tasks)}_{time.strftime('%m%d%H%M%S')}"
    stage = KIT / "runs" / "nist_cells" / tag; stage.mkdir(parents=True)
    rs = f"runs/kit/cells/{tag}"                                   # server-side staging (relative to nist_tb1)
    OP.sync_code(); OP.remote(f"mkdir -p ../{rs}")
    # 1. bundle
    OP.remote(f"../env/bin/python nist_kitlog.py bundle --ckpt ../{a.ckpt} --out ../{rs}/bundle.pt", repo=repo)
    OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{rs}/bundle.pt {stage}/")
    ad = get_adapter("assemble_nist"); sd, meta = ad.import_checkpoint(str(stage / "bundle.pt"))
    if any(t not in meta["train_tasks"] for t in tasks):
        raise SystemExit(f"{a.ckpt} was not trained on all of {tasks}")
    order = OP.pool_order(tasks)
    # 2. initial failures
    if a.traj_dir:
        rows = {r["episode"]: r for r in csv.DictReader(io.StringIO(OP.remote(f"cat ../{a.csv}")))}
        scanned, fails = [], []
        for e in order:
            scanned.append(e)
            if int(rows[e]["success"]) == 0:
                fails.append(e)
                if len(fails) == a.n_fail:
                    break
        files = " ".join(f"../{a.traj_dir}/{e.replace(':', '_')}.npz" for e in fails)
        OP.remote(f"../env/bin/python nist_kitlog.py convert --traj {files} --csv ../{a.csv} --out ../{rs}/initial --request initial", repo=repo)
    else:                                                          # live: base rollouts in batches of 16 until n_fail failures
        scanned, fails, k = [], [], 0
        ck = f"../{a.ckpt}"
        while len(fails) < a.n_fail:
            batch = order[k:k + 16]; k += 16
            OP.remote(f"../env/bin/python nist_kitlog.py rollout --policy {ck} --episodes {','.join(batch)} --out ../{rs}/scan_{k} "
                      f"--request scan --procs 4 2> ../{rs}/rollout.err | tail -n 1", repo=repo)
            mp = json.loads(OP.remote(f"cat ../{rs}/scan_{k}.map.json"))
            for row, e in zip(mp["rows"], batch):
                scanned.append(e)
                if row["outcome"] != "success":
                    fails.append(e)
                    if len(fails) == a.n_fail:
                        break
        OP.remote(f"../env/bin/python nist_kitlog.py rollout --policy {ck} --episodes {','.join(fails)} --out ../{rs}/initial "
                  f"--request initial --procs 1 2> ../{rs}/rollout.err | tail -n 1", repo=repo)
    OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{rs}/initial/ {stage}/initial/")
    # 3. training-distribution reference rollouts
    import numpy as np                                             # train banks are sorted by family: sample entries
    train = [f"{t}:train:{i}" for k, t in enumerate(tasks)
             for i in sorted(np.random.default_rng([1, k]).choice(a.train_bank, a.train_per_task, replace=False).tolist())]
    OP.remote(f"../env/bin/python nist_kitlog.py rollout --policy ../{a.ckpt} --episodes {','.join(train)} --out ../{rs}/train "
              f"--request train --source dataset --procs {max(1, min(OP.MAX_PROCS, len(train) // 4))} 2> ../{rs}/rollout.err | tail -n 1", repo=repo)
    OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{rs}/train/ {stage}/train/")
    # 4. job
    tmd = task_md(tasks, meta["frame"], stage / "task.md")
    jid, ws = create_job(sd, meta, str(stage / "train"), [str(stage / "initial")], str(tmd), a.episodes, a.batches, a.usd, a.kb_mode,
                         a.kb_exclude, a.cap_frac, a.ws_root, (), a.note or f"AssembleNIST {pathlib.Path(a.ckpt).name} {'+'.join(tasks)}", intro=INTRO_SHIFT_RL)
    jd = KIT / "runs" / "jobs" / jid
    from testbed.assemble_nist.kbcheck import record_kb_view
    record_kb_view(jd, pathlib.Path(ws), a.kb_mode, a.kb_exclude)
    import re
    from testbed.assemble_nist.regcheck import disable_fitting_tools, RULES_MD
    _ws = pathlib.Path(ws); disable_fitting_tools(_ws)
    _t = _ws / "TASK.md"; _t.chmod(0o644); _t.write_text(_t.read_text().rstrip("\n") + "\n" + RULES_MD); _t.chmod(0o444)
    from testbed.assemble_nist.leakcheck import record_leak_check
    record_leak_check(jd, pathlib.Path(ws), [])
    (jd / "cell.json").write_text(json.dumps(dict(tasks=tasks, repo=repo, base_ckpt=f"{OP.ROOT}/{a.ckpt}", pool="wspdev", stage=str(stage),
                                                  server_stage=f"{OP.ROOT}/{rs}", initial=fails, scanned=len(scanned)), indent=1))
    (jd / "operator_cursor.json").write_text(json.dumps(dict(order=order, next=0, used=sorted(scanned))))
    print(json.dumps(dict(job=jid, workspace=str(ws), tasks=tasks, initial_failures=fails, scanned=len(scanned), train=len(train)), indent=1))


if __name__ == "__main__":
    main()
