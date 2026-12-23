"""AssembleNIST trajectories -> wsp_kit episode logs (pure numpy; no kit import, so the cell side can run it too:
the operator copies this file next to netsrc.py into nist_tb1/code/wsp_nist/).

Input trajectory (p1_eval.py --save-traj-failures npz, or the live recorder of nist_kitlog.py rollout), per policy step:
  frame [T, F]   the newest proprio frame the policy saw (F = 30 released observation, 39 wsp-obsx) (its 5-frame history = the last 5 frames, the first frame
                 repeated at the reset, exactly as BatchedAssemblyEnv.set_states fills it)
  tcp_p [T, 3], tcp_R [T, 3, 3], part_p [T, 3], part_q [T, 4], finger [T, 2]   the point-cloud pose inputs
  action [T, 8]  what the policy commanded
Output episode arrays: t [T] (0.04 s per step), obs [T, F + 17] float32 (netsrc.obs_groups(F): frame F, tcp_R 9,
part_p 3, part_q 4, task 1 = global task index), action [T, 8] float32. A kit obs window [5, 47] (core.adapter.obs_windows, replicate-padded) is then
exactly the policy input. Per-step simulator truth (d_asm) is not written.
Metadata: id, outcome (success | timeout | safety | unstable), label_source, model, request, source, interventions,
notes, task, family, and the per-episode summary columns of p1_eval.py's CSV (passed in by the caller).
"""
from __future__ import annotations
import json, os
import numpy as np

try:
    from wsp_kit.plugins.assemble_nist import netsrc as N
except ImportError:                       # cell side: wsp_nist/{kitlog,netsrc}.py
    from . import netsrc as N

DT = 0.04
# Only operator-level labels reach the agent. The evaluator's diagnostic columns (d_asm*, grasped, lifted, reached_pre,
# contact_s, max_tilt, first_fail_phase) are derived from simulator ground truth and read like failure-cause labels,
# which the repair agent must not get (PLAN §5); they stay in the experimenters' CSVs only.
SUMMARY = ("success", "steps")


def layout_json(frame=30, fixture=False):
    return dict(obs_groups=[list(g) for g in N.obs_groups(frame, fixture)], action_groups=[list(g) for g in N.ACTION_GROUPS],
                roles=N.roles(frame), limits={})


def obs_of(tr, task):
    """Trajectory dict + task name -> obs [T, F + 17] float32 (+ fix_p, fix_q when the trajectory has them)."""
    fr = np.asarray(tr["frame"], np.float32); T, Fr = fr.shape
    fx = "fix_p" in tr
    sl = N.slices(Fr, fx)
    # the frame already holds tcp_p and finger (same float32 values the point cloud uses): check, do not duplicate
    if not (np.array_equal(fr[:, sl["tcp_p"]], np.asarray(tr["tcp_p"], np.float32))
            and np.array_equal(fr[:, sl["finger"]], np.asarray(tr["finger"], np.float32))):
        raise ValueError("trajectory: frame tcp_p/finger differ from the point-cloud inputs")
    o = np.empty((T, N.obs_dim(Fr, fx)), np.float32)
    o[:, :Fr] = fr
    if fx:
        o[:, sl["fix_p"]] = tr["fix_p"]; o[:, sl["fix_q"]] = tr["fix_q"]
    o[:, sl["tcp_R"]] = np.asarray(tr["tcp_R"], np.float32).reshape(T, 9)
    o[:, sl["part_p"]] = tr["part_p"]
    o[:, sl["part_q"]] = tr["part_q"]
    o[:, sl["task"]] = N.TASKS.index(task)
    return o


def arrays_of(tr, task):
    o = obs_of(tr, task)
    return dict(t=np.arange(len(o)) * DT, obs=o, action=np.asarray(tr["action"], np.float32))


def meta_of(ep_id, tr, task, row=None, model="base", request="initial", source="robot", notes=""):
    out = str(np.asarray(tr["outcome"]).item()) if "outcome" in tr else (row or {}).get("outcome")
    m = dict(id=ep_id, outcome=out, label_source="operator", model=model, request=request, source=source, interventions=0,
             notes=notes, task=task, family=str(np.asarray(tr["family"]).item()) if "family" in tr else (row or {}).get("family"))
    for k in SUMMARY:
        if row is not None and k in row:
            v = row[k]
            try:
                v = float(v) if k in ("d_asm_final", "min_d_asm", "contact_s", "max_tilt") else int(v) if k not in ("first_fail_phase",) else str(v)
            except (TypeError, ValueError):
                v = str(v)
            m[k] = None if isinstance(v, float) and not np.isfinite(v) else v
    return m


def write(out, metas, arrays):
    """Append episodes to a kit log dir (layout.json, episodes.jsonl, ep_<id>.npz)."""
    os.makedirs(out, exist_ok=True)
    dims = {a["obs"].shape[1] for a in arrays}
    if len(dims) != 1:
        raise ValueError(f"episodes with different obs widths {dims}")
    lay = layout_json(*N.layout_of_dim(dims.pop()))
    lp = os.path.join(out, "layout.json")
    if os.path.exists(lp) and json.load(open(lp)) != lay:
        raise ValueError(f"{out}: different layout")
    json.dump(lay, open(lp, "w"), indent=1)
    have = set()
    if os.path.exists(os.path.join(out, "episodes.jsonl")):
        have = {json.loads(l)["id"] for l in open(os.path.join(out, "episodes.jsonl")) if l.strip()}
    with open(os.path.join(out, "episodes.jsonl"), "a") as f:
        for m, a in zip(metas, arrays):
            assert m["id"] not in have, m["id"]
            np.savez_compressed(os.path.join(out, f"ep_{m['id']}.npz"), **a)
            f.write(json.dumps(m) + "\n")


def load_traj(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def read_csv_rows(path):
    import csv
    with open(path) as f:
        return {r["episode"]: r for r in csv.DictReader(f)}
