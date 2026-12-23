"""Repair jobs and agent workspaces (operator side).

A job = one failing deployment to repair:
  <kit>/runs/jobs/<job>/job.json        configuration (budget, KB mode, cap, paths) -- operator only
  <kit>/runs/jobs/<job>/store/          ModelStore (base + every patched version)
  <kit>/runs/jobs/<job>/requests/, logs/  rollout request queue and delivered episode logs (core.requests)
  <kit>/runs/jobs/<job>/state.json, calls.jsonl, driver.jsonl, kb_usage.jsonl
The agent workspace (opaque name, outside the kit) holds only copies:
  TASK.md (RECIPE + task description + network + tools), tool, models/, wslib/ (forward, ext, wspedit, kitlog),
  data/train/ (training dataset as native logs), logs/<batch>/ (delivered logs), reports/
"""
from __future__ import annotations
import hashlib, json, os, pathlib, secrets, shutil, sys, time

KIT = pathlib.Path(__file__).resolve().parent.parent.parent
JOBS = KIT / "runs" / "jobs"
WS_ROOT_DEFAULT = pathlib.Path(os.environ.get("WSP_WS_ROOT", "/home/wook/Airlab/weight_as_policy/wsp_kit_ws"))

KITLOG = '''"""Read kit episode logs inside the workspace (pure numpy).
  load(dir) -> (episodes, layout); episode = dict(meta=..., t=[T], obs=[T,D], action=[T,A], ...)
  layout = dict(obs_groups=[[name, dim], ...], action_groups=..., roles=...); slices(layout) -> {group: slice}"""
import json, os
import numpy as np


def load(d, arrays=True):
    lay = json.load(open(os.path.join(d, "layout.json"))) if os.path.exists(os.path.join(d, "layout.json")) else None
    eps = []
    for l in open(os.path.join(d, "episodes.jsonl")):
        if l.strip():
            m = json.loads(l); e = dict(meta=m)
            if arrays:
                e.update(dict(np.load(os.path.join(d, f"ep_{m['id']}.npz"))))
            eps.append(e)
    return eps, lay


def slices(layout):
    out, i = {}, 0
    for n, k in layout["obs_groups"]:
        out[n] = slice(i, i + k); i += k
    return out
'''

TOOL = """#!/bin/bash
# repair workspace tool (runs on the operator side)
export MUJOCO_GL=egl PYTHONPATH=%(kit)s
exec %(py)s -m wsp_kit.runner.tool "$(dirname "$(readlink -f "$0")")" "$@"
"""

INTRO_SHIFT = """# Repair task: a deployed robot policy fails after a change in its cell

You are a weight-space engineer. A robot policy learned by imitation works in the cell it was developed in, but
fails more often in its current deployment. **Your job: find out why from the logs, the training data and the
network itself, then repair the policy by editing its weights (or adding small declared structure), confirming
with a few real rollouts.** Nobody tells you the cause. Follow the recipe below."""

INTRO_SHIFT_RL = INTRO_SHIFT.replace("A robot policy learned by imitation", "A robot policy learned by reinforcement learning")

TASK = """%(INTRO)s

%(TASKDESC)s

%(NET)s

%(EXT)s

## What you have (all inside this directory)
- `logs/initial/`: episode logs of the deployed (base) policy in the current cell, as delivered by the line.
- `data/train/`: the original training dataset (demonstrations), same log format.
- `models/base.pt`: the deployed policy (plain torch state_dict); every version you create appears in `models/`.
- `wslib/`: `odepolicy.py`-style forward pass of the network, `ext.py` (extensions), `wspedit/` (edit tools: read the
  module docstrings, they say when to use each), `kitlog.py` (log reader), example patches.
- The knowledge base of earlier failures and repairs, through `./tool kb ...`%(KBNOTE)s.

## Tools (run with Bash exactly as `./tool ...`; nothing else is available in the shell). `./tool help` lists all.
Offline (free): status, inspect, diagnose, ood, replay, sensitivity, kb, patch, gate, py.
Robot time (budgeted): `request <model> --n N` files a rollout request. A human operator approves it (after the
safety gate), runs it on the robot and uploads the logs to `logs/<request id>/`. This takes a long time: after
filing a request, write your notes to JOURNAL.md and END YOUR TURN; you will be resumed when the logs arrive.

## Budget and rules
1. Robot budget: %(EPS)d episodes in at most %(BATCH)d batches in total (requests are charged when filed). LLM budget is limited too.
2. **Before your first patch**, write `DIAGNOSIS.md` (hypotheses, evidence with [real_log]/[rollout_request] marks,
   discriminating tests, confidence). The patch command refuses to run without it. Append dated revisions; keep the original.
3. A patch is a python file defining `apply(sd) -> sd` (see `wslib/example_patch.py`). Closed-form computation only:
   no iterative gradient training (no autograd/backward/optimizers).
4. Keep `JOURNAL.md` up to date (what you did, results, next step): your session may be restarted with only your files.
5. When done: `./tool submit <model>`, write `REPORT.md`, write `KB_DRAFT.yaml` and register it with `./tool kb draft KB_DRAFT.yaml`.
6. Work only inside this directory. Do not try to find out how the tool, the robot or the operator side is implemented.

---
%(RECIPE)s
"""

EXT_DOC = """## Architecture extension (allowed)
Besides editing values you may add structure, declared (not coded): extra MLP blocks reading existing signals
(observation frames, condition, hidden states, ODE state), combined into a target node by add or FiLM, and LoRA terms
on any base Linear (`wslib/ext.py` docstring: format, exact forward, `init_params`, `set_arch`, `validate`).
Allowed modules: Linear, SiLU/ReLU/tanh/GELU/sigmoid, LayerNorm, residual add, concatenation, FiLM. No new inputs, no
external controller code, no state-dependent branching. Added parameters <= %(CAP)d (%(FRAC)d%% of the base). Base
tensors keep their shapes."""


def create_job(sd, meta, dataset, initial_logs, task_md, budget_episodes=50, budget_batches=3, usd=15.0, kb_mode="full",
               kb_exclude=(), cap_frac=0.25, ws_root=None, strip_keys=(), note="", intro=None, recipe="RECIPE.md"):
    """sd/meta: base model; dataset: path of the training dataset (any supported format); initial_logs: log dirs from
    the failing deployment; task_md: description of robot/task/observation (no hints about the failure)."""
    from ..core.adapter import get_adapter
    from ..core.store import ModelStore
    from ..core.episode import EpisodeLog
    from ..formats import load_dataset
    ad = get_adapter(meta["kind"])
    jid = "job_" + time.strftime("%m%d") + "_" + secrets.token_hex(3); jd = JOBS / jid; jd.mkdir(parents=True)
    sd = {k: v for k, v in sd.items() if not any(s in k for s in strip_keys)}
    ModelStore.create(jd / "store", sd, meta)
    cap = ad.ext_cap(sd, cap_frac) if ad.supports_ext else 0
    ws_root = pathlib.Path(ws_root or WS_ROOT_DEFAULT); ws = ws_root / ("cell_" + secrets.token_hex(3))
    for d in ("models", "wslib", "wslib/wspedit", "data", "logs", "reports"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    import torch
    try:                                   # same bytes as the store's base: hard link (large image policies)
        os.link(ModelStore(jd / "store").path("base"), ws / "models" / "base.pt")
    except OSError:
        torch.save(sd, ws / "models" / "base.pt")
    for name, src in ad.agent_files(sd, meta).items():
        (ws / "wslib" / name).parent.mkdir(parents=True, exist_ok=True); (ws / "wslib" / name).write_text(src)
    for p in (KIT / "wsp_kit" / "edits").glob("*.py"):
        shutil.copy(p, ws / "wslib" / "wspedit" / p.name)
    (ws / "wslib" / "kitlog.py").write_text(KITLOG)
    tr, trl = load_dataset(dataset)
    L = EpisodeLog(ws / "data" / "train"); L.set_layout(trl)
    for e in tr:
        e.meta = {k: v for k, v in e.meta.items() if k in ("id", "outcome", "source", "split")}; L.append(e)
    Li = EpisodeLog(ws / "logs" / "initial"); n_init = 0
    for d in initial_logs:
        eps, lay = load_dataset(d)
        if Li.layout is None:
            Li.set_layout(lay)
        for e in eps:
            Li.append(e); n_init += 1
    kbnote = "" if kb_mode == "full" else " (some entries are withheld in this evaluation mode)"
    ext = (ad.ext_doc(sd, cap, cap_frac) if hasattr(ad, "ext_doc") else EXT_DOC % dict(CAP=cap, FRAC=int(100 * cap_frac))) if ad.supports_ext else ""
    task = TASK % dict(INTRO=intro or INTRO_SHIFT, TASKDESC=pathlib.Path(task_md).read_text().strip(), NET=ad.agent_net_doc(sd, meta), EXT=ext, KBNOTE=kbnote,
                       EPS=budget_episodes, BATCH=budget_batches, RECIPE=(KIT / recipe).read_text())
    (ws / "TASK.md").write_text(task)
    (ws / "tool").write_text(TOOL % dict(kit=KIT, py=sys.executable))
    for p in [ws / "tool", ws / "TASK.md", *(ws / "wslib").rglob("*"), *(ws / "models").glob("*"), *(ws / "data").rglob("*"), *(ws / "logs").rglob("*")]:
        if p.is_file():
            os.chmod(p, 0o555 if p.name == "tool" else 0o444)
    for d in [ws / "wslib", ws / "wslib" / "wspedit", ws / "data" / "train", ws / "logs" / "initial"]:
        os.chmod(d, 0o555)
    job = dict(id=jid, ws=str(ws), kind=meta["kind"], dataset=str(dataset), initial_logs=[str(x) for x in initial_logs], n_initial=n_init,
               task_md=str(task_md), budget=dict(episodes=budget_episodes, batches=budget_batches, usd=usd), kb_mode=kb_mode,
               kb_exclude=list(kb_exclude), cap=cap, cap_frac=cap_frac, strip_keys=list(strip_keys), created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               note=note, recipe=dict(file=str(recipe), sha256=hashlib.sha256((KIT / recipe).read_bytes()).hexdigest()))
    (jd / "job.json").write_text(json.dumps(job, indent=1))
    idx = JOBS / "index.json"; m = json.loads(idx.read_text()) if idx.exists() else {}
    m[str(ws)] = jid; idx.write_text(json.dumps(m, indent=1))
    return jid, ws


def job_for_ws(ws):
    m = json.loads((JOBS / "index.json").read_text())
    jid = m.get(str(pathlib.Path(ws).resolve()))
    if jid is None:
        raise SystemExit("unknown workspace")
    return jid, JOBS / jid, json.loads((JOBS / jid / "job.json").read_text())
