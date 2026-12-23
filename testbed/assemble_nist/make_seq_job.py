"""Create a TB1-Seq (L2 stage A) WSP job -- operator side.

Job kinds (PLAN_LH v3.31): E = existing parameters only (kind assemble_nist_seq: validate_patch rejects any added tensor);
E+B = declared blocks / LoRA allowed under the parameter cap (kind assemble_nist_seq_eb), created only from an E job whose
submission failed the harness criterion (--parent <E job>): base = the E job's submitted model, logs/initial = the E
job's initial failures + its confirmation logs (labelled "previous attempt"), previous_attempt/DIAGNOSIS.md, fresh
confirmation budget.
Inputs (shared, built once on the server): start_ckpt (nist_tb1/runs/l2/start_ckpt.pt, PLAN_LH v3.32) -> kit bundle
(actor + point tables, NO critic) + operator-side critic; data/train = deterministic rollouts of the original
single-part policy (it12500 with the wsp-obsx frame) on single-part train-bank starts of the 8 peg / rod tasks
(runs/l2/ref_single, single-part observation format, obs 56); the seq evaluator's dev results of start_ckpt
(runs/l2/start_ckpt_dev.csv) as the base reference.
logs/initial (E): 6 dev failures of start_ckpt, the first entry of each cell (k = 2 / 3 x loose / held / assembled) in
the job's dev order (dev list shuffled per cell with seed 0, cells interleaved); they count as used.
Checks: KB blind (kbcheck), fitting helpers disabled + RULES_MD (regcheck), leak scan with seq-specific tokens.
usage: python -m testbed.assemble_nist.make_seq_job [--parent runs/jobs/<E job>]
"""
import argparse, hashlib, json, os, pathlib, shutil, time

from . import operator as OP
from . import seq_operator as SO

L2 = "runs/l2"
SEQ_LEAK_PATTERNS = [r"parts_done", r"part_done", r"\bregressions\b", r"others_moved", r"\bB7\b", r"b7chain", r"\bchain\b",
                     r"any_once", r"\bholdout\b", r"transplant", r"\border=", r"\bcorrect order\b", r"\btarget slot\b",
                     r"target_obs_slot", r"\bn_pre\b", r"\bl2eval\b", r"\bl2train\b", r"start_ckpt", r"it12500", r"\bTB1-Seq\b"]
CELLS = [(k, s) for k in (2, 3) for s in ("loose", "held", "assembled")]
SINGLE_TABLE = ("obs [T, 56] = the single-part policy's observation: the same 39 proprio channels as above, tcp_R 9, "
                "part_p 3, part_q 4 (the one part's pose) and task 1 (its type, index into R4 R8 R12 R16 P4 P8 P12 P16 Gs Gm Gl N4 "
                "N8 N12 N16 BNC DSUB RJ45 USB WP); action [T, 8]; t [T]")


def dev_order(meta):
    import numpy as np
    per = {c: [e for e, m in meta.items() if (m["k"], m["start_kind"]) == c] for c in CELLS}
    per = {c: [v[i] for i in np.random.default_rng([0, n]).permutation(len(v))] for n, (c, v) in enumerate(per.items())}
    out, i = [], 0
    while any(i < len(v) for v in per.values()):
        out += [v[i] for v in per.values() if i < len(v)]; i += 1
    return out


def task_md(out, kind, cap=None, previous=False):
    from wsp_kit.plugins.assemble_nist_seq import netsrc as N
    from .make_job import MEANING
    mean = dict(MEANING)
    for s in range(N.K):
        mean.update({f"s{s}_mask": f"slot {s}: 1 if a part is in this slot, 0 if empty",
                     f"s{s}_task": f"slot {s}: part type, index into ({', '.join(N.TASKS)}); -1 if empty",
                     f"s{s}_part_p": f"slot {s}: part position, world [m]", f"s{s}_part_q": f"slot {s}: part orientation quaternion (w, x, y, z)"})
    mean["tcp_R"] = "TCP rotation matrix, row-major"
    rows = "\n".join(f"| {g} | {k} | {mean[g]} |" for g, k in N.OBS_GROUPS)
    scope = ("Edit scope for this job: existing parameters only (no added parameters, layers or blocks)." if kind == "E" else
             f"Edit scope for this job: added blocks allowed (cap: {cap} added parameters).")
    prev = ("- This job continues a previous attempt on the same policy: `models/base.pt` is the previous attempt's submitted "
            "model; `previous_attempt/DIAGNOSIS.md` is its diagnosis; `logs/initial/` also holds its confirmation rollouts "
            "(episode `notes` = \"previous attempt\").\n") if previous else ""
    train = ("rollouts of the original single-part policy, each with exactly one part on the board (the 8 part types above, "
             "start states from that policy's training distribution), run deterministically, in the single-part observation "
             "format: " + SINGLE_TABLE + ". Episode metadata: id, outcome, source, split. The kit's tools (diagnose, replay, "
             "gate) read these rows as set observations with that one part in slot 0 and slots 1, 2 empty.")
    src = (pathlib.Path(__file__).parent / "task_seq.md").read_text()
    out.write_text(src % dict(SCOPE=scope, PREVIOUS=prev, OBS_TABLE=rows, TRAIN=train))
    return out


def stage(tag):
    """Local copies of the shared inputs (bundle, critic, reference bundle, data/train)."""
    from wsp_kit.runner.workspace import KIT
    st = KIT / "runs" / "nist_cells" / tag; st.mkdir(parents=True, exist_ok=True)
    H = f"{OP.HOST}:{OP.HOST_ROOT}/{L2}"
    # always re-sync by checksum: the shared inputs may be rebuilt on the server (a stale local copy must never be used)
    OP._sh(f"rsync -ac {H}/kitbase/bundle.pt {H}/kitbase/critic.pt {H}/ref_single_bundle.pt {st}/ && rsync -ac --delete {H}/ref_single/ {st}/train/")
    return st


def _content_sha(sd):
    """sha256 over the sorted (name, dtype, shape, bytes) of every tensor of a state dict (independent of file packaging)."""
    import hashlib, torch
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def _check_base(jd, ws, st, kind, expected_sd):
    """Round-1 lesson (2026-11-30): the workspace base must be the intended model. E: the local bundle equals the server's
    kitbase bundle (md5) and kitbase is newer than start_ckpt; workspace base.pt content == bundle. E+B: base.pt content ==
    the parent's submitted model. Recorded in job.json; mismatch fails the job creation."""
    import hashlib, torch
    b = torch.load(ws / "models" / "base.pt", map_location="cpu", weights_only=False)
    b = b.get("model", b) if isinstance(b, dict) and "model" in b else b
    got, exp = _content_sha(b), _content_sha(expected_sd)
    rec = dict(workspace_base_sha256=got, expected_sha256=exp, match=got == exp, kind=kind)
    if kind == "E":
        loc = hashlib.md5((st / "bundle.pt").read_bytes()).hexdigest()
        rem = SO.remote(f"md5sum ../{L2}/kitbase/bundle.pt | cut -d' ' -f1; stat -c %Y ../{L2}/kitbase/bundle.pt ../{L2}/start_ckpt.pt").split()
        rec.update(local_bundle_md5=loc, server_bundle_md5=rem[0], kitbase_mtime=int(rem[1]), start_ckpt_mtime=int(rem[2]),
                   bundle_synced=loc == rem[0], kitbase_newer_than_start=int(rem[1]) >= int(rem[2]))
        ok = rec["match"] and rec["bundle_synced"] and rec["kitbase_newer_than_start"]
    else:
        ok = rec["match"]
    j = json.loads((jd / "job.json").read_text()); j["base_check"] = rec; (jd / "job.json").write_text(json.dumps(j, indent=1))
    assert ok, f"workspace base is not the intended model: {rec}"
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", default=None, help="E job whose submission failed the criterion -> create its E+B job")
    ap.add_argument("--episodes", type=int, default=20); ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--cap_frac", type=float, default=0.25); ap.add_argument("--ws_root"); ap.add_argument("--stage", default="l2_seq_inputs")
    ap.add_argument("--recipe", default="RECIPE_v0_2.md")
    from .kbcheck import add_args as _kb_args; _kb_args(ap)
    a = ap.parse_args(argv)
    from wsp_kit.core.adapter import get_adapter
    from wsp_kit.core.store import ModelStore
    from wsp_kit.runner.workspace import create_job, INTRO_SHIFT_RL, KIT
    SO.sync_code()
    st = stage(a.stage)
    start = json.loads(SO.remote(f"cat ../{L2}/start_ckpt.json"))
    commit = SO.remote("git -C ../assembly-nist-seq rev-parse HEAD").strip()
    kind = "E" if a.parent is None else "E+B"
    adk = "assemble_nist_seq" if kind == "E" else "assemble_nist_seq_eb"
    ad = get_adapter(adk)
    sd, meta = ad.import_checkpoint(str(st / "bundle.pt"), critic_file=str(st / "critic.pt"), reference_bundle=str(st / "ref_single_bundle.pt"))
    devmeta = json.loads(SO.remote(f"../env/bin/python seq_kit.py devmeta"))
    order = dev_order(devmeta)
    jtag = "seq_" + hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]; tmp = st / jtag; tmp.mkdir()
    previous = None
    if kind == "E":
        firsts = [next(e for e in order if (devmeta[e]["k"], devmeta[e]["start_kind"]) == c) for c in CELLS]
        out = f"runs/kit/cells/{jtag}/initial"
        SO.remote(f"mkdir -p ../runs/kit/cells/{jtag} && ../env/bin/python seq_kit.py rollout --policy ../{L2}/start_ckpt.pt "
                  f"--episodes {','.join(firsts)} --out ../{out} --request initial --procs 1 2> ../{out}.err | tail -n 1")
        OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{out}/ {tmp}/initial/")
        initial_dirs = [str(tmp / "initial")]; used = firsts
    else:                                # E+B from a failed E job
        pj = pathlib.Path(a.parent); pjob = json.loads((pj / "job.json").read_text())
        crit = pjob.get("criterion")
        if pjob.get("job_kind") != "E" or crit is None or crit.get("pass"):
            raise SystemExit("E+B jobs are created only from an E job whose criterion record exists and failed")
        pst = ModelStore(pj / "store"); sub = crit["model"]
        sd = pst.load(sub)
        if any(ad.is_ext_key(k) for k in sd):
            raise SystemExit("the E submission carries extension tensors")
        from wsp_kit.core.episode import EpisodeLog, Episode
        merged = EpisodeLog(tmp / "initial")
        for d in [pathlib.Path(x) for x in pjob["initial_logs"]] + sorted((pj / "logs").glob("rq_*")):
            L = EpisodeLog(d)
            if merged.layout is None:
                merged.set_layout(L.layout)
            for e in L.load():
                if d.name.startswith("rq_"):
                    e.meta["notes"] = "previous attempt"
                merged.append(e)
        initial_dirs = [str(tmp / "initial")]; used = []
        previous = dict(job=pj.name, model=sub, diagnosis=str(pathlib.Path(pjob["ws"]) / "DIAGNOSIS.md"))
        pc = json.loads((pj / "operator_cursor.json").read_text()); used = pc["used"]
    cap = ad.ext_cap(sd, a.cap_frac) if ad.supports_ext else None
    tmd = task_md(tmp / "task.md", kind, cap, previous is not None)
    meta["job_kind"] = kind
    from .kbcheck import l2_draft_ids
    a.kb_exclude = sorted(set(a.kb_exclude) | set(l2_draft_ids(KIT / "runs" / "jobs")))   # earlier L2 drafts never visible
    jid, ws = create_job(sd, meta, str(st / "train"), initial_dirs, str(tmd), a.episodes, a.batches, None, a.kb_mode, a.kb_exclude,
                         a.cap_frac, a.ws_root, (), f"L2 stage A {kind} job" + (f" (parent {previous['job']})" if previous else ""),
                         intro=INTRO_SHIFT_RL, recipe=a.recipe)
    ws = pathlib.Path(ws); jd = KIT / "runs" / "jobs" / jid
    if previous:
        os.chmod(ws, 0o755); (ws / "previous_attempt").mkdir()
        shutil.copy(previous["diagnosis"], ws / "previous_attempt" / "DIAGNOSIS.md"); os.chmod(ws / "previous_attempt" / "DIAGNOSIS.md", 0o444)
    from .kbcheck import record_kb_view
    from .regcheck import disable_fitting_tools, RULES_MD
    from .leakcheck import record_leak_check
    record_kb_view(jd, ws, a.kb_mode, a.kb_exclude)
    disabled = disable_fitting_tools(ws)
    t = ws / "TASK.md"; t.chmod(0o644); t.write_text(t.read_text().rstrip("\n") + "\n" + RULES_MD); t.chmod(0o444)
    from .seq_taskfix import fix_workspace          # planner review 2026-11-30: seq-specific wording of the shared template
    fix_workspace(ws)
    record_leak_check(jd, ws, (), SEQ_LEAK_PATTERNS)
    j = json.loads((jd / "job.json").read_text())
    j.update(job_kind=kind, parent_job=previous["job"] if previous else None, parent_model=previous["model"] if previous else None,
             edit_scope="existing parameters only" if kind == "E" else f"added blocks allowed (cap {cap})", fitting_tools_disabled=disabled,
             wsp_seq_commit=commit, start_ckpt=dict(file=start["file"], md5=start["md5"]), caps=dict(max_calls=3, max_turns=40, work_minutes=20,
             confirmation_episodes=a.episodes))
    (jd / "job.json").write_text(json.dumps(j, indent=1))
    _check_base(jd, ws, st, kind, sd)
    (jd / "cell.json").write_text(json.dumps(dict(kind="tb1seq", repo=SO.SEQ_REPO, base_set=f"{OP.ROOT}/{L2}/start_ckpt.pt",
                                                  base_dev_csv=f"../{L2}/start_ckpt_dev.csv", stage=str(st), wsp_seq_commit=commit,
                                                  initial=used if kind == "E" else None), indent=1))
    (jd / "operator_cursor.json").write_text(json.dumps(dict(order=order, next=0, used=sorted(used))))
    print(json.dumps(dict(job=jid, workspace=str(ws), job_kind=kind, parent=previous, initial_used=len(used), cap=cap,
                          leak_hits=len(j["leak_check"]["hits"]), kb_visible=len(j["kb_visible"]), commit=commit), indent=1))


if __name__ == "__main__":
    main()
