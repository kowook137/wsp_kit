"""Operator emulator for TB1-Seq (L2 stage A) jobs -- experimenters only. The cell is the lab server
(assembly-nist-seq, branch wsp-seq); everything runs through nist_tb1/code/seq_kit.py (the seq evaluator's own
episode loop, deterministic, torch threads 1, batch >= 4). HOLDOUT is never used in stage A (seq_kit.py refuses it).

  serve     claim an approved request -> export the model (seq evaluator "set" format; the operator-side critic is
            merged back) -> rollouts on the NEXT UNUSED dev entries (cursor <job>/operator_cursor.json: dev list shuffled
            with seed 0, interleaved over the 6 cells k x start kind) -> kit log -> <job>/logs/<request>
  criterion the harness criterion of an E job's submission (PLAN_LH v3.31) on the dev list: edited-only dev success
            >= 0.5 AND regcheck clean AND single-slot max |delta a| <= 1e-3 -> job.json "criterion";
            results/l2_stageA/<job>_judge.{csv,json}
  b8        random controls (B8, seeds 1000-1002) of a job's submission, same metrics -> results/l2_stageA/<job>_B8_s<seed>.*
usage: python -m testbed.assemble_nist.seq_operator serve --job runs/jobs/<job> [--watch] [--auto_approve]
       python -m testbed.assemble_nist.seq_operator criterion --job runs/jobs/<job> [--model NAME]
       python -m testbed.assemble_nist.seq_operator b8 --job runs/jobs/<job> [--model NAME] [--seeds 1000 1001 1002]"""
import argparse, json, pathlib, shlex, time

import torch

from . import operator as OP

KIT = OP.KIT
SEQ_REPO = f"{OP.ROOT}/assembly-nist-seq"
RESULTS = KIT.parent / "nist_tb1" / "results" / "l2_stageA"
CRIT = dict(dev_success_min=0.5, slot_max_abs_da=1e-3)


def sync_code():
    OP._sh(f"rsync -c {KIT}/wsp_kit/plugins/assemble_nist_seq/netsrc.py {OP.HOST}:{OP.HOST_ROOT}/code/wsp_nist/seq_netsrc.py")
    OP._sh(f"rsync -c {KIT}/wsp_kit/plugins/assemble_nist_seq/ext.py {OP.HOST}:{OP.HOST_ROOT}/code/wsp_nist/seq_ext.py")


def remote(inner, timeout=7200):
    return OP.remote(inner, repo=SEQ_REPO, timeout=timeout)


def export_sd(job, sd, meta, tag):
    """A state dict -> set checkpoint on the server (runs/kit/jobs/<job>/models/<tag>.pt); returns the container path."""
    from wsp_kit.core.adapter import get_adapter
    job = pathlib.Path(job); loc = job / "export" / f"{tag}.pt"; loc.parent.mkdir(exist_ok=True)
    get_adapter(meta["kind"]).export_checkpoint(sd, meta, loc)
    rel = f"runs/kit/jobs/{job.name}/models"; remote(f"mkdir -p ../{rel}")
    OP._sh(f"rsync -a {loc} {OP.HOST}:{OP.HOST_ROOT}/{rel}/{tag}.pt"); loc.unlink()
    return f"../{rel}/{tag}.pt"


def serve_once(job, auto_approve=False, worker="sim-operator-seq"):
    from wsp_kit.core.requests import RequestQueue
    from wsp_kit.core.store import ModelStore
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
            entries = OP.take(job, r["n"])
            st = ModelStore(job / "store")
            ck = export_sd(job, st.load(r["model"]), st.meta, r["model"]); out = f"runs/kit/jobs/{job.name}/req/{r['id']}"
            remote(f"rm -rf ../{out} ../{out}.map.json && mkdir -p ../runs/kit/jobs/{job.name}/req && ../env/bin/python seq_kit.py rollout "
                   f"--policy {ck} --episodes {','.join(entries)} --out ../{out} --model {r['model']} --request {r['id']} "
                   f"--procs {max(1, min(OP.MAX_PROCS, len(entries) // 4))} 2> ../{out}.err | tail -n 1")
            dst = job / "logs" / r["id"]; dst.mkdir(parents=True, exist_ok=True)
            OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{out}/ {dst}/")
            n = sum(1 for l in (dst / "episodes.jsonl").read_text().splitlines() if l.strip())
            with open(job / "operator_log.jsonl", "a") as f:
                f.write(json.dumps(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), request=r["id"], model=r["model"], entries=entries)) + "\n")
            q.complete(r["id"], dst, n, interventions=0, notes=f"ran {n} episodes")
        except Exception as ex:
            q.update(r["id"], state="failed", operator_notes=f"operator error: {type(ex).__name__}")
            with open(job / "operator_log.jsonl", "a") as f:
                f.write(json.dumps(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), request=r["id"], error=str(ex)[-3000:])) + "\n")
            raise
        n_done += 1


def _judge(job, ck, tag, label):
    """seq_kit.py judge on the dev list -> results/l2_stageA/<tag>.{csv,json}."""
    job = pathlib.Path(job); c = OP.cell(job); out = f"runs/kit/jobs/{job.name}/judge/{tag}"
    remote(f"mkdir -p ../runs/kit/jobs/{job.name}/judge && ../env/bin/python seq_kit.py judge --policy {ck} --out ../{out} "
           f"--label {shlex.quote(label)} --base_csv {c['base_dev_csv']} --nthread {OP.MAX_PROCS} > ../{out}.log 2>&1", timeout=4 * 3600)
    RESULTS.mkdir(parents=True, exist_ok=True)
    OP._sh(f"rsync -a {OP.HOST}:{OP.HOST_ROOT}/{out}.json {OP.HOST}:{OP.HOST_ROOT}/{out}.csv {RESULTS}/")
    return json.loads((RESULTS / f"{tag}.json").read_text())


def _submitted(job, model):
    return model or json.loads((pathlib.Path(job) / "state.json").read_text()).get("submitted") or "base"


def criterion(job, model=None):
    from wsp_kit.core.store import ModelStore
    from .regcheck import record as reg_record
    job = pathlib.Path(job); j = json.loads((job / "job.json").read_text()); model = _submitted(job, model)
    sync_code(); st = ModelStore(job / "store")
    ck = export_sd(job, st.load(model), st.meta, f"crit_{model}")
    res = _judge(job, ck, f"{job.name}_judge", f"{job.name}:{model}")
    kinds = reg_record(job, pathlib.Path(j["ws"]))
    rec = dict(model=model, dev_success=res["dev"]["success"], by_remaining=res["dev"]["by_remaining"],
               slot_max_abs_da=res["slot_equivalence"]["max_abs_da"], regcheck_clean=not kinds, regcheck_kinds=kinds, criteria=CRIT,
               files=[str(RESULTS / f"{job.name}_judge.json"), str(RESULTS / f"{job.name}_judge.csv")], ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
    rec["pass"] = bool(rec["dev_success"] >= CRIT["dev_success_min"] and rec["regcheck_clean"] and rec["slot_max_abs_da"] <= CRIT["slot_max_abs_da"])
    j = json.loads((job / "job.json").read_text()); j["criterion"] = rec; (job / "job.json").write_text(json.dumps(j, indent=1))
    return rec


def b8_state(sd_base, sd_sub, seed, is_ext):
    """B8 random control: for every existing tensor the submission changed, base + Gaussian delta with the same Frobenius
    norm; for added (extension) tensors, the same structure with Gaussian weights scaled to each submitted tensor's norm."""
    g = torch.Generator().manual_seed(seed); out = {k: v.clone() for k, v in sd_base.items()}; info = {}
    for k in sorted(sd_sub):
        if k.startswith("pts.") or k in ("norm.count", "norm.count_col"):
            continue
        if k == "arch.json":
            out[k] = sd_sub[k].clone(); continue
        if is_ext(k) or k not in sd_base:
            nrm = float(sd_sub[k].float().norm()); G = torch.randn(sd_sub[k].shape, generator=g)
            out[k] = (G * (nrm / float(G.norm())) if nrm > 0 else torch.zeros_like(G)).to(sd_sub[k].dtype); info[k] = dict(kind="added", norm=nrm)
        elif sd_sub[k].shape == sd_base[k].shape and not torch.equal(sd_sub[k], sd_base[k]):
            d = (sd_sub[k].double() - sd_base[k].double()); nrm = float(d.norm()); G = torch.randn(d.shape, generator=g, dtype=torch.float64)
            out[k] = (sd_base[k].double() + G * (nrm / float(G.norm()))).to(sd_base[k].dtype); info[k] = dict(kind="changed", norm=nrm)
    if "norm.var" in out and not bool((out["norm.var"] > -1e-5).all()):
        info["warning"] = "norm.var + 1e-5 <= 0 for some columns after the random delta"
    return out, info


def b8(job, model=None, seeds=(1000, 1001, 1002)):
    from wsp_kit.core.store import ModelStore
    job = pathlib.Path(job); j = json.loads((job / "job.json").read_text()); model = _submitted(job, model)
    sync_code(); st = ModelStore(job / "store"); ad = st.adapter
    sd_sub = st.load(model)
    sd_ref = st.load("base")              # E: the job's base; E+B: the job's base IS the parent E submission
    out = {}
    for s in seeds:
        sd_b8, info = b8_state(sd_ref, sd_sub, s, ad.is_ext_key)
        ck = export_sd(job, sd_b8, st.meta, f"b8_{model}_s{s}")
        res = _judge(job, ck, f"{job.name}_B8_s{s}", f"{job.name}:B8_s{s}")
        res["b8"] = dict(seed=s, submission=model, job_kind=j.get("job_kind"), tensors=info)
        (RESULTS / f"{job.name}_B8_s{s}.json").write_text(json.dumps(res, indent=1))
        out[s] = dict(dev_success=res["dev"]["success"], slot_max_abs_da=res["slot_equivalence"]["max_abs_da"], n_tensors=len(info))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["serve", "criterion", "b8"]); ap.add_argument("--job", required=True)
    ap.add_argument("--watch", action="store_true"); ap.add_argument("--auto_approve", action="store_true"); ap.add_argument("--poll", type=float, default=15)
    ap.add_argument("--model"); ap.add_argument("--seeds", nargs="*", type=int, default=[1000, 1001, 1002])
    a = ap.parse_args(argv)
    if a.mode == "criterion":
        print(json.dumps(criterion(a.job, a.model), indent=1)); return
    if a.mode == "b8":
        print(json.dumps(b8(a.job, a.model, a.seeds), indent=1)); return
    while True:
        n = serve_once(a.job, a.auto_approve)
        if n:
            print(f"{time.strftime('%H:%M:%S')} served {n} request(s)", flush=True)
        if not a.watch or (pathlib.Path(a.job) / "STOP_OPERATOR").exists():
            break
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
