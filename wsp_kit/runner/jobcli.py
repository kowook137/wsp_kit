"""`wsp job ...`: repair jobs.
  wsp job create --store S | --ckpt C --kind K --layout L ; --dataset T --logs D [D ...] --task task.md
                 [--episodes 50 --batches 3 --usd 15 --kb_mode full|blind --kb_exclude ID ... --cap_frac 0.25 --strip KEY ...]
  wsp job status <job>                 budget, requests, models, KB usage
  wsp job approve <job> <rid> --by NAME [--override REASON]     human approval of a rollout request (gate attached)
  wsp job reject <job> <rid> --why TEXT
  wsp job leaktest <job> [--model sonnet]
  wsp job run <job> [--usd 15 --hours 6 --model opus]          the agent driver (async; restartable)
  wsp job collect <job>                submitted model, reports, KB draft -> kb/pending (with logged KB usage)"""
import argparse, json, pathlib, shutil


def main(argv):
    op, rest = argv[0], argv[1:]
    from .workspace import JOBS, create_job
    if op == "create":
        ap = argparse.ArgumentParser(prog="wsp job create"); ap.add_argument("--store"); ap.add_argument("--model", default=None)
        ap.add_argument("--ckpt"); ap.add_argument("--kind"); ap.add_argument("--layout"); ap.add_argument("--dataset", required=True)
        ap.add_argument("--logs", nargs="+", required=True); ap.add_argument("--task", required=True); ap.add_argument("--episodes", type=int, default=50)
        ap.add_argument("--batches", type=int, default=3); ap.add_argument("--usd", type=float, default=15.0); ap.add_argument("--kb_mode", default="full")
        ap.add_argument("--kb_exclude", nargs="*", default=[]); ap.add_argument("--cap_frac", type=float, default=0.25); ap.add_argument("--strip", nargs="*", default=[])
        ap.add_argument("--note", default=""); ap.add_argument("--ws_root")
        a = ap.parse_args(rest)
        if a.store:
            from ..core.store import ModelStore
            st = ModelStore(a.store); sd, meta = st.load(a.model or st.deployed()), st.meta
        else:
            from ..core.adapter import get_adapter
            from ..core.episode import Layout
            lay = Layout.from_json(json.loads(pathlib.Path(a.layout).read_text())) if a.layout else None
            sd, meta = get_adapter(a.kind).import_checkpoint(a.ckpt, layout=lay)
        jid, ws = create_job(sd, meta, a.dataset, a.logs, a.task, a.episodes, a.batches, a.usd, a.kb_mode, a.kb_exclude, a.cap_frac, a.ws_root, a.strip, a.note)
        print(json.dumps(dict(job=jid, workspace=str(ws)), indent=1))
    elif op == "status":
        from ..core.requests import RequestQueue
        jd = JOBS / rest[0]; job = json.loads((jd / "job.json").read_text())
        st = json.loads((jd / "state.json").read_text()) if (jd / "state.json").exists() else {}
        q = RequestQueue(jd)
        print(json.dumps(dict(job=job, state=st, requests=q.all(), usage=q.usage(),
                              driver=json.loads((jd / "driver_state.json").read_text()) if (jd / "driver_state.json").exists() else None), indent=1, default=str))
    elif op in ("approve", "reject"):
        from ..core.requests import RequestQueue
        ap = argparse.ArgumentParser(); ap.add_argument("job"); ap.add_argument("rid"); ap.add_argument("--by", default="human")
        ap.add_argument("--override"); ap.add_argument("--why", default=""); a = ap.parse_args(rest)
        q = RequestQueue(JOBS / a.job); r = q.get(a.rid)
        if op == "approve":
            print(json.dumps(q.approve(a.rid, a.by, r.get("gate", {}), a.override), indent=1))
        else:
            print(json.dumps(q.reject(a.rid, a.why, a.by), indent=1))
    elif op == "leaktest":
        from .leaktest import main as lt
        lt(rest)
    elif op == "run":
        from .driver import main as drv
        drv(rest)
    elif op == "collect":
        print(json.dumps(collect(rest[0]), indent=1, default=str))
    else:
        print(__doc__)


def collect(jid):
    """Gather a finished job: submitted model, REPORT/DIAGNOSIS, KB usage log; the KB draft goes to kb/pending/
    with the logged KB usage attached (what the agent was shown / opened)."""
    import yaml
    from .workspace import JOBS
    from ..kb.store import KB
    jd = JOBS / jid; job = json.loads((jd / "job.json").read_text()); ws = pathlib.Path(job["ws"])
    st = json.loads((jd / "state.json").read_text())
    out = dict(job=jid, submitted=st.get("submitted"))
    for f in ("REPORT.md", "DIAGNOSIS.md", "JOURNAL.md", "KB_DRAFT.yaml"):
        if (ws / f).exists():
            shutil.copy(ws / f, jd / f"agent_{f}")
    use = [json.loads(l) for l in (jd / "kb_usage.jsonl").read_text().splitlines()] if (jd / "kb_usage.jsonl").exists() else []
    opened = sorted({u["id"] for u in use if u["cmd"] == "kb show"}); shown = sorted({i for u in use for i in u.get("shown", [])})
    out["kb_usage_logged"] = dict(shown=shown, opened=opened, calls=len(use))
    if (jd / "kb_draft.yaml").exists():
        e = yaml.safe_load((jd / "kb_draft.yaml").read_text())
        ku = e.get("kb_usage") or {}
        ku["logged_by_tool"] = dict(shown_in_search_or_report=shown, opened=opened)
        e["kb_usage"] = ku; e["review"] = dict(by=None, date=None, notes=f"draft from {jid}")
        e["sources"] = [s if s.startswith("/") else str(ws / s) for s in e.get("sources", [])] + [str(jd)]
        p = KB().add_draft(e, overwrite=True); out["kb_pending"] = str(p)
    return out
