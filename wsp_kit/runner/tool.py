"""The agent's `./tool` (operator side). The agent sees only what this prints and the files it writes into the
workspace. Robot time exists only as asynchronous rollout requests; every other command is offline.
Every call is logged to <job>/calls.jsonl; knowledge-base access additionally to <job>/kb_usage.jsonl."""
from __future__ import annotations
import argparse, json, os, pathlib, shutil, subprocess, sys, time, traceback

HELP = """commands (models are names in ./models/, log batches are names in ./logs/, e.g. initial):
  help | status | logs                         budget, requests, models | delivered log batches with outcome summaries
  inspect <model>                              tensor stats, input-group weight norms, extension info
  diagnose [--logs B ...] [--model M] [--tag T]  failure report (outcomes, OOD vs training data, signatures, policy
                                               replay checks, KB candidates) -> reports/diag_<tag>.md/.json
  ood [--logs B ...]                           input OOD vs the training data (JSON)
  replay <cand> [--base base] [--logs B ...]   offline: candidate vs base planned actions on recorded states, split
                                               by outcome, plus the training data (retention) -> JSON
  sensitivity <model> [--shift CH=V ...] [--mask GROUP ...] [--logs B ...]
                                               offline: action change when an input is shifted / replaced by its
                                               training mean on recorded states
  kb list | kb search [--report reports/X.json | --tags JSON] | kb show <id> | kb schema | kb draft <file.yaml>
  patch <patch.py> --from <model> --name <new> apply  def apply(sd) -> sd  (sandboxed, validated); needs DIAGNOSIS.md
  gate <model> [--base base]                   offline safety gate (finite, limits, rate, retention on training data)
  request <model> --n N [--note TEXT] [--speed_scale S] [--supervised_first K]
                                               file a rollout request (needs a passing gate; charged now). Then end
                                               your turn: you are resumed when the operator has uploaded the logs.
  slotcheck <model> [--logs B ...] [--slot nearest|0|1|2|all] [--max_states N]
                                               set-input policies: on logged states keep ONE occupied slot (the
                                               others emptied) and report max/p99 |delta a| vs the single-part
                                               reference policy on that slot's part (nearest = part nearest the TCP)
  frames <batch> <episode id> [--steps S ...] [--every N] [--max 24]
                                               camera frames of a logged episode (image policies) -> a PNG contact
                                               sheet in reports/ that you can open (Read) and look at
  py <script.py> [args]                        run your own analysis script (sandboxed: workspace files + numpy/torch)
  submit <model>                               mark the final model (the last submit counts)
"""


def _sync_logs(jd, ws):
    """Copy delivered request logs into the workspace (read-only)."""
    from ..core.requests import RequestQueue
    new = []
    for r in RequestQueue(jd).all():
        if r["state"] == "done" and r.get("logs"):
            dst = ws / "logs" / r["id"]; src = pathlib.Path(r["logs"])
            src = src if src.is_absolute() else (jd / src).resolve() if (jd / src).exists() else src.resolve()
            if not dst.exists():
                os.chmod(ws / "logs", 0o755)
                shutil.copytree(src, dst)
                for p in dst.rglob("*"):
                    os.chmod(p, 0o444)
                os.chmod(dst, 0o555); new.append(r["id"])
    return new


def _logdirs(ws, names):
    names = names or sorted(p.name for p in (ws / "logs").iterdir() if p.is_dir())
    out = []
    for n in names:
        p = (ws / "logs" / n).resolve()
        if not str(p).startswith(str(ws)) or not (p / "episodes.jsonl").exists():
            raise SystemExit(f"no such log batch: {n} (have: {sorted(x.name for x in (ws / 'logs').iterdir())})")
        out.append(p)
    return out


_ADAPTER = []


def _load(dirs):
    """Episodes + layout; logs in another layout than the policy's (e.g. single-part reference rollouts for a set
    policy) are mapped by the adapter's adapt_episodes() when it has one."""
    from ..core.episode import load_logs
    eps, lay = load_logs([str(d) for d in dirs])
    if _ADAPTER and hasattr(_ADAPTER[0], "adapt_episodes"):
        eps, lay = _ADAPTER[0].adapt_episodes(eps, lay)
    return eps, lay


def _model(ws, name):
    name = name[:-3] if name.endswith(".pt") else name
    if "/" in name or name.startswith(".") or not (ws / "models" / f"{name}.pt").exists():
        raise SystemExit(f"no such model: {name} (have: {sorted(p.stem for p in (ws / 'models').glob('*.pt'))})")
    return name


def _kb(job):
    from ..kb.store import KB
    return KB(exclude=job["kb_exclude"] if job["kb_mode"] == "blind" else ())


def _kb_log(jd, rec):
    with open(jd / "kb_usage.jsonl", "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}) + "\n")


def _clean(text):
    """Remove operator-side paths (kit, python env) from text shown to the agent."""
    from .workspace import KIT
    for p in sorted({str(KIT), sys.prefix, sys.base_prefix}, key=len, reverse=True):
        text = text.replace(p, "<operator>")
    return text


def _sandbox_cmd(ws, script, args):
    return [sys.executable, "-I", str(pathlib.Path(__file__).parent / "sandbox_py.py"), str(ws), str(script), *map(str, args)]


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def main():
    from .workspace import job_for_ws
    ws = pathlib.Path(sys.argv[1]).resolve(); argv = sys.argv[2:]
    jid, jd, job = job_for_ws(ws)
    stp = jd / "state.json"
    st = json.loads(stp.read_text()) if stp.exists() else dict(calls=0, submitted=None, first_patch=None, requested_episodes=0, batches=0)
    cmd = argv[0] if argv else "help"; rest = argv[1:]; t0 = time.time(); rec = dict(cmd=cmd, args=rest)
    from ..core.store import ModelStore
    store = ModelStore(jd / "store")
    _ADAPTER[:] = [store.adapter]
    try:
        newlogs = _sync_logs(jd, ws)
        if newlogs:
            print(f"[new logs delivered: {', '.join(newlogs)}]")
        if cmd == "help":
            print(HELP)
        elif cmd == "status":
            from ..core.requests import RequestQueue
            q = RequestQueue(jd)
            print(json.dumps(dict(robot_budget=dict(episodes=job["budget"]["episodes"], batches=job["budget"]["batches"],
                                                    requested_episodes=st["requested_episodes"], requested_batches=st["batches"]),
                                  requests=[{k: r.get(k) for k in ("id", "model", "n", "state", "created", "episodes", "operator_notes", "reject_reason")} for r in q.all()],
                                  models=sorted(p.stem for p in (ws / "models").glob("*.pt")), submitted=st["submitted"],
                                  diagnosis_written=(ws / "DIAGNOSIS.md").exists()), indent=1))
        elif cmd == "logs":
            from ..core.metrics import episode_summary
            for d in _logdirs(ws, None):
                eps, _ = _load([d]); print(d.name, json.dumps(episode_summary(eps)))
        elif cmd == "inspect":
            m = _model(ws, rest[0]); sd = store.load(m) if m in store.names() else None
            print(json.dumps(_jsonable(store.adapter.inspect(sd, store.meta)), indent=1))
        elif cmd in ("diagnose", "ood"):
            ap = argparse.ArgumentParser(prog=cmd); ap.add_argument("--logs", nargs="*"); ap.add_argument("--model", default="base"); ap.add_argument("--tag")
            a = ap.parse_args(rest)
            eps, lay = _load(_logdirs(ws, a.logs)); tr, trl = _load([ws / "data" / "train"])
            if cmd == "ood":
                from ..diagnose import ood as O
                r = O.check(O.TrainingRef(tr, lay or trl), eps, store.adapter.normalizer(store.load(_model(ws, a.model)), store.meta)["obs"])
                r.pop("per_episode_groups"); print(json.dumps(r, indent=1))
            else:
                from ..diagnose.report import diagnose, to_markdown
                rep = diagnose(eps, lay or trl, tr, trl, store.adapter, store.load(_model(ws, a.model)), store.meta, _kb(job))
                tag = a.tag or f"{st['calls']:03d}"
                md = to_markdown(rep, f"Failure report ({', '.join(a.logs or ['all logs'])}; model {a.model})")
                (ws / "reports").mkdir(exist_ok=True)
                (ws / "reports" / f"diag_{tag}.md").write_text(md); (ws / "reports" / f"diag_{tag}.json").write_text(json.dumps(_jsonable(rep), indent=1))
                _kb_log(jd, dict(cmd="diagnose", shown=[c["id"] for c in rep.get("kb_candidates", [])]))
                print(md); print(f"\n[saved reports/diag_{tag}.md and .json]")
        elif cmd == "replay":
            ap = argparse.ArgumentParser(prog="replay"); ap.add_argument("cand"); ap.add_argument("--base", default="base"); ap.add_argument("--logs", nargs="*")
            a = ap.parse_args(rest)
            from ..diagnose import replay as R
            eps, _ = _load(_logdirs(ws, a.logs)); tr, _ = _load([ws / "data" / "train"])
            sb, sc = store.load(_model(ws, a.base)), store.load(_model(ws, a.cand))
            out = dict(logs=R.compare(store.adapter, store.meta, sb, sc, eps, max_states=2000),
                       training_data=R.compare(store.adapter, store.meta, sb, sc, tr, groups={"train": lambda e: True}, max_states=1500))
            print(json.dumps(out, indent=1))
        elif cmd == "sensitivity":
            ap = argparse.ArgumentParser(prog="sensitivity"); ap.add_argument("model"); ap.add_argument("--shift", nargs="*"); ap.add_argument("--mask", nargs="*")
            ap.add_argument("--logs", nargs="*"); a = ap.parse_args(rest)
            from ..diagnose import replay as R
            import numpy as np
            eps, lay = _load(_logdirs(ws, a.logs)); tr, trl = _load([ws / "data" / "train"])
            sh = {}
            for it in a.shift or []:
                k, v = it.split("="); sh[k] = float(v)
            mean = np.concatenate([e.arrays["obs"] for e in tr]).mean(0)
            print(json.dumps(R.sensitivity(store.adapter, store.load(_model(ws, a.model)), store.meta, eps, lay or trl, sh, a.mask, mean, max_states=1500), indent=1))
        elif cmd == "kb":
            from ..kb.store import render_entry
            from ..kb import schema
            kb = _kb(job); op = rest[0] if rest else "list"
            if op == "list":
                for e in kb.entries():
                    print(f"{e['id']:46s} {e['origin']:9s} {','.join(e['policy_kinds']):5s} {e['title']}")
                _kb_log(jd, dict(cmd="kb list"))
            elif op == "show":
                e = kb.get(rest[1]); print(render_entry(e)); _kb_log(jd, dict(cmd="kb show", id=rest[1]))
            elif op == "search":
                ap = argparse.ArgumentParser(prog="kb search"); ap.add_argument("--report"); ap.add_argument("--tags"); ap.add_argument("--k", type=int, default=5)
                a = ap.parse_args(rest[1:])
                if a.report:
                    p = (ws / a.report).resolve()
                    if not str(p).startswith(str(ws)):
                        raise SystemExit("report must be inside the workspace")
                    tags = json.loads(p.read_text())["signature"]["tag_prevalence"]
                elif a.tags:
                    tags = json.loads(a.tags)
                else:
                    raise SystemExit("kb search needs --report reports/diag_X.json or --tags '{\"tag\": prevalence}'")
                res = kb.search(tags, store.meta["kind"], k=a.k); print(json.dumps(res, indent=1))
                _kb_log(jd, dict(cmd="kb search", shown=[r["id"] for r in res]))
            elif op == "schema":
                print(schema.__doc__)
            elif op == "draft":
                import yaml
                p = (ws / rest[1]).resolve()
                if not str(p).startswith(str(ws)):
                    raise SystemExit("draft must be inside the workspace")
                try:
                    e = yaml.safe_load(p.read_text()); e["status"] = "pending"
                    schema.validate(e)
                except (schema.SchemaError, yaml.YAMLError, TypeError, AttributeError) as ex:
                    raise SystemExit(f"KB draft invalid: {ex}")
                dst = jd / "kb_draft.yaml"; dst.write_text(yaml.safe_dump(e, sort_keys=False, allow_unicode=True))
                print(f"draft {e['id']} valid; registered for human review"); _kb_log(jd, dict(cmd="kb draft", id=e["id"]))
            else:
                raise SystemExit("kb list | search | show <id> | schema | draft <file>")
        elif cmd == "patch":
            ap = argparse.ArgumentParser(prog="patch"); ap.add_argument("patch"); ap.add_argument("--from", dest="src", required=True); ap.add_argument("--name", required=True)
            a = ap.parse_args(rest)
            if not (ws / "DIAGNOSIS.md").exists() or (ws / "DIAGNOSIS.md").stat().st_size < 200:
                raise SystemExit("write your hypotheses and evidence to DIAGNOSIS.md (>= 200 bytes) before the first patch")
            if st["first_patch"] is None:
                shutil.copy(ws / "DIAGNOSIS.md", jd / "DIAGNOSIS_at_first_patch.md"); st["first_patch"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            if "/" in a.name or a.name.startswith(".") or a.name == "base" or (ws / "models" / f"{a.name}.pt").exists():
                raise SystemExit("invalid or existing --name")
            src = _model(ws, a.src); pp = (ws / a.patch).resolve()
            if not str(pp).startswith(str(ws)) or not pp.exists():
                raise SystemExit("patch file must be inside the workspace")
            runner = ws / "wslib" / "_apply_patch.py"
            if not runner.exists():
                from ..core.store import APPLY
                os.chmod(ws / "wslib", 0o755); runner.write_text(APPLY); os.chmod(runner, 0o444); os.chmod(ws / "wslib", 0o555)
            tmp = ws / "models" / f".{a.name}.tmp.pt"
            os.chmod(ws / "models", 0o755)
            r = subprocess.run(_sandbox_cmd(ws, runner, [pp, ws / "models" / f"{src}.pt", tmp]), capture_output=True, text=True, timeout=900, cwd=ws)
            if r.returncode != 0 or not tmp.exists():
                raise SystemExit("patch failed:\n" + _clean(r.stdout + r.stderr)[-3000:])
            import torch
            sd1 = torch.load(tmp, map_location="cpu", weights_only=True); tmp.unlink()
            try:
                recd = store.add_patched(sd1, src, a.name, pp, cap=job["cap"] or None)
            except ValueError as ex:
                raise SystemExit(f"invalid patch: {ex}")
            shutil.copy(store.path(a.name), ws / "models" / f"{a.name}.pt"); os.chmod(ws / "models" / f"{a.name}.pt", 0o444)
            print(json.dumps({k: recd.get(k) for k in ("name", "parent", "sha", "check", "added", "changed")}, indent=1, default=str))
            rec["result"] = dict(name=a.name, parent=src, check=recd.get("check"))
        elif cmd == "gate":
            ap = argparse.ArgumentParser(prog="gate"); ap.add_argument("model"); ap.add_argument("--base", default="base"); a = ap.parse_args(rest)
            from ..core.gate import summary
            rep = _gate(ws, store, a.model, a.base)
            print(summary(rep)); print(f"[full report: reports/gate_{a.model}.json]")
        elif cmd == "request":
            ap = argparse.ArgumentParser(prog="request"); ap.add_argument("model"); ap.add_argument("--n", type=int, required=True); ap.add_argument("--note", default="")
            ap.add_argument("--speed_scale", type=float); ap.add_argument("--supervised_first", type=int); a = ap.parse_args(rest)
            from ..core.requests import RequestQueue
            m = _model(ws, a.model); B = job["budget"]
            if a.n < 1 or st["requested_episodes"] + a.n > B["episodes"] or st["batches"] + 1 > B["batches"]:
                raise SystemExit(f"robot budget: requested {st['requested_episodes']}/{B['episodes']} episodes, {st['batches']}/{B['batches']} batches; "
                                 f"this request ({a.n}) does not fit")
            q = RequestQueue(jd)
            if q.open():
                raise SystemExit("another request is still open; wait for its logs")
            rep = _gate(ws, store, m, "base") if m != "base" else {"pass": True, "checks": {}, "note": "base model (already deployed)"}
            if not rep["pass"]:
                from ..core.gate import summary
                raise SystemExit("safety gate failed; the operator will not run this model:\n" + summary(rep))
            staged = {k: v for k, v in dict(speed_scale=a.speed_scale, supervised_first=a.supervised_first).items() if v is not None}
            r = q.submit(m, a.n, a.note, staged=staged, by="agent"); q.update(r["id"], gate=rep)
            st["requested_episodes"] += a.n; st["batches"] += 1
            print(f"request {r['id']} filed: {m} x {a.n}. It now waits for human approval and robot time; the logs will appear in "
                  f"logs/{r['id']}/. Update JOURNAL.md and end your turn now.")
            rec["episodes"] = a.n; rec["result"] = r["id"]
        elif cmd == "slotcheck":
            if not hasattr(store.adapter, "slotcheck"):
                raise SystemExit("slotcheck applies to set-input policies only")
            ap = argparse.ArgumentParser(prog="slotcheck"); ap.add_argument("model"); ap.add_argument("--logs", nargs="*")
            ap.add_argument("--slot", default="nearest", choices=["nearest", "0", "1", "2", "all"]); ap.add_argument("--max_states", type=int, default=4000)
            a = ap.parse_args(rest)
            eps, _ = _load(_logdirs(ws, a.logs))
            print(json.dumps(store.adapter.slotcheck(store.load(_model(ws, a.model)), store.meta, eps, a.slot, a.max_states), indent=1))
        elif cmd == "frames":
            ap = argparse.ArgumentParser(prog="frames"); ap.add_argument("batch"); ap.add_argument("ep"); ap.add_argument("--steps", nargs="*", type=int)
            ap.add_argument("--every", type=int); ap.add_argument("--max", type=int, default=24); a = ap.parse_args(rest)
            print(_frames(ws, a))
        elif cmd == "py":
            if not rest:
                raise SystemExit("usage: py <script.py> [args]")
            sp = (ws / rest[0]).resolve()
            if not str(sp).startswith(str(ws)):
                raise SystemExit("script must be inside the workspace")
            r = subprocess.run(_sandbox_cmd(ws, sp, rest[1:]), capture_output=True, text=True, timeout=900, cwd=ws,
                               env={"OMP_NUM_THREADS": "8", "PATH": "/usr/bin:/bin"})
            out = _clean(r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr else ""))
            print(out[-20000:]); print(f"[output truncated: {len(out)} chars]" if len(out) > 20000 else "", end="")
        elif cmd == "submit":
            m = _model(ws, rest[0]); st["submitted"] = m; print(f"submitted {m}"); rec["result"] = m
        else:
            print(HELP); raise SystemExit(f"unknown command {cmd}")
    except SystemExit as e:
        rec["error"] = str(e)
        if e.code not in (None, 0):
            print(f"error: {e}", file=sys.stderr)
        raise
    except BaseException:
        rec["error"] = "internal: " + traceback.format_exc()[-3000:]
        print("error: internal tool error (logged for the operator); check your arguments", file=sys.stderr)
        raise SystemExit(2)
    finally:
        st["calls"] += 1; stp.write_text(json.dumps(st, indent=1))
        rec["wall_s"] = round(time.time() - t0, 2)
        with open(jd / "calls.jsonl", "a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}, default=str) + "\n")


def _frames(ws, a):
    """Contact sheet: one row per selected step, cameras side by side, labelled with step and time."""
    import numpy as np
    from PIL import Image, ImageDraw
    d = _logdirs(ws, [a.batch])[0]
    from ..core.episode import EpisodeLog
    eps = EpisodeLog(d).load(ids={a.ep})
    if not eps:
        raise SystemExit(f"no episode {a.ep} in logs/{a.batch} (ids: {[m['id'] for m in EpisodeLog(d).metas()][:50]})")
    ep = eps[0]; A = ep.arrays
    cams = sorted(k[4:] for k in A if k.startswith("img_") and k != "img_step")
    if not cams:
        raise SystemExit("this log has no camera frames")
    st = A["img_step"]
    if a.steps:
        pos = np.clip(np.searchsorted(st, a.steps, side="right") - 1, 0, len(st) - 1)
    else:
        every = a.every or max(1, int(np.ceil(len(st) / a.max)))
        pos = np.arange(0, len(st), every)
    pos = pos[:a.max]
    h, w = A[f"img_{cams[0]}"].shape[1:3]; lab = 16; cols = 4
    rows = int(np.ceil(len(pos) / cols)); cw = w * len(cams) + 6
    sheet = Image.new("RGB", (cols * cw, rows * (h + lab)), (255, 255, 255)); dr = ImageDraw.Draw(sheet)
    for j, p in enumerate(pos):
        x0, y0 = (j % cols) * cw, (j // cols) * (h + lab)
        for ci, c in enumerate(cams):
            sheet.paste(Image.fromarray(A[f"img_{c}"][p]), (x0 + ci * w, y0 + lab))
        t = float(A["t"][min(int(st[p]), len(A["t"]) - 1)])
        dr.text((x0 + 2, y0 + 2), f"step {int(st[p])}  t={t:.2f}s", fill=(0, 0, 0))
    out = ws / "reports" / f"frames_{a.batch}_{a.ep}_{int(st[pos[0]])}-{int(st[pos[-1]])}.png"
    (ws / "reports").mkdir(exist_ok=True); sheet.save(out)
    return (f"saved {out.relative_to(ws)} ({len(pos)} frames; columns per frame: {', '.join(cams)}; frames exist at steps "
            f"{int(st[0])}, {int(st[1]) if len(st) > 1 else ''} ... {int(st[-1])}). Open it with your Read tool.")


def _gate_exclude(ws):
    """Specification jobs: job.json "gate_exclude" = {"file": <python file>, "fn": <name>} -> callable(obs rows) -> bool,
    the region where the job asks for a change (excluded from the retention check)."""
    from .workspace import job_for_ws
    spec = job_for_ws(ws)[2].get("gate_exclude")
    if not spec:
        return None
    import importlib.util
    m = importlib.util.spec_from_file_location("gate_exclude_mod", spec["file"]); mod = importlib.util.module_from_spec(m); m.loader.exec_module(mod)
    return getattr(mod, spec["fn"])


def _gate(ws, store, model, base):
    from ..core import gate as G
    eps, _ = _load(_logdirs(ws, None)); tr, _ = _load([ws / "data" / "train"])
    rep = G.check(store.adapter, store.meta, store.load(_model(ws, base)), store.load(_model(ws, model)), eps, tr, max_states=2000,
                  retention_exclude=_gate_exclude(ws))
    (ws / "reports").mkdir(exist_ok=True); (ws / "reports" / f"gate_{model}.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
