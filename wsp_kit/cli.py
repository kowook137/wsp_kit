"""wsp: command-line interface of the kit.

  wsp import   --ckpt C --kind ode --layout L.json --store S          import a trained policy into a model store
  wsp diagnose --logs D [D ...] --dataset T [--store S --model M] [--out report.md]
                                                                   failure report without any agent
  wsp ood      --logs D --dataset T                                 input OOD vs the training data only
  wsp replay   --store S --base base --cand v1 --logs D              offline candidate-vs-base action change
  wsp gate     --store S --cand v1 --logs D --dataset T              safety gate (offline) -> JSON
  wsp patch    --store S --patch p.py --from base --name v1          apply a patch (validated, versioned)
  wsp deploy   --store S --model v1 --by NAME --gate gate.json       move the DEPLOYED pointer   | wsp rollback --store S
  wsp kb search|show|validate|approve|reject|list ...               knowledge base
  wsp job create|status|request|approve|leaktest|run ...            repair jobs (wsp_kit.runner)
  wsp eval     --logs D [--ref D0]                                   operating metrics from labelled logs
"""
from __future__ import annotations
import argparse, json, pathlib, sys


def _load_logs(paths, roles=None):
    from .formats import load_dataset
    eps, layout = [], None
    for p in paths:
        e, l = load_dataset(p); eps += e; layout = layout or l
    if roles and layout is not None:
        layout.roles.update(roles)
    return eps, layout


def _store_model(a):
    if not getattr(a, "store", None):
        return None, None, None
    from .core.store import ModelStore
    st = ModelStore(a.store); m = a.model or st.deployed()
    return st.adapter, st.load(m), st.meta


def cmd_import(a):
    from .core.adapter import get_adapter
    from .core.episode import Layout
    from .core.store import ModelStore
    lay = Layout.from_json(json.loads(pathlib.Path(a.layout).read_text())) if a.layout else None
    sd, meta = get_adapter(a.kind).import_checkpoint(a.ckpt, layout=lay)
    ModelStore.create(a.store, sd, meta, name=a.name); print(f"imported {a.ckpt} -> {a.store} as {a.name}")


def cmd_diagnose(a):
    from .diagnose.report import diagnose, to_markdown
    from .kb.store import KB
    roles = json.loads(a.roles) if a.roles else None
    eps, lay = _load_logs(a.logs, roles); tr, trl = _load_logs([a.dataset], roles)
    if lay is None:
        lay = trl
    if a.unlabelled:
        for e in eps:
            e.meta["outcome"] = None
    ad, sd, meta = _store_model(a)
    rep = diagnose(eps, lay, tr, trl, ad, sd, meta, KB(a.kb, exclude=a.kb_exclude or ()), k=a.k)
    md = to_markdown(rep, a.title)
    if a.out:
        pathlib.Path(a.out).write_text(md); pathlib.Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1, default=str))
    print(md)


def cmd_ood(a):
    from .diagnose import ood as O
    eps, lay = _load_logs(a.logs); tr, trl = _load_logs([a.dataset])
    print(json.dumps({k: v for k, v in O.check(O.TrainingRef(tr, lay or trl), eps).items() if k != "per_episode_groups"}, indent=1))


def cmd_replay(a):
    from .core.store import ModelStore
    from .diagnose import replay as R
    st = ModelStore(a.store); eps, _ = _load_logs(a.logs)
    print(json.dumps(R.compare(st.adapter, st.meta, st.load(a.base), st.load(a.cand), eps), indent=1))


def cmd_gate(a):
    from .core.store import ModelStore
    from .core import gate as G
    st = ModelStore(a.store); eps, _ = _load_logs(a.logs); tr, _ = _load_logs([a.dataset]) if a.dataset else ([], None)
    rep = G.check(st.adapter, st.meta, st.load(a.base or st.deployed()), st.load(a.cand), eps, tr, retention_max=a.retention_max)
    s = json.dumps(rep, indent=1)
    if a.out:
        pathlib.Path(a.out).write_text(s)
    print(s)


def cmd_patch(a):
    from .core.store import ModelStore
    st = ModelStore(a.store); sd = st.load(getattr(a, "from"))
    cap = a.cap if a.cap is not None else st.adapter.ext_cap({k: v for k, v in st.load("base").items()}) if st.adapter.supports_ext else None
    print(json.dumps(st.apply_patch(a.patch, getattr(a, "from"), a.name, cap=cap, cwd=a.cwd), indent=1, default=str))


def cmd_deploy(a):
    from .core.store import ModelStore
    st = ModelStore(a.store); g = json.loads(pathlib.Path(a.gate).read_text())
    st.deploy(a.model, a.by, g); print("deployed", a.model)


def cmd_rollback(a):
    from .core.store import ModelStore
    print("rolled back to", ModelStore(a.store).rollback(a.why))


def cmd_kb(a):
    from .kb.store import KB, render_entry
    kb = KB(a.kb)
    if a.op == "list":
        for e in kb.entries():
            print(f"{e['id']:48s} {e['origin']:9s} {','.join(e['policy_kinds']):6s} {e['title']}")
        for e in kb.pending():
            print(f"[pending] {e['id']:38s} {e['title']}")
    elif a.op == "validate":
        errs = kb.validate_all(); print(json.dumps(errs, indent=1) if errs else "all entries valid"); sys.exit(1 if errs else 0)
    elif a.op == "show":
        print(render_entry(kb.get(a.arg)))
    elif a.op == "search":
        tags = json.loads(a.arg) if a.arg.strip().startswith("{") else json.loads(pathlib.Path(a.arg).read_text())["signature"]["tag_prevalence"]
        print(json.dumps(kb.search(tags, a.kind, k=a.k), indent=1))
    elif a.op == "approve":
        print(kb.approve(a.arg, a.by, a.notes))
    elif a.op == "reject":
        kb.reject(a.arg, a.by, a.notes); print("rejected", a.arg)
    elif a.op == "add":
        import yaml
        print(kb.add_draft(yaml.safe_load(pathlib.Path(a.arg).read_text())))


def cmd_eval(a):
    from .core.metrics import episode_summary, paired
    eps, _ = _load_logs(a.logs); out = dict(summary=episode_summary(eps))
    if a.ref:
        ref, _ = _load_logs(a.ref); out["ref"] = episode_summary(ref)
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import"); p.add_argument("--ckpt", required=True); p.add_argument("--kind", required=True)
    p.add_argument("--layout"); p.add_argument("--store", required=True); p.add_argument("--name", default="base"); p.set_defaults(f=cmd_import)
    p = sub.add_parser("diagnose"); p.add_argument("--logs", nargs="+", required=True); p.add_argument("--dataset", required=True)
    p.add_argument("--store"); p.add_argument("--model"); p.add_argument("--kb"); p.add_argument("--kb_exclude", nargs="*")
    p.add_argument("--k", type=int, default=5); p.add_argument("--out"); p.add_argument("--title", default="Failure diagnosis")
    p.add_argument("--unlabelled", action="store_true", help="ignore outcome labels (diagnosis must work without them)")
    p.add_argument("--roles", help='channel roles as JSON, e.g. {"qvel": "joint_velocity", "ee_wrench": "force"}'); p.set_defaults(f=cmd_diagnose)
    p = sub.add_parser("ood"); p.add_argument("--logs", nargs="+", required=True); p.add_argument("--dataset", required=True); p.set_defaults(f=cmd_ood)
    p = sub.add_parser("replay"); p.add_argument("--store", required=True); p.add_argument("--base", default="base"); p.add_argument("--cand", required=True)
    p.add_argument("--logs", nargs="+", required=True); p.set_defaults(f=cmd_replay)
    p = sub.add_parser("gate"); p.add_argument("--store", required=True); p.add_argument("--base"); p.add_argument("--cand", required=True)
    p.add_argument("--logs", nargs="+", required=True); p.add_argument("--dataset"); p.add_argument("--retention_max", type=float)
    p.add_argument("--out"); p.set_defaults(f=cmd_gate)
    p = sub.add_parser("patch"); p.add_argument("--store", required=True); p.add_argument("--patch", required=True); p.add_argument("--from", required=True)
    p.add_argument("--name", required=True); p.add_argument("--cap", type=int); p.add_argument("--cwd"); p.set_defaults(f=cmd_patch)
    p = sub.add_parser("deploy"); p.add_argument("--store", required=True); p.add_argument("--model", required=True); p.add_argument("--by", required=True)
    p.add_argument("--gate", required=True); p.set_defaults(f=cmd_deploy)
    p = sub.add_parser("rollback"); p.add_argument("--store", required=True); p.add_argument("--why", default="rollback"); p.set_defaults(f=cmd_rollback)
    p = sub.add_parser("kb"); p.add_argument("op", choices=["list", "validate", "show", "search", "approve", "reject", "add"]); p.add_argument("arg", nargs="?")
    p.add_argument("--kb"); p.add_argument("--kind"); p.add_argument("--k", type=int, default=5); p.add_argument("--by", default="human")
    p.add_argument("--notes"); p.set_defaults(f=cmd_kb)
    p = sub.add_parser("eval"); p.add_argument("--logs", nargs="+", required=True); p.add_argument("--ref", nargs="*"); p.set_defaults(f=cmd_eval)
    p = sub.add_parser("job"); p.add_argument("op"); p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(f=lambda a: __import__("wsp_kit.runner.jobcli", fromlist=["main"]).main([a.op] + a.rest))
    a = ap.parse_args(argv); a.f(a)


if __name__ == "__main__":
    main()
