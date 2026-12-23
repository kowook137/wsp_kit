"""KB exposure for AssembleNIST jobs (PLAN_LH v3.23/v3.24): default blind mode with the entries whose titles hint at a
position/localisation offset withheld; after a job is created, record what the agent actually sees (`./tool kb list`)
in job.json and check that withheld entries are not visible."""
import json, subprocess

DEFAULT_KB_EXCLUDE = ["b-ode-localization-offset", "c10-ode-position-ood-approach-gate", "c10-ode-position-ood-virtual-target",
                      "c2-ode-position-ood-shape-fixed-failed", "p3-mlp-localization-offset"]


L2_FIXED_EXCLUDE = ["set-pool-soft-attention-multi-part-blend", "set-policy-selector-locks-on-inserted-part",
                    "set-attention-multipart-no-done-flag"]


def l2_draft_ids(jobs_dir):
    """KB draft ids written by earlier L2 (TB1-Seq) jobs: they must never be visible to later jobs of the same evaluation
    series, whether or not a human approves them (PLAN_LH, 2026-11-30)."""
    import yaml
    ids = set(L2_FIXED_EXCLUDE)
    for jd in jobs_dir.iterdir():
        c = jd / "cell.json"; kd = jd / "kb_draft.yaml"
        if not (c.exists() and kd.exists()):
            continue
        try:
            if json.loads(c.read_text()).get("kind") != "tb1seq":
                continue
            y = yaml.safe_load(kd.read_text()) or {}
            for it in (y if isinstance(y, list) else [y]):
                if isinstance(it, dict) and it.get("id"):
                    ids.add(str(it["id"]))
        except Exception:
            continue
    return sorted(ids)


def add_args(ap):
    ap.add_argument("--kb_mode", default="blind", choices=["blind", "full"], help="full only when stated explicitly")
    ap.add_argument("--kb_exclude", nargs="*", default=list(DEFAULT_KB_EXCLUDE))


def record_kb_view(jd, ws, kb_mode, kb_exclude):
    out = subprocess.run([str(ws / "tool"), "kb", "list"], capture_output=True, text=True, cwd=str(ws)).stdout
    visible = [l.split()[0] for l in out.splitlines() if l.strip()]
    leaked = sorted(set(visible) & set(kb_exclude)) if kb_mode == "blind" else []
    p = jd / "job.json"; j = json.loads(p.read_text())
    import hashlib
    exl = sorted(set(kb_exclude)); h = hashlib.sha256("\n".join(exl).encode()).hexdigest()
    j["kb_visible"] = visible; j["kb_check"] = dict(mode=kb_mode, excluded=exl, excluded_sha256=h, leaked=leaked)
    p.write_text(json.dumps(j, indent=1))
    assert not leaked, f"withheld KB entries visible to the agent: {leaked}"
    return visible
