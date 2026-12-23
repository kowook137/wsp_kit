"""`wsp diagnose`: a human-readable failure report from rollout logs + the original training dataset (+ the policy,
optional) + the KB. No simulator, no agent, labels optional.

Sections: data, outcomes/takt, input OOD vs training data (normaliser secondary), failure signatures
(failures vs successes if labelled), policy checks (replay fidelity, input sensitivity of the OOD groups),
KB candidates with matched tags and their discriminating tests, images, caveats.
"""
from __future__ import annotations
import json
import numpy as np

from ..core.metrics import episode_summary
from . import ood as OOD, signature as SIG


def diagnose(eps, layout, train_eps, train_layout=None, adapter=None, sd=None, meta=None, kb=None, k=5, sensitivity=True,
             max_replay_states=1500):
    rep = dict(n_episodes=len(eps), n_train_episodes=len(train_eps))
    rep["outcomes"] = episode_summary(eps)
    ref = OOD.TrainingRef(train_eps, layout)
    norm = adapter.normalizer(sd, meta) if adapter is not None and sd is not None else None
    rep["ood"] = OOD.check(ref, eps, normalizer=norm["obs"] if norm else None)
    sref = SIG.reference_stats(train_eps, layout); rep["reference"] = sref
    rep["signature"] = SIG.run_signature(eps, layout, sref, rep["ood"]["per_episode_groups"])
    if adapter is not None and sd is not None:
        from . import replay as RP
        try:
            rep["replay_fidelity"] = RP.fidelity(adapter, sd, meta, eps, max_states=max_replay_states)
        except Exception as ex:          # logs without usable chunks etc.
            rep["replay_fidelity"] = dict(error=str(ex)[:300])
        if sensitivity and rep["ood"]["groups"]:
            groups = sorted(rep["ood"]["groups"], key=lambda g: -rep["ood"]["groups"][g]["frac_outside"])[:6]
            mean = np.concatenate([e.arrays["obs"] for e in train_eps]).mean(0)
            try:
                rep["sensitivity_mask_ood_groups"] = RP.sensitivity(adapter, sd, meta, eps, layout, masks=groups, train_mean=mean,
                                                                    max_states=min(800, max_replay_states))
            except Exception as ex:
                rep["sensitivity_mask_ood_groups"] = dict(error=str(ex)[:300])
    if kb is not None:
        rep["kb_candidates"] = kb.search(rep["signature"]["tag_prevalence"], meta["kind"] if meta else None, k=k)
        rep["kb_tests"] = {c["id"]: kb.get(c["id"])["diagnosis"].get("discriminating_tests", []) for c in rep["kb_candidates"][:3]}
    imgs = [(e.id, e.meta.get("images")) for e in eps if e.meta.get("images")]
    rep["images"] = imgs[:10]
    return rep


def _fmt_list(x, n=6):
    return ", ".join(f"{v:.4g}" for v in list(x)[:n]) + (" ..." if len(x) > n else "")


def to_markdown(rep, title="Failure diagnosis"):
    o = rep["outcomes"]; L = [f"# {title}", ""]
    L += [f"Episodes: {rep['n_episodes']} (labelled {o['labelled']}); training dataset: {rep['n_train_episodes']} episodes.", ""]
    L += ["## 1. Outcomes", f"- success rate (labelled): {o['success']}", f"- outcomes: {json.dumps(o['outcomes'])}",
          f"- takt mean {o.get('takt_mean')} s; successful episodes {o.get('takt_success_mean')} s "
          f"(training data p95 duration {round(rep['reference']['takt_p95'], 3) if rep['reference'].get('takt_p95') else None} s)", ""]
    od = rep["ood"]; L += ["## 2. Inputs vs the training data (primary OOD check)"]
    if od["groups"]:
        L += ["| input group | samples outside training range | max excess (training spans) |", "|---|---|---|"]
        L += [f"| {g} | {v['frac_outside']:.1%} | {v['max_excess_spans']} |" for g, v in od["groups"].items()]
        L += ["", "Top channels:", "", "| channel | outside | max excess | training range | log range | constant in training |", "|---|---|---|---|---|---|"]
        L += [f"| {c['channel']} | {c['frac_outside']:.1%} | {c['max_excess_spans']} | {c['train_range']} | {c['log_range']} | {c['constant_in_training']} |"
              for c in od["channels"][:12]]
    else:
        L.append("- all input channels stay inside the training-data range.")
    j = od["joint"]
    L += ["", f"- joint state distance (relative to the training data's own 99th percentile; >1 = unusual): Mahalanobis p50 {j['maha_rel_p50']}, "
              f"p95 {j['maha_rel_p95']} ({j['frac_maha_gt1']:.1%} > 1); nearest-neighbour p50 {j['nn_rel_p50']}, p95 {j['nn_rel_p95']} ({j['frac_nn_gt1']:.1%} > 1)"]
    if od.get("normalizer"):
        L.append(f"- (secondary) policy normaliser: {od['normalizer']['frac_outside_unit']:.1%} of samples have a normalised input outside [-1, 1]; "
                 f"top: {json.dumps(od['normalizer']['channels'])[:300]}")
    if od["non_finite_rows"]:
        L.append(f"- {od['non_finite_rows']} logged samples are non-finite (NaN/inf) -- check the logger / policy output.")
    s = rep["signature"]; L += ["", "## 3. Failure signature (tag = fraction of episodes)"]
    L += ["| tag | all | failures | successes |", "|---|---|---|---|"]
    fvs = s.get("failure_vs_success", {})
    for t, v in s["tag_prevalence"].items():
        f = fvs.get(t, {})
        L.append(f"| {t} | {v:.2f} | {f.get('failures', '–')} | {f.get('successes', '–')} |")
    L += ["", "Tag meanings: see wsp_kit/diagnose/signature.py. Thresholds are relative to the training data."]
    if "replay_fidelity" in rep:
        r = rep["replay_fidelity"]; L += ["", "## 4. Policy checks (offline, on recorded states)"]
        if "error" in r:
            L.append(f"- replay fidelity: not available ({r['error']})")
        else:
            L.append(f"- replay fidelity: the policy re-planned on {r['n_states']} logged states reproduces the logged actions with mean |error| "
                     f"[{_fmt_list(r['mean_abs_err'])}] (action spans [{_fmt_list(r['action_span'])}]). Small = the logs and this model agree.")
        if "sensitivity_mask_ood_groups" in rep:
            L.append("- input sensitivity (replace one OOD group by its training mean, max |change| of the planned actions):")
            for k2, v in rep["sensitivity_mask_ood_groups"].items():
                if isinstance(v, dict) and "mean" in v:
                    L.append(f"  - {k2}: mean [{_fmt_list(v['mean'])}], p95 [{_fmt_list(v['p95'])}]")
    if rep.get("kb_candidates") is not None:
        L += ["", "## 5. Knowledge-base candidates"]
        if not rep["kb_candidates"]:
            L.append("- none")
        for c in rep["kb_candidates"]:
            m = ", ".join(f"{t} (seen {a:.2f} / entry {b:.2f})" for t, (a, b) in c["matched"].items())
            L.append(f"- **{c['id']}** (score {c['score']} = OOD-group coverage {c['parts']['ood']} / behaviour {c['parts']['behaviour']}; {c['origin']}, {'/'.join(c['policy_kinds'])}, confidence {c['confidence']}): {c['title']}")
            L.append(f"  - matched: {m or 'none'}; fix types: {', '.join(c['edit_types'])}")
        for eid, tests in rep.get("kb_tests", {}).items():
            if tests:
                L.append(f"- tests from {eid}: " + "; ".join(f"[{t['observable']}] {t['test']}" for t in tests))
    if rep.get("images"):
        L += ["", "## 6. Images (by reference)"] + [f"- {i}: {json.dumps(v)[:200]}" for i, v in rep["images"]]
    L += ["", "## Caveats",
          "- Signatures and OOD are relative to the training dataset given; if it is not the data the policy was trained on, so is the report.",
          "- KB scores rank by symptom similarity; they are hypotheses to test, not diagnoses.",
          "- Offline replay uses states the deployed policy visited; it cannot show what a changed policy would encounter."]
    return "\n".join(L)
