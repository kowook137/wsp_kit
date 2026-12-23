"""Knowledge-base entry schema: one failure mode = one YAML file (kb/entries/<id>.yaml; drafts in kb/pending/).

Required fields (types checked by `validate`):
  id               str, kebab-case, equals the file stem
  title            str
  status           approved | pending | rejected
  origin           injected (fault planted on purpose in a test) | natural (arose without planting)
  policy_kinds     [str]         adapter kinds the evidence is from (e.g. [ode], [mlp])
  task             str           task / cell description
  symptoms:
    text           str           what an operator sees
    tags           {tag: weight} signature tags (diagnose.signature vocabulary) with typical prevalence 0..1
  diagnosis:
    evidence       [{what: str, observable: real_log | sim_only}]
    discriminating_tests [{test: str, observable: real_log | sim_only | rollout_request}]
  cause            str
  fix:
    edit_types     [str]         from EDIT_TYPES
    procedure      [str]         steps, in order
    template       str | null    path (relative to kb/) of reusable edit code
  results          [{run: str, metric: str, base: num|null, after: num|null, delta: str|null, retention: str|null,
                     takt: str|null, cost: {episodes: int|null, batches: int|null, usd: num|null, human: str|null}}]
  side_effects     [str]
  failed_attempts  [str]
  sources          [str]         file paths of the evidence (reports, patches, diagnosis snapshots)
  confidence       low | medium | high
  review           {by: str|null, date: str|null, notes: str|null}
Optional: kb_usage (for drafts written by agents: which entries were consulted and whether they were used),
related ([ids]), notes.
"""
from __future__ import annotations
import re

EDIT_TYPES = {"affine_input", "ridge_refit", "residual_block", "virtual_obs", "capacity", "closed_form", "unit_repurpose",
              "normalizer", "none"}
OBSERVABLE = {"real_log", "sim_only", "rollout_request"}
TOP = {"id": str, "title": str, "status": str, "origin": str, "policy_kinds": list, "task": str, "symptoms": dict,
       "diagnosis": dict, "cause": str, "fix": dict, "results": list, "side_effects": list, "failed_attempts": list,
       "sources": list, "confidence": str, "review": dict}
OPTIONAL = {"kb_usage", "related", "notes"}


class SchemaError(ValueError):
    pass


def _req(cond, msg):
    if not cond:
        raise SchemaError(msg)


def validate(e, stem=None):
    _req(isinstance(e, dict), "entry must be a mapping")
    for k, t in TOP.items():
        _req(k in e, f"missing field {k}")
        _req(isinstance(e[k], t), f"{k} must be {t.__name__}")
    extra = set(e) - set(TOP) - OPTIONAL
    _req(not extra, f"unknown fields {sorted(extra)}")
    _req(re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", e["id"]) is not None, "id: kebab-case")
    if stem is not None:
        _req(e["id"] == stem, f"id {e['id']} != file name {stem}")
    _req(e["status"] in ("approved", "pending", "rejected"), "status: approved|pending|rejected")
    _req(e["origin"] in ("injected", "natural"), "origin: injected|natural")
    _req(e["confidence"] in ("low", "medium", "high"), "confidence: low|medium|high")
    s = e["symptoms"]
    _req(isinstance(s.get("text"), str) and isinstance(s.get("tags"), dict) and s["tags"], "symptoms: text + non-empty tags")
    for t, w in s["tags"].items():
        _req(isinstance(t, str) and isinstance(w, (int, float)) and 0 <= w <= 1, f"symptoms.tags[{t}] weight in [0,1]")
    d = e["diagnosis"]
    _req(isinstance(d.get("evidence"), list) and d["evidence"], "diagnosis.evidence: non-empty list")
    for ev in d["evidence"]:
        _req(isinstance(ev, dict) and isinstance(ev.get("what"), str) and ev.get("observable") in OBSERVABLE,
             f"evidence item needs what + observable in {sorted(OBSERVABLE)}: {ev}")
    for ts in d.get("discriminating_tests", []):
        _req(isinstance(ts, dict) and isinstance(ts.get("test"), str) and ts.get("observable") in OBSERVABLE,
             f"discriminating test needs test + observable: {ts}")
    f = e["fix"]
    _req(isinstance(f.get("edit_types"), list) and set(f["edit_types"]) <= EDIT_TYPES, f"fix.edit_types subset of {sorted(EDIT_TYPES)}")
    _req(isinstance(f.get("procedure"), list), "fix.procedure: list")
    for r in e["results"]:
        _req(isinstance(r, dict) and isinstance(r.get("run"), str) and isinstance(r.get("cost", {}), dict), f"results item: {r}")
    for k in ("side_effects", "failed_attempts", "sources"):
        _req(all(isinstance(x, str) for x in e[k]), f"{k}: list of strings")
    if "kb_usage" in e:
        u = e["kb_usage"]
        _req(isinstance(u, dict) and isinstance(u.get("consulted", []), list), "kb_usage: {consulted: [...], used: [...], notes}")
    return e
