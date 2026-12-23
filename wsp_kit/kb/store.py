"""Knowledge base: load / validate / search / draft / approve.

  kb/entries/<id>.yaml   approved entries (the searchable KB)
  kb/pending/<id>.yaml   drafts (from an agent or an engineer) waiting for human review
  kb/templates/          reusable edit code referenced by entries (fix.template)

Search: a signature (tag -> prevalence, from diagnose.signature.run_signature) is matched against each entry's
symptom tags: coverage of the dominant out-of-range input groups + IDF-weighted cosine of behaviour tags (see search). Every hit lists which tags
matched, so a human can see why. `exclude` hides entries (blind research mode: the failure under test is not in
the KB the agent sees).
"""
from __future__ import annotations
import json, math, pathlib, shutil, time
import yaml

from .schema import validate, SchemaError

DEFAULT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "kb"


class KB:
    def __init__(self, root=None, exclude=()):
        self.root = pathlib.Path(root or DEFAULT_ROOT); self.exclude = set(exclude)

    def _load_dir(self, d):
        out = []
        for p in sorted((self.root / d).glob("*.yaml")):
            e = yaml.safe_load(p.read_text()); validate(e, p.stem); out.append(e)
        return out

    def entries(self):
        return [e for e in self._load_dir("entries") if e["id"] not in self.exclude]

    def pending(self):
        return self._load_dir("pending")

    def get(self, eid):
        if eid in self.exclude:
            raise KeyError(eid)
        for d in ("entries", "pending"):
            p = self.root / d / f"{eid}.yaml"
            if p.exists():
                return yaml.safe_load(p.read_text())
        raise KeyError(eid)

    def validate_all(self):
        errs = {}
        for d in ("entries", "pending"):
            for p in sorted((self.root / d).glob("*.yaml")):
                try:
                    validate(yaml.safe_load(p.read_text()), p.stem)
                except (SchemaError, yaml.YAMLError) as ex:
                    errs[str(p)] = str(ex)
        return errs

    def search(self, tags, policy_kind=None, k=5, text=None, ood_min=0.3):
        """tags: {tag: prevalence}. Two parts:
          ood   coverage of the query's dominant OOD input groups (ood:* tags with prevalence >= ood_min) by the
                entry's OOD tags: sum min(q, e) / sum q. Out-of-range inputs are the most specific evidence.
          behav IDF-weighted cosine similarity of the remaining tags (a tag shared by many entries, e.g. takt:long,
                says little).
        score = 0.5 ood + 0.5 behav if the query has dominant OOD groups, else behav (x0.5 for entries whose own
        signature is dominated by OOD inputs the query does not show). Returns [{id, title, score, parts, matched}]."""
        ents = self.entries(); N = max(1, len(ents))
        isood = lambda t: t.startswith("ood:")
        df = {}
        for e in ents:
            for t in e["symptoms"]["tags"]:
                df[t] = df.get(t, 0) + 1
        idf = lambda t: math.log(1.0 + N / df.get(t, 0.5))
        qo = {t: v for t, v in tags.items() if isood(t) and v >= ood_min}
        qb = {t: v * idf(t) for t, v in tags.items() if not isood(t)}
        nq = math.sqrt(sum(v * v for v in qb.values())) or 1.0
        res = []
        for e in ents:
            E = e["symptoms"]["tags"]
            eb = {t: w * idf(t) for t, w in E.items() if not isood(t)}
            ne = math.sqrt(sum(v * v for v in eb.values())) or 1.0
            behav = sum(qb.get(t, 0) * eb[t] for t in eb) / (nq * ne)
            if qo:
                ood = sum(min(v, E.get(t, 0)) for t, v in qo.items()) / sum(qo.values())
                s = 0.5 * ood + 0.5 * behav
            else:
                ood = None; s = behav
                if any(isood(t) and w >= 0.5 for t, w in E.items()):
                    s *= 0.5
            if policy_kind and policy_kind in e["policy_kinds"]:
                s += 0.05
            if text:
                words = {w for w in text.lower().split() if len(w) > 3}
                hay = (e["title"] + " " + e["symptoms"]["text"] + " " + e["cause"]).lower()
                s += 0.02 * sum(w in hay for w in words)
            matched = {t: (tags[t], E[t]) for t in E if t in tags}
            res.append(dict(id=e["id"], title=e["title"], score=round(s, 3), parts=dict(ood=None if ood is None else round(ood, 3), behaviour=round(behav, 3)),
                            matched=matched, origin=e["origin"], policy_kinds=e["policy_kinds"], edit_types=e["fix"]["edit_types"],
                            confidence=e["confidence"]))
        res.sort(key=lambda r: -r["score"])
        return res[:k]

    # ------------------------------------------------------------ drafts and review
    def add_draft(self, entry, overwrite=False):
        entry = dict(entry); entry["status"] = "pending"; validate(entry)
        p = self.root / "pending" / f"{entry['id']}.yaml"
        if p.exists() and not overwrite:
            raise FileExistsError(p)
        if (self.root / "entries" / f"{entry['id']}.yaml").exists():
            raise FileExistsError(f"approved entry {entry['id']} exists; choose a new id")
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(yaml.safe_dump(entry, sort_keys=False, allow_unicode=True))
        return p

    def approve(self, eid, by, notes=None):
        p = self.root / "pending" / f"{eid}.yaml"; e = yaml.safe_load(p.read_text())
        e["status"] = "approved"; e["review"] = dict(by=by, date=time.strftime("%Y-%m-%d"), notes=notes); validate(e, eid)
        q = self.root / "entries" / f"{eid}.yaml"
        if q.exists():
            raise FileExistsError(q)
        q.write_text(yaml.safe_dump(e, sort_keys=False, allow_unicode=True)); p.unlink()
        return q

    def reject(self, eid, by, notes):
        p = self.root / "pending" / f"{eid}.yaml"; e = yaml.safe_load(p.read_text())
        e["status"] = "rejected"; e["review"] = dict(by=by, date=time.strftime("%Y-%m-%d"), notes=notes)
        (self.root / "rejected").mkdir(exist_ok=True)
        (self.root / "rejected" / f"{eid}.yaml").write_text(yaml.safe_dump(e, sort_keys=False, allow_unicode=True)); p.unlink()


def render_entry(e):
    """Markdown view of one entry (for reports and the agent tool)."""
    L = [f"### {e['id']}: {e['title']}", f"origin: {e['origin']} | policy: {', '.join(e['policy_kinds'])} | confidence: {e['confidence']} | status: {e['status']}",
         f"task: {e['task']}", "", f"**Symptoms.** {e['symptoms']['text']}", f"tags: {json.dumps(e['symptoms']['tags'])}", "", "**Evidence.**"]
    L += [f"- [{ev['observable']}] {ev['what']}" for ev in e["diagnosis"]["evidence"]]
    if e["diagnosis"].get("discriminating_tests"):
        L += ["", "**Discriminating tests.**"] + [f"- [{t['observable']}] {t['test']}" for t in e["diagnosis"]["discriminating_tests"]]
    L += ["", f"**Cause.** {e['cause']}", "", f"**Fix** ({', '.join(e['fix']['edit_types'])}):"]
    L += [f"{i + 1}. {s}" for i, s in enumerate(e["fix"]["procedure"])]
    if e["fix"].get("template"):
        L.append(f"template: {e['fix']['template']}")
    if e["results"]:
        L += ["", "**Results.**"]
        for r in e["results"]:
            c = r.get("cost", {})
            L.append(f"- {r['run']}: {r.get('metric', '')} base {r.get('base')} -> {r.get('after')} (Δ {r.get('delta')}); retention {r.get('retention')}; "
                     f"takt {r.get('takt')}; cost {c.get('episodes')} ep, {c.get('batches')} batches, ${c.get('usd')}, human: {c.get('human')}")
    if e["side_effects"]:
        L += ["", "**Side effects.**"] + [f"- {s}" for s in e["side_effects"]]
    if e["failed_attempts"]:
        L += ["", "**Failed attempts.**"] + [f"- {s}" for s in e["failed_attempts"]]
    L += ["", "sources: " + "; ".join(e["sources"])]
    return "\n".join(L)
