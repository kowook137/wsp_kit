"""Environment-model leak check for AssembleNIST jobs (PLAN_LH v3.25): the repair agent gets rollout data and the
policy's weights/activations only — never condition names, error/shift magnitudes, physics parameters, simulator
truth, or experimenter-side survival/IK results. After a job is created, every text file of the workspace (and every
file name) is scanned for forbidden tokens; the result is written to job.json and creation fails on any hit."""
import json, re

TEXT_EXT = {".md", ".py", ".json", ".yaml", ".yml", ".txt", ".csv", ".jsonl", ".sh", ".toml", ".cfg"}
BASE_PATTERNS = [r"\bO[1-5]b?\b", r"\bO4b\b", r"\bdx\s*=", r"\bdy\s*=", r"ood_feas", r"l0_ood_survey", r"ood_calib",
                 r"\bfeasibility\b", r"\bIK (?:check|feasib)", r"seedlists/ood", r"\bwspho\b", r"\bholdout\b", r"l1_eval",
                 r"\bd_asm\b", r"first_fail_phase", r"\bcalibration mismatch\b", r"\bboard (?:shift|offset|moved)\b"]


# known benign text that contains parameter-like numbers (removed before scanning): the action-scale tuple in TASK.md
ALLOW_SNIPPETS = ["(0.05, 0.05, 0.05, 0.06, 0.07, 0.1, 0.17)", "0.05, 0.05, 0.05, 0.06, 0.07, 0.1, 0.17"]


def _num(v):    # a parameter value as a standalone number (0.002 but not 0.0021 or 10.002)
    return r"(?<![\d.])" + re.escape(str(v)) + r"(?!\d)"


def scan(ws, extra_values=(), extra_patterns=()):
    pats = [re.compile(p) for p in list(BASE_PATTERNS) + list(extra_patterns)] + [re.compile(_num(v)) for v in extra_values]
    hits = []
    for f in ws.rglob("*"):
        rel = str(f.relative_to(ws))
        if "__pycache__" in rel:
            continue
        for p in pats:
            if p.search(rel):
                hits.append(dict(file=rel, pattern=p.pattern, where="name"))
        if f.is_file() and f.suffix in TEXT_EXT and f.stat().st_size < 20_000_000:
            txt = f.read_text(errors="ignore")
            for a in ALLOW_SNIPPETS:
                txt = txt.replace(a, "")
            for p in pats:
                m = p.search(txt)
                if m:
                    hits.append(dict(file=rel, pattern=p.pattern, context=txt[max(0, m.start() - 40):m.end() + 40]))
    return hits


def record_leak_check(jd, ws, extra_values=(), extra_patterns=()):
    hits = scan(ws, extra_values, extra_patterns)
    p = jd / "job.json"; j = json.loads(p.read_text())
    j["leak_check"] = dict(patterns=BASE_PATTERNS + list(extra_patterns), values=[str(v) for v in extra_values], hits=hits)
    p.write_text(json.dumps(j, indent=1))
    assert not hits, f"environment-model information visible to the agent: {hits[:5]}"
    return hits
