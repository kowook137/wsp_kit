"""No-regression rule for WSP edits (PLAN_LH v3.29).
Forbidden: gradients/optimizers, any fitting of weights to data (incl. closed-form ridge / least squares / linear solves on
data matrices), automated weight search, new demonstrations. Allowed: hand-derived values and data-statistics directions
whose derivation is stated (means, mean differences, projections — not fits).
- disable_fitting_tools(ws): replaces the fitting modules of the shipped edit library with stubs that raise.
- scan(ws): after-the-fact detection in the agent's patches/scripts/build files (for labelling, not enforcement)."""
import json, re

FIT_MODULES = {"closed_form.py": "ridge, random-feature fits", "ridge_refit.py": "layer refit by ridge",
               "residual_block.py": "random-feature block fitted to targets"}
STUB = '''"""Disabled in this job (no-regression rule): fitting weights to data is not allowed."""


def __getattr__(name):
    raise NotImplementedError("{mod}: fitting weights to data is not allowed in this job (hand-derived values only)")
'''
RULES_MD = """
## Rules for weight edits (no regression)
- **Forbidden:** gradient descent or any optimizer; fitting weights to data in any form, including closed-form ridge,
  least squares, linear solves or pseudo-inverses of data matrices; automated search over weights; new demonstrations.
- **Allowed:** values you derive by hand from the network and the task (analytic constructions), and directions from
  data statistics whose derivation you state (means, mean differences, projections onto such directions) — not fits.
- State in REPORT.md how every changed or added weight was obtained. The fitting helpers of `wslib/wspedit` are disabled.
"""
PATTERNS = {"lstsq": r"\blstsq\b", "ridge": r"\bridge\b|\bRidge\b", "linalg.solve": r"linalg\.solve\b|\bsolve\(",
            "pinv": r"\bpinv\b", "optimizer": r"torch\.optim|\boptim\.\w+\(|scipy\.optimize|\bminimize\(",
            "autograd": r"\.backward\(|autograd\.grad|requires_grad_?\(True", "sklearn": r"\bsklearn\b",
            "kit_fit": r"fit_random_features|refit_linear|rf_block|closed_form\.ridge"}
SCAN_DIRS = ("patches", "scripts", "build")


def disable_fitting_tools(ws):
    d = ws / "wslib" / "wspedit"
    if not d.exists():
        return []
    done = []
    for f, what in FIT_MODULES.items():
        p = d / f
        if p.exists():
            p.chmod(0o644); p.write_text(STUB.replace("{mod}", f"wspedit.{f[:-3]} ({what})")); p.chmod(0o444); done.append(f)
    return done


def scan(ws):
    hits = []
    for sub in SCAN_DIRS:
        for f in (ws / sub).rglob("*.py") if (ws / sub).exists() else []:
            if "__pycache__" in str(f):
                continue
            txt = f.read_text(errors="ignore")
            for name, pat in PATTERNS.items():
                for m in re.finditer(pat, txt):
                    line = txt.count("\n", 0, m.start()) + 1
                    hits.append(dict(file=str(f.relative_to(ws)), kind=name, line=line,
                                     context=txt[max(0, m.start() - 60):m.end() + 60].replace("\n", " ")))
    return hits


def record(jd, ws):
    hits = scan(ws); kinds = sorted({h["kind"] for h in hits})
    p = jd / "job.json"; j = json.loads(p.read_text())
    j["regression_check"] = dict(kinds=kinds, n_hits=len(hits), hits=hits[:200],
                                 label="uses regression/fitting (review)" if kinds else "no fitting detected")
    p.write_text(json.dumps(j, indent=1))
    return kinds
