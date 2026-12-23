"""Job-specific wording fixes for TB1-Seq TASK.md (planner review 2026-11-30): the shared kit template keeps its text for
other job kinds; seq jobs replace the lines that conflict with their rules. Recipe text (RECIPE_v0_1.md) is untouched."""
import re

SLOT_TOL = "1e-3"


def fix(text):
    R = [
        ("then repair the policy by editing its weights (or adding small declared structure), confirming",
         "then repair the policy by editing its weights within the edit scope stated for this job, confirming"),
        ("- `data/train/`: the original training dataset (demonstrations), same log format.",
         "- `data/train/`: reference rollouts of the original single-part policy (single-part format, see the task section)."),
        ("- `wslib/`: `odepolicy.py`-style forward pass of the network,", "- `wslib/`: `seqpolicy.py` forward pass of the network,"),
        ("3. A patch is a python file defining `apply(sd) -> sd` (see `wslib/example_patch.py`). Closed-form computation only:\n"
         "   no iterative gradient training (no autograd/backward/optimizers).",
         "3. A patch is a python file defining `apply(sd) -> sd` (see `wslib/example_patch.py`). Weights must follow the\n"
         "   no-regression rules at the end of this task."),
        ("  single-part reference policy (`./tool slotcheck <model>` reports the difference on logged states).",
         f"  single-part reference policy (`./tool slotcheck <model>` reports the difference on logged states; accepted if\n"
         f"  max|Δa| ≤ {SLOT_TOL})."),
    ]
    for a, b in R:
        assert a in text, a[:60]
        text = text.replace(a, b)
    text, n = re.subn(r"1\. Robot budget: \d+ episodes in at most \d+ batches in total \(requests are charged when filed\)\. LLM budget is limited too\.",
                      "1. Limits for this job: at most 20 confirmation episodes in at most 2 batches (requests are charged when filed),\n"
                      "   at most 3 agent calls, at most 40 turns per call and at most 20 minutes of agent working time (waiting for\n"
                      "   rollouts does not count). When a limit is reached, your last explicitly submitted version counts (base if none).", text)
    assert n == 1, "budget line not found"
    return text


def fix_workspace(ws):
    p = ws / "TASK.md"; p.chmod(0o644); p.write_text(fix(p.read_text())); p.chmod(0o444)
