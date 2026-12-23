"""KB schema validation of every shipped entry, rejection of malformed entries, search, draft -> approve."""
import copy, pathlib, shutil
import pytest
import yaml

from wsp_kit.kb.store import KB
from wsp_kit.kb.schema import validate, SchemaError

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_all_entries_valid():
    kb = KB(ROOT / "kb"); assert kb.validate_all() == {}; assert len(kb.entries()) >= 10


def test_every_evidence_item_marked_observable():
    for e in KB(ROOT / "kb").entries():
        assert all(ev["observable"] in ("real_log", "sim_only", "rollout_request") for ev in e["diagnosis"]["evidence"])


def test_malformed_rejected():
    e = yaml.safe_load((ROOT / "kb" / "entries" / "p3-mlp-wrench-bias-retare.yaml").read_text())
    for mut in [lambda x: x.pop("cause"), lambda x: x.update(origin="maybe"), lambda x: x["diagnosis"]["evidence"][0].pop("observable"),
                lambda x: x["fix"].update(edit_types=["magic"]), lambda x: x["symptoms"]["tags"].update({"ood:x": 3})]:
        b = copy.deepcopy(e); mut(b)
        with pytest.raises(SchemaError):
            validate(b)


def test_search_and_review_flow(tmp_path):
    shutil.copytree(ROOT / "kb", tmp_path / "kb"); kb = KB(tmp_path / "kb")
    top = kb.search({"ood:hole_belief": 1.0, "outcome:abort_force": 0.5}, "ode", k=3)
    assert top[0]["id"].startswith("c") and top[0]["parts"]["ood"] == 1.0
    assert kb.search({"ood:wrench": 0.9}, "mlp", k=1)[0]["id"] in ("p3-mlp-wrench-bias-retare", "a1-asinh-bias-behind-nonlinear-input")
    blind = KB(tmp_path / "kb", exclude=["c10-ode-position-ood-virtual-target"])
    assert all(r["id"] != "c10-ode-position-ood-virtual-target" for r in blind.search({"ood:hole_belief": 1.0}, k=20))
    d = yaml.safe_load((tmp_path / "kb" / "entries" / "b-ode-localization-offset.yaml").read_text()); d["id"] = "new-test-entry"
    kb.add_draft(d); assert "new-test-entry" in [x["id"] for x in kb.pending()]
    kb.approve("new-test-entry", by="tester"); assert kb.get("new-test-entry")["status"] == "approved" and "new-test-entry" not in [x["id"] for x in kb.pending()]
