"""Model store: versioned patches, validation, immutability, deploy / rollback."""
import json
import numpy as np
import pytest
import torch

from wsp_kit.core.store import ModelStore


def _patch(tmp_path, name, body):
    p = tmp_path / f"{name}.py"; p.write_text("import torch\n\ndef apply(sd):\n    sd = {k: v.clone() for k, v in sd.items()}\n" + body + "    return sd\n"); return p


def test_patch_versions_and_rollback(ode_model, tmp_path):
    sd, meta = ode_model
    st = ModelStore.create(tmp_path / "store", sd, meta)
    rec = st.apply_patch(_patch(tmp_path, "p1", "    sd['field.out.bias'] += 0.5\n"), "base", "v1")
    assert rec["parent"] == "base" and "field.out.bias" in rec["changed"]
    assert torch.allclose(st.load("v1")["field.out.bias"], sd["field.out.bias"] + 0.5)
    assert torch.equal(st.load("base")["field.out.bias"], sd["field.out.bias"])          # parent untouched
    with pytest.raises(ValueError):
        st.apply_patch(_patch(tmp_path, "p1b", ""), "base", "v1")                          # immutable names
    with pytest.raises(ValueError):
        st.apply_patch(_patch(tmp_path, "bad", "    sd['field.out.bias'] = torch.zeros(3)\n"), "base", "bad")
    with pytest.raises(ValueError):
        st.apply_patch(_patch(tmp_path, "nan", "    sd['field.out.bias'][0] = float('nan')\n"), "base", "nan")
    with pytest.raises(ValueError):
        st.deploy("v1", "tester", {"pass": False})
    st.deploy("v1", "tester", {"pass": True})
    assert st.deployed() == "v1" and st.record("v1")["status"] == "deployed"
    assert st.rollback() == "base" and st.deployed() == "base" and st.record("v1")["status"] == "rolled_back"
    assert st.lineage("v1") == ["v1", "base"]
