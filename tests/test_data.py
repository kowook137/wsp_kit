"""Episode logs and dataset formats, OOD vs training data, safety gate, signatures."""
import numpy as np
import pytest

from wsp_kit.core.episode import EpisodeLog, Layout, Episode
from tests.conftest import LAYOUT


def test_native_and_hdf5_roundtrip(tmp_path, episodes):
    lay = Layout.from_json(LAYOUT)
    L = EpisodeLog(tmp_path / "log"); L.set_layout(lay)
    for e in episodes:
        L.append(e)
    from wsp_kit.formats import load_dataset
    eps, l2 = load_dataset(tmp_path / "log")
    assert len(eps) == 4 and l2.obs_names == lay.obs_names and np.array_equal(eps[0].arrays["obs"], episodes[0].arrays["obs"])
    from wsp_kit.formats.hdf5_aloha import save
    save(tmp_path / "h5", episodes, lay); eps3, l3 = load_dataset(tmp_path / "h5")
    assert l3.obs_names == lay.obs_names and np.allclose(eps3[1].arrays["obs"], episodes[1].arrays["obs"]) and eps3[1].outcome == "success"
    with pytest.raises(ValueError):
        L.append(episodes[0])                                      # duplicate id
    with pytest.raises(ValueError):
        Episode(dict(id="x"), dict(t=np.array([0.0, -1.0]), obs=np.zeros((2, 33)), action=np.zeros((2, 6)))).validate()


def test_ood_flags_constant_training_channel(episodes):
    from wsp_kit.diagnose import ood as O
    lay = Layout.from_json(LAYOUT)
    tr = []
    for e in episodes:
        o = e.arrays["obs"].copy(); o[:, 32] = 0.1; tr.append(Episode(dict(e.meta), dict(e.arrays, obs=o)))
    test = [Episode(dict(id="t"), dict(tr[0].arrays, obs=tr[0].arrays["obs"].copy()))]; test[0].arrays["obs"][:, 32] = 0.08
    r = O.check(O.TrainingRef(tr, lay), test)
    assert r["channels"][0]["channel"] == "hole_belief[2]" and r["channels"][0]["constant_in_training"]
    assert "hole_belief" in r["groups"] and r["per_episode_groups"]["t"] == ["hole_belief"]


def test_gate_identical_passes_nan_fails(ode_model, episodes):
    import torch
    from wsp_kit.core import gate as G
    from wsp_kit.core.adapter import get_adapter
    sd, meta = ode_model; ad = get_adapter("ode")
    assert G.check(ad, meta, sd, sd, episodes, episodes)["pass"]
    bad = dict(sd); bad["field.out.bias"] = sd["field.out.bias"].clone(); bad["field.out.bias"][0] = float("nan")
    assert not G.check(ad, meta, sd, bad, episodes, episodes)["pass"]


def test_signature_without_labels(episodes):
    from wsp_kit.diagnose import signature as S
    lay = Layout.from_json(LAYOUT)
    for e in episodes:
        e.meta["outcome"] = None
    ref = S.reference_stats(episodes, lay); sig = S.run_signature(episodes, lay, ref)
    assert sig["labelled"] == 0 and sig["n"] == 4 and "failure_vs_success" not in sig
