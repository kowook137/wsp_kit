"""AssembleNIST PPO actor adapter: load, bitwise agreement with the deployed TorchPolicy (golden reference computed on
the cell side by nist_tb1/code/nist_kitlog.py golden at batch 8), extensions (zero init = exact base), export round
trip, wsp-obsx frames and task subsets, log converter, agent copy of the forward pass."""
import importlib.util, pathlib, sys
import numpy as np
import pytest
import torch

from wsp_kit.core.adapter import get_adapter, obs_windows

DATA = pathlib.Path(__file__).parent / "data"
BUNDLE, GOLDEN = DATA / "assemble_nist_it2500_bundle.pt", DATA / "assemble_nist_it2500_golden.pt"


@pytest.fixture(scope="module")
def nist():
    ad = get_adapter("assemble_nist")
    sd, meta = ad.import_checkpoint(str(BUNDLE))
    return ad, sd, meta, torch.load(GOLDEN, weights_only=False)


def test_load_has_no_critic(nist):
    ad, sd, meta, _ = nist
    assert not any(k.startswith(("critic.", "priv_norm.")) for k in sd)
    assert meta["obs_dim"] == 47 and meta["frame"] == 30 and meta["n_obs_steps"] == 5 and meta["chunk"] == 1
    assert sd["pts.part"].shape == (20, 128, 3) and sd["pts.task_row"].tolist() == list(range(20))
    assert ad.n_params(sd) == sum(v.numel() for k, v in sd.items() if k.startswith(("actor.", "log_std")))


@pytest.mark.parametrize("B", [1, 2, 3, 4, 5, 8, 64])
def test_plan_equals_torchpolicy_mean(nist, B):
    """Bitwise equal to TorchPolicy(deterministic) at every batch size (padding to >= 4, one thread)."""
    ad, sd, meta, g = nist
    W, ref = g["windows"].numpy(), g["mean_b8"].double().numpy()
    a = np.concatenate([ad.plan(sd, meta, W[i:i + B])[:, 0] for i in range(0, len(W), B)])
    assert a.shape == ref.shape and np.array_equal(a, ref)
    assert np.array_equal(ref, g["logged"].double().numpy())      # the golden rows are logged closed-loop actions


ARCH = {"version": 1,
        "blocks": [{"name": "pe", "inputs": ["pts", "prop"], "layers": [["linear", 16], ["tanh"], ["linear", 128]], "to": "e", "mode": "add"},
                   {"name": "w0", "inputs": ["z0"], "layers": [["layernorm"], ["linear", 32], ["silu"], ["linear", 256]], "to": "z1", "mode": "add"},
                   {"name": "f2", "inputs": ["prop", "b1_h"], "layers": [["linear", 8], ["relu"], ["linear", 512]], "to": "z2", "mode": "film"},
                   {"name": "out", "inputs": ["zl", "x"], "layers": [["linear", 8]], "to": "mean", "mode": "add"},
                   {"name": "res", "inputs": ["z2"], "layers": [["layernorm"], ["linear", 16], ["silu"], ["linear", 256]], "to": "z2", "mode": "add"}],
        "lora": [{"target": t, "rank": 2} for t in ("actor.enc.0", "actor.enc.2", "actor.inp", "actor.blocks.0.fc1",
                                                     "actor.blocks.1.fc2", "actor.head")]}


def _ext(sd, arch=ARCH, zero=True):
    from wsp_kit.plugins.assemble_nist import ext as E
    E.configure(30)
    sd1 = dict(sd); sd1.update(E.init_params(arch, seed=1, zero_last=zero))
    if not zero:
        sd1 = {k: (v + 0.01 * torch.randn_like(v) if k.startswith("lora.") and k.endswith(".B") else v) for k, v in sd1.items()}
    return E.set_arch(sd1, arch)


def test_zero_init_extension_is_exact_base(nist):
    ad, sd, meta, g = nist
    W = g["windows"].numpy()
    sd1 = _ext(sd)
    rep = ad.validate_patch(sd, sd1, meta, cap=ad.ext_cap(sd))
    assert rep["added_params"] > 0
    assert np.array_equal(ad.plan(sd1, meta, W), ad.plan(sd, meta, W))
    acts = ad.activations(sd1, meta, W[:6])
    assert set(acts) >= {"pts", "prop", "e", "z0", "b0_h", "z1", "b1_h", "z2", "zl", "mean"} and acts["b0_h"].shape == (6, 1024)
    sd2 = _ext(sd, zero=False)                                      # a non-zero extension changes the actions
    assert np.abs(ad.plan(sd2, meta, W) - ad.plan(sd, meta, W)).max() > 1e-4


def test_invalid_patches_rejected(nist):
    ad, sd, meta, _ = nist
    from wsp_kit.plugins.assemble_nist import ext as E
    bad = dict(ARCH, blocks=[dict(ARCH["blocks"][1], inputs=["z2"])])              # reads a later node
    with pytest.raises(ValueError):
        E.validate(bad)
    with pytest.raises(ValueError):
        ad.validate_patch(sd, _ext(sd), meta, cap=100)                              # over the cap
    sd1 = dict(sd); sd1["pts.fix"] = sd["pts.fix"] + 0.001                         # point tables are inputs, fixed
    with pytest.raises(ValueError):
        ad.validate_patch(sd, sd1, meta)
    sd1 = dict(sd); sd1["ext.x.0.weight"] = torch.zeros(1, 1)                       # tensors without a spec
    with pytest.raises(ValueError):
        ad.validate_patch(sd, sd1, meta)


def _rebundle(ck, sd):
    """Exported checkpoint -> the bundle the cell would make from it (tables are rebuilt from meshes there)."""
    return dict(format="wsp_nist_bundle_v1", args=ck.get("args", ck.get("wsp_args")), it=ck["it"], transitions=ck["transitions"],
                actor=ck["model"], tables={k: sd[f"pts.{k}"] for k in ("part", "fix", "left", "right")}, train_tasks=sd and None)


def test_export_round_trip(nist, tmp_path):
    ad, sd, meta, g = nist
    b0 = torch.load(BUNDLE, weights_only=False)
    p = tmp_path / "m.pt"; ad.export_checkpoint(sd, meta, p)
    ck = torch.load(p, weights_only=False)
    assert set(ck) == {"model", "it", "transitions", "args"}                       # TorchPolicy's checkpoint keys
    assert set(ck["model"]) == set(b0["actor"]) and all(torch.equal(ck["model"][k], b0["actor"][k]) for k in b0["actor"])
    assert ck["args"]["n_part"] == 128 and tuple(ck["args"]["env"]["action_scale_joints"]) == b0["args"]["env"]["action_scale_joints"]
    b1 = _rebundle(ck, sd); b1["train_tasks"] = list(meta["train_tasks"]); torch.save(b1, tmp_path / "b1.pt")
    sd1, meta1 = ad.import_checkpoint(str(tmp_path / "b1.pt"))
    W = g["windows"].numpy()
    assert np.array_equal(ad.plan(sd1, meta1, W), ad.plan(sd, meta, W))
    # an extended model: no plain "args" (an unhooked loader fails loudly), extension carried separately
    ad.export_checkpoint(_ext(sd), meta, tmp_path / "x.pt")
    ckx = torch.load(tmp_path / "x.pt", weights_only=False)
    assert "args" not in ckx and ckx["wsp_args"] == ck["args"] and ckx["wsp_ext"]["arch"] == ARCH
    assert not any(k.startswith(("ext.", "lora.")) for k in ckx["model"])


def test_obsx_frame_and_task_subset(nist, tmp_path):
    """wsp-obsx (frame 39) with zero input columns = the same function of the original 30 channels; a checkpoint trained
    on a task subset maps global task indices to its own table rows."""
    ad, sd, meta, g = nist
    from wsp_kit.plugins.assemble_nist import netsrc as N
    b = torch.load(BUNDLE, weights_only=False)
    idx = torch.tensor([f * 39 + j for f in range(5) for j in range(30)])
    act = dict(b["actor"]); w = torch.zeros(256, 128 + 195); w[:, :128] = act["actor.inp.weight"][:, :128]; w[:, 128 + idx] = act["actor.inp.weight"][:, 128:]
    act["actor.inp.weight"] = w
    act["norm.mean"] = torch.zeros(195).index_copy(0, idx, b["actor"]["norm.mean"]); act["norm.var"] = torch.ones(195).index_copy(0, idx, b["actor"]["norm.var"])
    sub = ["R4", "R8", "R12", "R16"]; rows = [N.TASKS.index(t) for t in sub]
    bx = dict(b, actor=act, args=dict(b["args"], obsx=dict(frame=39)), train_tasks=sub,
              tables=dict(b["tables"], part=b["tables"]["part"][rows], fix=b["tables"]["fix"][rows]))
    torch.save(bx, tmp_path / "bx.pt")
    sdx, metax = ad.import_checkpoint(str(tmp_path / "bx.pt"))
    assert metax["frame"] == 39 and metax["obs_dim"] == 56 and sdx["pts.task_row"][N.TASKS.index("R8")] == 1
    assert sdx["pts.task_row"][N.TASKS.index("P4")] == -1
    W = g["windows"].numpy()                                                        # golden rows are R4..R16
    Wx = np.zeros(W.shape[:2] + (56,), np.float32); sl = N.slices(39)
    Wx[..., :30] = W[..., :30]; Wx[..., 30:39] = np.random.default_rng(0).normal(size=W.shape[:2] + (9,))
    Wx[..., 39:] = W[..., 30:]
    assert np.abs(ad.plan(sdx, metax, Wx) - ad.plan(sd, meta, W)).max() < 1e-5
    assert sl["task"].start == 55
    with pytest.raises(ValueError):                                                 # 30-channel logs on a 39-frame model
        ad.plan(sdx, metax, W)
    Wp = Wx.copy(); Wp[..., 55] = N.TASKS.index("P4")
    with pytest.raises(ValueError):                                                 # task without point tables
        ad.plan(sdx, metax, Wp)
    from wsp_kit.plugins.assemble_nist import ext as E
    sde = _ext(sd)                                                                  # extension on the obsx model
    E.configure(39)
    sde = dict(sdx); sde.update(E.init_params(ARCH, seed=1)); sde = E.set_arch(sde, ARCH)
    assert sde["lora.actor.inp.A"].shape == (2, 323)
    assert np.array_equal(ad.plan(sde, metax, Wx), ad.plan(sdx, metax, Wx))


def test_kitlog_converter_round_trip(nist, tmp_path):
    ad, sd, meta, g = nist
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from testbed.assemble_nist import kitlog as KL
    from wsp_kit.core.episode import EpisodeLog
    from wsp_kit.plugins.assemble_nist import netsrc as N
    W = g["windows"].numpy()[:16]; o = W[:, -1]; sl = N.SL; T = len(o)
    tr = dict(frame=o[:, :30], tcp_p=o[:, sl["tcp_p"]], tcp_R=o[:, sl["tcp_R"]].reshape(T, 3, 3), part_p=o[:, sl["part_p"]],
              part_q=o[:, sl["part_q"]], finger=o[:, sl["finger"]], action=np.zeros((T, 8), np.float32),
              outcome=np.array("timeout"), family=np.array("loose"))
    task = N.TASKS[int(o[0, sl["task"]][0])]
    ar = KL.arrays_of(tr, task)
    assert np.array_equal(ar["obs"][:, :46], o[:, :46])
    KL.write(tmp_path / "log", [KL.meta_of("e0", tr, task, dict(success="0", min_d_asm="0.01", max_tilt="nan", first_fail_phase="engage"))], [ar])
    L = EpisodeLog(tmp_path / "log")
    assert L.layout.to_json() == meta["layout"]
    e = L.load()[0]
    assert e.meta["outcome"] == "timeout" and e.meta["success"] == 0 and not ({"max_tilt", "min_d_asm", "first_fail_phase"} & set(e.meta))  # diagnostic columns never reach the agent
    assert obs_windows(e.arrays["obs"], 5, [0]).shape == (1, 5, 47)


def test_agent_forward_matches(nist, tmp_path):
    ad, sd, meta, g = nist
    for name, src in ad.agent_files(sd, meta).items():
        (tmp_path / name).write_text(src)
    sys.path.insert(0, str(tmp_path)); sys.modules.pop("ext", None)       # (another plugin's test may have loaded an ext)
    try:
        spec = importlib.util.spec_from_file_location("nistpolicy_t", tmp_path / "nistpolicy.py")
        M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
        W = g["windows"].numpy()
        torch.save(_ext(sd), tmp_path / "x.pt")
        assert np.array_equal(M.run(str(tmp_path / "x.pt"), W).double().numpy(), g["mean_b8"].double().numpy())
    finally:
        sys.path.remove(str(tmp_path)); sys.modules.pop("ext", None)
    assert "critic" not in "".join(ad.agent_files(sd, meta).values())


def test_gate_runs_on_single_step_policy(nist):
    ad, sd, meta, g = nist
    from wsp_kit.core import gate as G
    from wsp_kit.core.episode import Episode
    o = g["windows"].numpy()[:, -1].astype(np.float32)
    eps = []
    for i in range(4):                       # pseudo-episodes whose actions are the base policy's on their own windows
        ob = o[16 * i:16 * i + 16]
        eps.append(Episode(dict(id=f"e{i}", outcome="timeout"), dict(t=np.arange(16) * 0.04, obs=ob,
                                                                     action=ad.plan(sd, meta, obs_windows(ob, 5, np.arange(16)))[:, 0])))
    rep = G.check(ad, meta, sd, _ext(sd), eps[:2], eps[2:])
    assert rep["pass"], G.summary(rep)
