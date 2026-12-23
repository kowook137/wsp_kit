"""Versioned model store: every policy version is a plain state_dict + a lineage record; nothing is ever overwritten.

  <root>/policy.json          adapter meta shared by all versions (kind, cfg, layout, ...)
  <root>/models/<name>.pt     plain state_dict
  <root>/models/<name>.json   {name, parent, patch (copied file), sha, created, check (validation result), status}
  <root>/patches/<name>.py    the exact patch source that produced <name>
  <root>/DEPLOYED             name of the version currently deployed (pointer; history in deploy_log.jsonl)

Closed-form patches (least squares etc.) are reproducible bit-for-bit only with the same BLAS thread count:
the lineage records the patch environment (OMP_NUM_THREADS, torch version).

Patches are python files defining `apply(sd) -> sd`. `apply_patch` runs them in a subprocess (optionally inside the
agent sandbox), validates the result with the policy adapter (shapes, finiteness, extension spec, parameter cap) and
stores the new version. `rollback()` moves the DEPLOYED pointer back to the previous deployed version.
"""
from __future__ import annotations
import hashlib, json, os, pathlib, shutil, subprocess, sys, time
import torch

from .adapter import get_adapter

APPLY = '''import sys, os, importlib.util, torch
spec = importlib.util.spec_from_file_location("agent_patch", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)


def _load(p):
    o = torch.load(p, map_location="cpu", weights_only=True)
    if "__wsp_delta__" in o:
        sd = _load(os.path.join(os.path.dirname(p), o["__wsp_delta__"]["parent"] + ".pt")); sd.update(o["tensors"])
        return sd
    return o


sd = _load(sys.argv[2])
out = mod.apply({k: v.clone() for k, v in sd.items()})
torch.save({k: v.contiguous() for k, v in out.items()}, sys.argv[3])
'''


def sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(tuple(v.shape)).encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()[:16]


class ModelStore:
    def __init__(self, root):
        self.root = pathlib.Path(root)

    # ------------------------------------------------------------------ basics
    @classmethod
    def create(cls, root, sd, meta, name="base"):
        s = cls(root); (s.root / "models").mkdir(parents=True, exist_ok=True); (s.root / "patches").mkdir(exist_ok=True)
        (s.root / "policy.json").write_text(json.dumps(meta, indent=1))
        s._put(name, sd, dict(parent=None, patch=None, status="deployed"))
        (s.root / "DEPLOYED").write_text(name)
        s._log_deploy(name, "initial")
        return s

    @property
    def meta(self):
        return json.loads((self.root / "policy.json").read_text())

    @property
    def adapter(self):
        return get_adapter(self.meta["kind"])

    def names(self):
        return sorted(p.stem for p in (self.root / "models").glob("*.pt"))

    def path(self, name):
        if "/" in name or name.startswith(".") or not name:
            raise ValueError("model names are plain names")
        p = self.root / "models" / f"{name}.pt"
        if not p.exists():
            raise KeyError(f"no such model: {name} (have: {self.names()})")
        return p

    def load(self, name):
        """Full state_dict (delta files {"__wsp_delta__": {"parent": p}, "tensors": {...}} are resolved recursively)."""
        obj = torch.load(self.path(name), map_location="cpu", weights_only=True)
        if "__wsp_delta__" in obj:
            sd = self.load(obj["__wsp_delta__"]["parent"]); sd.update(obj["tensors"])
            return sd
        return obj

    def record(self, name):
        return json.loads((self.root / "models" / f"{name}.json").read_text())

    def _put(self, name, sd, rec):
        if (self.root / "models" / f"{name}.pt").exists():
            raise ValueError(f"model {name} exists (versions are immutable)")
        par = rec.get("parent")
        if par is not None and self.meta.get("store_delta"):
            # large models (image encoders): store only the tensors that differ from the parent
            sd0 = self.load(par)
            delta = {k: v for k, v in sd.items() if k not in sd0 or v.shape != sd0[k].shape or v.dtype != sd0[k].dtype or not torch.equal(v, sd0[k])}
            torch.save({"__wsp_delta__": {"parent": par}, "tensors": delta}, self.root / "models" / f"{name}.pt")
        else:
            torch.save(sd, self.root / "models" / f"{name}.pt")
        rec = dict(name=name, sha=sha(sd), created=time.strftime("%Y-%m-%dT%H:%M:%S"), **rec)
        (self.root / "models" / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
        return rec

    def lineage(self, name):
        out = []
        while name is not None:
            r = self.record(name); out.append(name); name = r.get("parent")
        return out

    # ------------------------------------------------------------------ patching
    def apply_patch(self, patch_file, parent, name, cap=None, sandbox=None, timeout=600, note=None, cwd=None):
        """Run patch_file's apply() on `parent`, validate, store as `name`. sandbox: callable(cmd list) -> cmd list that
        wraps the python invocation (the agent runner passes its audit-hook sandbox). Returns the lineage record."""
        if (self.root / "models" / f"{name}.pt").exists():
            raise ValueError(f"model {name} exists")
        src = self.path(parent); tmp = self.root / "models" / f".{name}.tmp.pt"
        runner = self.root / "patches" / "_apply.py"
        if not runner.exists():
            runner.write_text(APPLY)
        cmd = [sys.executable, "-I", str(runner), str(pathlib.Path(patch_file).resolve()), str(src.resolve()), str(tmp.resolve())]
        if sandbox is not None:
            cmd = sandbox(cmd)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        if r.returncode != 0 or not tmp.exists():
            raise RuntimeError("patch failed:\n" + (r.stdout + r.stderr)[-3000:])
        sd1 = torch.load(tmp, map_location="cpu", weights_only=True); tmp.unlink()
        return self.add_patched(sd1, parent, name, patch_file, cap, note)

    def add_patched(self, sd1, parent, name, patch_file, cap=None, note=None):
        """Validate a patched state_dict against its parent and store it (used by apply_patch and by the agent tool,
        which runs the patch inside the workspace sandbox)."""
        sd0 = self.load(parent); ad = self.adapter
        check = ad.validate_patch(sd0, sd1, self.meta, cap)
        sd1 = {k: (v.float() if v.is_floating_point() and ad.is_ext_key(k) else v) for k, v in sd1.items()}
        shutil.copy(patch_file, self.root / "patches" / f"{name}.py")
        diff = {k: dict(n_changed=int((sd1[k] != sd0[k]).sum()), l2=round(float((sd1[k].double() - sd0[k].double()).norm()), 6))
                for k in sd0 if k in sd1 and sd1[k].shape == sd0[k].shape and k != "arch.json" and not torch.equal(sd1[k], sd0[k])}
        penv = dict(omp_threads=os.environ.get("OMP_NUM_THREADS"), torch=torch.__version__, python=sys.version.split()[0])
        return self._put(name, sd1, dict(parent=parent, patch=f"patches/{name}.py", status="candidate", note=note, patch_env=penv,
                                         check={k: v for k, v in check.items() if k != "arch"}, arch=check.get("arch"),
                                         changed=diff, added=sorted(set(sd1) - set(sd0))))

    # ------------------------------------------------------------------ deployment pointer
    def deployed(self):
        return (self.root / "DEPLOYED").read_text().strip()

    def _log_deploy(self, name, why):
        with open(self.root / "deploy_log.jsonl", "a") as f:
            f.write(json.dumps(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), deployed=name, why=why)) + "\n")

    def _set_status(self, name, status):
        p = self.root / "models" / f"{name}.json"; r = json.loads(p.read_text()); r["status"] = status
        p.write_text(json.dumps(r, indent=1, default=str))

    def deploy(self, name, approved_by, gate_report=None):
        """Move the DEPLOYED pointer (requires a passed safety gate report unless it is a rollback target)."""
        if gate_report is not None and not gate_report.get("pass"):
            raise ValueError("safety gate did not pass")
        old = self.deployed(); self._set_status(old, "retired"); self._set_status(name, "deployed")
        (self.root / "DEPLOYED").write_text(name); self._log_deploy(name, f"approved by {approved_by}")

    def rollback(self, why="rollback"):
        """Re-deploy the version that was deployed before the current one."""
        hist = [json.loads(l)["deployed"] for l in (self.root / "deploy_log.jsonl").read_text().splitlines() if l.strip()]
        cur = self.deployed()
        prev = next((h for h in reversed(hist[:-1]) if h != cur), None)
        if prev is None:
            raise ValueError("nothing to roll back to")
        self._set_status(cur, "rolled_back"); self._set_status(prev, "deployed")
        (self.root / "DEPLOYED").write_text(prev); self._log_deploy(prev, why)
        return prev
