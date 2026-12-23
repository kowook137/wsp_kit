"""Asynchronous rollout requests: the only way new robot data is produced.

The repair agent (or an engineer) files a request "run model X for N episodes"; a human/robot operator claims it,
deploys X on the robot (after the safety gate and approval), runs the episodes, uploads the episode logs and closes it.
The kit never drives a robot itself. File-based queue (works across machines through a shared dir / rsync):

  <job>/requests/<rid>.json   {id, model, n, note, staged: {speed_scale, supervised_first}, state, created,
                               claimed_by, done_at, logs (dir), episodes (actual count), interventions, operator_notes,
                               gate (safety gate report), approved_by, reject_reason}
  states: pending -> approved (gate passed + human approval) -> claimed -> done | rejected | failed
  <job>/logs/<rid>/           the uploaded episode log (core.episode.EpisodeLog)
"""
from __future__ import annotations
import json, pathlib, secrets, time, fcntl, contextlib

STATES = ("pending", "approved", "claimed", "done", "rejected", "failed")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class RequestQueue:
    def __init__(self, job_dir):
        self.root = pathlib.Path(job_dir); (self.root / "requests").mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _lock(self):
        with open(self.root / "requests" / ".lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _p(self, rid):
        return self.root / "requests" / f"{rid}.json"

    def get(self, rid):
        return json.loads(self._p(rid).read_text())

    def _put(self, r):
        tmp = self._p(r["id"]).with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1, default=str)); tmp.replace(self._p(r["id"]))

    def all(self):
        return sorted((json.loads(p.read_text()) for p in (self.root / "requests").glob("*.json")), key=lambda r: r["created"])

    def submit(self, model, n, note="", staged=None, by="agent"):
        with self._lock():
            rid = "rq_" + time.strftime("%m%d%H%M%S") + "_" + secrets.token_hex(2)
            r = dict(id=rid, model=model, n=int(n), note=note, staged=staged or {}, state="pending", created=_now(), by=by,
                     logs=None, episodes=0, interventions=0, operator_notes="")
            self._put(r)
        return r

    def update(self, rid, **kw):
        with self._lock():
            r = self.get(rid); r.update(kw); self._put(r)
        return r

    def approve(self, rid, by, gate, override=None):
        """Human approval. A failed gate needs an explicit override reason (recorded)."""
        if not gate.get("pass") and not override:
            raise ValueError("safety gate failed; approval needs an override reason")
        return self.update(rid, state="approved", approved_by=by, approved_at=_now(), gate=gate, gate_override=override)

    def reject(self, rid, reason, by="operator"):
        return self.update(rid, state="rejected", reject_reason=reason, rejected_by=by)

    def claim(self, worker):
        """Next approved request (FIFO) -> claimed; None if there is none."""
        with self._lock():
            for r in self.all():
                if r["state"] == "approved":
                    r.update(state="claimed", claimed_by=worker, claimed_at=_now()); self._put(r)
                    return r
        return None

    def complete(self, rid, logs, episodes, interventions=0, notes=""):
        return self.update(rid, state="done", logs=str(pathlib.Path(logs).resolve()), episodes=int(episodes), interventions=int(interventions),
                           operator_notes=notes, done_at=_now())

    def open(self):
        return [r for r in self.all() if r["state"] in ("pending", "approved", "claimed")]

    def usage(self):
        done = [r for r in self.all() if r["state"] == "done"]
        return dict(batches=len(done), episodes=sum(r["episodes"] for r in done), interventions=sum(r["interventions"] for r in done),
                    open=len(self.open()))
