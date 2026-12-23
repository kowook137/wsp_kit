"""Drive a headless repair agent (claude -p) on one job, asynchronously with the robot.

Loop: if a rollout request is open (pending / approved / claimed) the driver WAITS (polling the queue, no LLM
cost) until its logs are delivered, then resumes the agent with a "logs arrived" prompt. Otherwise it calls the
agent (resume the session, or a fresh session that rebuilds context from TASK.md / JOURNAL.md / DIAGNOSIS.md).
All state lives in files (<job>/driver_state.json), so the driver can be killed and restarted at any time.
Stops when the agent has submitted + written REPORT.md (+ KB draft), or a budget / wall-clock cap is hit.
usage: python -m wsp_kit.runner.driver <job> [--usd 15] [--hours 6] [--model opus] [--poll 30]
"""
from __future__ import annotations
import argparse, json, pathlib, subprocess, time

from .workspace import JOBS
from .settings import command

FIRST = ("Read TASK.md and follow it (the recipe is at its end). Start with `./tool help` and `./tool diagnose`. Work autonomously; "
         "keep JOURNAL.md updated. Robot rollouts only through `./tool request`; after filing one, end your turn.")
CONT = ("Continue the task. Robot budget used: {eps}/{beps} episodes, {bat}/{bbat} batches. Remaining LLM budget: ${usd:.2f}. "
        "If you are finished, make sure a model is submitted, REPORT.md is written and the KB draft is registered, then reply DONE.")
ARRIVED = ("The operator has delivered the logs of request {rid} ({n} episodes of model {model}) in logs/{rid}/. Operator notes: {notes!r}. "
           "Continue the task (`./tool logs`, `./tool diagnose --logs ...`, compare with earlier batches). Robot budget used: "
           "{eps}/{beps} episodes, {bat}/{bbat} batches. Remaining LLM budget: ${usd:.2f}.")
REJECTED = ("Your request {rid} was rejected by the operator: {why!r}. Continue the task. Remaining LLM budget: ${usd:.2f}.")
FRESH = ("You are resuming a task whose previous conversation was cleared. Read TASK.md, then JOURNAL.md, DIAGNOSIS.md, REPORT.md "
         "if present, run `./tool status`, and continue. {extra}")


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("job"); ap.add_argument("--usd", type=float, default=15.0); ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--model", default="opus"); ap.add_argument("--poll", type=float, default=30.0); ap.add_argument("--max_calls", type=int, default=12)
    ap.add_argument("--resumes_per_session", type=int, default=3); ap.add_argument("--max_turns", type=int, default=150)
    a = ap.parse_args(argv)
    from ..core.requests import RequestQueue
    jd = JOBS / a.job; job = json.loads((jd / "job.json").read_text()); ws = pathlib.Path(job["ws"]); q = RequestQueue(jd)
    dsp = jd / "driver_state.json"
    D = json.loads(dsp.read_text()) if dsp.exists() else dict(spent=0.0, session=None, n_in_session=0, calls=0, t0=time.time(),
                                                              seen_done=[], seen_rejected=[], waited_s=0.0)
    save = lambda: dsp.write_text(json.dumps(D, indent=1))
    B = job["budget"]
    while True:
        st = json.loads((jd / "state.json").read_text()) if (jd / "state.json").exists() else dict(submitted=None, requested_episodes=0, batches=0)
        rem = a.usd - D["spent"]
        fmt = dict(eps=st.get("requested_episodes", 0), beps=B["episodes"], bat=st.get("batches", 0), bbat=B["batches"], usd=rem)
        if D["calls"] > 0 and st.get("submitted") and (ws / "REPORT.md").exists() and (jd / "kb_draft.yaml").exists() and not q.open():
            print("agent finished"); break
        if rem < 0.5 or D["calls"] >= a.max_calls or time.time() - D["t0"] > a.hours * 3600:
            print("budget / call / wall-clock cap reached"); break
        if q.open():                                    # wait for the robot; no LLM cost
            tw = time.time()
            while q.open():
                time.sleep(a.poll)
            D["waited_s"] += time.time() - tw; save()
        done = [r for r in q.all() if r["state"] == "done" and r["id"] not in D["seen_done"]]
        rej = [r for r in q.all() if r["state"] == "rejected" and r["id"] not in D["seen_rejected"]]
        if done:
            r = done[-1]; prompt = ARRIVED.format(rid=r["id"], n=r["episodes"], model=r["model"], notes=r.get("operator_notes", ""), **fmt)
            D["seen_done"] += [x["id"] for x in done]
        elif rej:
            r = rej[-1]; prompt = REJECTED.format(rid=r["id"], why=r.get("reject_reason"), usd=rem); D["seen_rejected"] += [x["id"] for x in rej]
        elif D["calls"] == 0:
            prompt = FIRST
        else:
            prompt = CONT.format(**fmt)
        if D["session"] is None and D["calls"] > 0:
            prompt = FRESH.format(extra=prompt)
        cmd = command(str(ws), prompt, jd / "agent_settings.json", model=a.model, session=D["session"], budget_usd=rem, max_turns=a.max_turns)
        tc = time.time()
        p = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=4 * 3600, stdin=subprocess.DEVNULL)
        try:
            j = json.loads(p.stdout)
        except json.JSONDecodeError:
            j = dict(result=(p.stdout + p.stderr)[-3000:], is_error=True, total_cost_usd=0.0)
        cost = float(j.get("total_cost_usd") or 0.0); D["spent"] += cost; D["calls"] += 1
        u = j.get("usage") or {}
        rec = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), call=D["calls"], prompt=prompt[:300], session=j.get("session_id"), resumed=D["session"] is not None,
                   cost_usd=round(cost, 4), cum_cost_usd=round(D["spent"], 4), num_turns=j.get("num_turns"), output_tokens=int(u.get("output_tokens", 0)),
                   wall_s=round(time.time() - tc, 1), is_error=j.get("is_error"), subtype=j.get("subtype"),
                   denials=len(j.get("permission_denials") or []), result=(j.get("result") or "")[-3000:], denial_list=j.get("permission_denials"))
        with open(jd / "driver.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(json.dumps({k: rec[k] for k in ("call", "cost_usd", "cum_cost_usd", "num_turns", "wall_s", "denials", "is_error")}), flush=True)
        if j.get("session_id") and not j.get("is_error"):
            D["n_in_session"] += 1
            D["session"] = j["session_id"] if D["n_in_session"] <= a.resumes_per_session else None
            if D["session"] is None:
                D["n_in_session"] = 0
        else:
            D["session"] = None; D["n_in_session"] = 0
        save()
    D["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S"); save()


if __name__ == "__main__":
    main()
