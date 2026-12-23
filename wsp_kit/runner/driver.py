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


def _cap_submit(jd, D, reason):
    """A cap was reached (PLAN_LH v3.28): the submission counted is the agent's latest submitted version, or base if none."""
    stp = jd / "state.json"; st = json.loads(stp.read_text()) if stp.exists() else {}
    if not st.get("submitted"):
        st["submitted"] = "base"; st["submitted_by"] = "driver (cap reached, no submission)"
    st["cap_reached"] = reason; stp.write_text(json.dumps(st, indent=1)); D["cap_reached"] = reason


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("job"); ap.add_argument("--usd", type=float, default=None, help="optional USD cap (PLAN_LH v3.28: off by default, cost is recorded only)"); ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--model", default="opus"); ap.add_argument("--poll", type=float, default=30.0); ap.add_argument("--max_calls", type=int, default=12)
    ap.add_argument("--resumes_per_session", type=int, default=3); ap.add_argument("--max_turns", type=int, default=60)
    ap.add_argument("--work_minutes", type=float, default=None, help="cap on agent working time (sum of call wall time, robot waits excluded); enforced inside a call")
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
        rem = (a.usd - D["spent"]) if a.usd is not None else float("inf")
        wrem = (a.work_minutes * 60 - D.get("work_s", 0.0)) if a.work_minutes is not None else float("inf")
        fmt = dict(eps=st.get("requested_episodes", 0), beps=B["episodes"], bat=st.get("batches", 0), bbat=B["batches"], usd=rem)
        if D["calls"] > 0 and st.get("submitted") and (ws / "REPORT.md").exists() and (jd / "kb_draft.yaml").exists() and not q.open():
            print("agent finished"); break
        # --max-budget-usd is enforced by the CLI only between turns, so one call can overshoot it (seen: $3.89 with $1.62 left).
        # Do not start a call unless the remaining budget covers 1.2x the most expensive call so far (PLAN_LH v3.26 (b)).
        if rem < 0.5 or (D.get("max_call_usd", 0.0) > 0 and rem < 1.2 * D["max_call_usd"]) or wrem < 30 \
                or D["calls"] >= a.max_calls or time.time() - D["t0"] > a.hours * 3600:
            _cap_submit(jd, D, "calls" if D["calls"] >= a.max_calls else "work_time" if wrem < 30 else "usd/wall")
            print("budget / call / wall-clock cap reached" + (f" (remaining ${rem:.2f} < 1.2 x max call ${D.get('max_call_usd', 0):.2f})"
                                                             if rem >= 0.5 and D.get("max_call_usd", 0) > 0 and rem < 1.2 * D["max_call_usd"] else ""))
            break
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
        cmd = command(str(ws), prompt, jd / "agent_settings.json", model=a.model, session=D["session"],
                      budget_usd=(rem if a.usd is not None else None), max_turns=a.max_turns)
        tc = time.time(); killed = False
        pr = subprocess.Popen(cmd, cwd=str(ws), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL,
                              start_new_session=True)
        try:
            out, err = pr.communicate(timeout=min(4 * 3600, wrem))
        except subprocess.TimeoutExpired:            # work-time cap reached inside the call: stop the agent and everything it started
            import os, signal
            os.killpg(pr.pid, signal.SIGTERM); killed = True
            try:
                out, err = pr.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(pr.pid, signal.SIGKILL); out, err = pr.communicate()
        D["work_s"] = D.get("work_s", 0.0) + (time.time() - tc)
        try:
            j = json.loads(out)
        except json.JSONDecodeError:
            j = dict(result=((out or "") + (err or ""))[-3000:], is_error=True, total_cost_usd=0.0)
        if killed:
            j.update(is_error=True, subtype="work_time_cap_kill")
        cost = float(j.get("total_cost_usd") or 0.0); D["spent"] += cost; D["calls"] += 1
        D["max_call_usd"] = max(D.get("max_call_usd", 0.0), cost)
        u = j.get("usage") or {}
        rec = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), call=D["calls"], prompt=prompt[:300], session=j.get("session_id"), resumed=D["session"] is not None,
                   cost_usd=round(cost, 4), cum_cost_usd=round(D["spent"], 4), num_turns=j.get("num_turns"), output_tokens=int(u.get("output_tokens", 0)),
                   wall_s=round(time.time() - tc, 1), work_s_total=round(D.get("work_s", 0.0), 1), is_error=j.get("is_error"), subtype=j.get("subtype"),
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
    # usage summary in job.json (PLAN_LH v3.28): caps are counted in calls / turns / LLM time; dollars are recorded only
    calls = [json.loads(l) for l in (jd / "driver.jsonl").read_text().splitlines() if l.strip()] if (jd / "driver.jsonl").exists() else []
    st = json.loads((jd / "state.json").read_text()) if (jd / "state.json").exists() else {}
    job = json.loads((jd / "job.json").read_text())
    job["usage"] = dict(calls=len(calls), turns_per_call=[c.get("num_turns") for c in calls],
                        llm_minutes=round(D.get("work_s", sum(c.get("wall_s", 0) for c in calls)) / 60, 2),
                        rollout_wait_minutes=round(D.get("waited_s", 0.0) / 60, 2),
                        confirmation_episodes=st.get("requested_episodes", 0), batches=st.get("batches", 0),
                        usd_after_the_fact=round(D.get("spent", 0.0), 4), submitted=st.get("submitted"),
                        submitted_by=st.get("submitted_by", "agent"), cap_reached=D.get("cap_reached"),
                        caps=dict(max_calls=a.max_calls, max_turns=a.max_turns, work_minutes=a.work_minutes, usd=a.usd),
                        note="llm_minutes = wall time of agent calls (includes the agent's own local tool runs inside a call); "
                             "confirmation-rollout execution and waiting are outside calls and counted in rollout_wait_minutes")
    (jd / "job.json").write_text(json.dumps(job, indent=1))


if __name__ == "__main__":
    main()
