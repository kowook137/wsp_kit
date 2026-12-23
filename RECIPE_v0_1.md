# WSP recipe: repairing a deployed policy (trained with RL) by weight editing

This is the general procedure. A repair agent receives it verbatim in its TASK; engineers follow the same steps by
hand with the `wsp` CLI. It contains no task-specific answers.

## 0. Principles
- **Real robots are slow and expensive.** New data only comes from rollout *requests* (a batch: "run model X for N
  episodes"). A human operator approves each one after an offline safety gate, runs it and uploads the logs.
  Expect hours between request and logs. Hard limits for this job: **at most 20 confirmation episodes**, **at most 2
  agent calls**, **at most 40 turns per call** and **at most 20 minutes of agent working time** (waiting for rollouts
  does not count). When a limit is reached, your last explicitly submitted version counts (base if none).
- **Offline first.** Most of the work uses what already exists:
  - the logs of the failing deployment (rollouts of the current policy);
  - the reference rollouts described in the task section (`data/train`);
  - the policy's weights and internals (activations).
  Offline replay and input shifts on recorded states replace environment probes.
- **Plausible and quick, not proven.** Do not spend batches on statistical certainty. Use a few dozen paired
  episodes to confirm the fix works and does no obvious harm, then submit. Humans and operating metrics make the
  final call: success rate, takt time and retention of existing behaviour.
- **No privileged information.** There is no simulator truth, no expert labels and no "true fault". Labels can be
  missing; takt comes from timestamps.
- **Edit scope is set per job.** The task section states the rule for this job: either "existing parameters only" (no
  added parameters, layers or blocks) or "added blocks allowed" (within the stated parameter cap). Choose what to change
  from your own diagnosis. Prefer minimal, reversible edits. Every version is kept, and rollback is one command.
- **No regression.** Weights must be derived by hand (analytic constructions) or from data-statistics directions whose
  derivation you state (means, mean differences, projections). Forbidden: gradient training or any optimizer, fitting
  weights to data in any form (including closed-form ridge, least squares, linear solves or pseudo-inverses of data
  matrices), automated search over weights, new demonstrations.

## 1. Diagnose: few rollouts + signature + OOD + KB
1. Read the failure report (`./tool diagnose`, i.e. `wsp diagnose`): outcomes and takt, input OOD against the
   training data, failure signature tags, failures vs successes, and replay fidelity.
2. Look at the episodes yourself: time series of the inputs that are out of range, the phase where failures end,
   force and speed profiles. If several groups are flagged, find out which one is the cause and which only follow
   from it.
3. Query the knowledge base (`./tool kb search`, `./tool kb show <id>`). Treat entries as hypotheses with known
   side effects and failed attempts, not as answers. Record which entries you consulted and whether they helped.

## 2. Hypotheses
- Write 1–3 candidate causes in DIAGNOSIS.md before the first patch. For each, give:
  - the evidence for and against it;
  - a **discriminating test**, preferably one you can run offline on logs;
  - a confidence level.
- Mark which evidence is observable in real logs and which would need a new rollout.

## 3. Offline screening
- Build candidate edits with the edit library (`wslib/wspedit`) or by hand. Weights must be derived by hand
  (analytic constructions) or from data-statistics directions whose derivation you state (means, mean differences,
  projections). No gradient training, no optimizer, and no fitting of weights to data (no ridge, least squares or
  linear solves on data); the library's fitting helpers are disabled.
- Screen each candidate on recorded states (`./tool replay`):
  - Do the actions change where they should (failing states)?
  - Do they stay put where they should (training-like states)?
  - Are they finite and in range?
- Check the edit on held-out states.
- Discard candidates that change behaviour on the training data.
- Remember that replay only sees the states the old policy visited.

## 4. Small rollout confirmation
- Run the safety gate (`./tool gate <model>`). A request needs a passing gate, plus human approval.
- Request a small batch of the most promising candidate. Use 10–20 episodes; include the base only if you have no
  base logs for comparison. Then stop working; your session resumes when the logs arrive.
- Compare against the base logs from the same cell (paired if the operator ran the same conditions): success, failure
  modes, takt. One or two iterations at most.

## 5. Submit
- `./tool submit <model>`. Write REPORT.md:
  - final diagnosis;
  - what changed (tensors and how each value was derived, mechanism);
  - offline evidence and rollout evidence (with n);
  - expected side effects;
  - which part of the training-like behaviour may change.

## 6. Knowledge-base draft
- Write `KB_DRAFT.yaml` following the KB schema (see `./tool kb schema`). Include:
  - symptoms and tags;
  - evidence, each marked real_log, sim_only or rollout_request;
  - cause and fix procedure;
  - results with cost (confirmation episodes, batches, agent calls, turns, minutes), side effects and failed attempts;
  - confidence;
  - `kb_usage`: the entries you consulted and whether they were used.
- Register it with `./tool kb draft KB_DRAFT.yaml`. A human reviews it before it enters the KB.

## 7. Stopping criteria
- **Stop and submit** when a candidate improves the target cell in the rollout batch and the offline checks show no
  change on training-like states.
- **Stop without a fix** (submit the base, explain why) when any of these holds:
  - a limit is reached (calls, turns, working time or confirmation episodes);
  - the candidates you could confirm within the limits fail;
  - the diagnosis points to something weight editing cannot fix (broken hardware, missing sensing). Say what data
    or hardware change would be needed.
- Never trade away existing behaviour silently. If a fix costs retention, say so in REPORT.md and in the KB draft.
