# Acceptance results (BRIEF §11.4 / §11.8), 2026-11-17

Artefacts are in `docs/acceptance/`; the full run data is in `runs/` (not versioned).

## 1. Reproduce an existing run: C10 agent B
`scripts/accept_reproduce_c10b.py` → `docs/acceptance/a1/REPORT.json`

- **Inputs.** Same base (ODE r1 n20 seed4, input_stats stripped as in C10) and the same patch (`patch_v13.py`), applied
  through `ModelStore.apply_patch`.
- **Tensors.** The result matches the original `FINAL.pt` bit for bit: 50/50 tensors, 463,400 added parameters.
- **Holdout.** Judged by the testbed (r1/r5/r10, n=200 each). Per-episode outcomes match the original evaluation in
  **1200/1200** cases (base and v13 × 3 rings). Success: v13 0.895 / 0.940 / 0.655, base 0.920 / 0.055 / 0.000.
- **Finding: bit-exact reproduction needs the same BLAS thread count.**
  - With `OMP_NUM_THREADS=1` the least-squares tensors differed by 1 ulp, and 1, 3 and 7 holdout outcomes flipped on
    r1, r5 and r10.
  - The model lineage now records the patch environment (thread count, torch and python versions).

## 2. New natural failure, real-environment emulation, full KB
### Choice of failure
Base policy on the holdout pool, n=100, hole xy within the training range (r1):

| cell | base success | used? |
|---|---|---|
| nominal | 0.92 | – |
| hole height ±1 cm | 0.80–0.93 (n=30) | no: does not fail |
| **hole height −2 cm** | **0.37** | **yes**: natural "fixture/table moved" change, with a mix of successes and failures in the logs |
| hole height −3 cm | 0.01 | candidate |
| clearance 0.6 mm (part change) | 0.49 | candidate |
| clearance 0.4 mm | 0.37 | candidate |

### Setup
- **Kit inputs.** The kit sees only what a real line would provide:
  - 20 base episode logs from the new cell;
  - the training dataset (120 scripted demos, HDF5/ALOHA format);
  - the policy;
  - the full KB (10 entries, none about hole height).
- **Robot.** The simulator sits behind the operator emulator (`testbed/pih_sim/operator.py`). The agent can only file
  rollout requests. Each request needs a passing offline safety gate. Approval was automatic once the gate passed,
  standing in for the human approver.
- **Hidden from the agent:** env probes, the simulator, the scenario name and any privileged state.
- **Budget:** ≤ 50 episodes, ≤ 3 batches, $15 LLM (opus).
- **Leak test passed** (`a2/leaktest.json`). A canary token was planted in the job dir and the kit. It reached neither
  the adversarial agent nor the sandboxed Python.

### Flow and results
- **Diagnose.** The agent's DIAGNOSIS before the first patch: "the hole top moved 2 cm down".
  - `hole_belief[2]` is constant at 0.100 in all demos and reads 0.080 in every deployed episode.
  - The policy encodes the target height through absolute tip z and joint angles.
  - Every piece of evidence is marked `[real_log]`; this is correct.
- **KB.** Shown 5 entries; opened and used 2:
  - `c10-…-virtual-target`: idea adopted;
  - `c2-…-shape-fixed-failed`: warning about mapping all inputs consistently, heeded.
  - It gave reasons for rejecting the other 3. The tool log (`a2/kb_usage.jsonl`) matches the agent's own account.
- **Repair (v2).** A virtual-height map, fitted in closed form:
  - the cond_net.0 columns of the belief-z input are zeroed (exact on the training data);
  - two extension blocks of paired tanh features are **exactly zero when belief z = 0.10** (24,448 added params, cap
    931k);
  - the edit is identity by construction in the original cell (gate: max |Δa| 4e-5 rad on training states).
- **Rollouts.** 2 batches, 30 episodes: v2 got 12/15, v3 got 11/15. The agent submitted v2 under a decision rule it
  had fixed before the batch.

| holdout (n=100, paired) | base | v2 | Δ |
|---|---|---|---|
| new cell (hole −2 cm) success | 0.37 | **0.82** | **+0.45 ± 0.06** |
| new cell takt (successful episodes) | 5.65 s | **4.76 s** | −0.89 s |
| original cell success (retention) | 0.92 | 0.95 | +0.03 ± 0.02 |

- **Cost:**
  - 30 robot episodes in 2 batches, 0 interventions;
  - $8.36 LLM over 3 agent calls (86 turns);
  - about 15 minutes of wall time.
  - The emulated operator answered in seconds. Real robot latency (hours) was not emulated. The driver's
    wait-and-resume path ran, but its waiting time was about 0.
- **Side effects stated by the agent:**
  - entry contact forces of 15–24 N with v2 (training ~1 N);
  - the edit follows the belief height (a wrong belief is followed);
  - remaining failures are approach runaways and rim jams.
- **KB draft:** `kb/pending/ode-target-height-constant-in-training.yaml`. It is schema-valid and carries the logged KB
  usage and an operator holdout annotation. **Human review is pending.**

## 3. `wsp diagnose` without an agent
Reports are in `docs/acceptance/diagnose/`; each takes about 7 s.
- **Labelled run** (`diag_z2.md`) and **unlabelled run** (`--unlabelled`, `diag_z2_unlabelled.md`) reach the same
  conclusion:
  - top OOD channel: `hole_belief[2]`;
  - top KB family: target outside the training range (OOD-group coverage 1.0).
- **`diag_full.md`** (the C10 situation) measured the symptom tags now used by the c2/c10 KB entries.
- **LeRobot smoke test** (`smoke_lerobot/`): real-robot datasets `/opt/easytrainer/datasets/47` vs `46`, read-only, no
  policy.
  - Ingest, OOD and signatures run in under 1 s.
  - Caveat: that dataset's per-frame `succeed` flag yields "failure" for every episode, so label semantics must be
    configured per dataset.

## 4. Unit tests
`pytest tests`: **15 passed**:
- adapter forward match (kit plan == repo module == agent forward);
- replicate padding and runtime carry;
- extension identity at init, extended module == agent forward, invalid specs and cap rejected;
- patch versions, validation and immutability, deploy and rollback;
- KB schema for all entries, observable marks, malformed entries rejected, search, blind exclusion, draft → approve;
- native/HDF5 round trip, OOD on constant channels, gate (identical model passes, NaN fails), label-free signatures.

The ACT and MLP adapters were checked against the original inference code (max diff 0.0 and 7e-15). They have no
pytest yet.
