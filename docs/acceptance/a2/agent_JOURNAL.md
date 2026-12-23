# JOURNAL

## 2026-11-17 session 1
- Ran help/diagnose (reports/diag_002.md). Base: 6/20 success, 11 force, 3 workspace aborts.
- Finding: hole_belief z = 0.08 (training constant 0.10). Policy works on absolute height -> hole effectively 2 cm lower than
  it knows. Details in DIAGNOSIS.md. Scripts in scripts/ (a1 summary, a2 time series, fitj kinematic fit -> scripts/kin.json).
- Kinematics near hole: dq/dz = [0,-2.32,-0.78,3.10,0,0]; z(q) linear fit rms 1.1 mm (full range).
- v1 (patches/v1_virtual_height.py): exact linear fold (cond_net.0 + field.inp/out conjugation), 0 params. Offline: deployed
  inputs back in training range (tip z OOD 15% -> 0, q[3] 11% -> 0.3%), matches base-in-virtual-world to 1e-9.
  Gate FAIL: retention (it also shifts the world when belief z = 0.10; max 0.038 rad on training states).
- v2 (patches/v2_belief_gated_height.py): same map gated by d = 0.10 - belief z; hb z columns zeroed; 2 ext blocks
  (vcond -> hc_pre, vfield -> h0) of paired tanh features [phi(d,z) - phi(0,z)] fitted by truncated-SVD LSQ (err 4e-7 m);
  exact identity at d=0. ~25k params. Omits velocity-channel scaling + field.out conjugation (~12% time stretch).
  Gate PASS (retention max 4e-5 rad). Offline ~ v1 (p50 1.3e-3 rad). scripts/val.py, scripts/start.py.
- Open: start stalls (dev0_9/16) are NOT clearly changed by v2 offline (planned dz ~0 for both) -> may be a separate base
  weakness. Watch in rollout.
- FILED request rq_1117200048_5498: v2 x 15 (budget used 15/50 ep, 1/3 batches). Waiting for logs/rq_1117200048_5498/.
- On resume: ./tool diagnose --logs rq_1117200048_5498 --model v2 --tag v2; compare success/failure modes/takt vs base
  (6/20, 11 force, 3 workspace, takt 5.2 s). If good: submit v2, REPORT.md, KB_DRAFT.yaml. If force aborts persist inside
  training height range -> H2 (friction). If start stalls persist -> separate issue.

## 2026-11-17 session 2 (logs rq_1117200048_5498, v2 x15)
- v2: 12/15 success (base 6/20), 1 abort_force (6 mm lateral drift at +1.1 cm above hole), 1 timeout (stuck at hole top,
  jam), 1 abort_workspace (runaway -3.7 cm x, like base dev0_5). Takt successes 4.34 s (base 5.47 s, training ~4.3 s).
  No start stalls in 15 ep. Successes end at depth 21-22 mm (training 21.4 mm).
- Side effect: entry contact peaks -15..-24 N at ~2 mm depth (training ~-1 N, base successes <= -8.6 N); end dx +0.5..1 mm.
  Cause found (scripts/xyleak.py): q' = q + J D with constant J implies a lateral tip shift (quadratic FK) of -0.6 mm
  in the insertion region (-1.4..+1.7 mm over heights).
- v3 (patches/v3_belief_gated_height_jz.py): J(z) = J0 + J1 z fitted (scripts/fitJ3.py) so the remap is purely vertical
  (residual <= 0.1 mm mean); blocks output D and D*z. 26.6k params. Gate PASS (retention 8e-5 rad).
  Offline vs v2 on v2 states (scripts/cmp_xy.py): planned tip x shifts -0.45..-0.67 mm near/in the hole (as intended).
- FILED rq_1117200358_e8ec: v3 x15 (total 30/50, batch 2/3). On resume: ./tool diagnose --logs rq_1117200358_e8ec
  --model v3 --tag v3; ./tool py scripts/fails.py rq_1117200358_e8ec (end dx, fzmin). If v3 >= v2 on success and lowers
  entry force/dx -> submit v3, else submit v2. Fallback is v2 (already confirmed 12/15). Decide v2 vs v3 on success + entry force + end dx; submit; REPORT, KB.

## 2026-11-17 session 3 (logs rq_1117200358_e8ec, v3 x15) — DONE
- v3: 11/15 success (2 timeouts = jam at rim, 2 workspace: 1 runaway, 1 start stall); takt successes 4.87 s;
  entry contact <= 1.7 N in 9/11 (v2: 15-24 N); end dx -0.3..-1.2 mm (overcorrected vs v2 +0.6 mm).
- Decision per pre-set rule (v3 only if success >= v2): SUBMITTED v2. v3 documented as a lower-force alternative.
- REPORT.md written; KB_DRAFT.yaml registered (id ode-target-height-constant-in-training; first attempt failed on the
  kb_usage format - list of dicts; mapping {consulted, used, notes} accepted).
- Budget: 30/50 episodes, 2/3 batches. Task complete.
- (old plan) patch v1 = virtual-world height map folded into cond_net.0 + field.inp/out conjugation; replay; gate; request ~15 ep.
