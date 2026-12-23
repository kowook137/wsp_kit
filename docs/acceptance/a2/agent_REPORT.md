# REPORT — repair of the FR5 peg-in-hole ODE policy after a cell change (submitted: **v2**)

## Final diagnosis
The hole top moved **2 cm down** (block/table change): `hole_belief[2]` = 0.080 in every deployed episode, while it was a
**constant 0.100** in all 120 training demos. The localisation reports the new height correctly, but the policy never learned to use
that channel (constant in training) and encodes the target height implicitly in absolute tip height / joint angles. Consequences
seen in the base logs (6/20 success):
- the slow insertion phase starts at the old hole-top height, 2 cm above the new one (+~1.3 s takt; successes 5.47 s vs ≤4.3 s);
- the final insertion runs below any height seen in training (tip z < 0.0786, q[1]/q[3] OOD) where the policy extrapolates:
  growing joint speeds, jams and bottoming out → 11 force aborts.
Hole x/y belief is fine (end alignment ≈ 1 mm). No evidence for a dynamics change (friction): after the fix, no deep-phase force aborts.

## What changed (v2, patches/v2_belief_gated_height.py; closed form, no gradient training)
The policy sees a virtual world in which the hole is back at 0.10. With d = 0.10 − hole_belief_z:
`z' = z + D(z,d)`, `q' = q + J·D(z,d)`, `hole_belief_z' = 0.10`, with `D = d·(0.25 − z)/(0.15 + d)`. The start height (0.25) stays
fixed and the new hole top maps to 0.10. J = dq/dz near the hole, fitted on training data. The ODE state (joint targets) is
shifted the same way, using a linear z(q) fit.
- `cond_net.0.weight`: hole-belief-z columns (both frames) set to 0. This is exact on training data, whose normalised value is 0.
- Extension block `vcond` → `hc_pre`: 256 tanh units → 2 scalars (D for previous and current frame) → 512, written through the
  base q / tip-z columns of cond_net.0.
- Extension block `vfield` → `h0`: 128 tanh units on (ODE state, belief z) → D → 512, written through field.inp.
- The features are paired, `tanh(a·d + b·z + c) − tanh(b·z + c)`, so the edit is **exactly zero when belief z = 0.10** (old cell).
  Coefficients are fitted by truncated-SVD least squares (fit error 4e-7 m).
- Added parameters ≈ 25k (cap 931k). Base tensors otherwise unchanged.
- Not included: scaling of the velocity channels and the inverse map on field.out. This gives a ~12 % time-stretch in the virtual
  z direction.

## Evidence
Offline [real_log]:
- deployed tip-z samples outside the training range drop from 15 % to 0 % after the map; q[3] from 11 % to 0.3 %;
- exact linear version v1 reproduces the base in the virtual world to 1e-9;
- v2 vs v1: median deviation 1.3e-3 rad;
- gate PASS; retention on training states: max |Δaction| 4e-5 rad (float rounding).

Rollouts [rollout_request], same cell:
| model | n | success | failures | takt (successes) | entry contact force (successes) |
|---|---|---|---|---|---|
| base | 20 | 6 (30 %) | 11 force, 3 workspace | 5.47 s | ≤ 8.6 N |
| **v2** | 15 | **12 (80 %)** | 1 force (lateral drift above hole), 1 timeout (jam at rim), 1 workspace (runaway) | **4.34 s** | **15–24 N in most** |
| v3 | 15 | 11 (73 %) | 2 timeouts (jam at rim), 2 workspace (1 runaway, 1 start stall) | 4.87 s | ≤ 1.7 N in 9/11 |

Base vs v2 (6/20 vs 12/15) is a clear improvement (Fisher exact p ≈ 0.007). v2 vs v3 is not distinguishable at n = 15.

## Why v2 and not v3
v3 (patches/v3_belief_gated_height_jz.py, 26.6k params) replaces the constant joint-shift direction with a height-dependent one,
J(z) = J0 + J1·z. This removes a lateral mismatch between the virtual joint angles and the virtual tip position: v2's map implies
a tip shift of up to ±1.5 mm sideways (from a quadratic FK fit), and v2 ends ~+0.6 mm off-centre in x. v3 almost removed the
entry contact forces, but its end offset flipped to −0.75 mm. It also had one more timeout and a longer takt. The decision rule
set before the run was "v3 only if its success is ≥ v2's"; it was not met, so **v2 is submitted**. If contact force / wear at
entry matters more to the line than ~0.5 s of takt, v3 is a gated, safe alternative (one model swap).

## Expected side effects
- **Entry contact forces with v2: 15–24 N** at ~2 mm depth in most successful insertions, vs ~1 N in training. No abort
  was triggered, but it means more wear on the peg / chamfer.
- Fault-specific to the *height*: the edit follows `hole_belief_z`. If the localisation reports a wrong height, the policy follows it.
  Fitted for |0.10 − hole z| ≤ 3 cm; beyond that, untested.
- Training-cell behaviour (belief z = 0.10) is unchanged by construction (verified to 4e-5 rad).
- Remaining failures (~20 %): lateral runaway / drift during approach (also seen in the base); jams at the hole rim.
  Rare start stalls were also seen with the base (dev0_9) and with v3. These look like pre-existing weaknesses of the base
  policy, not part of this fault.

## Cost
- Robot: 30 episodes in 2 batches (20 left unused).
- Models kept: base, v1 (exact fold, gate fail on retention), v2 (submitted), v3. Rollback = submit base.
