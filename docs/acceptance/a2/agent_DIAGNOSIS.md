# DIAGNOSIS (original, 2026-11-17, before first patch)

## Observations
- [real_log] base in current cell: 6/20 success, 11 abort_force, 3 abort_workspace; takt 5.2 s (successes 5.5 s) vs training ≤4.3 s.
- [real_log] hole_belief[2] = 0.080 in every deployed episode; it is **constant 0.100** across all 120 training demos. hole_belief x/y are
  inside the training range (±1 cm). The normaliser for this channel is scale 1, offset -0.1 (constant channel): the network
  never had a reason to learn a dependence on it.
- [real_log] the policy works in **absolute height**, not relative to the belief: in training the slow (15 mm/s) insertion phase
  starts at tip z ≈ 0.100 (= hole top); in deployment it starts at the same absolute z ≈ 0.100, i.e. 2 cm above the new hole top
  (adds ~1.3 s of takt). Then it continues descending below the training height range (training min tip z 0.0786;
  deployed down to 0.0553 = hole bottom 0.080-0.025). tip_pos[2], q[1], q[3] are OOD exactly in that final phase.
- [real_log] force aborts: contact first appears 7-15 mm inside the hole (z 0.056-0.073), i.e. in the OOD height region, with
  joint speeds growing (qd, tip_vel OOD) — extrapolated behaviour; several hit the hole bottom (z ≈ 0.0555) and press.
- [real_log] workspace aborts: dev0_9 never starts moving, dev0_16 first rises 1 cm and starts late, dev0_5 reaches z=0.104
  (training hole top) and drifts up/sideways. Start pose (absolute) is identical to training; the only start-input difference
  is hole_belief[2] (-0.02 in normalised units) — the first chunk is near a saddle where a small input change matters.

## Hypotheses
H1 (main, confidence medium-high): **the hole top moved 2 cm down** (block/table change); belief reports it correctly, but the
policy, trained with a constant hole height, encodes the target height implicitly in absolute tip z / joint angles. Result:
early slow phase (takt), insertion into an unseen height range (force aborts / bottoming out), and a perturbed start through the
untrained belief-z column (workspace aborts).
  - for: all of the above; xy belief error is ~1 mm (dxy at end), so localisation in xy is fine.
  - against: none found yet. Alternative "the hole is at 0.10 but the belief is biased" is ruled out: successes end at z≈0.057
    with no contact at 0.10 (the peg passes 0.10 freely, never touches a surface there).
  - discriminating test [real_log, offline]: show the policy a virtual world shifted so the hole is at 0.10 (tip z, q, belief z
    mapped consistently); on deployed states the mapped inputs must fall inside the training range, and planned actions in the
    deep phase must look like training (steady 15 mm/s descent, no lateral jerk).
  - [rollout_request] the confirming test: 10-20 episodes of the virtual-world model.
H2 (lower, confidence low): an additional dynamics change (friction / clearance) causing the in-hole jams. Test: if after H1's
fix force aborts persist with contacts inside the training height range, revisit (KB b-ode-friction-press-reduction).

## KB consulted
- c10-ode-position-ood-virtual-target (idea used: virtual observation keeping inputs in range; here a single 1-D height shift,
  so a linear exact fold instead of random-feature blocks).
- c2-ode-position-ood-shape-fixed-failed (warning: must map q, tip_pos and belief consistently; there it failed for ±10 cm xy
  shifts; here the shift is 2 cm in z only).

## Planned fix
Virtual-world conjugation, zero added parameters: z' = z + α - βz (maps start height 0.25 → 0.25 and new hole top 0.08 → 0.10),
q' = q + J_z (α - β z) with J_z = dq/dz fitted from training data near the hole, matching velocity maps, belief z 0.08 → 0.10;
fold into cond_net.0 (both frames), and conjugate the ODE state (field.inp input map, field.out inverse map) with the same
joint-space map using a linear z(q) fit.

# Revision 2026-11-17 (after rollout rq_1117200048_5498, v2 x15)
- [rollout_request] H1 confirmed: virtual-height model v2 12/15 success vs base 6/20; takt of successes 4.34 s vs 5.47 s; the deep-phase OOD force aborts are gone (1 force abort, above the hole).
- [rollout_request] new side effect: entry contact forces -15..-24 N and +0.6 mm x offset at the end. Cause (offline, quadratic FK fit on training data): the constant joint-shift direction J implies a height-dependent lateral shift of the virtual tip (-1.4..+1.7 mm). Fix candidate v3: J(z) = J0 + J1 z.
- H2 (friction): no support; remaining failures are runaway / lateral drift / one jam at the hole top, not deep-phase.
- Start stalls (base dev0_9/16) did not recur in 15 v2 episodes.
