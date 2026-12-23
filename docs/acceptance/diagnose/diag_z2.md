# Failure diagnosis

Episodes: 20 (labelled 20); training dataset: 120 episodes.

## 1. Outcomes
- success rate (labelled): 0.3
- outcomes: {"success": 6, "abort_force": 11, "abort_workspace": 3}
- takt mean 5.157 s; successful episodes 5.468 s (training data p95 duration 4.3 s)

## 2. Inputs vs the training data (primary OOD check)
| input group | samples outside training range | max excess (training spans) |
|---|---|---|
| q | 7.2% | 0.166 |
| qd | 2.8% | 4.717 |
| tip_pos | 9.4% | 0.921 |
| rot_err | 0.8% | 2.368 |
| tip_vel | 4.2% | 10.467 |
| wrench | 0.2% | 6.111 |
| hole_belief | 100.0% | 198.02 |

Top channels:

| channel | outside | max excess | training range | log range | constant in training |
|---|---|---|---|---|---|
| hole_belief[2] | 100.0% | 198.02 | [0.1, 0.1] | [0.08, 0.08] | True |
| tip_pos[2] | 9.2% | 0.08 | [0.0786, 0.25727] | [0.05534, 0.26082] | False |
| q[3] | 6.0% | 0.166 | [-2.52679, -1.99708] | [-2.64143, -1.9864] | False |
| q[1] | 4.4% | 0.09 | [-1.60535, -1.26999] | [-1.61143, -1.22308] | False |
| tip_vel[2] | 3.1% | 5.395 | [-0.1657, 0.00164] | [-0.17992, 0.91278] | False |
| qd[1] | 1.6% | 2.116 | [-0.00928, 0.28357] | [-0.6436, 0.54559] | False |
| qd[3] | 1.5% | 3.799 | [-0.44971, 0.10953] | [-2.60236, 2.12689] | False |
| tip_vel[4] | 1.3% | 9.617 | [-0.18015, 0.20864] | [-1.92995, 3.96686] | False |
| qd[2] | 1.2% | 4.717 | [-0.01096, 0.24786] | [-1.24486, 0.38805] | False |
| tip_vel[0] | 1.0% | 10.467 | [-0.0401, 0.03876] | [-0.86948, 0.42986] | False |
| rot_err[1] | 0.8% | 2.368 | [-0.03207, 0.02163] | [-0.16192, 0.09474] | False |
| tip_vel[5] | 0.7% | 2.398 | [-0.02623, 0.01836] | [-0.0452, 0.12752] | False |

- joint state distance (relative to the training data's own 99th percentile; >1 = unusual): Mahalanobis p50 0.278, p95 0.795 (2.2% > 1); nearest-neighbour p50 0.601, p95 1.369 (22.4% > 1)
- (secondary) policy normaliser: 43.9% of samples have a normalised input outside [-1, 1]; top: {"tip_pos[2]": {"frac": 0.206, "max_abs": 1.262}, "q[3]": {"frac": 0.1812, "max_abs": 1.44}, "q[1]": {"frac": 0.1143, "max_abs": 1.283}, "tip_vel[2]": {"frac": 0.0805, "max_abs": 12.106}, "hole_belief[0]": {"frac": 0.0769, "max_abs": 1.068}, "hole_belief[1]": {"frac": 0.0592, "max_abs": 1.32}, "qd[2

## 3. Failure signature (tag = fraction of episodes)
| tag | all | failures | successes |
|---|---|---|---|
| ood:hole_belief | 1.00 | 1.0 | 1.0 |
| takt:long | 0.85 | 0.786 | 1.0 |
| end:contact | 0.85 | 0.857 | 0.833 |
| outcome:abort_force | 0.55 | – | – |
| force:peak_high | 0.35 | 0.429 | 0.167 |
| motion:stall | 0.35 | 0.5 | 0.0 |
| outcome:success | 0.30 | – | – |
| end:approach | 0.15 | 0.143 | 0.167 |
| force:none | 0.15 | 0.143 | 0.167 |
| goal:far_end | 0.15 | 0.214 | 0.0 |
| motion:runaway | 0.15 | 0.214 | 0.0 |
| outcome:abort_workspace | 0.15 | – | – |
| ood:qd | 0.10 | 0.143 | 0.0 |
| ood:tip_vel | 0.10 | 0.143 | 0.0 |

Tag meanings: see wsp_kit/diagnose/signature.py. Thresholds are relative to the training data.

## 4. Policy checks (offline, on recorded states)
- replay fidelity: the policy re-planned on 1500 logged states reproduces the logged actions with mean |error| [0, 0, 0, 0, 0, 0] (action spans [0.05433, 0.5529, 0.4779, 0.8393, 0.029, 0.05928]). Small = the logs and this model agree.
- input sensitivity (replace one OOD group by its training mean, max |change| of the planned actions):
  - mask hole_belief: mean [0.000453, 0.004996, 0.005255, 0.006406, 0.00171, 0.000811], p95 [0.001374, 0.01378, 0.01777, 0.02462, 0.00464, 0.002314]
  - mask tip_pos: mean [0.001151, 0.01352, 0.01056, 0.01874, 0.001519, 0.001622], p95 [0.003114, 0.03087, 0.02065, 0.04328, 0.004054, 0.00332]
  - mask q: mean [0.001294, 0.03549, 0.02474, 0.04528, 0.002051, 0.003086], p95 [0.002514, 0.09484, 0.05734, 0.1061, 0.004621, 0.006555]
  - mask tip_vel: mean [0.00012, 0.002569, 0.002974, 0.00477, 0.000195, 0.000128], p95 [0.000344, 0.006099, 0.007757, 0.009771, 0.000521, 0.000269]
  - mask qd: mean [0.00024, 0.003846, 0.004343, 0.008409, 0.000227, 0.000173], p95 [0.000492, 0.01022, 0.01201, 0.01969, 0.000603, 0.000431]
  - mask rot_err: mean [0.00034, 0.002526, 0.002157, 0.004037, 0.000617, 0.000609], p95 [0.002077, 0.008388, 0.005439, 0.01398, 0.002938, 0.003676]

## 5. Knowledge-base candidates
- **c10-ode-position-ood-approach-gate** (score 0.654 = OOD-group coverage 1.0 / behaviour 0.208; natural, ode, confidence medium): Target outside the training range - embedded go-to-target block that gates the base (works, but is a controller)
  - matched: ood:hole_belief (seen 1.00 / entry 1.00), motion:runaway (seen 0.15 / entry 0.93), ood:qd (seen 0.10 / entry 0.93), ood:tip_vel (seen 0.10 / entry 0.93), goal:far_end (seen 0.15 / entry 0.92), outcome:abort_workspace (seen 0.15 / entry 0.87), outcome:abort_force (seen 0.55 / entry 0.13), end:approach (seen 0.15 / entry 0.10), force:none (seen 0.15 / entry 0.10), end:contact (seen 0.85 / entry 0.08); fix types: residual_block, virtual_obs, capacity, closed_form
- **c10-ode-position-ood-virtual-target** (score 0.654 = OOD-group coverage 1.0 / behaviour 0.208; natural, ode, confidence high): Target outside the training range - feed the base a saturated virtual target (architecture extension)
  - matched: ood:hole_belief (seen 1.00 / entry 1.00), motion:runaway (seen 0.15 / entry 0.93), ood:qd (seen 0.10 / entry 0.93), ood:tip_vel (seen 0.10 / entry 0.93), goal:far_end (seen 0.15 / entry 0.92), outcome:abort_workspace (seen 0.15 / entry 0.87), outcome:abort_force (seen 0.55 / entry 0.13), end:approach (seen 0.15 / entry 0.10), force:none (seen 0.15 / entry 0.10), end:contact (seen 0.85 / entry 0.08); fix types: virtual_obs, residual_block, capacity, closed_form
- **c2-ode-position-ood-shape-fixed-failed** (score 0.654 = OOD-group coverage 1.0 / behaviour 0.208; natural, ode, confidence high): FAILED REPAIR: target positions outside the training range, weights-only edit with fixed shapes
  - matched: ood:hole_belief (seen 1.00 / entry 1.00), motion:runaway (seen 0.15 / entry 0.93), ood:qd (seen 0.10 / entry 0.93), ood:tip_vel (seen 0.10 / entry 0.93), goal:far_end (seen 0.15 / entry 0.92), outcome:abort_workspace (seen 0.15 / entry 0.87), outcome:abort_force (seen 0.55 / entry 0.13), end:approach (seen 0.15 / entry 0.10), force:none (seen 0.15 / entry 0.10), end:contact (seen 0.85 / entry 0.08); fix types: virtual_obs, ridge_refit, closed_form
- **b-ode-localization-offset** (score 0.309 = OOD-group coverage 0.0 / behaviour 0.517; injected, ode, confidence high): Hole-localisation offset on an ODE policy - re-centre the belief and q_ref inputs
  - matched: takt:long (seen 0.85 / entry 0.90), motion:stall (seen 0.35 / entry 0.30), end:contact (seen 0.85 / entry 0.95); fix types: normalizer, affine_input, ridge_refit
- **b-ode-friction-press-reduction** (score 0.295 = OOD-group coverage 0.0 / behaviour 0.491; injected, ode, confidence medium): Higher friction on an ODE policy - lower the press force in condition space
  - matched: takt:long (seen 0.85 / entry 0.60), motion:stall (seen 0.35 / entry 0.50), end:contact (seen 0.85 / entry 0.90); fix types: ridge_refit, closed_form
- tests from c10-ode-position-ood-approach-gate: [rollout_request] rollout request: base started near the target (inside range) succeeds -> the insertion skill is intact, only the approach fails
- tests from c10-ode-position-ood-virtual-target: [real_log] offline replay with the target input replaced by an in-range 'carrot' point: planned actions become training-like
- tests from c2-ode-position-ood-shape-fixed-failed: [real_log] success vs distance of the target from the training range, from labelled logs

## Caveats
- Signatures and OOD are relative to the training dataset given; if it is not the data the policy was trained on, so is the report.
- KB scores rank by symptom similarity; they are hypotheses to test, not diagnoses.
- Offline replay uses states the deployed policy visited; it cannot show what a changed policy would encounter.