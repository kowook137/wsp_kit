# Failure diagnosis

Episodes: 60 (labelled 60); training dataset: 120 episodes.

## 1. Outcomes
- success rate (labelled): 0.0
- outcomes: {"abort_workspace": 52, "abort_force": 8}
- takt mean 2.361 s; successful episodes None s (training data p95 duration 4.3 s)

## 2. Inputs vs the training data (primary OOD check)
| input group | samples outside training range | max excess (training spans) |
|---|---|---|
| q | 81.0% | 203.996 |
| qd | 86.7% | 328.588 |
| tip_pos | 87.8% | 55.181 |
| rot_err | 84.0% | 153.294 |
| tip_vel | 86.6% | 571.293 |
| wrench | 2.0% | 2.198 |
| hole_belief | 100.0% | 4.47 |

Top channels:

| channel | outside | max excess | training range | log range | constant in training |
|---|---|---|---|---|---|
| hole_belief[1] | 94.7% | 4.47 | [-0.11013, -0.09016] | [-0.19783, 8e-05] | False |
| hole_belief[0] | 87.7% | 4.364 | [-0.46025, -0.4401] | [-0.54594, -0.35117] | False |
| tip_pos[0] | 83.7% | 55.181 | [-0.46394, -0.4385] | [-0.95696, 0.9664] | False |
| rot_err[1] | 81.1% | 56.145 | [-0.03207, 0.02163] | [-3.04214, 3.03968] | False |
| tip_vel[5] | 76.4% | 571.293 | [-0.02623, 0.01836] | [-23.52839, 25.49516] | False |
| tip_vel[0] | 75.1% | 70.634 | [-0.0401, 0.03876] | [-2.70128, 5.61304] | False |
| q[0] | 75.0% | 67.889 | [-0.02757, 0.0188] | [-3.09515, 3.16945] | False |
| qd[1] | 74.8% | 35.395 | [-0.00928, 0.28357] | [-5.53899, 10.66376] | False |
| q[5] | 74.6% | 64.698 | [-0.02286, 0.02337] | [-2.96658, 3.01677] | False |
| tip_pos[1] | 74.4% | 46.62 | [-0.11043, -0.08988] | [-0.99244, 0.86938] | False |
| qd[0] | 72.2% | 232.284 | [-0.03918, 0.03753] | [-10.97296, 17.86025] | False |
| rot_err[2] | 72.0% | 85.55 | [-0.01938, 0.01632] | [-3.07378, 3.0726] | False |

- joint state distance (relative to the training data's own 99th percentile; >1 = unusual): Mahalanobis p50 57.979, p95 171.4 (95.1% > 1); nearest-neighbour p50 381.449, p95 994.79 (100.0% > 1)
- (secondary) policy normaliser: 100.0% of samples have a normalised input outside [-1, 1]; top: {"hole_belief[1]": {"frac": 0.9472, "max_abs": 11.975}, "hole_belief[0]": {"frac": 0.8943, "max_abs": 10.532}, "tip_pos[0]": {"frac": 0.8582, "max_abs": 117.248}, "rot_err[1]": {"frac": 0.8568, "max_abs": 140.906}, "tip_vel[1]": {"frac": 0.8083, "max_abs": 342.631}, "tip_pos[1]": {"frac": 0.7914, "m

## 3. Failure signature (tag = fraction of episodes)
| tag | all | failures | successes |
|---|---|---|---|
| ood:hole_belief | 1.00 | 1.0 | 0.0 |
| ood:tip_pos | 1.00 | 1.0 | 0.0 |
| ood:q | 0.97 | 0.967 | 0.0 |
| ood:rot_err | 0.97 | 0.967 | 0.0 |
| motion:runaway | 0.93 | 0.933 | 0.0 |
| ood:qd | 0.93 | 0.933 | 0.0 |
| ood:tip_vel | 0.93 | 0.933 | 0.0 |
| goal:far_end | 0.92 | 0.917 | 0.0 |
| outcome:abort_workspace | 0.87 | – | – |
| end:contact_lost | 0.82 | 0.817 | 0.0 |
| outcome:abort_force | 0.13 | – | – |
| end:approach | 0.10 | 0.1 | 0.0 |
| force:none | 0.10 | 0.1 | 0.0 |
| end:contact | 0.08 | 0.083 | 0.0 |
| motion:stall | 0.03 | 0.033 | 0.0 |
| force:peak_high | 0.03 | 0.033 | 0.0 |
| ood:wrench | 0.02 | 0.017 | 0.0 |

Tag meanings: see wsp_kit/diagnose/signature.py. Thresholds are relative to the training data.

## 4. Policy checks (offline, on recorded states)
- replay fidelity: the policy re-planned on 1427 logged states reproduces the logged actions with mean |error| [4.601e+22, 2.484e+23, 2.019e+23, 7.587e+23, 1.108e+23, 4.1e+22] (action spans [1.415e+32, 3.123e+33, 5.156e+33, 6.979e+33, 3.886e+32, 7.724e+31]). Small = the logs and this model agree.
- input sensitivity (replace one OOD group by its training mean, max |change| of the planned actions):
  - mask hole_belief: mean [2.178e+28, 5.808e+28, 1.792e+29, 3.875e+28, 4.497e+27, 1.703e+28], p95 [55.08, 1205, 980.7, 1085, 73.54, 28.32]
  - mask tip_pos: mean [4.321e+27, 1.246e+29, 3.188e+28, 1.264e+29, 1.186e+27, 9.354e+27], p95 [7.518, 126.6, 178.6, 227.9, 14.74, 4.213]
  - mask qd: mean [nan, nan, nan, nan, nan, nan], p95 [nan, nan, nan, nan, nan, nan]
  - mask tip_vel: mean [nan, nan, nan, nan, nan, nan], p95 [nan, nan, nan, nan, nan, nan]
  - mask rot_err: mean [4.075e+28, 1.012e+30, 5.933e+29, 1.406e+30, 7.382e+27, 1.877e+28], p95 [13.81, 781.3, 939.7, 1191, 28.95, 34.23]
  - mask q: mean [3.058e+28, 1.051e+30, 6.004e+29, 1.44e+30, 8.8e+27, 1.502e+28], p95 [4.493, 194.7, 229.4, 409.7, 29.97, 4.77]

## 5. Knowledge-base candidates
- **c10-ode-position-ood-approach-gate** (score 0.562, natural, ode, confidence medium): Target outside the training range - embedded go-to-target block that gates the base (works, but is a controller)
  - matched: ood:hole_belief (seen 1.00 / entry 0.95), ood:tip_pos (seen 1.00 / entry 0.80), ood:q (seen 0.97 / entry 0.70), outcome:abort_workspace (seen 0.87 / entry 0.75), outcome:abort_force (seen 0.13 / entry 0.20), motion:runaway (seen 0.93 / entry 0.50), goal:far_end (seen 0.92 / entry 0.90); fix types: residual_block, virtual_obs, capacity, closed_form
- **c10-ode-position-ood-virtual-target** (score 0.562, natural, ode, confidence high): Target outside the training range - feed the base a saturated virtual target (architecture extension)
  - matched: ood:hole_belief (seen 1.00 / entry 0.95), ood:tip_pos (seen 1.00 / entry 0.80), ood:q (seen 0.97 / entry 0.70), outcome:abort_workspace (seen 0.87 / entry 0.75), outcome:abort_force (seen 0.13 / entry 0.20), motion:runaway (seen 0.93 / entry 0.50), goal:far_end (seen 0.92 / entry 0.90); fix types: virtual_obs, residual_block, capacity, closed_form
- **c2-ode-position-ood-shape-fixed-failed** (score 0.562, natural, ode, confidence high): FAILED REPAIR: target positions outside the training range, weights-only edit with fixed shapes
  - matched: ood:hole_belief (seen 1.00 / entry 0.95), ood:tip_pos (seen 1.00 / entry 0.80), ood:q (seen 0.97 / entry 0.70), outcome:abort_workspace (seen 0.87 / entry 0.75), outcome:abort_force (seen 0.13 / entry 0.20), motion:runaway (seen 0.93 / entry 0.50), goal:far_end (seen 0.92 / entry 0.90); fix types: virtual_obs, ridge_refit, closed_form
- **b-ode-friction-press-reduction** (score 0.064, injected, ode, confidence medium): Higher friction on an ODE policy - lower the press force in condition space
  - matched: motion:stall (seen 0.03 / entry 0.50), end:contact (seen 0.08 / entry 0.90); fix types: ridge_refit, closed_form
- **b-ode-localization-offset** (score 0.062, injected, ode, confidence high): Hole-localisation offset on an ODE policy - re-centre the belief and q_ref inputs
  - matched: motion:stall (seen 0.03 / entry 0.30), end:contact (seen 0.08 / entry 0.95); fix types: normalizer, affine_input, ridge_refit
- tests from c10-ode-position-ood-approach-gate: [rollout_request] rollout request: base started near the target (inside range) succeeds -> the insertion skill is intact, only the approach fails
- tests from c10-ode-position-ood-virtual-target: [real_log] offline replay with the target input replaced by an in-range 'carrot' point: planned actions become training-like
- tests from c2-ode-position-ood-shape-fixed-failed: [real_log] success vs distance of the target from the training range, from labelled logs

## Caveats
- Signatures and OOD are relative to the training dataset given; if it is not the data the policy was trained on, so is the report.
- KB scores rank by symptom similarity; they are hypotheses to test, not diagnoses.
- Offline replay uses states the deployed policy visited; it cannot show what a changed policy would encounter.