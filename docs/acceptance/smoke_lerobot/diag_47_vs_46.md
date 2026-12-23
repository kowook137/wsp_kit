# Smoke test: LeRobot dataset 47 vs training dataset 46 (no policy)

Episodes: 34 (labelled 34); training dataset: 29 episodes.

## 1. Outcomes
- success rate (labelled): 0.0
- outcomes: {"failure": 34}
- takt mean 8.35 s; successful episodes None s (training data p95 duration 1.45 s)

## 2. Inputs vs the training data (primary OOD check)
| input group | samples outside training range | max excess (training spans) |
|---|---|---|
| qpos | 31.2% | 2.918 |
| qvel | 22.4% | 7.019 |
| qeffort | 14.8% | 1.057 |
| q_dpos | 39.7% | 3.617 |
| eepos | 59.4% | 2.864 |
| ee_dpos | 59.9% | 2.974 |
| ee_wrench | 17.8% | 1.252 |

Top channels:

| channel | outside | max excess | training range | log range | constant in training |
|---|---|---|---|---|---|
| ee_dpos[2] | 37.7% | 2.974 | [0.74803, 0.75909] | [0.74535, 0.79252] | False |
| eepos[2] | 36.9% | 2.864 | [0.74828, 0.75963] | [0.74673, 0.79271] | False |
| qpos[3] | 25.9% | 2.918 | [-2.69244, -2.64402] | [-2.69844, -2.50029] | False |
| q_dpos[3] | 25.3% | 3.112 | [-2.69285, -2.64399] | [-2.70359, -2.48949] | False |
| ee_dpos[5] | 23.5% | 0.273 | [-2.04515, -1.87637] | [-2.01477, -1.82191] | False |
| eepos[5] | 23.3% | 0.27 | [-2.04709, -1.8763] | [-2.01481, -1.82161] | False |
| ee_dpos[4] | 19.4% | 0.224 | [-0.23778, 0.06523] | [-0.17629, 0.14816] | False |
| eepos[4] | 19.3% | 0.224 | [-0.23805, 0.06528] | [-0.1761, 0.14826] | False |
| q_dpos[6] | 14.6% | 3.617 | [0.29324, 0.29334] | [0.29306, 0.29368] | False |
| eepos[0] | 14.4% | 0.458 | [-0.73694, -0.65022] | [-0.78101, -0.62953] | False |
| ee_wrench[3] | 14.1% | 1.15 | [-2.38263, 3.64205] | [-2.81359, 10.86886] | False |
| ee_dpos[0] | 13.6% | 0.46 | [-0.73686, -0.65025] | [-0.78104, -0.62951] | False |

- joint state distance (relative to the training data's own 99th percentile; >1 = unusual): Mahalanobis p50 1.51, p95 7.767 (66.8% > 1); nearest-neighbour p50 2.279, p95 10.782 (97.5% > 1)

## 3. Failure signature (tag = fraction of episodes)
| tag | all | failures | successes |
|---|---|---|---|
| outcome:failure | 1.00 | – | – |
| ood:ee_dpos | 0.88 | 0.882 | 0.0 |
| ood:eepos | 0.88 | 0.882 | 0.0 |
| takt:long | 0.85 | 0.853 | 0.0 |
| motion:runaway | 0.82 | 0.824 | 0.0 |
| end:contact | 0.73 | 0.735 | 0.0 |
| ood:qvel | 0.65 | 0.647 | 0.0 |
| ood:q_dpos | 0.59 | 0.588 | 0.0 |
| ood:qpos | 0.50 | 0.5 | 0.0 |
| motion:stall | 0.38 | 0.382 | 0.0 |
| force:peak_high | 0.32 | 0.324 | 0.0 |
| end:approach | 0.21 | 0.206 | 0.0 |
| force:none | 0.21 | 0.206 | 0.0 |
| ood:ee_wrench | 0.21 | 0.206 | 0.0 |
| ood:qeffort | 0.12 | 0.118 | 0.0 |
| jam | 0.06 | 0.059 | 0.0 |
| end:contact_lost | 0.06 | 0.059 | 0.0 |

Tag meanings: see wsp_kit/diagnose/signature.py. Thresholds are relative to the training data.

## 5. Knowledge-base candidates
- **p3-mlp-localization-offset** (score 0.137 = OOD-group coverage 0.0 / behaviour 0.274; injected, mlp, confidence high): Constant hole-localisation (belief) offset of about 1 mm
  - matched: takt:long (seen 0.85 / entry 0.80), motion:stall (seen 0.38 / entry 0.30), end:contact (seen 0.73 / entry 0.90); fix types: affine_input, normalizer
- **b-ode-localization-offset** (score 0.135 = OOD-group coverage 0.0 / behaviour 0.271; injected, ode, confidence high): Hole-localisation offset on an ODE policy - re-centre the belief and q_ref inputs
  - matched: takt:long (seen 0.85 / entry 0.90), motion:stall (seen 0.38 / entry 0.30), end:contact (seen 0.73 / entry 0.95); fix types: normalizer, affine_input, ridge_refit
- **p3-mlp-friction-gated-residual** (score 0.135 = OOD-group coverage 0.0 / behaviour 0.27; injected, mlp, confidence high): Higher surface friction (part/material change) - search stalls on the surface
  - matched: takt:long (seen 0.85 / entry 0.70), motion:stall (seen 0.38 / entry 0.60), jam (seen 0.06 / entry 0.30), end:contact (seen 0.73 / entry 0.90); fix types: unit_repurpose, ridge_refit, residual_block, closed_form
- **b-ode-friction-press-reduction** (score 0.134 = OOD-group coverage 0.0 / behaviour 0.269; injected, ode, confidence medium): Higher friction on an ODE policy - lower the press force in condition space
  - matched: takt:long (seen 0.85 / entry 0.60), motion:stall (seen 0.38 / entry 0.50), jam (seen 0.06 / entry 0.30), end:contact (seen 0.73 / entry 0.90); fix types: ridge_refit, closed_form
- **c10-ode-position-ood-approach-gate** (score 0.1 = OOD-group coverage 0.0 / behaviour 0.2; natural, ode, confidence medium): Target outside the training range - embedded go-to-target block that gates the base (works, but is a controller)
  - matched: motion:runaway (seen 0.82 / entry 0.93), end:contact_lost (seen 0.06 / entry 0.82), end:approach (seen 0.21 / entry 0.10), force:none (seen 0.21 / entry 0.10), end:contact (seen 0.73 / entry 0.08); fix types: residual_block, virtual_obs, capacity, closed_form
- tests from p3-mlp-localization-offset: [real_log] friction vs offset: with an offset the high lateral force appears only at the rim side; with friction it appears in every direction; [rollout_request] rollout request with the belief shifted by the estimated offset
- tests from b-ode-localization-offset: [real_log] friction vs offset: direction dependence of the lateral force ratio
- tests from p3-mlp-friction-gated-residual: [real_log] ratio is direction independent (vs localisation offset: rim-side only)

## 6. Images (by reference)
- 47_0: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000000.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_1: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000001.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_2: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000002.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_3: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000003.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_4: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000004.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_5: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000005.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_6: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000006.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_7: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000007.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_8: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000008.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea
- 47_9: {"observation.images.sensor_20": {"path": "/opt/easytrainer/datasets/47/videos/chunk-000/observation.images.sensor_20/episode_000009.mp4", "fps": 20}, "observation.images.sensor_22": {"path": "/opt/ea

## Caveats
- Signatures and OOD are relative to the training dataset given; if it is not the data the policy was trained on, so is the report.
- KB scores rank by symptom similarity; they are hypotheses to test, not diagnoses.
- Offline replay uses states the deployed policy visited; it cannot show what a changed policy would encounter.