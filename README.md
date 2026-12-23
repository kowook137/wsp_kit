# wsp_kit: weight-space repair of deployed imitation policies

wsp_kit helps you use a robot policy that fails after its cell changed:

1. **Find out why it fails from the data you already have:**
   - rollout logs (labels optional);
   - the original training dataset;
   - the policy's weights and internals.
2. **Repair it by editing weights,** with very few new robot episodes. This replaces most of the manual work of
   collecting more demonstrations and retraining.

Every repair leaves an entry in a growing **knowledge base**: "for this symptom, this diagnosis, this weight edit,
with these side effects".

The kit is built for real robots. It never drives a robot itself:
- New data arrives as standard **episode logs**, uploaded by an operator in answer to **rollout requests**.
- A simulator (`testbed/`) is used only to test the kit.

```
logs + training data + policy ──> wsp diagnose ──> failure report + KB candidates
                                        │
            (engineer or LLM agent)     ▼
     hypotheses ──> offline screening (replay on recorded states) ──> patch (versioned)
                                        │
                     safety gate (offline) ──> human approval ──> rollout request ──> operator runs, uploads logs
                                        │
                              submit ──> KB draft ──> human review ──> kb/entries
```

## Install
```bash
cd wsp_kit
python -m venv --system-site-packages .venv          # on top of an env with torch, numpy, pyyaml (mujoco only for the testbed)
.venv/bin/pip install pytest h5py pyarrow
./wsp --help                                         # CLI wrapper (python -m wsp_kit.cli)
.venv/bin/python -m pytest -q tests                  # unit tests
```
- The ODE and ACT adapters use the vendored `third_party/ODE-POLICY` (Apache-2.0).
- The LLM agent runner needs the `claude` CLI.

## Layout
| path | what |
|---|---|
| `wsp_kit/core/` | `episode.py` (log format), `adapter.py` (policy interface), `store.py` (versions, patches, rollback), `requests.py` (async rollout queue), `gate.py` (safety gate), `metrics.py` |
| `wsp_kit/formats/` | dataset/log readers: LeRobot, HDF5 (ACT/ALOHA), kit-native, rosbag2 (interface only) |
| `wsp_kit/diagnose/` | `signature.py` (failure tags), `ood.py` (vs the training data), `replay.py` (offline replay, input shift/mask), `report.py` |
| `wsp_kit/edits/` | the edit library (also shipped to agents as `wslib/wspedit`): affine_input, ridge_refit, residual_block, virtual_obs, capacity, closed_form |
| `wsp_kit/kb/` | KB schema, search, draft/approve |
| `wsp_kit/runner/` | jobs and workspaces, the agent's `./tool`, sandbox, permission settings, async driver, leak test |
| `wsp_kit/plugins/` | policy adapters: `ode` (complete, with declarative extensions), `img_ode` / `img_act`, `assemble_nist` (AssembleNIST PPO actor, deterministic mean, extensions, frame 30 / wsp-obsx 39), `act` and `mlp` (load / inspect / plan / patch) |
| `kb/entries`, `kb/pending`, `kb/templates` | the knowledge base |
| `RECIPE.md` | the procedure (also the body of every agent TASK) |
| `testbed/pih_sim/` | MuJoCo peg-in-hole cell: operator emulator, holdout judge, dataset export (kit testing only) |
| `scripts/` | acceptance scripts |

## Using it without an agent
```bash
# 1. import the deployed policy (any adapter kind) with the observation layout of your logs
./wsp import --ckpt policy.pt --kind ode --layout layout.json --store runs/mycell/store
# 2. failure report from logs + training dataset (+ policy for replay checks); labels optional
./wsp diagnose --logs /data/line_logs_monday --dataset /data/train_lerobot --store runs/mycell/store \
               --roles '{"ee_wrench": "force", "qvel": "joint_velocity"}' --out report.md
# 3. write a patch (apply(sd) -> sd), screen it offline, gate it, deploy with rollback available
./wsp patch  --store runs/mycell/store --patch fix.py --from base --name v1
./wsp replay --store runs/mycell/store --cand v1 --logs /data/line_logs_monday
./wsp gate   --store runs/mycell/store --cand v1 --logs /data/line_logs_monday --dataset /data/train_lerobot --out gate.json
./wsp deploy --store runs/mycell/store --model v1 --by alice --gate gate.json     # ./wsp rollback --store ... to undo
```
The report covers:
- outcomes and takt;
- inputs out of the training range (per channel, plus joint distance; the normaliser is a secondary check);
- failure tags (failures vs successes);
- replay fidelity;
- input sensitivity of the OOD groups;
- the top KB entries, with the matched tags and their discriminating tests.

## Using it with an LLM repair agent
```bash
./wsp job create --store runs/mycell/store --dataset /data/train --logs /data/line_logs --task my_task.md \
                 --episodes 50 --batches 3 --usd 15 --kb_mode full
./wsp job leaktest <job>                 # adversarial agent + sandbox probe must not see planted canaries
./wsp job run <job>                      # async driver: sleeps while a rollout request is open, resumes on logs
./wsp job approve <job> <request> --by alice     # human approval of each rollout request (gate report attached)
#   ... operator runs the approved model N times and uploads logs:
#       RequestQueue(job).complete(rid, logs_dir, episodes, interventions, notes)
./wsp job collect <job>                  # submitted model, REPORT, KB draft -> kb/pending (with logged KB usage)
./wsp kb approve <draft id> --by alice   # human review; the entry joins kb/entries
```
- **Workspace contents.** The agent sees only its workspace:
  - TASK.md: RECIPE + your task description + the network description;
  - the initial logs and the training dataset (as copies);
  - the models, a pure-torch forward pass and the edit library.
- **Tools.** All tools are offline except `request`. Read access outside the workspace is denied, both in Claude
  Code's permissions and in a Python audit-hook sandbox.
- **Modes.** `--kb_mode blind --kb_exclude <ids>` withholds entries, for research evaluation. `full` is real use.

## Adding a new policy family (adapter)
Subclass `wsp_kit.core.adapter.PolicyAdapter`, decorate it with `@register("<kind>")`, and put it in
`wsp_kit/plugins/<kind>/adapter.py`. You need:
- `import_checkpoint(path, layout)` -> `(sd, meta)`; meta holds `kind`, `obs_dim`, `n_obs_steps`, `chunk`, `layout` and `cfg`.
- `plan(sd, meta, obs_window[B,To,D], carry, images)` -> `chunk[B,Ta,A]` in raw units. This is the deployed
  computation, including normalisation. `images` carries camera inputs for image policies.
- `inspect`, plus optionally `normalizer`, `activations` and `runtime` (temporal ensembling, etc.).
- For agents: `agent_files` (a pure-torch forward the agent can run) and `agent_net_doc`.
- For structural edits: `supports_ext` with `is_ext_key` and `validate_ext`. The ODE adapter's `ext.py` is the
  reference: a declarative spec, whitelisted ops, a parameter cap, and identity at init.

Add a test that `plan` matches the original training code's inference (see `tests/test_adapter.py`).

## Adding a new task / cell
The kit needs only two things:
1. **A log layout.** Channel groups, plus `roles` that tell the generic diagnosis what a group means: `force`,
   `joint_velocity`, `ee_velocity`, `ee_position`, `target_position`, `joint_position`.
2. **A task description** for agents (`--task my_task.md`): robot, task, observation table and operator labels.
   Do not include hints about the failure.

Real logs come in through a format reader (`wsp_kit/formats/`). To support a new logger, write
`load(path) -> (episodes, layout)`.

## Adding a knowledge-base entry
1. Copy an entry from `kb/entries/` (schema: `wsp_kit/kb/schema.py`, or `./wsp kb validate`) to `kb/pending/<id>.yaml`.
2. Fill in:
   - `symptoms.tags`: preferably measured, i.e. the `tag_prevalence` of a `wsp diagnose` report on the failing logs;
   - evidence, each item marked `real_log`, `sim_only` or `rollout_request`;
   - discriminating tests and cause;
   - the fix procedure, with an optional template in `kb/templates/`;
   - results with cost (episodes, batches, $, human time);
   - side effects, failed attempts and sources;
   - `origin` (`injected` vs `natural`) and confidence.
3. `./wsp kb validate`, then a reviewer runs `./wsp kb approve <id> --by <name>`.

Agents write `KB_DRAFT.yaml`. `wsp job collect` moves it to `kb/pending/` with the KB usage the tool logged
(which entries were shown and opened), so the reviewer can see whether the KB helped.

## Recipe summary (full text: RECIPE.md)
1. Diagnose from existing logs + training data + KB.
2. Write 1–3 hypotheses, each with a discriminating test.
3. Screen candidate edits offline.
4. Pass the gate, then confirm with 1–2 small rollout batches (≤ ~50 episodes in total).
5. Submit.
6. Write a KB draft.
7. Stop early when the fix is plausible and causes no harm on training-like states, or when weight editing cannot
   fix the cause.

Final judgement belongs to humans and operating metrics: success, takt and retention.

## Testbed and acceptance
- **`scripts/accept_reproduce_c10b.py`** reproduces the earlier C10 agent-B repair through the kit:
  - same base and same patch give identical tensors;
  - all 1200 holdout episodes (r1/r5/r10 × base/v13) give identical outcomes.
- **`testbed/assemble_nist`**: AssembleNIST cell on the lab server: `make_job.py` (job from N dev failures + training-bank
  reference rollouts), `operator.py` (serve requests on the next unused dev episodes; holdout `judge`), `kitlog.py`
  (trajectory -> kit log converter, also run on the cell). Cell-side code: `nist_tb1/code/nist_kitlog.py`, `wsp_nist/hook.py`.
- **`testbed/pih_sim`** emulates a real cell:
  - `operator.py` claims approved requests and returns logs;
  - `judge.py` is the held-out judgement;
  - `make_dataset.py` publishes the training demos as HDF5;
  - `record.py` records line logs.
- **Hidden from the kit:** scenario names (hole offset, clearance) exist only on the testbed side.
