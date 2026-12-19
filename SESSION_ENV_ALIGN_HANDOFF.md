# Session handoff: how to fix MetaDrive environment alignment

This document exports one Cursor session's discussion about why the same seed did not reproduce the same MetaDrive episode, and what was concluded about fixing it. It is written for another model to continue the work.

- Session date: 2026-12-19
- Project: `/home/deepmiemie/Projects/workspace/DiffMPC-CBF-Demo`
- Experiment under discussion: `examples/metadrive-parallel/experiments/ct-br-spe`
- User constraint during most of the session: review and recommend; do not edit files unless asked. Later the user applied some recommended edits themselves.
- This export covers the reproducibility / environment-alignment thread. Earlier turns about migration, loss reduction, the first-order CBF solver, and trainer logging are omitted except where they affect replay.

## 1. What the next model needs to know first

The training episode is not determined by `(weights, seed)` alone when the same MetaDrive process reuses one Bullet physics world across `reset()` calls.

- `reset(seed=203)` regenerates the scenario. Reset-time poses can match.
- `engine.reset()` clears bodies. It does not recreate `BulletWorld`.
- `PhysicsWorld` is created once per environment and reused for every later episode.
- A fresh process, or closing and recreating the environment before each episode, produced bit-identical open-loop trajectories in the measurements below.
- Checkpoint files from these runs stored weights, optimizer state, metrics, and loss. They did not store the physics-world history.

Two attempted fixes were discussed:

1. Save and restore the episode start state / MetaDrive record. This can replay a past episode only if that record was saved at training time. Old checkpoints cannot be repaired after the fact.
2. Cancel the reset-history difference itself.
   - Freeze untriggered traffic until trigger. This removed the early waiting-vehicle drift, and was the option the user first applied.
   - Recreate the environment on every episode reset. This was later recommended as the complete fix, because freeze did not stop drift after vehicles became dynamic.

Switching `traffic_mode` away from `trigger` does not fix alignment.

## 2. Experiment setup used in the measurements

From `examples/metadrive-parallel/env/config.py` and `examples/metadrive-parallel/experiments/ct-br-spe/main.py`:

- Single environment: `ParallelEnv(num=1)`
- Map `'O'`, `traffic_mode='trigger'`, `traffic_density=0.1`, `random_traffic=False`
- `horizon=1000`, training inner cap `N=500`
- Scene seed `203`, config `get_config(1, 203, False)`
- One episode per epoch, reset seed 203 every epoch
- Training loss: mean over SQP-converged steps, weights `[1.0, 0.5, 0.5]`, vehicle hinge `relu(0.5 - b)`, road hinge `relu(-b)`
- Checkpoints are saved before `optimizer.step()`, so the stored weights are the weights that produced that episode
- MetaDrive lives in a spawn worker. `examples/metadrive-parallel/env/parallel.py` sends reset as an integer seed
- Python with torch is `.venv/bin/python`. System `python3` did not have torch
- GPU MetaDrive runs needed unsandboxed execution

MetaDrive maps the reset seed by `((seed - start_seed) % num_scenarios) + start_seed`. Seed 203 is valid for both `get_config(1, 203)` and the older `get_config(10, 201)`. Replaying both configs with seed 203 produced the same initial state and the same crash, so the scenario window was not the cause of the original mismatch.

## 3. Discussion timeline

### 3.1 Loaded `safe_arrive.pt` did not match the training record

User asked why `perf-safety.py` loading `./log/ct-br-spe/ckpt/safe_arrive.pt` disagreed with the episode stored in that checkpoint.

Measured facts from the 2026-12-17 run:

- `safe_arrive.pt`: epoch 100, saved before the optimizer step
- Recorded: loss `6.401784548029137`, length 233, `safe_arrive=1`, crash 0, out 0, completion `0.9762400912255359`, `sqp_sr=1`
- Train log: `[18:09:25] Train 100, policy: 6.401785`
- 2026-12-19 replay of the same weights: 129 steps, crash at the roundabout exit, completion about `0.52341`, train-formula loss about `10.373`
- `epoch_99.pt` also failed to bit-match: recorded completion `0.52305` / loss `10.37910`; replay completion `0.52239` / loss `10.37149`
- Two same-day replays of epoch 99 matched each other

At that time `perf-safety.py` also used a different loss from training. That explained a printed-loss mismatch, not the trajectory mismatch. A later read found perf using the training hinges and weights, but still averaging all steps rather than only converged steps.

### 3.2 Why the successful episode could not be reproduced

Epoch 0 of a fresh process reproduced the 2026-12-17 training log exactly: loss `7.817264220483491`, length 185, crash. The same initial weights, same environment, second reset arrived in 231 steps.

`safe_arrive.pt` in a fresh process crashed at step 129. A second episode in the same environment ran 198 steps without arrival or crash.

Open-loop fixed throttle, zero steer:

- Ego start stayed `[5, 7, 0, 0]`
- Ego matched for the first 20 steps
- At step 21, when trigger traffic appeared, traffic poses already differed across resets in the same process:
  - episode 1: `[74.52225, 34.19183, ...]`
  - episode 2: `[74.52306, 34.19214, ...]`
  - episode 3: `[74.52286, 34.19214, ...]`

Conclusion given to the user: epoch 100 success was produced by that checkpoint's weights plus the traffic state after 101 resets in the training process. `perf-safety.py` starts a new environment and only performs the first reset, so it sees a different traffic state. The checkpoint did not save vehicles, the physics world, or trigger state.

### 3.3 First proposed save/restore design

The user then asked how saving should change so a finished training run can be reproduced, and asked for the key code.

Recommendation at that point:

- Keep saving weights before `optimizer.step()`
- Also save the episode-start environment state
- On load: reset, restore frame 0 / object and manager state, then re-solve
- Use MetaDrive `record_episode`, `dump_episode()`, and restore with `only_reset_when_replay=True`, plus explicit `set_state()` because `only_reset_when_replay` respawns from `spawn_info` and restores manager state but does not call object `set_state()`
- `ReplayManager.reset()` mutates the episode dict by reversing and popping frames, so restore must `deepcopy`
- Manager `set_state()` asserts `episode_step == 0`
- Environment work must go through `worker.py` and `parallel.py`
- Verify step-21 traffic, then length / arrive / completion, then the training loss formula
- Existing `safe_arrive.pt` cannot be repaired; a new run is required

This save/restore design was given as key code. It was not the path the user later chose. The later measurements showed that if every episode starts from a fresh physics world, seed plus weights can be enough, and the record is then a checksum rather than the only way to reproduce.

### 3.4 Why the same seed still diverged, and whether the difference can be cancelled

User asked why behavior still changed when the seed was the same, and whether that difference could be cancelled explicitly.

Same-process open-loop measurement, before any freeze:

- Reset poses, headings, and speeds matched. Only internal vehicle names changed.
- Step 1 still matched.
- From step 2, traffic diverged: about `4e-6` at step 2, about `0.002` at step 21.
- Two fresh processes, each running only the first episode, matched at step 21 with difference `0`.
- Closing and recreating the environment every episode also matched at step 21.

Cause given:

- Config is `traffic_mode='trigger'`. Vehicles are spawned at reset and wait until the ego vehicle reaches the trigger road.
- `base_vehicle.reset()` calls `set_static(False)` and zeros velocity.
- Waiting vehicles remained dynamic rigid bodies and micro-settled under `doPhysics()`. At step 21 an untriggered vehicle already had speed about `0.003`.
- The first episode sees a new `BulletWorld`. A later reset puts vehicles back at the same poses, but the reused world no longer integrates those waiting vehicles identically.
- Closed-loop MPC reads those traffic poses every step, so a small exit-of-roundabout difference can flip crash versus arrival.

Two cancellation methods were verified to step 21:

1. Recreate the MetaDrive environment before every episode.
2. Hold waiting vehicles static until trigger: after reset and on every step, `set_static(True)` and zero linear/angular velocity for vehicles not yet in `traffic_manager.traffic_vehicles`; restore dynamic on trigger.

The user chose method 2. The reply also said the already saved success checkpoint would not be recovered by changing reset behavior alone.

### 3.5 Key freeze code that was given

The user asked for the key code of method 2. The given design was:

In `thirdparty/metadrive/metadrive/manager/traffic_manager.py`:

- import `Vec3`
- add `_hold_vehicle(vehicle, static)` and `hold_waiting_vehicles()`
- call `hold_waiting_vehicles()` at the end of `_create_trigger_vehicles`
- in `before_step`, unfreeze newly triggered vehicles, then hold the remaining waiting vehicles, then run IDM

In `examples/metadrive-parallel/env/worker.py`:

- after `env.reset(seed=data)`, call `hold_waiting_vehicles()` again, because `vehicle.reset()` sets vehicles dynamic

The user applied this. Later file reads confirmed:

- `_create_trigger_vehicles` ended with `hold_waiting_vehicles()`
- `before_step` unfroze triggered vehicles, then held waiting vehicles
- worker reset called `hold_waiting_vehicles()` after `env.reset`

### 3.6 Replay of the new frozen-traffic checkpoints did not fully match training

The user trained new weights into `log/ct-br-spe/ckpt` and asked whether replaying them matched the training records.

That run started at 17:28:55. Freeze in `traffic_manager.py` was already present. `worker.py` was modified at 17:34, during the run. The replay used the then-current frozen environment, seed 203, training config, and the trainer loss formula. Each checkpoint was rolled out twice: first episode of a new environment, then a second episode in that same environment.

| Checkpoint | Training record | Fresh first episode | Second episode in the same env |
|---|---|---|---|
| `epoch_1.pt` | 129 crash, loss 11.184822 | 129 crash, loss 11.184815 | 129 crash, loss 11.184834 |
| `epoch_3.pt` | 188 crash, loss 7.813132 | 188 crash, loss 7.817805 | 188 crash, loss 7.813195 |
| `epoch_5.pt` | 187 crash, loss 7.898645 | 188 crash, loss 7.850649 | 187 crash, loss 7.938909 |
| `epoch_7.pt` | 188 crash, loss 7.831345 | 188 crash, loss 7.832489 | 188 crash, loss 7.832554 |
| `epoch_9.pt` | 95 out-of-road, loss 14.959909 | 95 out-of-road, loss 14.959914 | 95 out-of-road, loss 14.959913 |
| `epoch_11.pt` | 187 crash, loss 7.694385 | 235 safe arrive, loss 6.881449 | 187 crash, loss 7.694237 |
| `best_training.pt` | epoch 13, 235 arrive, loss 6.915715 | 235 arrive, loss 6.915943 | 235 arrive, loss 6.915802 |

Conclusion given:

- No checkpoint replay bit-matched the stored metrics.
- Most outcomes and lengths matched, with small numeric drift.
- `epoch_11.pt` was a hard mismatch: training recorded a crash, a fresh first replay arrived.
- The same weights still produced different first-episode and second-episode trajectories after freeze.
- Training epoch 11 was the 12th episode of a reused environment, so it was closer to the second replay than to a fresh first episode.

Side observation from that run: `train.txt` stopped at epoch 12, while `best_training.pt` stored an epoch-13 safe arrival. The trainer then tried to save `ckpt/safe-arrive/sfa0.pt`, and `__init__` had not created `safe-arrive/`. Save happens before the epoch log line. The checkpoint directory had no `safe-arrive`, `epoch_13.pt`, or `latest.pt`. The user later changed safe-arrive saves to `safe_arrive_{n}.pt` in the checkpoint directory.

### 3.7 Recommended fix after freeze proved incomplete

The user asked how to solve the remaining misalignment, considering all earlier analysis.

New open-loop measurement with the freeze code still in place, seed 203, fixed throttle:

- Same environment, three resets: waiting vehicles were static after reset, speed 0.
- Ego and traffic stayed identical through step 32.
- First traffic difference appeared at step 33 or 34, about `1e-9`, then grew. By the end of the 93-step open-loop episode, traffic max diff was about `7.6e-6`. Ego stayed matched in that open-loop run.
- Recreating the environment for each of three episodes: ego and traffic difference stayed `0` through the whole episode.

Recommendation given:

- Recreate the MetaDrive environment on every worker `reset`.
- `close()` first, because one process may have only one MetaDrive environment.
- Recreate `EnvTransitor` too, because it holds the old env.
- Shared-memory buffers can stay.
- Freeze may remain as extra protection for waiting vehicles, but recreation is what makes every episode a fresh first episode.
- After the change, verify open-loop repeated resets, closed-loop repeated resets with the same weights, then replay against checkpoint metrics.
- Weights trained on a reused world still belong to the N-th reset of that process. Recreation does not recover those old trajectories. A new training run is required for later alignment.

Key worker snippet given:

```python
if cmd == 'reset':
    if env is not None:
        env.close()
    env = MetaDriveEnv(config)
    transitor = EnvTransitor(env, T, delta_t, vref, nobs)
    obs, info = env.reset(seed=data)
    buffers['_obses'][rank] = obs
    buffers['_rewards'][rank] = 0.0
    buffers['_terminateds'][rank] = False
    buffers['_truncateds'][rank] = False
    transitor.init_object()
    result = info
```

### 3.8 Switching traffic mode does not fix alignment

The user asked whether leaving `trigger` mode would help, and pointed to the MetaDrive docs.

Doc page used: [https://metadrive-simulator.readthedocs.io/en/latest/rl_environments.html](https://metadrive-simulator.readthedocs.io/en/latest/rl_environments.html)

- `trigger`: default; maximize interaction; vehicles stay static until the ego vehicle enters the road leading into the block
- `respawn`: vehicles are placed at init and start moving immediately; a new vehicle is spawned when one leaves the lane
- `hybrid`: trigger plus respawn
- `basic`: neither trigger nor respawn

Stock code does not match the doc's "keep static" description: `vehicle.reset()` sets `set_static(False)`. The freeze patch was restoring that documented waiting behavior.

Measurement with seed 203 and fixed throttle, freeze still present for trigger/hybrid:

| Mode | Same-env second reset, first difference | Open-loop end, max traffic diff |
|---|---|---|
| `trigger` with freeze | step 33 | `7.6e-6` |
| `hybrid` with freeze | step 33 | same as trigger |
| `basic` | step 3 | `2.3e-5` |
| `respawn` | step 3 | `2.3e-5` |

For every mode, recreating the environment made the compared episodes match exactly, difference `0`.

`basic` and `respawn` start with 12 already-moving vehicles on this map and density. `trigger` starts with 5 waiting vehicles. Changing mode changes the CBF task. `respawn` and `hybrid` also spawn replacements later.

Conclusion given: keep `trigger` if the experiment is this scene. Alignment still requires recreating the environment each episode.

## 4. Current conclusion to carry forward

1. Same seed is not a full environment reset when `BulletWorld` is reused.
2. Freeze waiting vehicles removes the early trigger-mode settle, and matches the documented trigger behavior, but dynamic traffic after trigger still drifts on a reused world.
3. Recreating the environment each episode was the only method that matched full open-loop episodes exactly in these tests.
4. Changing traffic mode does not remove the reused-world drift.
5. Old checkpoints trained on a reused world cannot be made to reproduce those exact training episodes by changing reset alone.
6. After recreation is in place, a new training run is the run whose checkpoints can be replayed from seed plus weights.
7. Saving episode traffic snapshots remains useful as a replay checksum, even if recreation makes seed-plus-weights sufficient.

## 5. Suggested verification for the next model

Do not treat the discussion as a completed verification of whatever code is in the tree now.

Open-loop:

- Same worker or same process, reset seed 203 three times
- Fixed action, for example `[0.0, 0.4]`
- Ego and traffic states should match at every step through episode end

Closed-loop:

- Load one checkpoint
- First episode and a later episode in the same training process should match length, arrive/crash/out, completion, and training-formula loss

Replay:

- Compare against the checkpoint written before `optimizer.step()`
- Use converged-step mean, weights `[1.0, 0.5, 0.5]`, vehicle hinge `relu(0.5 - b)`, road hinge `relu(-b)`

## 6. Workspace snapshot at export time

This snapshot is after the discussion. The discussion itself did not re-verify these later edits.

- `examples/metadrive-parallel/env/worker.py` mtime 2026-12-19 20:25. Reset now closes the old env, constructs a new `MetaDriveEnv(config)`, rebuilds `EnvTransitor`, then `env.reset(seed=data)`. The earlier `hold_waiting_vehicles()` call is no longer in this reset branch.
- `thirdparty/metadrive/metadrive/manager/traffic_manager.py` mtime 2026-12-19 20:14. The freeze helpers are no longer present. `before_step` again adds triggered vehicles and runs IDM without unfreeze/hold.
- `examples/metadrive-parallel/env/config.py` still uses `traffic_mode='trigger'`, map `'O'`, seed window starting at the caller-provided start seed.
- `examples/metadrive-parallel/experiments/ct-br-mle/env/worker.py` also recreates the env on reset, but the reset line currently reads `env.reset(seed=seed)` while the received payload is `data`. That name mismatch was observed at export time and was not part of the original discussion.
- `log/ct-br-spe/train.txt` at export time contained a later short run starting `[19:39:56]`, with epoch 0 loss `11.220713` and epoch 1 loss `11.184822`. That log is not the frozen-traffic verification run from 17:28.

## 7. Files that mattered in the discussion

- `examples/metadrive-parallel/experiments/ct-br-spe/main.py`
- `examples/metadrive-parallel/experiments/ct-br-spe/trainer.py`
- `examples/metadrive-parallel/experiments/ct-br-spe/perf-safety.py`
- `examples/metadrive-parallel/env/config.py`
- `examples/metadrive-parallel/env/worker.py`
- `examples/metadrive-parallel/env/parallel.py`
- `examples/metadrive-parallel/env/transitor.py`
- `thirdparty/metadrive/metadrive/manager/traffic_manager.py`
- `thirdparty/metadrive/metadrive/component/vehicle/base_vehicle.py`
- `thirdparty/metadrive/metadrive/engine/base_engine.py`
- `thirdparty/metadrive/metadrive/engine/core/physics_world.py`
- `thirdparty/metadrive/metadrive/engine/core/engine_core.py`
- `log/ct-br-spe/ckpt/`
- `log/ct-br-spe/train.txt`

## 8. User questions in this thread

1. Why does loading `safe_arrive.pt` in `perf-safety.py` disagree with the training episode stored in that checkpoint?
2. Why can the successful result not be reproduced?
3. How should saving change so the result can be reproduced after training?
4. Give the key code for that save/restore design.
5. Why does the same seed still produce different behavior, and can that difference be cancelled explicitly?
6. Give the key code for the second cancellation method: hold untriggered traffic static until trigger.
7. Verify whether the newly trained weights in `log/ct-br-spe/ckpt` replay to the training records.
8. How should the remaining environment misalignment be solved, considering all earlier analysis?
9. Would switching away from trigger mode help?
10. Export this environment-alignment discussion to the repo root for handoff to GPT.
