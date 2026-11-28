# Reward-free curiosity ensemble experiment

This note records the additions made for the reward-free curiosity/self-play experiment. The
new functionality is opt-in: the original `train_dynamics.py`, ordinary `eval_mpc.py`, and
non-curiosity `scripts/train_ensemble.py` workflows retain their previous defaults.

## Experiment objective

The baseline dynamics pipeline collects an initial random dataset and then collects additional
goal-reward-guided MPC data. This experiment adds a reward-free alternative: an ensemble of
forward dynamics models selects pushes that maximize disagreement between its members. The
resulting transitions should concentrate data collection on dynamics that the current models do
not yet agree on, without using the task goal or reward.

Curiosity training is performed separately for the two ManiSkill tasks:

- `PushBlock-v1`: cube pushing, with full rigid-motion prediction.
- `RollBallPhys-v1`: rolling ball, with translation-only prediction.

Each invocation uses one homogeneous task selected with `--env`; block and ball never share a
dataset, physics pool, latent table, or FDM checkpoint.

## 1. Per-member ensemble predictions

File: `dynamics_model/model.py`

`Ensemble.predict_members()` exposes both:

- the mean ensemble prediction `(R_mean, t_mean)`; and
- stacked member predictions `(R_members, t_members)` with leading shape `E`.

Each member consumes its own slice of the concatenated ensemble latent:

```text
z_ensemble = concat(z^(0), ..., z^(E-1))
member e receives z^(e)
```

The ordinary `Ensemble.forward()` interface still returns only `(R_mean, t_mean)`, so existing
callers are unchanged.

## 2. Action sampling modes

File: `policy/mpc.py`

`ActionSampler` now accepts:

```text
sampling_mode = uniform | log_uniform | multi_scale_regimes
```

`uniform` is the unchanged baseline. The old `log_uniform_force=True` argument remains
backward-compatible and maps the default mode to `log_uniform`.

### Four multi-scale regimes

For configured force bounds `[F_min, F_max]` and duration bounds `[T_min, T_max]`, the sampler
computes geometric midpoints:

```text
F_mid = sqrt(F_min * F_max)
T_mid = sqrt(T_min * T_max)
```

It then samples uniformly inside one of four regimes:

1. `[F_min, F_mid] x [T_min, T_mid]`: micro-tap.
2. `[F_min, F_mid] x [T_mid, T_max]`: gentle sustained push.
3. `[F_mid, F_max] x [T_min, T_mid]`: impulse/flick.
4. `[F_mid, F_max] x [T_mid, T_max]`: power shove.

For a curiosity candidate set with `K >= 4`, each environment receives approximately 25% of
its candidates from every regime, independently shuffled. For `K=1` warm-start or pure-random
draws, the regime is sampled uniformly. Push direction, push height, and the 75% object-aimed /
25% workspace-uniform contact mixture remain unchanged.

## 3. Three-dimensional ensemble disagreement

File: `policy/mpc.py`

For every candidate push, all ensemble members predict an object rigid motion. Those motions
are converted from the action frame to the world frame and applied to the raised object points
using the same transformation as ordinary MPC. Table points remain fixed.

The curiosity score is the mean squared 3-D distance from every member's imagined cloud to the
ensemble-mean imagined cloud, averaged over members and points:

```text
disagreement(a) = mean_(member, point) ||x'_(member,a) - mean_member(x'_a)||^2
```

Candidate inference remains chunked to bound GPU memory.

## 4. Curiosity action selection

File: `policy/mpc.py`

`curiosity_action()` mirrors the random-shooting MPC batch structure but takes no goal and does
not evaluate reward:

```text
clouds [B,P,3]
  -> K stratified actions per environment [B,K,7]
  -> ensemble member predictions in chunks
  -> disagreement scores [B,K]
  -> argmax disagreement per environment
```

With probability `epsilon` independently per environment, a random proposal is executed rather
than the maximum-disagreement proposal. `epsilon >= 1` skips ensemble inference and directly
samples one action per environment.

## 5. Online curiosity ensemble training

File: `scripts/train_ensemble.py`

The original static-dataset ensemble mode is unchanged when `--curiosity` is absent. With
`--curiosity`, the script performs:

1. Collect initial random warm-start rollouts.
2. Initialize `E` independent `(DynamicsModel, LatentTable, AdamW)` tuples.
3. For every curiosity round:
   - train every member on the complete replay buffer;
   - concatenate the members' setting latents for each parallel environment;
   - collect new maximum-disagreement transitions; and
   - append valid transitions using `train_dynamics.run_rollout()` and its existing filters.
4. Train every member on the complete final buffer and save the ensemble.

Every ensemble member has its own latent table `d_i^(e)`. Model weights, latent values,
minibatch order, and augmentation randomness are independent across member seeds.

### Curiosity CLI

```text
--curiosity
--env {PushBlock-v1,RollBallPhys-v1,block,ball}
--num_envs
--pushes_per_rollout
--init_rollouts
--rounds
--rollouts_per_round
--steps_per_round
--final_steps
--members
--epsilon
--action_sampling {uniform,log_uniform,multi_scale_regimes}
```

The curiosity defaults are 32 environments, 5 pushes per rollout, 4 initial rollouts, 4 rounds,
5 rollouts per round, 5 ensemble members, 2,500 steps per round, 10,000 final steps, epsilon
0.1, and `multi_scale_regimes` action sampling. This is 24 nominal rollouts and 3,840 nominal
transitions per task before visibility/off-table filtering, with 20,000 gradient steps per
member.

## 6. Saved experiment layout

Curiosity outputs default to `runs/hypo1`. A run name includes its environment and collection
strategy:

```text
runs/hypo1/
  push_block_v1_multi_scale_regimes/
  roll_ball_phys_v1_multi_scale_regimes/
```

Each completed run contains:

```text
config.json
physics_pool.json
metrics.jsonl
curiosity_summary.json
dataset_<environment>_<action_sampling>.pt
member0/model.pt
member0/events.out.tfevents.*
...
memberE/model.pt
```

Only the descriptive dataset file is saved; no duplicate generic `dataset.pt` is produced.
Dataset metadata, member checkpoints, and run metadata record the environment and action
sampling strategy.

## 7. Uncertainty-aware and shifted-goal evaluation

File: `eval_mpc.py`

Two optional evaluation arguments were added:

```text
--uncertainty_penalty FLOAT
--goal_shift {none,far,opposite}
```

For an ensemble and a positive uncertainty penalty, candidate scoring becomes:

```text
score = goal_reward - uncertainty_penalty * point_cloud_disagreement
```

`goal_shift=none` preserves the original goal generation. `far` evaluates longer safely bounded
goal distances, while `opposite` places goals in the `-x` direction, opposite the environment's
standard `+x` training goal. The selected goal mode is printed and stored in evaluation JSON.

## 8. Verification performed

The multi-scale sampler was checked with 4,000 candidates and produced exactly 25% in every
regime. All force and duration values were strictly inside their configured global bounds.
Single-action draws produced approximately 25% per regime. The default uniform sampler was
verified bit-for-bit against the pre-change implementation, and the legacy log-uniform flag
matched `sampling_mode=log_uniform` exactly.

End-to-end GPU smoke tests were run on an NVIDIA RTX 4060:

- `PushBlock-v1`: 38 valid transitions saved; both member checkpoints loaded successfully.
- `RollBallPhys-v1`: 36 valid transitions saved; both member checkpoints loaded successfully.
- Standard ensemble MPC evaluation succeeded.
- Uncertainty-aware MPC with a far shifted goal succeeded for both tasks.

These were integration smoke tests with only two members, 20 steps per training phase, and one
evaluation push; their control success rates are not meaningful experimental results. The smoke
artifacts were removed before transferring the repository to AWS.

## 9. Example commands

Block curiosity training:

```bash
python scripts/train_ensemble.py \
  --curiosity \
  --env PushBlock-v1 \
  --action_sampling multi_scale_regimes
```

Ball curiosity training:

```bash
python scripts/train_ensemble.py \
  --curiosity \
  --env RollBallPhys-v1 \
  --action_sampling multi_scale_regimes
```

Uncertainty-aware evaluation:

```bash
python eval_mpc.py \
  --checkpoint runs/hypo1/push_block_v1_multi_scale_regimes \
  --uncertainty_penalty 1.0 \
  --goal_shift far
```
