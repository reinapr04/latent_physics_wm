# Latent physics world model: results

MPC with a latent-conditioned point-cloud dynamics model, evaluated on physics settings never
seen in training. Each environment is probed with a few pushes, the physics latent is fitted to
them with the model frozen, and the model is then used for random-shooting MPC. The three latent
conditions start every episode from the same object pose and goal:

- **mean**: the mean training latent (no adaptation)
- **fitted, 4 probes** / **fitted, 16 probes**: the latent fitted on that many probe pushes

## Push block

`demos/block_push_v0/`: 5-model ensemble, 64 unseen physics settings.

Standard: goal 10–25 cm away (16.3 cm on average), up to 10 pushes.

| latent | success (within 2 cm) | success (within 5 cm) | pushes to success | predicted position error |
|---|---|---|---|---|
| mean (no adaptation) | 75% | 83% | 3.7 | 4.8 cm |
| fitted, 4 probes | 83% | **92%** | 2.2 | **3.3 cm** |
| fitted, 16 probes | **86%** | **92%** | **2.1** | 3.8 cm |

Harder: goal 20–35 cm away (23.3 cm on average), only 2 pushes.

| latent | success (within 2 cm) | success (within 5 cm) | final distance mean / median | off table | predicted position error |
|---|---|---|---|---|---|
| mean (no adaptation) | 30% | 61% | 5.9 / 3.6 cm | 2% | 5.2 cm |
| fitted, 4 probes | 44% | **72%** | 4.5 / 2.3 cm | 0% | **2.8 cm** |
| fitted, 16 probes | **48%** | **72%** | **4.3 / 2.1 cm** | 0% | 2.9 cm |

Videos:

- [mean vs. fitted latent, envs 1, 2 and 11, with the probe pushes](demos/block_push_v0/mean_latent_vs_fitted_latent/compare_mean_vs_fitted_env1_2_11_with_probes.mp4) ([black-and-white version](demos/block_push_v0/mean_latent_vs_fitted_latent/compare_mean_vs_fitted_env1_2_11_with_probes_bw.mp4))
- [mean vs. fitted latent, MPC only](demos/block_push_v0/mean_latent_vs_fitted_latent/compare_mean_vs_fitted_env1_mpc_2_11.mp4)
- [MPC with the fitted latent, 16 of 64 envs](demos/block_push_v1/mpc_fitted_64envs.mp4) (`demos/block_push_v1/`: a single PointNet trained on 3.7k transitions, whose results are below)

| `block_push_v1` latent | success (within 2 cm) | within 5 cm | final distance mean / median | pushes to success | off table |
|---|---|---|---|---|---|
| mean | 66% | 78% | 5.0 / 1.8 cm | 3.6 | 2% |
| fitted, 4 probes | 80% | 86% | 4.1 / 1.4 cm | 3.4 | 2% |
| fitted, 16 probes | **83%** | **88%** | 4.4 / 1.4 cm | 2.8 | 2% |

## Roll ball

`demos/roll_ball_v1/`: a PointNet trained on 3.5k transitions, 64 unseen physics settings (mass,
friction, rolling resistance). Goal 16–18 cm away, up to 10 pushes, success = within 2 cm.

| latent | success (within 2 cm) | within 5 cm | final distance mean / median | pushes to success | off table |
|---|---|---|---|---|---|
| mean | 38% | 45% | 10.7 / 4.6 cm | 6.0 | 9% |
| fitted, 4 probes | **52%** | **66%** | **7.7 / 2.0 cm** | **3.2** | 6% |
| fitted, 16 probes | 47% | 61% | 10.3 / 1.9 cm | 4.4 | 9% |

Videos:

- [MPC with the fitted latent, 16 of 64 envs](demos/roll_ball_v1/mpc_fitted_64envs.mp4)
- [random pushes on the ball](demos/roll_ball_v0/push_demo_ball_seed0.mp4)

## Push-T

`demos/push_t_mpc/`: 5-model `bicross_transformer` ensemble, 32 unseen physics settings, up to
20 pushes; success = the T covers the goal pose.

Start coverage 0.19 on average. Success = coverage of the goal T ≥ 0.95 (≥ 0.90 in parentheses);
pushes to success are averaged over successful episodes; pose / coverage prediction error = the
planner's error predicting the T's pose (cm) / its coverage after each push.

| latent | success | final coverage | best coverage | pushes to success | unreachable pushes | pose error (cm) | coverage prediction error |
|---|---|---|---|---|---|---|---|
| mean (no adaptation) | 22% (25%) | 0.68 | 0.82 | 9.3 | 2% | 2.68 | 0.18 |
| fitted, 4 probes | 44% (47%) | **0.82** | 0.82 | 5.4 | 1% | 0.73 | 0.04 |
| fitted, 16 probes | **47% (47%)** | **0.82** | **0.83** | **4.4** | 1% | **0.55** | **0.03** |

Data: [`runs/push_t_ensemble/mpc_eval_push_t_run1.log`](runs/push_t_ensemble/mpc_eval_push_t_run1.log)
(parsed into [`mpc_eval_push_t_run1.json`](runs/push_t_ensemble/mpc_eval_push_t_run1.json), with the
coverage after every push). A rerun with seeded probe pushes
([`mpc_eval_push_t_run2.log`](runs/push_t_ensemble/mpc_eval_push_t_run2.log),
[`mpc_eval_push_t.json`](runs/push_t_ensemble/mpc_eval_push_t.json)) gave 34% / 41% / 38% success
and final coverage 0.75 / 0.81 / 0.79: with 32 environments a success rate varies by about ±8
points between runs, while coverage and pose error barely change.

![Push-T scene](demos/push_t_mpc/push_t_scene.png)

Videos:

- mean vs. fitted latent (16 probes), side by side, at 2× speed: [env 6](demos/push_t_mpc/env6_mean_vs_fitted_N_2x.mp4), [env 10](demos/push_t_mpc/env10_mean_vs_fitted_N_2x.mp4), [env 13](demos/push_t_mpc/env13_mean_vs_fitted_N_2x.mp4)
- collages: [envs 13 and 10](demos/push_t_mpc/collage_env13_env10_mean_vs_fitted_N_2x.mp4), [all three](demos/push_t_mpc/collage_mean_vs_fitted_N_2x.mp4), [all three with the probe pushes](demos/push_t_mpc/collage_mean_vs_fitted_N_with_probes.mp4) ([black-and-white version](demos/push_t_mpc/collage_mean_vs_fitted_N_with_probes_bw.mp4))
- probing with the model's point flow (blue: the T now, orange: predicted, green: actual): [env 6](demos/push_t_mpc/probe_flow_env6.mp4), [env 13](demos/push_t_mpc/probe_flow_env13.mp4)
