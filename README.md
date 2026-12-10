# Latent physics world model: results

MPC on unseen physics settings. **mean**: mean training latent; **fitted, K probes**: latent fitted on K probe pushes.

Checkpoints (5-member ensembles, `member*/model.pt`):
- Push block: [`runs/block/ensemble_wide/`](runs/block/ensemble_wide/) (PointNet)
- Roll ball: [`runs/ball/ensemble_wide/`](runs/ball/ensemble_wide/) (PointNet)
- Push-T: [`runs/push_t_ensemble/`](runs/push_t_ensemble/) (`bicross_transformer`)

## Push block

![Push block scene](demos/block_push_v1/block_scene.png)

5-model ensemble, 64 envs, goal 10–25 cm away, up to 10 pushes:

| latent | success (within 2 cm) | success (within 5 cm) | pushes to success | predicted position error |
|---|---|---|---|---|
| mean | 75% | 83% | 3.7 | 4.8 cm |
| fitted, 4 probes | 83% | **92%** | 2.2 | **3.3 cm** |
| fitted, 16 probes | **86%** | **92%** | **2.1** | 3.8 cm |

Harder: goal 20–35 cm away, 2 pushes:

| latent | success (within 2 cm) | success (within 5 cm) | final distance mean / median | off table | predicted position error |
|---|---|---|---|---|---|
| mean | 30% | 61% | 5.9 / 3.6 cm | 2% | 5.2 cm |
| fitted, 4 probes | 44% | **72%** | 4.5 / 2.3 cm | 0% | **2.8 cm** |
| fitted, 16 probes | **48%** | **72%** | **4.3 / 2.1 cm** | 0% | 2.9 cm |

Single PointNet (`block_push_v1`), 64 envs, up to 10 pushes:

| latent | success (within 2 cm) | success (within 5 cm) | final distance mean / median | pushes to success | off table |
|---|---|---|---|---|---|
| mean | 66% | 78% | 5.0 / 1.8 cm | 3.6 | 2% |
| fitted, 4 probes | 80% | 86% | 4.1 / 1.4 cm | 3.4 | 2% |
| fitted, 16 probes | **83%** | **88%** | 4.4 / 1.4 cm | 2.8 | 2% |

Videos:
- [mean vs. fitted, with probes](demos/block_push_v0/mean_latent_vs_fitted_latent/compare_mean_vs_fitted_env1_2_11_with_probes.mp4) ([b/w](demos/block_push_v0/mean_latent_vs_fitted_latent/compare_mean_vs_fitted_env1_2_11_with_probes_bw.mp4))
- [mean vs. fitted, MPC only](demos/block_push_v0/mean_latent_vs_fitted_latent/compare_mean_vs_fitted_env1_mpc_2_11.mp4)
- [MPC, fitted latent, 16 envs (`block_push_v1`)](demos/block_push_v1/mpc_fitted_64envs.mp4)

## Roll ball

![Roll ball scene](demos/roll_ball_v1/roll_ball_scene.png)

Single PointNet, 64 envs, goal 16–18 cm away, up to 10 pushes:

| latent | success (within 2 cm) | success (within 5 cm) | final distance mean / median | pushes to success | off table |
|---|---|---|---|---|---|
| mean | 38% | 45% | 10.7 / 4.6 cm | 6.0 | 9% |
| fitted, 4 probes | **52%** | **66%** | **7.7 / 2.0 cm** | **3.2** | 6% |
| fitted, 16 probes | 47% | 61% | 10.3 / 1.9 cm | 4.4 | 9% |

Videos:
- [MPC, fitted latent, 16 envs](demos/roll_ball_v1/mpc_fitted_64envs.mp4)
- [random pushes](demos/roll_ball_v0/push_demo_ball_seed0.mp4)

## Push-T

5-model `bicross_transformer` ensemble, 32 envs, up to 20 pushes, start coverage 0.19. Success: coverage ≥ 0.95 (≥ 0.90).

| latent | success | final coverage | best coverage | pushes to success | unreachable pushes | position error (cm) | coverage prediction error |
|---|---|---|---|---|---|---|---|
| mean | 22% (25%) | 0.68 | 0.82 | 9.3 | 2% | 2.68 | 0.18 |
| fitted, 4 probes | 44% (47%) | **0.82** | 0.82 | 5.4 | 1% | 0.73 | 0.04 |
| fitted, 16 probes | **47% (47%)** | **0.82** | **0.83** | **4.4** | 1% | **0.55** | **0.03** |

![Push-T scene](demos/push_t_mpc/push_t_scene.png)

Videos:
- mean vs. fitted (16 probes): [env 6](demos/push_t_mpc/env6_mean_vs_fitted_N_2x.mp4), [env 10](demos/push_t_mpc/env10_mean_vs_fitted_N_2x.mp4), [env 13](demos/push_t_mpc/env13_mean_vs_fitted_N_2x.mp4)
- collages: [envs 13 + 10](demos/push_t_mpc/collage_env13_env10_mean_vs_fitted_N_2x.mp4), [all three](demos/push_t_mpc/collage_mean_vs_fitted_N_2x.mp4), [with probes](demos/push_t_mpc/collage_mean_vs_fitted_N_with_probes.mp4) ([b/w](demos/push_t_mpc/collage_mean_vs_fitted_N_with_probes_bw.mp4))
- probing point flow (blue: now, orange: predicted, green: actual): [env 6](demos/push_t_mpc/probe_flow_env6.mp4), [env 13](demos/push_t_mpc/probe_flow_env13.mp4)
