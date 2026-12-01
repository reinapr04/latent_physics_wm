# Phase 1 Benchmarks: Curiosity Multi-Scale Self-Play vs. Task-Directed Baselines

All evaluations run on **64 unseen physics environments** (`--seed 1000`, never seen during training) using a 5-member `cross_attn` ensemble trained with **24 rollouts** (`4 init + 10 x 2`) across **32 training physics settings** (`multi_scale_regimes` curiosity sampling). Standard error on 64-env success rates is ~+/-6 percentage points.

## 1. Test-Time Latent Adaptation (`eval_latent_inference.py` - Sec. 3.2)

3D point-flow prediction error (**cm**) on held-out pushes that moved the object (`moved > 5 mm`):

| Task | Method / Model | Settings / Rollouts | Mean (0) | 1 Probe | 2 Probes | 4 Probes | 8 Probes | Oracle |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Block** | Baseline PointNet (`runs/block`) | 64 / 24 | 5.28 | 4.47 | 4.32 | 4.02 | 3.64 | 2.15-2.61 |
| **Block** | Baseline 5x Wide Ensemble (`runs/block`) | 64 / 24 | - | - | - | - | 3.52 | - |
| **Block** | Baseline 5x Wide Ensemble (`runs/block_big`) | 128 / 56 | - | - | - | - | 2.22 | - |
| **Block** | **Ours: Curiosity 5x Ensemble** | **32 / 24** | **5.75** | **3.90** | **3.63** | **2.76** | **1.87** | **0.75-2.33** |
| **Ball** | Baseline PointNet (`runs/ball`) | 64 / 24 | 6.90 | 4.73 | 4.27 | 3.68 | 2.82 | 1.68-2.12 |
| **Ball** | **Ours: Curiosity 5x Ensemble** | **32 / 24** | **8.51** | **7.00** | **5.97** | **4.64** | **3.22** | **1.71-2.82** |

## 2. Standard Goal-Reaching MPC (`eval_mpc.py` - Sec. 3.3 & 3.4)

64 unseen environments, start-to-goal **16-18 cm** (mean `16.2 cm`), up to **10 pushes**, success = within **2 cm**:

| Task | Model | Latent / Probes | Success | Within 5 cm | Final Dist Mean / Med (cm) | Off Table |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Block** | Baseline PointNet (`runs/block`) | Mean (0) | 66% | 78% | 5.0 / 1.8 | 2% |
| **Block** | Baseline PointNet (`runs/block`) | Fitted (4 probes) | 80% | 86% | 4.1 / 1.4 | 2% |
| **Block** | Baseline PointNet (`runs/block`) | Fitted (16 probes) | 83% | 88% | 4.4 / 1.4 | 2% |
| **Block** | Baseline 5x Wide Ensemble (`runs/block`) | Mean / 4p / 16p | 66% / 83% / 88% | 91% (fitted) | 2.4 (fitted) | - |
| **Block** | Baseline 5x Wide Ensemble (`runs/block_big`) | Mean / 4p / 16p | 67% / 80% / 81% | 88% (fitted) | 2.3 (fitted) | - |
| **Block** | **Ours: Curiosity 5x Ensemble** | **Mean (0)** | **72-80%** | **77-84%** | **2.8-4.5 / 1.6-1.8** | **2-5%** |
| **Block** | **Ours: Curiosity 5x Ensemble** | **Online `fitted_N` (0p)** | **86%** | **91%** | **2.8 / 1.5** | **2%** |
| **Block** | **Ours: Curiosity 5x Ensemble** | **Fitted (4 probes)** | **80%** | **84%** | **5.2 / 1.6** | **5%** |
| **Block** | **Ours: Curiosity 5x Ensemble** | **Fitted (16 probes)** | **94%** | **97%** | **1.7 / 1.4** | **0%** |
| **Ball** | Baseline PointNet (`runs/ball`) | Mean (0) | 38% | 45% | 10.7 / 4.6 | 9% |
| **Ball** | Baseline PointNet (`runs/ball`) | Fitted (4 probes) | 52% | 66% | 7.7 / 2.0 | 6% |
| **Ball** | Baseline PointNet (`runs/ball`) | Fitted (16 probes) | 47% | 61% | 10.3 / 1.9 | 9% |
| **Ball** | Baseline 5x Wide Ensemble (`runs/ball`) | Fitted (4p / 16p) | 70% / 75% | 86% (16p) | 3.5 (16p) | 0% (16p) |
| **Ball** | **Ours: Curiosity 5x Ensemble** | **Mean (0)** | **31-45%** | **41-53%** | **9.0-12.1 / 2.5-9.3** | **3-8%** |
| **Ball** | **Ours: Curiosity 5x Ensemble** | **Online `fitted_N` (0p)** | **62%** | **69%** | **7.6 / 1.5** | **11%** |
| **Ball** | **Ours: Curiosity 5x Ensemble** | **Fitted (4 probes)** | **62%** | **75%** | **5.8 / 1.7** | **2%** |
| **Ball** | **Ours: Curiosity 5x Ensemble** | **Fitted (16 probes)** | **75%** | **86%** | **3.6 / 1.4** | **2%** |

## 3. Hard Long-Horizon MPC (`eval_mpc.py` - Sec. 3.3: 15-30 cm, Max 2 Pushes)

| Task | Model | Mean (0p) | Fitted (4p) | Fitted (16p) | Online `fitted_N` (0p) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Block** | Baseline PointNet (`runs/block`) | 17% | 41% | 36% | - |
| **Block** | Baseline 5x Wide Ensemble (`runs/block_big`) | - | 42% (72% <5cm) | - | - |
| **Block** | **Ours: Curiosity 5x Ensemble** | **28-36%** | **52%** (80% <5cm) | **53%** (83% <5cm) | **53%** (80% <5cm) |
| **Ball** | Baseline PointNet (`runs/ball`) | 5% | 22% | 14% | - |
| **Ball** | **Ours: Curiosity 5x Ensemble** | **11-20%** | **20%** (53% <5cm) | **19%** (52% <5cm) | **28%** (56% <5cm) |
