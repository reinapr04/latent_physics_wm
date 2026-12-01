# latent_physics_wm

A point-cloud dynamics model whose predictions are conditioned on a learned physics latent. It is trained on pushes in ManiSkill 3 environments where the physics (mass, friction) are randomized:

- **Model:** observed object point cloud + push action + physics latent z → the object's rigid motion. Each physics setting gets its own latent, learned jointly with the model.
- **Test time:** the model weights stay frozen and only z is fitted to a few probe pushes on an unseen physics setting. The fitted model is then used for MPC.

| path | what |
|---|---|
| `env/push_block/` | `PushBlockEnv` (extends ManiSkill `PushCube-v1`) with configurable block physics |
| `env/push_t/` | `PushTPhysics-v1` (extends ManiSkill `PushT-v1`), `panda_stick` robot, T physics centered on the PushT defaults, plus the stick push primitive |
| `env/push_primitive.py` | push primitive for the block |
| `dynamics_model/` | model (`model.py`), point clouds / action frame (`geometry.py`), transition buffer (`data.py`) |
| `train_dynamics.py` | data collection in the simulator + training (`--task push_block` / `push_t`) |
| `scripts/compare_encoders.py` | offline architecture / size sweeps on a saved dataset |
| `scripts/train_ensemble.py` | offline ensemble training (members with different seeds) |
| `eval_mpc.py`, `eval_latent_inference.py` | latent fitting + MPC evaluation (block task) |
| `scripts/tensorboard.sh` | (re)start TensorBoard on port 6009 for everything in `runs/` |

## Push-T: best dynamics model (`bicross_transformer`)

### Architecture

1. **Patch tokens.** Farthest-point sampling picks 64 centers on the 1024-point input cloud (T + table, in the action frame). Each center is grouped with its 16 nearest points. A shared mini-PointNet over each group's offsets, plus an embedding of the center position, gives one 128-d token per patch.
2. **Conditioning tokens.** One token embeds the action (p_z, F, T); another embeds the physics latent z.
3. **3 `BiCrossBlock`s.** Each block runs these steps, all pre-norm with residual connections and 4 heads:
   - cross-attention [action, latent] ← patches, then FFN (the conditioning reads the geometry);
   - cross-attention patches ← [action, latent] (every patch takes in the physics and the push);
   - self-attention among the patches, then FFN.

   Each direction has its own attention weights, and the FFNs are 2× wide.
4. **Readout.** concat[action token, latent token, max-pool over the patches] → linear → 3-layer MLP head (hidden 256) → 6-DoF rigid motion (axis-angle + translation).

The model has 1.2M parameters, uses no dropout and no Fourier position embedding.

### Results

All models below were trained on `runs/push_t1`: 96,676 pushes over 256 physics settings, 80k steps with cosine LR. The errors are mean point error after the predicted motion, on validation pushes held out from the same settings.

| model | params | val (cm), settings 0–127 | val (cm), settings 128–255 | train (cm) | rotation error, turns > 5° |
|---|---|---|---|---|---|
| **`bicross_transformer` 128x256x3** | 1.2M | **0.81** | **0.84** | 0.41 | 5.2° |
| `joint_transformer` 128x256x3 (one joint self-attention) | 0.6M | 0.83 | 0.85 | 0.45 | 5.3° |
| `joint_transformer`, 6 blocks, 4× FFN | 1.4M | 0.84 | 0.86 | 0.41 | 5.3° |
| `joint_transformer`, width 256, 4× FFN | 3.1M | 0.90 | 0.94 | 0.61 | 5.9° |
| `joint_transformer` + dropout 0.1 | 0.6M | 0.93 (both) | | 0.73 | 5.6° |
| `joint_transformer`, trained on `push_t0` only (48k pushes, 40k steps) | 0.6M | 1.03 | – | 0.47 | 6.4° |
| `cross_attn` (one query attends over the points), `push_t0` | 0.25M | 1.13 | – | | |

What these results show:

- Doubling the data mattered most: 1.03 → 0.83 cm.
- Explicit two-way cross-attention is slightly but consistently better than joint self-attention.
- More depth didn't help, and more width or dropout made results worse.

### How to recreate

```bash
# 1. data: 128 physics settings x 80 rollouts x 5 random pushes (~48k transitions)
python train_dynamics.py --task push_t --run-dir runs/push_t0 --encoder cross_attn \
    --num-envs 128 --pool-size 128 --iterations 0 --init-rollouts 80 --pushes-per-rollout 5

# 2. more data: 128 new settings on top of push_t0 (-> ~97k transitions, 256 settings)
python train_dynamics.py --task push_t --resume-from runs/push_t0 --run-dir runs/push_t1 \
    --encoder cross_attn --num-envs 128 --add-settings 128 --iterations 0 --init-rollouts 80 \
    --pushes-per-rollout 5 --final-train-steps 1

# 3. train the model (~2 h on one GPU) -> runs/push_t2_arch/bicross_transformer_128x256x3/model.pt
python scripts/compare_encoders.py --task push_t --dataset runs/push_t1/dataset.pt --out runs/push_t2_arch \
    --encoders bicross_transformer --lr-schedule cosine --max-steps 80000 --patience 1000000000

# 4. ensemble of 5 (seeds 0-4, ~2 h each) -> runs/push_t_ensemble/member{k}/model.pt, results.json
python scripts/train_ensemble.py --task push_t --dataset runs/push_t1/dataset.pt --out runs/push_t_ensemble \
    --encoder bicross_transformer --members 5 --steps 80000 --lr-schedule cosine
```

The data collection in steps 1–2 trains only a throwaway `cross_attn` model; the datasets are what matter. Load a trained model with `DynamicsModel.from_checkpoint(torch.load(path))`. For the ensemble, `Ensemble([...members])` averages the members' predicted motions. The other rows of the results table come from `compare_encoders.py` with `--encoders joint_transformer` plus `--tf-layers 6 --ffn-mult 4`, `--sizes 256x512x3 --ffn-mult 4` or `--dropouts 0.1`.
