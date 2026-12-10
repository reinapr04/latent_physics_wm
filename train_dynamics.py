"""Model-based RL with on-policy data (Algorithm 1) for learning the latent-conditioned
push dynamics model.

    Run base policy pi_0 (random pushes on the object) to collect D = {(s_t, a_t, s_t+1)}
    while not done:
        train f_theta and the per-setting latents on D
        for rollout m = 1..M:
            for t = 1..T:
                a_t = first action of random-shooting MPC (push the object to the goal)
                execute a_t, add (s_t, a_t, s_t+1) to D

Tasks (--task, env/tasks.py): "block" pushes PushBlock-v1's 4 cm cube, "ball" rolls ManiSkill
RollBall-v1's ball (RollBallPhys-v1). The task sets the object, the sampled physics, the push
ranges and whether the model predicts rotation.

Physics settings. A fixed pool of physics settings (mass, friction, and for the ball its
rolling resistance) is sampled once. Each setting has an id and its own latent vector (a row of
an nn.Embedding), learned only by backprop through the dynamics loss. Every rollout assigns
settings from the pool to the parallel envs (env.set_physics + reconfigure), so a setting
always uses the same latent, and that latent keeps being trained as more data from that
setting comes in.

Model input: all observed points above the table plane (found by its known height, i.e. the
object) plus --table-points evenly spread table points, expressed in the push's action frame.
Pushes come from a mix of aimed and uniformly placed actions (see policy/mpc.py), so the data
also contains pushes that miss the object. With --save-images (default) the camera image of
every transition is stored too, for the image-feature models (scripts/dino_features.py,
scripts/ablate.py).

Run from the repo root:
    python train_dynamics.py --run-dir runs/block
    python train_dynamics.py --task ball --run-dir runs/ball
    python train_dynamics.py --run-dir runs/quick --num-envs 8 --pool-size 16 --iterations 2   # smoke test
    python train_dynamics.py --task push_t --run-dir runs/push_t0 --iterations 0   # the T (random pushes only, for now)

TensorBoard (loss curves, rollout stats, predicted vs. true point flow figures):
    tensorboard --logdir runs --port 6009
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dynamics_model.data import TransitionBuffer
from dynamics_model.geometry import (
    WORKSPACE_HIGH,
    WORKSPACE_LOW,
    action_features,
    action_frame,
    block_points,
    model_input,
    observed_cloud,
    pose_change,
    world_to_frame,
    world_transform_to_frame,
)
from dynamics_model.model import (
    ACTION_SCALE,
    ENCODERS,
    POS_EMBEDS,
    READOUTS,
    DynamicsModel,
    LatentTable,
    point_flow_loss,
    training_objective,
    true_flow_magnitude,
)
from dynamics_model.viz import flow_figure, plt
from env import PushPrimitiveConfig, get_task, make_push_env
from env.observation import OBS_MODE, split_obs
from env.tasks import ALIASES, TASKS
from policy.mpc import UNIFORM_HIGH, UNIFORM_LOW, ActionSampler, random_shooting_mpc

warnings.filterwarnings("ignore")

PHYSICS_FIELDS = ["mass", "static_friction", "dynamic_friction", "linear_damping", "angular_damping"]


@dataclass
class Config:
    run_dir: str = "runs/dynamics"
    # block | ball | push_t (env/tasks.py; "push_block" = block). The physics / push ranges and
    # n_in below are the block's; the task replaces them (task_defaults) unless given explicitly.
    task: str = "block"
    seed: int = 0
    # resume: continue from a previous run (its dataset, physics pool, model and latents, and
    # rollout count). init_model optionally replaces its model + latents with another checkpoint
    # trained on the same dataset (e.g. scripts/ablate.py output); add_settings adds new
    # physics settings (new latent rows, initialised at the mean latent) to the pool.
    resume_from: str = ""
    init_model: str = ""
    add_settings: int = 0
    # environments
    num_envs: int = 32  # parallel envs per rollout
    pool_size: int = 64  # number of unique physics settings (= number of latents)
    # physics ranges of the pool. The defaults below are the block task's; --task ball switches
    # to the ball's (env/tasks.py) unless a range is given explicitly.
    mass: tuple = (0.05, 1.0)  # kg, log-uniform
    static_friction: tuple = (0.2, 1.0)
    dynamic_ratio: tuple = (0.5, 1.0)  # mu_d = mu_s * U(ratio)  (keeps mu_d <= mu_s)
    linear_damping: tuple = (0.0, 0.0)  # 1/s (rolling resistance; the ball task samples these)
    angular_damping: tuple = (0.0, 0.0)
    pushes_per_rollout: int = 5  # T
    save_images: bool = True  # store the camera image of every transition (image-feature models)
    # algorithm
    init_rollouts: int = 4  # random-policy rollouts for the initial dataset
    iterations: int = 10
    rollouts_per_iter: int = 2  # M
    mpc_samples: int = 256
    mpc_horizon: int = 1
    random_uniform_fraction: float = 0.25  # random policy: share of pushes placed anywhere
    mpc_uniform_fraction: float = 0.5  # MPC proposals: share placed anywhere
    # push force / duration ranges for random and MPC pushes (task defaults, see above). Block
    # pushes longer than ~0.8 s mostly keep accelerating a block that already slides and launch
    # it (unpredictable, > 30 cm)
    min_force: float = 0.2  # N
    max_force: float = 5.0  # N
    min_duration: float = 0.3  # s
    max_duration: float = 0.8  # s
    # model / training
    encoder: str = "pointnet"  # see dynamics_model/model.py
    latent_dim: int = 8
    feat_dim: int = 128  # encoder output width
    hidden: int = 256  # head width
    layers: int = 3  # head linear layers (plain MLP) or residual blocks (--residual)
    head_layers: int = 0  # the push_t branch's name for `layers` (0 = use layers)
    residual: bool = False  # pre-LayerNorm residual MLP head instead of the plain MLP
    pos_embed: str = "none"  # point coordinates into the encoder: "none" (raw xyz) or "fourier"
    # attention readout (cross_attn / transformer): "simple" (one bare attention step) or "block"
    # (pre-norm cross-attention blocks: LayerNorm, residual, feed-forward), readout_layers of them
    readout: str = "simple"
    readout_layers: int = 1
    # transformer / joint_transformer / bicross_transformer: self-attention layers (0 = the
    # encoder's default: 2 / 3 / 3) and dropout inside them (attention weights, feed-forward,
    # residual branches; training only)
    tf_layers: int = 0
    dropout: float = 0.0
    ffn_mult: int = 2  # feed-forward width / token width (joint_transformer, bicross_transformer)
    # model input points: every observed point above the table (the block shows ~150-330), then
    # min(table_points, n_in - object points) table points spread evenly by farthest point
    # sampling, then repeats of the object points to fill
    n_in: int = 512
    table_points: int = 100
    n_loss: int = 512  # object points used in the loss (same rule)
    # each training phase: up to max_train_steps, checking the val error every eval_every steps;
    # stops after `patience` checks without improvement and keeps the best model + latents
    max_train_steps: int = 10000
    final_train_steps: int = 20000  # budget of the last training phase
    eval_every: int = 100
    patience: int = 20  # = 2000 steps (val is noisy; short patience stopped training too early)
    figure_every: int = 2000  # draw the point-flow figure every this many steps (0 = end of phase only)
    batch_size: int = 256
    lr: float = 1e-3
    # "constant", or "cosine": the learning rate (model and latents) decays from lr to
    # lr_min_ratio * lr over each training phase, so the val curve settles instead of bouncing
    lr_schedule: str = "constant"
    lr_min_ratio: float = 0.05
    weight_decay: float = 1e-4  # model weights only (AdamW)
    latent_lr: float = 1e-2
    latent_l2: float = 1e-3
    # "absolute": mean point-flow error in m. "relative": each push's error divided by how far
    # the object moved + relative_floor, so small moves count as much as long slides
    # (logged cm errors stay absolute either way; early stopping uses the training objective)
    loss: str = "absolute"
    relative_floor: float = 0.01  # m
    data_fraction: float = 1.0  # train on this share of the training split (data-scaling ablation)
    # augmentation (training batches only; point models)
    mirror_aug: bool = True  # reflect samples across the push direction (y -> -y in the action frame)
    point_noise: float = 0.001  # m, Gaussian noise on the input points


# ------------------------------------------------------------------ tasks
def task_defaults(task) -> dict:
    """Config fields whose defaults come from the task (env/tasks.py)."""
    t = get_task(task)
    return dict(mass=t.mass, static_friction=t.static_friction, dynamic_ratio=t.dynamic_ratio,
                linear_damping=t.linear_damping, angular_damping=t.angular_damping,
                min_force=t.force[0], max_force=t.force[1], min_duration=t.duration[0], max_duration=t.duration[1],
                n_in=t.n_in)


TASK_NAMES = list(TASKS) + list(ALIASES)
# the push_t branch's interface: Config values per task (Config(task=..., **TASK_DEFAULTS[task]))
TASK_DEFAULTS = {name: task_defaults(name) for name in TASK_NAMES}


def task_workspace(task):
    """Point-cloud crop of the task (observed_cloud's workspace)."""
    t = get_task(task)
    return t.workspace or (WORKSPACE_LOW, WORKSPACE_HIGH)


def task_uniform_box(task):
    """World xy box ((x_lo, y_lo), (x_hi, y_hi)) of the task's uniformly placed pushes."""
    t = get_task(task)
    return t.uniform_box or (UNIFORM_LOW, UNIFORM_HIGH)


def make_task_env(task, num_envs):
    """The task's env with its push primitive (gripper for block / ball, stick for push_t)."""
    t = get_task(task)
    if t.name == "push_t":
        from env.push_t import make_push_t_env
        return make_push_t_env(num_envs=num_envs, obs_mode="pointcloud")
    return make_push_env(num_envs=num_envs, obs_mode=OBS_MODE, task=t, push_config=PushPrimitiveConfig(phase_timeout=2.0))


def task_spec(name):
    """The push_t branch's task interface (eval_mpc_push_t.py, scripts/flow_video_push_t.py, ...),
    built from env/tasks.py: the env, the pushed object, the point-cloud crop, the push heights,
    where uniform pushes go, and the action scale."""
    t = get_task(name)
    return SimpleNamespace(
        make_env=lambda n: make_task_env(t, n),
        obj=t.obj_attr,  # env attribute of the pushed object
        goal_xy=lambda u: getattr(u, t.goal_attr).pose.p[:, :2],
        workspace=task_workspace(t),
        height=t.push_height,
        uniform_box=task_uniform_box(t),
        line_width=t.line_width,
        action_scale=t.action_scale,
        spec=t,
    )


MODEL_OPTION_DEFAULTS = dict(action_scale=ACTION_SCALE, pos_embed="none", readout="simple", readout_layers=1,
                             tf_layers=None, dropout=0.0, ffn_mult=2)


def model_kwargs(cfg: Config, task=None) -> dict:
    """DynamicsModel arguments. Options left at their defaults are not listed, so the checkpoints
    of models that don't use them keep the model_kwargs they had."""
    t = get_task(task or cfg.task)
    kw = dict(latent_dim=cfg.latent_dim, feat_dim=cfg.feat_dim, hidden=cfg.hidden, layers=cfg.head_layers or cfg.layers,
              encoder=cfg.encoder, rotation=t.rotation, residual=cfg.residual)
    options = dict(action_scale=tuple(t.action_scale), pos_embed=cfg.pos_embed, readout=cfg.readout,
                   readout_layers=cfg.readout_layers, tf_layers=cfg.tf_layers or None, dropout=cfg.dropout,
                   ffn_mult=cfg.ffn_mult)
    kw.update({k: v for k, v in options.items() if v != MODEL_OPTION_DEFAULTS[k]})
    return kw


def parse_config(argv=None) -> Config:
    """Command line -> Config. Fields not given take the task's defaults (task_defaults), then
    the Config defaults."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choices = dict(loss=["absolute", "relative"], encoder=ENCODERS, task=TASK_NAMES, lr_schedule=["constant", "cosine"],
                   pos_embed=POS_EMBEDS, readout=READOUTS)
    for f, v in asdict(Config()).items():
        if isinstance(v, bool):
            kw = dict(action=argparse.BooleanOptionalAction)
        elif isinstance(v, tuple):
            kw = dict(nargs=2, type=type(v[0]))
        else:
            kw = dict(type=type(v))
        if f in choices:
            kw["choices"] = choices[f]
        ap.add_argument("--" + f.replace("_", "-"), default=argparse.SUPPRESS, help=f"default {v}", **kw)
    given = {k: tuple(v) if isinstance(v, list) else v for k, v in vars(ap.parse_args(argv)).items()}
    base = {**asdict(Config()), **task_defaults(given.get("task", Config.task)), **given}
    return Config(**base)


# ------------------------------------------------------------------ settings
# Seed of the held-out test settings (eval_latent_inference.py / eval_mpc.py). Training settings
# never use it, and since physics values are drawn from continuous ranges, test settings are
# always unseen.
TEST_SEED = 1000


def make_physics_pool(cfg: Config, seed=None, size=None):
    """size physics settings drawn from cfg's ranges: dicts with the task's physics fields (the
    T's damping, for one, is not sampled: the env keeps stock PushT's), and their tensor."""
    fields = get_task(cfg.task).physics_fields
    seed = cfg.seed if seed is None else seed
    size = cfg.pool_size if size is None else size
    rng = np.random.default_rng(seed)
    mass = np.exp(rng.uniform(np.log(cfg.mass[0]), np.log(cfg.mass[1]), size))
    mu_s = rng.uniform(*cfg.static_friction, size)
    mu_d = mu_s * rng.uniform(*cfg.dynamic_ratio, size)
    lin = rng.uniform(*cfg.linear_damping, size)
    ang = rng.uniform(*cfg.angular_damping, size)
    pool = [
        {k: v for k, v in {"mass": float(m), "static_friction": float(s), "dynamic_friction": float(d),
                           "linear_damping": float(l), "angular_damping": float(a)}.items() if k in fields}
        for m, s, d, l, a in zip(mass, mu_s, mu_d, lin, ang)
    ]
    return pool, pool_tensor(pool, fields)


def pool_tensor(pool, fields=PHYSICS_FIELDS):
    """(len(pool), len(fields)) tensor of the settings' physics (missing fields 0)."""
    fields = [k for k in PHYSICS_FIELDS if k in fields]  # always in PHYSICS_FIELDS order
    return torch.tensor([[p.get(k, 0.0) for k in fields] for p in pool], dtype=torch.float32)


def settings_for_rollout(counts, num_envs, rng: np.random.Generator):
    """The num_envs settings with the least data so far (ties broken randomly), in random env
    order. From scratch this cycles through the pool; settings added later catch up first."""
    order = np.lexsort((rng.random(len(counts)), counts))  # by count, then random
    return rng.permutation(order[:num_envs])


# ------------------------------------------------------------------ rollouts
def run_rollout(env, cfg, pool, pool_t, ids, policy, buf, rollout_idx, task=None):
    """One rollout of cfg.pushes_per_rollout pushes in every parallel env, with the physics
    settings `ids` (indices into pool). policy(cloud, setting ids, goal xy, image) -> actions
    (num_envs, 7). Every push is stored in buf (with its image if cfg.save_images)."""
    task = get_task(task or cfg.task)
    u = env.unwrapped
    dev = u.device
    u.set_physics([pool[i] for i in ids])
    obs, _ = env.reset(seed=cfg.seed * 100_000 + rollout_idx, options={"reconfigure": True})
    obj = getattr(u, task.obj_attr)  # the pushed object (block, ball or T)
    seg_ids = torch.tensor([o.per_scene_id for o in obj._objs], device=dev)
    ids_t = torch.as_tensor(ids, device=dev)
    goal = getattr(u, task.goal_attr).pose.p[:, :2].clone()
    n_added, contact, settle, collided, unreachable = 0, [], [], [], []
    for _ in range(cfg.pushes_per_rollout):
        obs, img = split_obs(obs, env)
        cloud, n_obs = observed_cloud(obs, cfg.n_in, cfg.table_points, task_workspace(task))
        loss_pts, valid_loss = block_points(obs, seg_ids, cfg.n_loss)
        a = policy(cloud, ids_t, goal, img)
        pts_in = model_input(cloud, a)
        valid_in = n_obs >= 10
        p0, q0 = obj.pose.p.clone(), obj.pose.q.clone()
        obs, _, _, _, info = env.step(a)
        p1, q1 = obj.pose.p.clone(), obj.pose.q.clone()

        if task.rotation:
            R, t = pose_change(p0, q0, p1, q1)
        else:  # the object's rotation is not learned: its motion is the translation of its center
            R, t = torch.eye(3, device=dev).expand(len(p0), 3, 3), p1 - p0
        origin, R_a = action_frame(a)
        R_f, t_f = world_transform_to_frame(R, t, origin, R_a)
        still_on_table = (p0[:, 2] > 0) & (p1[:, 2] > 0)
        # a push whose start point the arm can't reach (push_t) is not made: no physics to learn,
        # and the model (which sees the cloud relative to the push) can't tell reachability
        not_made = info["push"].get("unreachable", torch.zeros_like(still_on_table))
        keep = valid_in & valid_loss & still_on_table & ~not_made & torch.isfinite(t_f).all(-1)
        unreachable.append(not_made.float().mean().item())
        buf.add(
            pts_in=pts_in[keep],
            pts_loss=world_to_frame(loss_pts, origin, R_a)[keep],
            act_feat=action_features(a)[keep],
            R_gt=R_f[keep],
            t_gt=t_f[keep],
            setting=ids_t[keep],
            action=a[keep],
            physics=pool_t.to(dev)[ids_t][keep],
            made_contact=info["push"]["made_contact"][keep],
            image=img[keep] if (img is not None and cfg.save_images) else None,
        )
        n_added += int(keep.sum())
        contact.append(info["push"]["made_contact"].float().mean().item())
        no = torch.zeros(len(a), dtype=torch.bool, device=dev)  # the T's stick primitive reports neither
        collided.append(info["push"].get("collided", no).float().mean().item())
        settle.append(info["push"]["settle_time"].mean().item() if "settle_time" in info["push"] else 0.0)
    dist = (obj.pose.p[:, :2] - goal).norm(dim=-1)
    on_table = obj.pose.p[:, 2] > 0
    return {
        "samples": n_added,
        "contact_rate": float(np.mean(contact)),
        "collided_rate": float(np.mean(collided)),
        "settle_time_s": float(np.mean(settle)),
        "unreachable_rate": float(np.mean(unreachable)),
        # mean over objects still on the table (one knocked onto the floor would dominate)
        "final_goal_dist_cm": 100 * dist[on_table].mean().item() if on_table.any() else float("nan"),
        "off_table": (~on_table).float().mean().item(),
        "success": info["success"].float().mean().item(),  # the env's own success test
    }


# ------------------------------------------------------------------ training
# transitions per forward pass when evaluating: activations scale with chunk x points x feature
# width, and 2048 x 1024 points x 512 features ran a 15 GB GPU out of memory
EVAL_CHUNK = 512


def batch_inputs(model, t, b):
    """The model's observation input for the transitions b (dynamics_model.model.ENCODER_IO): the
    action-frame cloud, precomputed image tokens, or images attached to the buffer."""
    return t[model.input_key][b]


def aux_inputs(model, t, b):
    """The second input of fusion models (None otherwise)."""
    return t[model.aux_key][b] if model.aux_key else None


def evaluate(model, latents, t, idx):
    model.eval()
    errs = []
    with torch.no_grad():
        for i in range(0, len(idx), EVAL_CHUNK):
            b = idx[i:i + EVAL_CHUNK]
            R, tr = model(batch_inputs(model, t, b), t["act_feat"][b], latents(t["setting"][b]), act_world=t["action"][b],
                          aux=aux_inputs(model, t, b))
            errs.append(point_flow_loss(t["pts_loss"][b], R, tr, t["R_gt"][b], t["t_gt"][b]))
    model.train()
    return torch.cat(errs) if errs else torch.zeros(0)


def augment(x, pts_loss, R, t, cfg, kind="points"):
    """Training-time augmentation, in the action frame.

    Mirror: reflecting a push across its own direction (y -> -y) gives another valid push - the
    object, the gripper and the table are symmetric - so with S = diag(1, -1, 1) the points become
    S x and the object's motion R, t becomes S R S, S t. kind (model.aug_kind): "points" mirrors
    the input cloud, "flip" mirrors an action-frame image by flipping its rows (row <-> y),
    "none" = world-frame inputs that cannot be mirrored (no augmentation at all).
    Noise: small Gaussian jitter on the input points (not on the loss points)."""
    if kind == "none":
        return x, pts_loss, R, t
    if cfg.mirror_aug:
        m = torch.rand(len(R), device=R.device) < 0.5
        s = torch.ones(len(R), 3, device=R.device)
        s[m, 1] = -1
        pts_loss = pts_loss * s[:, None]
        R = s[:, :, None] * R * s[:, None, :]  # S R S
        t = t * s
        if kind == "points":
            x = x * s[:, None]
        else:
            x = torch.where(m[:, None, None, None], x.flip(1), x)
    if kind == "points" and cfg.point_noise > 0:
        x = x + cfg.point_noise * torch.randn_like(x)
    return x, pts_loss, R, t


def train(model, latents, opt, buf, cfg, dev, tb, step, max_steps=None):
    """One training phase with early stopping on the val error (see Config), at most max_steps
    (default cfg.max_train_steps). Logs the loss of every step and the val error of every check
    to TensorBoard. step: [global step]."""
    t = buf.tensors(dev)
    tr_idx, va_idx = buf.split_indices(dev)
    if cfg.data_fraction < 1.0:  # data-scaling ablation: a fixed random subset of the training split
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        keep = torch.randperm(len(tr_idx), generator=g)[: max(1, int(cfg.data_fraction * len(tr_idx)))]
        tr_idx = tr_idx[keep.to(dev)]
    kind = model.aug_kind
    floor = cfg.relative_floor if cfg.loss == "relative" else None
    val_mag = true_flow_magnitude(t["pts_loss"][va_idx], t["R_gt"][va_idx], t["t_gt"][va_idx])
    moved = val_mag > 0.005  # pushes where the object actually moved

    # flow figure: the same few validation pushes all phase (3 where the object moved, 1 where it
    # didn't), drawn every figure_every steps and at the end
    g = torch.Generator(device="cpu").manual_seed(step[0])
    mv, st = va_idx[moved].cpu(), va_idx[~moved].cpu()
    pick = torch.cat([mv[torch.randperm(len(mv), generator=g)[:3]], st[torch.randperm(len(st), generator=g)[:1]]]).to(dev)

    def log_figure():
        if len(pick) and tb is not None:
            fig = flow_figure(model, latents, t, pick)
            tb.add_figure("val/point_flow", fig, step[0])
            plt.close(fig)

    def scalar(name, v):
        if tb is not None:
            tb.add_scalar(name, v, step[0])

    losses = []
    best_err, best_state, since_best = float("inf"), None, 0
    total = max_steps or cfg.max_train_steps
    for g_ in opt.param_groups:  # learning rates the schedule scales (kept across phases)
        g_.setdefault("initial_lr", g_["lr"])
    for i in range(1, total + 1):
        if cfg.lr_schedule == "cosine":  # from the full rate down to lr_min_ratio of it over the phase
            f = cfg.lr_min_ratio + (1 - cfg.lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * (i - 1) / total))
            for g_ in opt.param_groups:
                g_["lr"] = g_["initial_lr"] * f
            if i % 100 == 0:
                tb.add_scalar("train/lr_factor", f, step[0])
        b = tr_idx[torch.randint(len(tr_idx), (cfg.batch_size,), device=dev)]
        x, pts_loss, R_gt, t_gt = augment(batch_inputs(model, t, b), t["pts_loss"][b], t["R_gt"][b], t["t_gt"][b], cfg, kind)
        z = latents(t["setting"][b])
        R, tr = model(x, t["act_feat"][b], z, act_world=t["action"][b], aux=aux_inputs(model, t, b))
        err = point_flow_loss(pts_loss, R, tr, R_gt, t_gt)
        objective = training_objective(err, true_flow_magnitude(pts_loss, R_gt, t_gt), floor).mean()
        loss = objective + cfg.latent_l2 * z.pow(2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        flow = err.mean()
        losses.append(flow.item())
        step[0] += 1
        scalar("train/point_flow_err_cm", 100 * flow.item())
        scalar("train/loss", loss.item())
        if cfg.figure_every and i % cfg.figure_every == 0:
            log_figure()

        if len(va_idx) and i % cfg.eval_every == 0:
            val_err = evaluate(model, latents, t, va_idx)
            scalar("val/point_flow_err_cm", 100 * val_err.mean().item())
            err = training_objective(val_err, val_mag, floor).mean().item()  # early stopping criterion
            if floor is not None:
                scalar("val/relative_objective", err)
            if err < best_err:
                best_err, since_best = err, 0
                best_state = ({k: v.clone() for k, v in model.state_dict().items()},
                              {k: v.clone() for k, v in latents.state_dict().items()})
            else:
                since_best += 1
                if since_best >= cfg.patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state[0])
        latents.load_state_dict(best_state[1])
    steps_run = i

    # validation error, overall and on the pushes where the object actually moved (> 5 mm);
    # "no motion" = error of always predicting that the object stays put (= how far it moved)
    val = evaluate(model, latents, t, va_idx)
    still = val_mag
    log_figure()  # final figure, with the restored best model

    return {
        "steps": steps_run,
        "train_err_cm": 100 * float(np.mean(losses[-100:])),
        "val_err_cm": 100 * val.mean().item(),
        "val_err_moved_cm": 100 * val[moved].mean().item() if moved.any() else float("nan"),
        # error as a fraction of how far the object moved (median over pushes that moved > 5 mm)
        "val_rel_err_moved": (val[moved] / still[moved]).median().item() if moved.any() else float("nan"),
        "val_no_motion_baseline_cm": 100 * still.mean().item(),
        "val_frac_moved": moved.float().mean().item(),
        "n_train": len(tr_idx),
        "n_val": len(va_idx),
    }


# ------------------------------------------------------------------ main
def main():
    cfg = parse_config()
    task = get_task(cfg.task)
    if task.name == "push_t" and cfg.iterations > 0:
        raise SystemExit("push_t: the MPC rounds need the T's coverage reward, which isn't built yet. "
                         "Run with --iterations 0 (random-push data + training) for now.")

    run_dir = Path(cfg.run_dir)
    if cfg.resume_from:
        assert run_dir.resolve() != Path(cfg.resume_from).resolve(), "write the resumed run to a new --run-dir"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    # physics settings, data, and the rollout counter (continued when resuming)
    ckpt, rollout = None, 0
    if cfg.resume_from:
        prev = Path(cfg.resume_from)
        pool = json.loads((prev / "physics_pool.json").read_text())
        buf = TransitionBuffer.load(prev / "dataset.pt", seed=cfg.seed)
        ckpt = torch.load(cfg.init_model or prev / "checkpoint.pt", weights_only=False)
        saved_kw = ckpt.get("model_kwargs") or {"encoder": ckpt.get("encoder", "pointnet")}
        want = model_kwargs(cfg)
        bad = {k: (saved_kw[k], want[k]) for k in saved_kw if k in want and saved_kw[k] != want[k]}
        assert not bad, f"checkpoint model differs from the requested one (saved, requested): {bad}"
        rollout = sum('"rollout"' in line for line in open(prev / "metrics.jsonl"))
        print(f"resuming from {prev}: {len(buf)} transitions, {len(pool)} settings, {rollout} rollouts done, "
              f"model from {cfg.init_model or prev / 'checkpoint.pt'}", flush=True)
    else:
        pool, _ = make_physics_pool(cfg)
        buf = TransitionBuffer(seed=cfg.seed)
    n_old = len(pool)
    if cfg.add_settings:
        extra_seed = cfg.seed + 1 + n_old  # different for every extension, never the test seed
        assert extra_seed != TEST_SEED
        extra, _ = make_physics_pool(cfg, seed=extra_seed, size=cfg.add_settings)
        pool = pool + extra
        print(f"added {cfg.add_settings} new physics settings (ids {n_old}-{len(pool) - 1})", flush=True)
    pool_t = pool_tensor(pool, task.physics_fields)
    (run_dir / "physics_pool.json").write_text(json.dumps(pool, indent=2))

    env = make_task_env(task, cfg.num_envs)
    dev = env.unwrapped.device

    model = DynamicsModel(**model_kwargs(cfg)).to(dev)
    latents = LatentTable(len(pool), cfg.latent_dim).to(dev)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        old = ckpt["latents"]["emb.weight"].to(dev)
        assert len(old) == n_old, f"checkpoint has {len(old)} latents but the pool has {n_old} settings"
        with torch.no_grad():
            latents.emb.weight[:n_old] = old
            latents.emb.weight[n_old:] = old.mean(0)  # new settings start at the mean latent
    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": latents.parameters(), "lr": cfg.latent_lr, "weight_decay": 0.0},
    ])
    ranges = dict(force=(cfg.min_force, cfg.max_force), duration=(cfg.min_duration, cfg.max_duration),
                  height=task.push_height, shape=task.shape, uniform_low=task_uniform_box(task)[0],
                  uniform_high=task_uniform_box(task)[1], line_width=task.line_width)
    random_sampler = ActionSampler(uniform_fraction=cfg.random_uniform_fraction, **ranges)
    mpc_sampler = ActionSampler(uniform_fraction=cfg.mpc_uniform_fraction, **ranges)
    # a new run writes a fresh log (a job restarted from scratch in the same directory, e.g. after
    # being requeued, would otherwise append to the previous attempt's records)
    log = open(run_dir / "metrics.jsonl", "w")

    def next_settings():
        counts = np.bincount(torch.cat(buf.data["setting"]).numpy(), minlength=len(pool)) if len(buf) else np.zeros(len(pool))
        return settings_for_rollout(counts, cfg.num_envs, rng)

    def save():
        torch.save({"model": model.state_dict(), "latents": latents.state_dict(), "config": asdict(cfg),
                    "model_kwargs": model_kwargs(cfg), "task": cfg.task, "encoder": cfg.encoder,
                    "physics_pool": pool}, run_dir / "checkpoint.pt")
        buf.save(run_dir / "dataset.pt", meta={"task": cfg.task, "config": asdict(cfg),
                                               "physics_fields": [k for k in PHYSICS_FIELDS if k in task.physics_fields]})
    tb = SummaryWriter(str(run_dir / "tb"))
    step = [0]  # global gradient step

    def emit(rec):
        """Print + metrics.jsonl + TensorBoard (training metrics at the gradient step,
        rollout metrics at the rollout index)."""
        rec["time"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)  # flush: show up immediately even when piped to tee
        log.write(json.dumps(rec) + "\n")
        log.flush()
        phase = rec["phase"]
        tag, x = ("val", step[0]) if "train" in phase else (f"rollout_{phase}", rec["rollout"])
        for k, v in rec.items():
            if isinstance(v, (int, float)) and k not in ("rollout", "iteration", "time") and math.isfinite(v):
                tb.add_scalar(f"{tag}/{k}", v, x)
        tb.flush()

    def random_policy(cloud, ids, goal, img=None):
        return random_sampler(cloud, 1)[:, 0]

    def mpc_policy(cloud, ids, goal, img=None):
        model.eval()
        with torch.no_grad():
            a, _ = random_shooting_mpc(model, cloud, latents(ids), goal, mpc_sampler, num_samples=cfg.mpc_samples,
                                       horizon=cfg.mpc_horizon, half_size=task.half_size)
        model.train()
        return a

    t0 = time.time()
    for k in range(cfg.init_rollouts):
        emit({"phase": "random", "rollout": rollout,
              **run_rollout(env, cfg, pool, pool_t, next_settings(), random_policy, buf, rollout, task)})
        rollout += 1
        if (k + 1) % 10 == 0:
            save()  # dataset so far (+ the untrained model): a stopped run can --resume-from it

    for it in range(cfg.iterations):
        emit({"phase": "train", "iteration": it, **train(model, latents, opt, buf, cfg, dev, tb, step)})
        save()
        for _ in range(cfg.rollouts_per_iter):
            emit({"phase": "mpc", "iteration": it, "rollout": rollout,
                  **run_rollout(env, cfg, pool, pool_t, next_settings(), mpc_policy, buf, rollout, task)})
            rollout += 1

    emit({"phase": "final_train", **train(model, latents, opt, buf, cfg, dev, tb, step, max_steps=cfg.final_train_steps)})
    save()
    tb.close()
    env.close()


if __name__ == "__main__":
    main()
