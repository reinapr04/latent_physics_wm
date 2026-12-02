"""Demo videos of test-time adaptation, one environment per video: probing, then planning.

Each video follows one environment with physics never seen in training, as [camera | map]:
the camera view beside a top-down map of the point cloud the model sees, where blue is the object
now, orange is where the model expects it after the push (with the predicted point flow), and
green is where it actually went (drawn once the push is over). Four phases, announced by banners:
  1. probing: --probes pushes; after every probe the latent is refitted on the probes so far, so
     the orange prediction closes in on the green outcome (probes after --probes-fitted are
     fast-forwarded). A bar chart under the map tracks the prediction error of every probe, grey
     with the mean latent vs. orange with the latent fitted on the probes so far. Probes use a
     gentler force range than the evaluation and point towards the middle of the table; an object
     that still ends up out of the arm's reach is re-centred before the next probe.
  2. planning with the mean latent (no adaptation): push the object to a goal with MPC
  3. planning with the latent fitted on --probes-fitted probes (4)
  4. planning with the latent fitted on all probes (16)
Phases 2-4 start from the same object position and goal, both where the arm can push in any
direction; an episode whose object gets out of reach ends there. A closing card sums up the three.

"Out of reach" means the gripper cannot get behind the object for the push it needs (towards the
middle while probing, towards the goal while planning): measured with scripts/reach_test.py, a
push makes contact only while its pre-contact point is within about 0.77 m of the arm's base.

Outputs (in --out): mpc_flow_env<i>.mp4 for every environment (1024 x 512 px).

    python scripts/flow_video.py --checkpoint runs/block/ensemble_wide --out demos/block_push_v2
    python scripts/flow_video.py --checkpoint runs/ball/ensemble_wide --out demos/roll_ball_v2
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from mani_skill.utils import sapien_utils  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from dynamics_model.data import TransitionBuffer  # noqa: E402
from dynamics_model.geometry import (  # noqa: E402
    TABLE_Z, action_features, action_frame, block_points, model_input, observed_cloud, pose_change,
    world_to_frame, world_transform_to_frame,
)
from dynamics_model.latent_inference import infer_latents  # noqa: E402
from env import PushPrimitiveConfig, get_task, make_push_env  # noqa: E402
from env.demo_push_primitive import _font  # noqa: E402
from env.observation import OBS_MODE, split_obs  # noqa: E402
from eval_mpc import load_model  # noqa: E402
from policy.mpc import ActionSampler, ProbeSampler, block_position, imagine_next_cloud, random_shooting_mpc  # noqa: E402
from train_dynamics import TEST_SEED, Config, make_physics_pool, task_defaults  # noqa: E402

TILE = 512  # px: camera tile and map are both TILE x TILE
PAPER = "#F7F6F1"
C = dict(table="#CFCAC0", before="#3F6AA8", pred="#E07A2F", actual="#2E9E5B", push="#16213A", goal="#D94A52", ink="#16213A")


class MapPanel:
    """Top-down map (world x-y) of one environment's observed cloud and the point flows, no axes."""

    def __init__(self, size=TILE, dpi=128):
        self.size = size
        self.fig = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi)
        self.fig.patch.set_facecolor(PAPER)
        self.ax = self.fig.add_axes([0.03, 0.10, 0.94, 0.74])
        self.ax_bar = self.fig.add_axes([0.12, 0.10, 0.85, 0.17])
        self.title = self.fig.text(0.04, 0.955, "", fontsize=11.5, fontweight="bold", color=C["ink"], va="top")
        self.sub = self.fig.text(0.04, 0.9, "", fontsize=9.5, color="#44506A", va="top")
        self.rng = np.random.default_rng(0)

    def render(self, window, goal, goal_radius, cloud, action, pred, actual, title, sub, bars=None, bar_total=16,
               max_arrows=12):
        """cloud, pred, actual: (N, 3) world, corresponded by index (actual may be None); action (7,)
        world; window = (cx, cy, half). bars = (errors with the mean latent, errors with the latent so
        far) in cm per probe done so far: draws the bar chart under the map. Returns (size, size, 3)."""
        ax = self.ax
        ax.cla()
        ax.set_facecolor(PAPER)
        if bars is None:
            self.ax_bar.set_visible(False)
            ax.set_position([0.03, 0.10, 0.94, 0.74])
        else:
            ax.set_position([0.03, 0.38, 0.94, 0.48])
            self.ax_bar.set_visible(True)
            self.ax_bar.set_position([0.12, 0.145, 0.85, 0.16])
            self._bars(*bars, total=bar_total)
        cx, cy, half = window
        raised = cloud[:, 2] > TABLE_Z
        table = cloud[~raised]
        ridx = np.nonzero(raised)[0]
        if len(ridx):
            _, u = np.unique(cloud[ridx], axis=0, return_index=True)  # object points repeat to fill slots
            ridx = ridx[u]
        ax.scatter(table[:, 0], table[:, 1], s=5, c=C["table"], linewidths=0)
        if goal is not None:
            ax.add_patch(Circle(goal, 0.1, fc=C["goal"], ec=C["goal"], alpha=0.16, lw=1.5))
            ax.add_patch(Circle(goal, goal_radius, fc="none", ec=C["goal"], lw=1.5))
        if len(ridx):
            obj, pf = cloud[ridx], pred[ridx]
            sel = self.rng.choice(len(ridx), min(max_arrows, len(ridx)), replace=False)
            ax.scatter(pf[:, 0], pf[:, 1], s=16, c=C["pred"], linewidths=0)
            d = pf[sel] - obj[sel]
            ax.quiver(obj[sel, 0], obj[sel, 1], d[:, 0], d[:, 1], color=C["pred"], angles="xy", scale_units="xy",
                      scale=1, width=0.006, alpha=0.9)
            if actual is not None:
                ac = actual[ridx]
                ax.scatter(ac[:, 0], ac[:, 1], s=16, c=C["actual"], linewidths=0)
                d = ac[sel] - obj[sel]
                ax.quiver(obj[sel, 0], obj[sel, 1], d[:, 0], d[:, 1], color=C["actual"], angles="xy", scale_units="xy",
                          scale=1, width=0.006, alpha=0.9)
            ax.scatter(obj[:, 0], obj[:, 1], s=16, c=C["before"], linewidths=0)
        p, dv = action[:2], action[3:5]
        ax.annotate("", xy=(p[0], p[1]), xytext=(p[0] - 0.07 * dv[0], p[1] - 0.07 * dv[1]),
                    arrowprops=dict(arrowstyle="-|>", color=C["push"], lw=2.5))
        ax.plot(p[0], p[1], "o", ms=4.5, c=C["push"])
        x1, y = cx + half - 0.02, cy - half + 0.02  # 10 cm scale bar
        ax.plot([x1 - 0.1, x1], [y, y], color=C["ink"], lw=2)
        ax.text(x1 - 0.05, y + 0.008, "10 cm", ha="center", fontsize=8.5, color=C["ink"])
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.axis("off")
        for lg in list(self.fig.legends):
            lg.remove()
        keys = [("before", "object now"), ("pred", "predicted")] + ([("actual", "actual")] if actual is not None else [])
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=C[k], markersize=9, label=l) for k, l in keys]
        self.fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.0),
                        handletextpad=0.2, columnspacing=1.2)
        self.title.set_text(title)
        self.sub.set_text(sub)
        self.fig.canvas.draw()
        img = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = np.asarray(Image.fromarray(img).resize((self.size, self.size)))
        return img


def _bars_impl(self, em, ef, total):
    ax = self.ax_bar
    ax.cla()
    ax.set_facecolor(PAPER)
    x = np.arange(1, len(em) + 1)
    ax.bar(x - 0.2, em, width=0.38, color="#B8B3A8", linewidth=0)
    xf = np.array([i + 1 for i, v in enumerate(ef) if v is not None])
    vf = [v for v in ef if v is not None]
    if len(xf):
        ax.bar(xf + 0.2, vf, width=0.38, color=C["pred"], linewidth=0)
    ax.set_xlim(0.3, total + 0.7)
    ax.set_xticks([1, 4, 8, 12, 16] if total >= 16 else list(range(1, total + 1)))
    ax.set_ylim(0, max(3.0, 1.15 * max(list(em) + vf)) if len(em) else 3.0)
    ax.tick_params(labelsize=7.5, length=2)
    ax.set_ylabel("error (cm)", fontsize=8, labelpad=2)
    ax.set_title("error per probe:  grey = mean latent,  orange = latent fitted so far",
                 fontsize=7, loc="left", color="#44506A", pad=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


MapPanel._bars = _bars_impl


BASE_XY = (-0.615, 0.0)  # m, the arm's base
R_REACH = 0.77  # m, farthest pre-contact point the gripper reaches (scripts/reach_test.py)
GRIP = 0.06  # m, pre-contact gap: standoff + pusher radius + margin
R_ANY = 0.70  # m, object positions the arm can push in any direction (R_REACH - GRIP - object size)


def out_of_reach(p, target_xy, half):
    """(n,) bool: the object (p (n, 3) world) is off the table, or the gripper cannot get behind it
    for a push towards target_xy (n, 2)."""
    d = target_xy - p[:, :2]
    d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6)
    q = p[:, :2] - (half + GRIP) * d  # where the fingertips must start
    base = torch.tensor(BASE_XY, device=p.device)
    return (p[:, 2] < 0) | ((q - base).norm(dim=1) > R_REACH)


def reachable_goals(start_xy, dist_range, gen, y_max=0.18, x_min=-0.25):
    """Goals within dist_range of the start where the arm can still push in any direction."""
    base = torch.tensor(BASE_XY)
    goals = torch.empty_like(start_xy)
    for i, st in enumerate(start_xy):
        goals[i] = torch.tensor([0.0, 0.0])
        for _ in range(500):
            ang = torch.rand((), generator=gen) * 2 * math.pi
            d = dist_range[0] + torch.rand((), generator=gen) * (dist_range[1] - dist_range[0])
            g = st + d * torch.stack([torch.cos(ang), torch.sin(ang)])
            if g[0] >= x_min and abs(g[1]) <= y_max and (g - base).norm() <= R_ANY:
                goals[i] = g
                break
    return goals


def tile_text(frame, line1, line2, f1, f2):
    """Two lines of text on a translucent band at the top of a camera frame."""
    img = Image.fromarray(frame).convert("RGBA")
    band = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(band).rectangle([0, 0, img.width, f1.size + f2.size + 26], fill=(0, 0, 0, 165))
    img = Image.alpha_composite(img, band)
    d = ImageDraw.Draw(img)
    d.text((14, 8), line1, font=f1, fill=(255, 255, 255))
    d.text((14, 14 + f1.size), line2, font=f2, fill=(255, 230, 120))
    return np.asarray(img.convert("RGB"))


def overlay(frame, lines, fonts):
    """Dim the whole frame and write centred lines over it (phase banners, closing card)."""
    img = Image.fromarray(frame).convert("RGBA")
    img = Image.alpha_composite(img, Image.new("RGBA", img.size, (10, 14, 30, 178)))
    d = ImageDraw.Draw(img)
    y = img.height // 2 - sum(f.size + 16 for f in fonts) // 2
    for k, (text, f) in enumerate(zip(lines, fonts)):
        w = d.textlength(text, font=f)
        d.text(((img.width - w) / 2, y), text, font=f, fill=(255, 255, 255) if k == 0 else (255, 230, 120))
        y += f.size + 16
    return np.asarray(img.convert("RGB"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="checkpoint file or ensemble directory")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--num-envs", type=int, default=4, help="environments with unseen physics (one video each)")
    ap.add_argument("--seed", type=int, default=TEST_SEED)
    ap.add_argument("--probes", type=int, default=16, help="probing pushes per environment")
    ap.add_argument("--probes-fitted", type=int, default=4, help="probes of the 'fitted' condition; later probes are fast-forwarded")
    ap.add_argument("--probe-force-max", type=float, default=None,
                    help="N; gentler than the evaluation so the object stays in reach (default: ball 2.0, block 3.0)")
    ap.add_argument("--fit-steps", type=int, default=200)
    ap.add_argument("--max-pushes", type=int, default=6, help="MPC pushes per planning episode")
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--success-radius", type=float, default=0.02)
    ap.add_argument("--uniform-fraction", type=float, default=0.1)
    ap.add_argument("--stride", type=int, default=3, help="keep every n-th control step of a push")
    ap.add_argument("--ff-stride", type=int, default=12, help="stride of the fast-forwarded probes")
    ap.add_argument("--hold", type=int, default=30, help="frames showing the outcome after a push")
    ap.add_argument("--ff-hold", type=int, default=6)
    ap.add_argument("--banner", type=int, default=50, help="frames of each phase banner")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--task", default=None)
    args = ap.parse_args()
    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, z_mean, files, ck_task = load_model(args.checkpoint, "cpu")
    task = get_task(args.task or ck_task)
    cfg = Config(seed=args.seed, num_envs=args.num_envs, pool_size=args.num_envs, task=task.name, **task_defaults(task))
    pool, pool_t = make_physics_pool(cfg)
    n = cfg.num_envs
    env = make_push_env(num_envs=n, obs_mode=OBS_MODE, task=task,
                        push_config=PushPrimitiveConfig(phase_timeout=2.0, record_envs=n, record_frames=True),
                        render_mode="rgb_array",
                        human_render_camera_configs=dict(width=TILE, height=TILE,
                                                         pose=sapien_utils.look_at([0.45, 0.45, 0.6], [0.05, 0.0, 0.0])))
    u = env.unwrapped
    dev = u.device
    model, z_mean = model.to(dev), z_mean.to(dev)
    assert model.input_kind == "points", "flow videos are for point-cloud models"
    print(f"task {task.name}; model: {len(files)} checkpoint(s); {n} environments", flush=True)

    u.set_physics(pool)
    obs, _ = env.reset(seed=args.seed, options={"reconfigure": True})
    seg_ids = torch.tensor([o.per_scene_id for o in u.obj._objs], device=dev)
    ids_t = torch.arange(n, device=dev)
    pool_t = pool_t.to(dev)
    phys = {k: v.cpu() for k, v in u.block_physics.items()}
    f_big, f_small, f_banner, f_banner2 = _font(20), _font(16), _font(34), _font(20)
    panel = MapPanel()
    import imageio
    writers = [imageio.get_writer(str(out / f"mpc_flow_env{i}.mp4"), fps=args.fps, macro_block_size=8) for i in range(n)]
    z_mean_n = z_mean.expand(n, -1).clone()
    buf = TransitionBuffer(val_fraction=0.0, seed=args.seed)
    obj_name = "ball" if task.shape == "sphere" else "block"

    def emit(i, cam, pan, lines=None, fonts=None, times=1):
        frame = np.concatenate([cam, pan], axis=1)
        if lines:
            frame = overlay(frame, lines, fonts)
        for _ in range(times):
            writers[i].append_data(frame)

    def fit_latent(k):
        data = buf.tensors(dev)
        env_of = data["setting"]
        idx = torch.cat([(env_of == e).nonzero().flatten()[:k] for e in range(n)])
        sub = {key: data[key][idx] for key in [model.input_key, "act_feat", "pts_loss", "R_gt", "t_gt", "action"]}
        z = infer_latents(model, sub, env_of[idx], n, z_mean, steps=args.fit_steps, lr=cfg.latent_lr, l2=cfg.latent_l2)
        has = torch.bincount(env_of[idx], minlength=n) > 0
        return torch.where(has[:, None], z, z_mean.expand(n, -1))

    def true_motion(p0, q0, p1, q1):
        if task.rotation:
            return pose_change(p0, q0, p1, q1)
        return torch.eye(3, device=dev).expand(n, 3, 3), p1 - p0

    # ---------------------------------------------------------------- 1. probing
    f_max = args.probe_force_max or (2.0 if task.shape == "sphere" else min(3.0, cfg.max_force))
    probe = ProbeSampler(shape=task.shape, height=task.probe_height, force=(0.3, f_max),
                         duration=(cfg.min_duration + 0.1, cfg.max_duration), direction_noise=math.pi / 4)
    z_sofar, z_fitted = z_mean_n, {}
    hist_mean, hist_fit = [[] for _ in range(n)], [[] for _ in range(n)]  # per-probe errors, cm
    middle = torch.tensor([0.05, 0.0])
    print(f"probing: {args.probes} pushes per environment ...", flush=True)
    for j in range(args.probes):
        obs, _ = split_obs(obs, env)
        cloud, n_obs = observed_cloud(obs, cfg.n_in, cfg.table_points)
        loss_pts, valid_loss = block_points(obs, seg_ids, cfg.n_loss)
        a = probe(cloud, 1)[:, 0]
        with torch.no_grad():
            pred = imagine_next_cloud(model, cloud, a, z_sofar)
            pred_mean = imagine_next_cloud(model, cloud, a, z_mean_n)
        pred_xy = block_position(pred, task.half_size)[:, :2]
        pred_xy_mean = block_position(pred_mean, task.half_size)[:, :2]
        p0, q0 = u.obj.pose.p.clone(), u.obj.pose.q.clone()
        obs, _, _, _, info = env.step(a)
        p1, q1 = u.obj.pose.p.clone(), u.obj.pose.q.clone()
        R, t = true_motion(p0, q0, p1, q1)
        origin, R_a = action_frame(a)  # store the transition exactly as train_dynamics.run_rollout does
        R_f, t_f = world_transform_to_frame(R, t, origin, R_a)
        keep = (n_obs >= 10) & valid_loss & (p0[:, 2] > 0) & (p1[:, 2] > 0) & torch.isfinite(t_f).all(-1)
        buf.add(pts_in=model_input(cloud, a)[keep], pts_loss=world_to_frame(loss_pts, origin, R_a)[keep],
                act_feat=action_features(a)[keep], R_gt=R_f[keep], t_gt=t_f[keep], setting=ids_t[keep],
                action=a[keep], physics=pool_t[ids_t][keep], made_contact=info["push"]["made_contact"][keep])
        actual = cloud @ R.transpose(-1, -2) + t[:, None]
        err = (pred_xy - p1[:, :2]).norm(dim=1)
        err_mean = (pred_xy_mean - p1[:, :2]).norm(dim=1)
        stray = out_of_reach(p1, middle.to(dev).expand(n, 2), task.half_size)  # can the next probe reach it?
        cl, af, pf, ac = (x.cpu().numpy() for x in (cloud, a, pred, actual))
        frames = info["push"]["frames"]  # (steps, n, H, W, 3)
        fast = j >= args.probes_fitted
        stride, hold = (args.ff_stride, args.ff_hold) if fast else (args.stride, args.hold)
        with_z = f"latent from {j} probe{'s' if j != 1 else ''}" if j else "mean latent, no probes yet"
        for i in range(n):
            c = (p0[i, :2] + p1[i, :2]).cpu() / 2
            win = (float(c[0]), float(c[1]), max(0.16, 0.6 * float((p1[i, :2] - p0[i, :2]).norm()) + 0.05))
            title = f"Probe {j + 1} of {args.probes}" + ("  (fast forward)" if fast else "")
            before = (list(hist_mean[i]), list(hist_fit[i]))
            pan_pred = panel.render(win, None, args.success_radius, cl[i], af[i], pf[i], None, title,
                                    f"prediction with the {with_z}", bars=before, bar_total=args.probes)
            hist_mean[i].append(100 * float(err_mean[i]))
            hist_fit[i].append(100 * float(err[i]) if j else None)
            pan_out = panel.render(win, None, args.success_radius, cl[i], af[i], pf[i], ac[i], title,
                                   f"prediction error {100 * err[i]:.1f} cm" + (f"  (mean latent: {100 * err_mean[i]:.1f} cm)" if j else ""),
                                   bars=(hist_mean[i], hist_fit[i]), bar_total=args.probes)
            line1 = f"1  Probing  -  push {j + 1} of {args.probes}"
            if j == 0:
                first = tile_text(frames[0, i].numpy(), line1, "pushing ...", f_big, f_small)
                sub = f"this {obj_name}: mass {phys['mass'][i]:.2f} kg, friction {phys['static_friction'][i]:.2f}"
                if task.shape == "sphere":
                    sub += f", damping {phys['linear_damping'][i]:.1f}"
                emit(i, first, pan_pred, [f"1  Probing: {args.probes} pushes to identify the physics", sub,
                                          "(the model is never told these values)"], [f_banner, f_banner2, f_banner2], args.banner)
            for s in range(0, frames.shape[0], stride):
                emit(i, tile_text(frames[s, i].numpy(), line1, "pushing ...", f_big, f_small), pan_pred)
            note = f"latent refitted on {j + 1} probe{'s' if j else ''}" + ("  -  object out of reach, re-centred" if stray[i] else "")
            emit(i, tile_text(frames[-1, i].numpy(), line1, note, f_big, f_small), pan_out, times=hold)
        if stray.any():  # put strayed objects back in the middle of the table (physics unchanged)
            xy = p1[:, :2].cpu().clone()
            xy[stray.cpu()] = middle
            obs, _ = env.reset(seed=args.seed + 1 + j, options={"block_xy": xy, "goal_xy": u.goal_region.pose.p[:, :2].cpu()})
        z_sofar = fit_latent(j + 1)
        if j + 1 == args.probes_fitted:
            z_fitted[args.probes_fitted] = z_sofar
        print(f"probe {j + 1:2d}: prediction error (cm) " + " ".join(f"{100 * e:4.1f}" for e in err.tolist()), flush=True)
    z_fitted[args.probes] = z_sofar
    late = slice(args.probes_fitted, args.probes)  # probes after the 'fitted' condition's: a held-out-ish comparison
    for i in range(n):
        m = float(np.mean(hist_mean[i][late]))
        f = float(np.mean([v for v in hist_fit[i][late] if v is not None]))
        last = tile_text(frames[-1, i].numpy(), f"1  Probing done", f"latent fitted on {args.probes} probes", f_big, f_small)
        emit(i, last, panel.render(win, None, args.success_radius, cl[i], af[i], pf[i], ac[i], f"Probing done",
                                   "", bars=(hist_mean[i], hist_fit[i]), bar_total=args.probes),
             [f"Probing done: latent fitted on {args.probes} pushes",
              f"error on probes {args.probes_fitted + 1}-{args.probes}: {f:.1f} cm with the fitted latent",
              f"vs {m:.1f} cm with the mean latent"], [f_banner, f_banner2, f_banner2], args.banner + 20)
        print(f"env{i}: error on probes {args.probes_fitted + 1}-{args.probes}: fitted {f:.1f} cm, mean latent {m:.1f} cm")
    print(f"stored {len(buf)} probe transitions", flush=True)

    # ---------------------------------------------------------------- 2. planning, three latents
    sampler = ActionSampler(uniform_fraction=args.uniform_fraction, force=(cfg.min_force, cfg.max_force),
                            duration=(cfg.min_duration, cfg.max_duration), height=task.push_height, shape=task.shape)
    idle = torch.tensor([-0.25, 0.35, 0.15, 0.0, 1.0, 0.2, 0.3], device=dev)
    gen = torch.Generator().manual_seed(args.seed)
    start_xy = torch.stack([torch.rand(n, generator=gen) * 0.18 - 0.24, torch.rand(n, generator=gen) * 0.2 - 0.1], 1)
    goal_cpu = reachable_goals(start_xy, (task.goal_dist[0], min(task.goal_dist[1], 0.22)), gen)
    goal = goal_cpu.to(dev)
    windows = [(float(c[0]), float(c[1]), max(0.17, 0.6 * float((start_xy[i] - goal_cpu[i]).norm()) + 0.05))
               for i, c in enumerate((start_xy + goal_cpu) / 2)]
    conditions = [("mean latent (no probes)", "mean latent", z_mean_n),
                  (f"latent from {args.probes_fitted} probes", f"latent from {args.probes_fitted} probes", z_fitted[args.probes_fitted]),
                  (f"latent from {args.probes} probes", f"latent from {args.probes} probes", z_fitted[args.probes])]
    outcomes = {i: [] for i in range(n)}
    last_cam, last_pan = [None] * n, [None] * n
    for k, (name, short, z) in enumerate(conditions, start=2):
        torch.manual_seed(args.seed)  # same MPC randomness for every condition
        obs, _ = env.reset(seed=args.seed, options={"block_xy": start_xy, "goal_xy": goal_cpu})
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        lost = torch.zeros(n, dtype=torch.bool, device=dev)  # episode ended with the object out of reach
        pushes_used = torch.full((n,), args.max_pushes, device=dev)
        for step in range(args.max_pushes):
            obs, _ = split_obs(obs, env)
            cloud, _ = observed_cloud(obs, cfg.n_in, cfg.table_points)
            a, _ = random_shooting_mpc(model, cloud, z, goal, sampler, num_samples=args.samples, horizon=1,
                                       goal_radius=args.success_radius, half_size=task.half_size)
            with torch.no_grad():
                pred = imagine_next_cloud(model, cloud, a, z)
            pred_xy = block_position(pred, task.half_size)[:, :2]
            a_exec = torch.where(done[:, None], idle.expand(n, -1), a)
            was_done = done.clone()
            p0, q0 = u.obj.pose.p.clone(), u.obj.pose.q.clone()
            pred_d = (pred_xy - goal).norm(dim=1)
            obs, _, _, _, info = env.step(a_exec)
            p1, q1 = u.obj.pose.p.clone(), u.obj.pose.q.clone()
            dist = (p1[:, :2] - goal).norm(dim=1)
            off = p1[:, 2] < 0
            oor = out_of_reach(p1, goal, task.half_size)  # can the arm still push it towards the goal?
            newly = ~done & ((dist < args.success_radius) | oor)
            lost |= newly & oor & ~(dist < args.success_radius)
            pushes_used[newly] = step + 1
            done |= newly
            R, t = true_motion(p0, q0, p1, q1)
            actual = cloud @ R.transpose(-1, -2) + t[:, None]
            cl, af, pf, ac = (x.cpu().numpy() for x in (cloud, a, pred, actual))
            frames = info["push"]["frames"]
            for i in range(n):
                if was_done[i]:
                    continue
                g = goal_cpu[i].numpy()
                title = f"Push {step + 1}  -  {short}"
                pan_pred = panel.render(windows[i], g, args.success_radius, cl[i], af[i], pf[i], None, title,
                                        f"model expects to end {100 * pred_d[i]:.1f} cm from the goal")
                pan_out = panel.render(windows[i], g, args.success_radius, cl[i], af[i], pf[i], ac[i], title,
                                       f"ended {100 * dist[i]:.1f} cm from the goal (predicted {100 * pred_d[i]:.1f})")
                line1 = f"{k}  Planning: {short}"
                if step == 0:
                    first = tile_text(frames[0, i].numpy(), line1, "pushing ...", f_big, f_small)
                    emit(i, first, pan_pred, [f"{k}  Planning with the {name}", "same start and goal every time"],
                         [f_banner, f_banner2], args.banner)
                for s in range(0, frames.shape[0], args.stride):
                    emit(i, tile_text(frames[s, i].numpy(), line1, f"push {step + 1}, pushing ...", f_big, f_small), pan_pred)
                status = ("reached the goal" if dist[i] < args.success_radius else
                          "fell off the table" if off[i] else "out of the arm's reach" if oor[i]
                          else f"{100 * dist[i]:.1f} cm from the goal")
                last_cam[i] = tile_text(frames[-1, i].numpy(), line1, f"push {step + 1}: {status}", f_big, f_small)
                last_pan[i] = pan_out
                emit(i, last_cam[i], pan_out, times=args.hold)
            print(f"{short:22s} push {step + 1}: dist to goal (cm) " + " ".join(f"{100 * d:5.1f}" for d in dist.tolist()), flush=True)
            if done.all():
                break
        p = u.obj.pose.p
        dist = (p[:, :2] - goal).norm(dim=1)
        for i in range(n):
            if p[i, 2] < 0:
                res = "fell off the table"
            elif lost[i]:
                res = f"not reached: out of the arm's reach after {int(pushes_used[i])} push{'es' if pushes_used[i] > 1 else ''}"
            elif dist[i] < args.success_radius:
                res = f"reached the goal in {int(pushes_used[i])} push{'es' if pushes_used[i] > 1 else ''}"
            else:
                res = f"not reached, {100 * dist[i]:.1f} cm away after {args.max_pushes} pushes"
            outcomes[i].append((short, res))
            emit(i, last_cam[i], last_pan[i], times=args.hold)
    for i in range(n):
        lines = ["This environment, three latents:"] + [f"{s}: {r}" for s, r in outcomes[i]]
        emit(i, last_cam[i], last_pan[i], lines, [f_banner, f_banner2, f_banner2, f_banner2], 3 * args.banner)
        writers[i].close()
    env.close()
    for i in range(n):
        print(f"env{i}: " + "; ".join(f"{s}: {r}" for s, r in outcomes[i]))
    print(f"videos: {out}/mpc_flow_env0..{n - 1}.mp4  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
