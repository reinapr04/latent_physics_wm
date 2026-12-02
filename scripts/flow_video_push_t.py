"""Push-T probing videos with the model's point flow: one video per chosen environment.

The probing phase of eval_mpc_push_t.py (same seed, physics pool and probe sampler, so the same 32
test settings and the same probes), shown as [camera | map]: the camera beside a top-down map of
the point cloud the model sees. Blue is the T now, orange is where the model expects it after the
push (with the predicted point flow), green is where it actually went (drawn once the push is
over). After every probe the latent is refitted on the probes so far, so the orange prediction
closes in on the green outcome. A bar chart under the map tracks every probe's prediction error
(mean distance between predicted and actual T points): grey with the mean latent, orange with
the latent fitted on the probes so far. Probes after --probes-normal are fast-forwarded; a
closing banner gives the averages over the later probes.

The map, bar chart and captions are adapted from scripts/flow_video.py on the dev-prayuj branch.

    python scripts/flow_video_push_t.py --checkpoint runs/push_t_ensemble --env-ids 13 6 --out demos/push_t_mpc
"""

from __future__ import annotations

import argparse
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
from mani_skill.utils import sapien_utils  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from dynamics_model.data import TransitionBuffer  # noqa: E402
from dynamics_model.geometry import (  # noqa: E402
    TABLE_Z, action_features, action_frame, block_points, model_input, observed_cloud, pose_change, world_to_frame,
    world_transform_to_frame,
)
from dynamics_model.latent_inference import infer_latents  # noqa: E402
from env.demo_push_primitive import _font  # noqa: E402
from env.push_t import WORKSPACE, PushTPrimitiveConfig, make_push_t_env  # noqa: E402
from eval_mpc import load_model  # noqa: E402
from policy.mpc import ProbeSampler, predict_motion  # noqa: E402
from train_dynamics import TASK_DEFAULTS, TEST_SEED, Config, make_physics_pool, task_spec  # noqa: E402

TILE = 512  # px: camera tile and map are both TILE x TILE
PAPER = "#F7F6F1"
C = dict(table="#CFCAC0", before="#3F6AA8", pred="#E07A2F", actual="#2E9E5B", push="#16213A", ink="#16213A")


class MapPanel:
    """Top-down map (world x-y) of one environment's observed cloud and the point flows, no axes,
    with the per-probe error bar chart underneath."""

    def __init__(self, size=TILE, dpi=128):
        self.size = size
        self.fig = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi)
        self.fig.patch.set_facecolor(PAPER)
        self.ax = self.fig.add_axes([0.03, 0.36, 0.94, 0.50])
        self.ax_bar = self.fig.add_axes([0.12, 0.10, 0.85, 0.17])
        self.title = self.fig.text(0.04, 0.955, "", fontsize=11.5, fontweight="bold", color=C["ink"], va="top")
        self.sub = self.fig.text(0.04, 0.9, "", fontsize=9.5, color="#44506A", va="top")
        self.rng = np.random.default_rng(0)

    def render(self, window, cloud, action, pred, actual, title, sub, bars, bar_total, max_arrows=14):
        """cloud, pred, actual: (N, 3) world, corresponded by index (actual may be None); action (7,)
        world; window = (cx, cy, half); bars = (errors with the mean latent, errors with the latent
        so far) in cm per probe so far. Returns (size, size, 3) uint8."""
        ax = self.ax
        ax.cla()
        ax.set_facecolor(PAPER)
        self._bars(*bars, total=bar_total)
        cx, cy, half = window
        raised = cloud[:, 2] > TABLE_Z
        table = cloud[~raised]
        ridx = np.nonzero(raised)[0]
        if len(ridx):
            _, uniq = np.unique(cloud[ridx], axis=0, return_index=True)  # object points repeat to fill slots
            ridx = ridx[uniq]
        ax.scatter(table[:, 0], table[:, 1], s=5, c=C["table"], linewidths=0)
        if len(ridx):
            obj, pf = cloud[ridx], pred[ridx]
            sel = self.rng.choice(len(ridx), min(max_arrows, len(ridx)), replace=False)
            ax.scatter(pf[:, 0], pf[:, 1], s=6, c=C["pred"], linewidths=0)
            d = pf[sel] - obj[sel]
            ax.quiver(obj[sel, 0], obj[sel, 1], d[:, 0], d[:, 1], color=C["pred"], angles="xy", scale_units="xy",
                      scale=1, width=0.006, alpha=0.9)
            if actual is not None:
                ac = actual[ridx]
                ax.scatter(ac[:, 0], ac[:, 1], s=6, c=C["actual"], linewidths=0)
                d = ac[sel] - obj[sel]
                ax.quiver(obj[sel, 0], obj[sel, 1], d[:, 0], d[:, 1], color=C["actual"], angles="xy",
                          scale_units="xy", scale=1, width=0.006, alpha=0.9)
            ax.scatter(obj[:, 0], obj[:, 1], s=6, c=C["before"], linewidths=0)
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
        keys = [("before", "T now"), ("pred", "predicted")] + ([("actual", "actual")] if actual is not None else [])
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=C[k], markersize=9, label=l) for k, l in keys]
        self.fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9.5, frameon=False,
                        bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=1.2)
        self.title.set_text(title)
        self.sub.set_text(sub)
        self.fig.canvas.draw()
        img = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = np.asarray(Image.fromarray(img).resize((self.size, self.size)))
        return img

    def _bars(self, em, ef, total):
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
                     fontsize=7.5, loc="left", color="#44506A", pad=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)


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
    """Dim the whole frame and write centred lines over it (banners)."""
    img = Image.fromarray(frame).convert("RGBA")
    img = Image.alpha_composite(img, Image.new("RGBA", img.size, (10, 14, 30, 178)))
    d = ImageDraw.Draw(img)
    y = img.height // 2 - sum(f.size + 16 for f in fonts) // 2
    for k, (text, f) in enumerate(zip(lines, fonts)):
        w = d.textlength(text, font=f)
        d.text(((img.width - w) / 2, y), text, font=f, fill=(255, 255, 255) if k == 0 else (255, 230, 120))
        y += f.size + 16
    return np.asarray(img.convert("RGB"))


@torch.no_grad()
def predicted_cloud(model, cloud, a, z):
    """The cloud with the predicted rigid motion applied to the raised points (the T)."""
    R, t = predict_motion(model, cloud, a, z)
    moved = cloud @ R.transpose(-1, -2) + t[:, None]
    return torch.where((cloud[..., 2] > TABLE_Z)[..., None], moved, cloud)


def flow_error(pred, actual, cloud):
    """Mean distance (m) between predicted and actual positions of the T's points, (B,)."""
    raised = (cloud[..., 2] > TABLE_Z).float()
    return ((pred - actual).norm(dim=-1) * raised).sum(1) / raised.sum(1).clamp_min(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="runs/push_t_ensemble", help="checkpoint file or ensemble directory")
    ap.add_argument("--env-ids", type=int, nargs="+", default=[13, 6], help="environments to make videos of")
    ap.add_argument("--out", default="demos/push_t_mpc")
    ap.add_argument("--num-envs", type=int, default=32, help="as in eval_mpc_push_t.py (keeps the same test settings)")
    ap.add_argument("--seed", type=int, default=TEST_SEED)
    ap.add_argument("--probes", type=int, default=16)
    ap.add_argument("--probes-normal", type=int, default=4, help="probes shown at normal speed; later ones fast-forward")
    ap.add_argument("--fit-steps", type=int, default=200)
    ap.add_argument("--stride", type=int, default=3, help="keep every n-th control step of a push")
    ap.add_argument("--ff-stride", type=int, default=12, help="stride of the fast-forwarded probes")
    ap.add_argument("--hold", type=int, default=30, help="frames showing the outcome after a push")
    ap.add_argument("--ff-hold", type=int, default=8)
    ap.add_argument("--banner", type=int, default=50, help="frames of each banner")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = args.env_ids

    # the same setup as eval_mpc_push_t.py's probing, so the probes are the same
    cfg = Config(task="push_t", **TASK_DEFAULTS["push_t"], seed=args.seed, num_envs=args.num_envs,
                 pool_size=args.num_envs)
    task = task_spec("push_t")
    pool, pool_t = make_physics_pool(cfg)
    n = cfg.num_envs
    env = make_push_t_env(num_envs=n, obs_mode="pointcloud",
                          push_config=PushTPrimitiveConfig(record_frames=True, record_env_ids=tuple(ids)),
                          render_mode="rgb_array", human_render_camera_configs=dict(
                              width=TILE, height=TILE, pose=sapien_utils.look_at([0.3, 0.2, 0.6], [-0.15, -0.05, 0.0])))
    u = env.unwrapped
    dev = u.device
    model, z_mean, files = load_model(args.checkpoint, dev)
    print(f"model: {len(files)} checkpoint(s); videos of envs {ids}", flush=True)
    probe = ProbeSampler(height=task.height, force=(cfg.min_force, cfg.max_force),
                         duration=(cfg.min_duration, cfg.max_duration), lateral=0.03,
                         middle=(-0.15, -0.05), near_middle=0.08, line_width=task.line_width)

    # as run_rollout(env, cfg with pushes_per_rollout=probes, pool, pool_t, arange(n), probe, buf, 0)
    torch.manual_seed(args.seed)
    u.set_physics([pool[i] for i in range(n)])
    obs, _ = env.reset(seed=cfg.seed * 100_000, options={"reconfigure": True})
    seg_ids = torch.tensor([o.per_scene_id for o in u.tee._objs], device=dev)
    ids_t = torch.arange(n, device=dev)
    phys = {k: v.cpu() for k, v in u.tee_physics.items()}
    buf = TransitionBuffer(val_fraction=0.0, seed=args.seed)
    z_mean_n = z_mean.expand(n, -1).clone()

    def fit_latent(k):
        data = buf.tensors(dev)
        env_of = data["setting"]
        idx = torch.cat([(env_of == e).nonzero().flatten()[:k] for e in range(n)])
        sub = {key: data[key][idx] for key in ["pts_in", "act_feat", "pts_loss", "R_gt", "t_gt"]}
        z = infer_latents(model, sub, env_of[idx], n, z_mean, steps=args.fit_steps, lr=cfg.latent_lr, l2=cfg.latent_l2)
        has = torch.bincount(env_of[idx], minlength=n) > 0
        return torch.where(has[:, None], z, z_mean_n)

    import imageio
    writers = {i: imageio.get_writer(str(out / f"probe_flow_env{i}.mp4"), fps=args.fps, macro_block_size=8) for i in ids}
    f_big, f_small, f_banner, f_banner2 = _font(20), _font(16), _font(30), _font(19)
    panel = MapPanel()

    def emit(i, cam, pan, lines=None, fonts=None, times=1):
        frame = np.concatenate([cam, pan], axis=1)
        if lines:
            frame = overlay(frame, lines, fonts)
        for _ in range(times):
            writers[i].append_data(frame)

    z_sofar = z_mean_n
    hist_mean, hist_fit = {i: [] for i in ids}, {i: [] for i in ids}
    wins = {}
    for j in range(args.probes):
        cloud, n_obs = observed_cloud(obs, cfg.n_in, cfg.table_points, WORKSPACE)
        loss_pts, valid_loss = block_points(obs, seg_ids, cfg.n_loss)
        a = probe(cloud, 1)[:, 0]
        pred = predicted_cloud(model, cloud, a, z_sofar)
        pred_mean = predicted_cloud(model, cloud, a, z_mean_n)
        p0, q0 = u.tee.pose.p.clone(), u.tee.pose.q.clone()
        obs, _, _, _, info = env.step(a)
        p1, q1 = u.tee.pose.p.clone(), u.tee.pose.q.clone()
        R, t = pose_change(p0, q0, p1, q1)
        origin, R_a = action_frame(a)  # stored exactly as train_dynamics.run_rollout does
        R_f, t_f = world_transform_to_frame(R, t, origin, R_a)
        not_made = info["push"].get("unreachable", torch.zeros(n, dtype=torch.bool, device=dev))
        keep = (n_obs >= 10) & valid_loss & (p0[:, 2] > 0) & (p1[:, 2] > 0) & ~not_made & torch.isfinite(t_f).all(-1)
        buf.add(pts_in=model_input(cloud, a)[keep], pts_loss=world_to_frame(loss_pts, origin, R_a)[keep],
                act_feat=action_features(a)[keep], R_gt=R_f[keep], t_gt=t_f[keep], setting=ids_t[keep],
                action=a[keep], physics=pool_t.to(dev)[ids_t][keep], made_contact=info["push"]["made_contact"][keep])
        actual = cloud @ R.transpose(-1, -2) + t[:, None]
        err = flow_error(pred, actual, cloud)
        err_mean = flow_error(pred_mean, actual, cloud)
        cl, af, pf, ac = (x.cpu().numpy() for x in (cloud, a, pred, actual))
        frames = info["push"]["frames"]  # (steps, len(ids), H, W, 3)
        fast = j >= args.probes_normal
        stride, hold = (args.ff_stride, args.ff_hold) if fast else (args.stride, args.hold)
        with_z = f"latent fitted on {j} probe{'s' if j != 1 else ''}" if j else "mean latent (no probes yet)"
        for k, i in enumerate(ids):
            c = ((p0[i, :2] + p1[i, :2]) / 2).cpu()
            win = (float(c[0]), float(c[1]), max(0.2, 0.6 * float((p1[i, :2] - p0[i, :2]).norm()) + 0.14))
            title = f"Probe {j + 1} of {args.probes}" + ("  (fast forward)" if fast else "")
            before = (list(hist_mean[i]), list(hist_fit[i]))
            pan_pred = panel.render(win, cl[i], af[i], pf[i], None, title, f"prediction with the {with_z}",
                                    before, args.probes)
            hist_mean[i].append(100 * float(err_mean[i]))
            hist_fit[i].append(100 * float(err[i]) if j else None)
            sub = f"point-flow error {100 * err[i]:.1f} cm" + (f"  (mean latent: {100 * err_mean[i]:.1f} cm)" if j else "")
            if not_made[i]:
                sub = "push start out of reach: not made"
            elif float((ac[i] - cl[i])[cl[i][:, 2] > TABLE_Z].__abs__().max()) < 0.002:
                sub = "the push missed the T (no motion)"
            pan_out = panel.render(win, cl[i], af[i], pf[i], ac[i], title, sub, (hist_mean[i], hist_fit[i]), args.probes)
            line1 = f"Probing  -  push {j + 1} of {args.probes}"
            if j == 0:
                first = tile_text(frames[0, k].numpy(), line1, "pushing ...", f_big, f_small)
                emit(i, first, pan_pred, [f"Probing: {args.probes} pushes to identify the physics",
                                          f"this T: mass {phys['mass'][i]:.2f} kg, friction {phys['static_friction'][i]:.2f}"
                                          f"/{phys['dynamic_friction'][i]:.2f}",
                                          "(the model is never told these values)"], [f_banner, f_banner2, f_banner2],
                     args.banner)
            for s in range(0, frames.shape[0], stride):
                emit(i, tile_text(frames[s, k].numpy(), line1, "pushing ...", f_big, f_small), pan_pred)
            note = f"latent refitted on {j + 1} probe{'s' if j else ''}"
            emit(i, tile_text(frames[-1, k].numpy(), line1, note, f_big, f_small), pan_out, times=hold)
            wins[i] = win
        z_sofar = fit_latent(j + 1)
        print(f"probe {j + 1:2d}: point-flow error (cm) " + "  ".join(
            f"env{i} {100 * err[i]:.1f} (mean latent {100 * err_mean[i]:.1f})" for i in ids), flush=True)

    late = slice(args.probes_normal, args.probes)  # probes after the first few: the latent has had data
    for k, i in enumerate(ids):
        m = float(np.mean(hist_mean[i][late]))
        f = float(np.mean([v for v in hist_fit[i][late] if v is not None]))
        cam = tile_text(frames[-1, k].numpy(), "Probing done", f"latent fitted on {args.probes} probes", f_big, f_small)
        pan = panel.render(wins[i], cl[i], af[i], pf[i], ac[i], "Probing done", "", (hist_mean[i], hist_fit[i]), args.probes)
        emit(i, cam, pan, [f"Probing done: latent fitted on {args.probes} pushes",
                           f"error on probes {args.probes_normal + 1}-{args.probes}: {f:.1f} cm with the fitted latent",
                           f"vs {m:.1f} cm with the mean latent"], [f_banner, f_banner2, f_banner2], args.banner + 30)
        writers[i].close()
        print(f"env{i}: point-flow error on probes {args.probes_normal + 1}-{args.probes}: fitted {f:.1f} cm, "
              f"mean latent {m:.1f} cm")
    env.close()
    print(f"videos: " + ", ".join(str(out / f"probe_flow_env{i}.mp4") for i in ids)
          + f"  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
