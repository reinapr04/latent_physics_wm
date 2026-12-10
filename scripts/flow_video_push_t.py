"""Push-T probing clips with the model's point flow: one short clip per chosen environment.

The probing phase of eval_mpc_push_t.py (same seed, physics pool and probe sampler, so the same 32
test settings and the same probes), shown as [camera | map]: the camera beside a top-down map of
the T's points as the model sees them, on 5 cm graph paper. Blue is the T now, orange is where the
model expects it after the push (with the predicted point flow), green is where it actually went
(drawn once the push is over). After every probe the latent is refitted on the probes so far.

The first --probes-shown probes are shown in motion, the rest as outcome stills (or, with
--ff-seconds, in fast-forwarded motion), so a clip runs about 20 s. After probing, --test-pushes more pushes are executed (not shown, and after the probes
so the probes stay those of the evaluation) and stored; every probe's caption gives the error of
the latent fitted so far on those held-out pushes next to the mean latent's, and a closing card
gives the two numbers.

The style follows scripts/flow_video.py on the dev-prayuj branch (commit 18298a8).

    python scripts/flow_video_push_t.py --checkpoint runs/push_t_ensemble --env-ids 6 --out demos/push_t_mpc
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
from mani_skill.utils import sapien_utils  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from dynamics_model.data import TransitionBuffer  # noqa: E402
from dynamics_model.geometry import (  # noqa: E402
    TABLE_Z, action_features, action_frame, block_points, model_input, observed_cloud, pose_change, world_to_frame,
    world_transform_to_frame,
)
from dynamics_model.latent_inference import infer_latents  # noqa: E402
from dynamics_model.model import point_flow_loss  # noqa: E402
from env.demo_push_primitive import _font  # noqa: E402
from env.push_t import WORKSPACE, PushTPrimitiveConfig, make_push_t_env  # noqa: E402
from eval_mpc import load_model  # noqa: E402
from policy.mpc import ProbeSampler, predict_motion  # noqa: E402
from train_dynamics import TASK_DEFAULTS, TEST_SEED, Config, make_physics_pool, task_spec  # noqa: E402

TILE = 512  # px: camera tile and map are both TILE x TILE
PAPER = "#F7F6F1"
GRID = 0.05  # m, graph-paper spacing of the map
C = dict(grid="#DDD9CF", gridminor="#ECE9E1", before="#3F6AA8", pred="#E07A2F", actual="#2E9E5B", push="#16213A",
         ink="#16213A")


class MapPanel:
    """Top-down map (world x-y) of one environment's T points and the point flows, no axes."""

    def __init__(self, size=TILE, dpi=128):
        self.size = size
        self.fig = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi)
        self.fig.patch.set_facecolor(PAPER)
        self.ax = self.fig.add_axes([0.03, 0.10, 0.94, 0.74])
        self.title = self.fig.text(0.04, 0.955, "", fontsize=11.5, fontweight="bold", color=C["ink"], va="top")
        self.sub = self.fig.text(0.04, 0.9, "", fontsize=9, color="#44506A", va="top")
        self.rng = np.random.default_rng(0)

    def render(self, window, cloud, action, pred, actual, title, sub, max_arrows=14):
        """cloud, pred, actual: (N, 3) world, corresponded by index (actual may be None); action (7,)
        world; window = (cx, cy, half). Returns (size, size, 3) uint8."""
        ax = self.ax
        ax.cla()
        ax.set_facecolor("#FCFBF8")
        cx, cy, half = window
        lo, hi = math.floor((cx - half) / GRID) * GRID, math.ceil((cx + half) / GRID) * GRID
        lo, hi = min(lo, math.floor((cy - half) / GRID) * GRID), max(hi, math.ceil((cy + half) / GRID) * GRID)
        for v in np.arange(lo, hi + 1e-6, GRID / 5):  # 1 cm minor lines, 5 cm major lines
            ax.axvline(v, color=C["gridminor"], lw=0.5, zorder=0)
            ax.axhline(v, color=C["gridminor"], lw=0.5, zorder=0)
        for v in np.arange(lo, hi + 1e-6, GRID):
            ax.axvline(v, color=C["grid"], lw=0.9, zorder=0)
            ax.axhline(v, color=C["grid"], lw=0.9, zorder=0)
        ridx = np.nonzero(cloud[:, 2] > TABLE_Z)[0]  # only the T's points; the table samples are left out
        if len(ridx):
            _, uniq = np.unique(cloud[ridx], axis=0, return_index=True)  # object points repeat to fill slots
            ridx = ridx[uniq]
        if len(ridx):
            obj, pf = cloud[ridx], pred[ridx]
            sel = self.rng.choice(len(ridx), min(max_arrows, len(ridx)), replace=False)
            ax.scatter(pf[:, 0], pf[:, 1], s=12, c=C["pred"], linewidths=0)
            d = pf[sel] - obj[sel]
            ax.quiver(obj[sel, 0], obj[sel, 1], d[:, 0], d[:, 1], color=C["pred"], angles="xy", scale_units="xy",
                      scale=1, width=0.006, alpha=0.9)
            if actual is not None:
                ac = actual[ridx]
                ax.scatter(ac[:, 0], ac[:, 1], s=12, c=C["actual"], linewidths=0)
                d = ac[sel] - obj[sel]
                ax.quiver(obj[sel, 0], obj[sel, 1], d[:, 0], d[:, 1], color=C["actual"], angles="xy",
                          scale_units="xy", scale=1, width=0.006, alpha=0.9)
            ax.scatter(obj[:, 0], obj[:, 1], s=12, c=C["before"], linewidths=0)
        p, dv = action[:2], action[3:5]
        ax.annotate("", xy=(p[0], p[1]), xytext=(p[0] - 0.07 * dv[0], p[1] - 0.07 * dv[1]),
                    arrowprops=dict(arrowstyle="-|>", color=C["push"], lw=2.5))
        ax.plot(p[0], p[1], "o", ms=4.5, c=C["push"])
        ax.text(cx + half - 0.01, cy - half + 0.012, "grid 5 cm", ha="right", fontsize=8, color="#6B7590")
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
    """Dim the whole frame and write centred lines over it (banners, closing cards)."""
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


def plural(k, word="probe"):
    return f"{k} {word}{'s' if k != 1 else ''}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="runs/push_t_ensemble", help="checkpoint file or ensemble directory")
    ap.add_argument("--env-ids", type=int, nargs="+", default=[13, 6], help="environments to make clips of")
    ap.add_argument("--out", default="demos/push_t_mpc")
    ap.add_argument("--num-envs", type=int, default=32, help="as in eval_mpc_push_t.py (keeps the same test settings)")
    ap.add_argument("--seed", type=int, default=TEST_SEED)
    ap.add_argument("--probes", type=int, default=16)
    ap.add_argument("--probes-shown", type=int, default=3, help="probes shown in motion; the rest appear as outcome stills")
    ap.add_argument("--test-pushes", type=int, default=12,
                    help="held-out pushes for the error numbers (after probing, not shown); scored on those that moved the T")
    ap.add_argument("--fit-steps", type=int, default=200)
    ap.add_argument("--probe-seconds", type=float, default=2.6, help="video seconds per probe shown in motion")
    ap.add_argument("--ff-seconds", type=float, default=0.0,
                    help="if > 0, the fast-forwarded probes are also shown in motion, this many video seconds each")
    ap.add_argument("--probe-hold", type=int, default=14, help="frames showing the outcome of a probe in motion")
    ap.add_argument("--ff-hold", type=int, default=12, help="frames per fast-forwarded probe (outcome still)")
    ap.add_argument("--banner", type=int, default=30, help="frames of the opening banner")
    ap.add_argument("--card", type=int, default=40, help="frames of the closing card")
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
    model, z_mean, files, _ = load_model(args.checkpoint, dev)
    print(f"model: {len(files)} checkpoint(s); clips of envs {ids}", flush=True)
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
    z_mean_n = z_mean.expand(n, -1).clone()

    def push(buf):
        """One probe-sampler push in every env, stored exactly as train_dynamics.run_rollout does."""
        nonlocal obs
        cloud, n_obs = observed_cloud(obs, cfg.n_in, cfg.table_points, WORKSPACE)
        loss_pts, valid_loss = block_points(obs, seg_ids, cfg.n_loss)
        a = probe(cloud, 1)[:, 0]
        p0, q0 = u.tee.pose.p.clone(), u.tee.pose.q.clone()
        obs, _, _, _, info = env.step(a)
        p1, q1 = u.tee.pose.p.clone(), u.tee.pose.q.clone()
        R, t = pose_change(p0, q0, p1, q1)
        origin, R_a = action_frame(a)
        R_f, t_f = world_transform_to_frame(R, t, origin, R_a)
        not_made = info["push"].get("unreachable", torch.zeros(n, dtype=torch.bool, device=dev))
        keep = (n_obs >= 10) & valid_loss & (p0[:, 2] > 0) & (p1[:, 2] > 0) & ~not_made & torch.isfinite(t_f).all(-1)
        buf.add(pts_in=model_input(cloud, a)[keep], pts_loss=world_to_frame(loss_pts, origin, R_a)[keep],
                act_feat=action_features(a)[keep], R_gt=R_f[keep], t_gt=t_f[keep], setting=ids_t[keep],
                action=a[keep], physics=pool_t.to(dev)[ids_t][keep], made_contact=info["push"]["made_contact"][keep])
        return cloud, a, p0, p1, R, t, not_made, info["push"]["frames"]

    buf = TransitionBuffer(val_fraction=0.0, seed=args.seed)

    def fit_latent(k):
        data = buf.tensors(dev)
        env_of = data["setting"]
        idx = torch.cat([(env_of == e).nonzero().flatten()[:k] for e in range(n)])
        sub = {key: data[key][idx] for key in ["pts_in", "act_feat", "pts_loss", "R_gt", "t_gt"]}
        z = infer_latents(model, sub, env_of[idx], n, z_mean, steps=args.fit_steps, lr=cfg.latent_lr, l2=cfg.latent_l2)
        has = torch.bincount(env_of[idx], minlength=n) > 0
        return torch.where(has[:, None], z, z_mean_n)

    def stride_for(steps, seconds):
        return max(1, math.ceil(steps / (seconds * args.fps)))

    # ---------------------------------------------------------------- 1. probing (rendering deferred)
    zs = [z_mean_n]  # zs[k]: latent fitted on the first k probes
    rec = []  # per probe: what the clips need, for the chosen envs only
    print(f"probing: {args.probes} pushes in each of {n} environments ...", flush=True)
    for j in range(args.probes):
        cloud, a, p0, p1, R, t, not_made, frames = push(buf)
        pred = predicted_cloud(model, cloud, a, zs[-1])
        actual = cloud @ R.transpose(-1, -2) + t[:, None]
        shown = j < args.probes_shown
        st = stride_for(frames.shape[0], args.probe_seconds if shown else max(args.ff_seconds, 1e-3))
        moving = shown or args.ff_seconds > 0
        rec.append([dict(cl=cloud[i].cpu().numpy(), af=a[i].cpu().numpy(), pf=pred[i].cpu().numpy(),
                         ac=actual[i].cpu().numpy(), p0=p0[i, :2].cpu(), p1=p1[i, :2].cpu(), not_made=bool(not_made[i]),
                         cams=[frames[s, k].numpy() for s in range(0, frames.shape[0], st)] if moving else [],
                         last=frames[-1, k].numpy()) for k, i in enumerate(ids)])
        zs.append(fit_latent(j + 1))
        print(f"probe {j + 1:2d} done", flush=True)

    # ---------------------------------------------------------------- 2. held-out test pushes (not shown)
    test_buf = TransitionBuffer(val_fraction=0.0, seed=args.seed + 7)
    print(f"{args.test_pushes} held-out test pushes per environment ...", flush=True)
    for _ in range(args.test_pushes):
        push(test_buf)
    test = test_buf.tensors(dev)
    eye = torch.eye(3, device=dev).expand(len(test["setting"]), 3, 3)
    moved = point_flow_loss(test["pts_loss"], eye, torch.zeros_like(test["t_gt"]), test["R_gt"], test["t_gt"]) > 0.005
    if moved.sum() >= n:  # score only pushes that moved the T (> 5 mm), as the evaluation does
        test = {k: v[moved] for k, v in test.items()}
    test_env = test["setting"]
    test_count = torch.bincount(test_env, minlength=n)
    print("held-out pushes that moved the T: " + ", ".join(f"env{i} {int(test_count[i])}" for i in ids), flush=True)

    @torch.no_grad()
    def test_error(z):
        """(n,) mean point-flow error (cm) of latent z (n, L) on each environment's held-out pushes."""
        R, tr = model(test["pts_in"], test["act_feat"], z[test_env])
        err = point_flow_loss(test["pts_loss"], R, tr, test["R_gt"], test["t_gt"])
        return 100 * torch.zeros(n, device=dev).index_add_(0, test_env, err) / test_count.clamp_min(1).float()

    errs = [test_error(z).cpu() for z in zs]  # errs[k][i]: held-out error of env i with the latent from k probes

    # ---------------------------------------------------------------- 3. render the clips
    import imageio
    f_big, f_small, f_banner, f_banner2 = _font(20), _font(16), _font(30), _font(19)
    panel = MapPanel()
    for k, i in enumerate(ids):
        w = imageio.get_writer(str(out / f"probe_flow_env{i}.mp4"), fps=args.fps, macro_block_size=8)

        def emit(cam, pan, lines=None, fonts=None, times=1):
            frame = np.concatenate([cam, pan], axis=1)
            if lines:
                frame = overlay(frame, lines, fonts)
            for _ in range(times):
                w.append_data(frame)

        e0 = float(errs[0][i])
        for j in range(args.probes):
            r = rec[j][k]
            c = (r["p0"] + r["p1"]) / 2
            win = (float(c[0]), float(c[1]), max(0.2, 0.6 * float((r["p1"] - r["p0"]).norm()) + 0.14))
            shown = j < args.probes_shown
            title = f"Probe {j + 1} of {args.probes}" + ("" if shown else "  (fast forward)")
            held = (f"held-out error: {e0:.1f} cm (mean latent) -> {float(errs[j][i]):.1f} cm ({plural(j)})" if j
                    else f"held-out error with the mean latent: {e0:.1f} cm")
            line1 = f"Probing  -  push {j + 1} of {args.probes}"
            if j == 0:
                pan0 = panel.render(win, r["cl"], r["af"], r["pf"], None, title, held)
                emit(tile_text(r["cams"][0] if r["cams"] else r["last"], line1, "pushing ...", f_big, f_small), pan0,
                     [f"Probing: {args.probes} pushes to identify the physics",
                      f"this T: mass {phys['mass'][i]:.2f} kg, friction {phys['static_friction'][i]:.2f}"
                      f"/{phys['dynamic_friction'][i]:.2f}",
                      "(the model is never told these values)"], [f_banner, f_banner2, f_banner2], args.banner)
            if r["cams"]:
                pan_pred = panel.render(win, r["cl"], r["af"], r["pf"], None, title, held)
                for cam in r["cams"]:
                    emit(tile_text(cam, line1, "pushing ...", f_big, f_small), pan_pred)
            pan_out = panel.render(win, r["cl"], r["af"], r["pf"], r["ac"], title,
                                   f"held-out error: {e0:.1f} cm (mean latent) -> {float(errs[j + 1][i]):.1f} cm"
                                   f" ({plural(j + 1)})")
            note = f"latent refit on {plural(j + 1)}"
            if r["not_made"]:
                note = "push start out of reach: not made"
            elif float(np.abs(r["ac"] - r["cl"])[r["cl"][:, 2] > TABLE_Z].max()) < 0.002:
                note = f"missed the T  -  {note}"
            emit(tile_text(r["last"], line1, note, f_big, f_small), pan_out,
                 times=args.probe_hold if shown else args.ff_hold)
        eN = float(errs[-1][i])
        emit(tile_text(r["last"], "Probing done", f"latent fitted on {args.probes} probes", f_big, f_small), pan_out,
             [f"Probing done: latent fitted on {args.probes} pushes",
              f"error on held-out pushes: {e0:.1f} cm with the mean latent",
              f"-> {eN:.1f} cm with the fitted latent"], [f_banner, f_banner2, f_banner2], args.card)
        w.close()
        print(f"env{i}: held-out error {e0:.1f} cm (mean latent) -> {float(errs[4][i]):.1f} cm (4 probes)"
              f" -> {eN:.1f} cm ({args.probes} probes); per probe count: "
              + " ".join(f"{float(e[i]):.1f}" for e in errs), flush=True)
    env.close()
    print("clips: " + ", ".join(str(out / f"probe_flow_env{i}.mp4") for i in ids)
          + f"  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
