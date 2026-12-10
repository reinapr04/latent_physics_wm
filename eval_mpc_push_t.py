"""Push-T with MPC on T physics never seen in training: does fitting the latent help control?

For each new environment (one unseen T physics setting each, all run in parallel):
  1. probe: a few pushes through the T (policy.mpc.ProbeSampler, push_t ranges)
  2. fit the latent on them, dynamics model frozen (dynamics_model.latent_inference)
  3. reset the T to a stock PushT start (random pose in the spawn box, stock goal T) and push it
     onto the goal with MPC: every push, sample candidate pushes on the observed cloud, predict
     each one's rigid motion of the T with the model, apply it to the T's current pose, score
     the imagined pose, execute the best push, observe, replan.

Step 3 is repeated with each latent condition, from the same start:
  mean      mean of the training latents (no adaptation)
  fitted    fitted on the first --probe-pushes probes
  fitted_N  fitted on all --oracle-pushes probes (a best case for fitting)

Scoring (env.push_t.reward): the standard Push-T coverage (area of the goal T covered by the T,
as in Diffusion Policy). Success = coverage >= 0.95 (Diffusion Policy); ManiSkill's 0.90 is also
reported. The planner maximises coverage of the imagined pose minus --shaping x the mean
distance (m) of the T's corners to the goal T's: with one push of lookahead, coverage alone is
flat (zero) whenever the T is far from the goal, the corner distance gives a direction there.

The planner uses the T's current pose from the simulator (the state Push-T rewards are defined
on) and the model's predicted motion of it; the model itself only sees the point cloud.

    python eval_mpc_push_t.py --checkpoint runs/push_t_ensemble
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from mani_skill.utils import sapien_utils

from dynamics_model.data import TransitionBuffer
from dynamics_model.geometry import observed_cloud
from dynamics_model.latent_inference import infer_latents
from env.demo_push_primitive import ProbeRecorder, _font, annotate, grid
from env.push_t import WORKSPACE, PushTPrimitiveConfig, make_push_t_env
from env.push_t.env import TEE_HALF_THICKNESS
from env.push_t.reward import (DP_SUCCESS_COVERAGE, MANISKILL_SUCCESS_COVERAGE, coverage, keypoint_distance,
                               yaw_from_quat)
from eval_mpc import load_model
from policy.mpc import ActionSampler, ProbeSampler, imagine_next_cloud, predict_motion
from train_dynamics import TASK_DEFAULTS, TEST_SEED, Config, make_physics_pool, run_rollout, task_spec

warnings.filterwarnings("ignore")

TILE = 256  # px per env in the videos


def tee_pose(u):
    """Current T pose (x, y, yaw), (B, 3)."""
    return torch.cat([u.tee.pose.p[:, :2], yaw_from_quat(u.tee.pose.q)[:, None]], 1)


def move_pose(pose, R, t):
    """Apply a world-frame rigid motion x' = R x + t (from predict_motion) to planar poses (B, 3)."""
    # the T's center of mass is TEE_HALF_THICKNESS above the table
    xy = (R[:, :2, :2] @ pose[:, :2, None])[..., 0] + R[:, :2, 2] * TEE_HALF_THICKNESS + t[:, :2]
    return torch.cat([xy, (pose[:, 2] + torch.atan2(R[:, 1, 0], R[:, 0, 0]))[:, None]], 1)


def planning_score(pose, goal, shaping):
    return coverage(pose, goal) - shaping * keypoint_distance(pose, goal)


@torch.no_grad()
def plan(model, clouds, poses, z, goal, sampler, num_samples, horizon, shaping, chunk=1024):
    """Random-shooting MPC on (imagined) T poses. clouds (B, N, 3), poses (B, 3), z (B, L),
    goal (B, 3) -> best first actions (B, 7), their predicted next poses (B, 3), best scores (B,)."""
    B, N, _ = clouds.shape
    K = num_samples
    cur = clouds[:, None].expand(B, K, N, 3).reshape(B * K, N, 3)
    pose = poses[:, None].expand(B, K, 3).reshape(B * K, 3)
    zz = z[:, None].expand(B, K, -1).reshape(B * K, -1)
    gg = goal[:, None].expand(B, K, 3).reshape(B * K, 3)
    first = first_pose = None
    for h in range(horizon):
        acts, new_pose, new_cloud = [], [], []
        for i in range(0, B * K, chunk):
            c, a = cur[i:i + chunk], sampler(cur[i:i + chunk], 1)[:, 0]
            R, t = predict_motion(model, c, a, zz[i:i + chunk])
            acts.append(a)
            new_pose.append(move_pose(pose[i:i + chunk], R, t))
            if h < horizon - 1:
                new_cloud.append(imagine_next_cloud(model, c, a, zz[i:i + chunk]))
        acts, pose = torch.cat(acts), torch.cat(new_pose)
        if h < horizon - 1:
            cur = torch.cat(new_cloud)
        if first is None:
            first, first_pose = acts, pose
    score = planning_score(pose, gg, shaping).reshape(B, K)
    best = score.argmax(dim=1)
    rows = torch.arange(B, device=clouds.device)
    return first.reshape(B, K, 7)[rows, best], first_pose.reshape(B, K, 3)[rows, best], score[rows, best]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="runs/push_t_ensemble", help="checkpoint file or ensemble directory")
    ap.add_argument("--num-envs", type=int, default=32, help="new environments (one unseen physics setting each)")
    ap.add_argument("--seed", type=int, default=TEST_SEED, help="seed of the test settings (training never uses it)")
    ap.add_argument("--probe-pushes", type=int, default=4, help="probes the 'fitted' latent is fitted on")
    ap.add_argument("--oracle-pushes", type=int, default=16, help="probes for 'fitted_N'")
    ap.add_argument("--fit-steps", type=int, default=200)
    ap.add_argument("--max-pushes", type=int, default=20, help="MPC pushes per episode")
    ap.add_argument("--samples", type=int, default=1024, help="candidate pushes per MPC step")
    ap.add_argument("--horizon", type=int, default=1, help="pushes planned ahead")
    ap.add_argument("--shaping", type=float, default=1.0, help="weight of the corner distance (per m) in the plan score")
    ap.add_argument("--uniform-fraction", type=float, default=0.1, help="share of MPC candidates placed anywhere")
    ap.add_argument("--conditions", nargs="+", default=["mean", "fitted", "fitted_N"])
    ap.add_argument("--video-envs", type=int, default=16, help="envs rendered to video per condition (0 = no video)")
    ap.add_argument("--video-env-ids", type=int, nargs="+", default=None,
                    help="draw only these envs, in one row (default: the first --video-envs envs, as a grid)")
    ap.add_argument("--video-stride", type=int, default=3, help="keep every n-th control step in the video")
    ap.add_argument("--probe-video-stride", type=int, default=None,
                    help="same, for the probe pushes (default: 2 x --video-stride, i.e. shown at 2x speed)")
    ap.add_argument("--probes-only", action="store_true", help="stop after the probe pushes (and their video)")
    ap.add_argument("--out", default=None, help="default: <checkpoint dir>/mpc_eval_push_t.json")
    args = ap.parse_args()
    t_start = time.time()
    ck = Path(args.checkpoint)
    out = Path(args.out) if args.out else (ck if ck.is_dir() else ck.parent) / "mpc_eval_push_t.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    cfg = Config(task="push_t", **TASK_DEFAULTS["push_t"], seed=args.seed, num_envs=args.num_envs,
                 pool_size=args.num_envs)
    task = task_spec("push_t")
    pool, pool_t = make_physics_pool(cfg)  # same ranges as training, unseen seed
    n = cfg.num_envs
    vid_ids = args.video_env_ids or list(range(min(args.video_envs, n)))
    vid_cols = len(vid_ids) if args.video_env_ids else math.ceil(math.sqrt(len(vid_ids)))
    n_vid = max(vid_ids) + 1 if vid_ids and args.video_envs else 0  # frames are recorded for envs 0..n_vid-1
    # the point-cloud camera's view (frames the T workspace; the parked robot is out of the way)
    render_kw = dict(render_mode="rgb_array", human_render_camera_configs=dict(
        width=TILE, height=TILE, pose=sapien_utils.look_at([0.3, 0.2, 0.6], [-0.15, -0.05, 0.0]))) if n_vid else {}
    env = make_push_t_env(num_envs=n, obs_mode="pointcloud", push_config=PushTPrimitiveConfig(record_envs=n_vid),
                          **render_kw)
    u = env.unwrapped
    dev = u.device
    model, z_mean, files, _ = load_model(args.checkpoint, dev)
    print(f"model: {len(files)} checkpoint(s) {'(ensemble, mean prediction)' if len(files) > 1 else ''}", flush=True)

    # ---------------------------------------------------------------- 1. probe
    n_probe = max(args.probe_pushes, args.oracle_pushes if "fitted_N" in args.conditions else 0)
    print(f"probing: {n_probe} pushes in each of {n} new environments ...", flush=True)
    buf = TransitionBuffer(val_fraction=0.0, seed=args.seed)
    torch.manual_seed(args.seed)  # reproducible probes
    font = _font(10)
    probe_env = env
    if n_vid:
        # physics of the pool entries the probe rollout will give each env (run_rollout sets env i to pool[i])
        phys = {"mass": pool_t[:, 0], "static_friction": pool_t[:, 1], "dynamic_friction": pool_t[:, 2]}
        env.cfg.record_frames = True
        probe_env = ProbeRecorder(env, out.parent / "mpc_push_t_probes.mp4", n_vid, n_probe, phys,
                                  args.probe_video_stride or 2 * args.video_stride, font, vid_ids, vid_cols)
    probe = ProbeSampler(height=task.height, force=(cfg.min_force, cfg.max_force),
                         duration=(cfg.min_duration, cfg.max_duration), lateral=0.03,
                         middle=(-0.15, -0.05), near_middle=0.08, line_width=task.line_width)
    stats = run_rollout(probe_env, replace(cfg, pushes_per_rollout=n_probe), pool, pool_t, np.arange(n),
                        lambda c, i, g, *_: probe(c, 1)[:, 0], buf, 0)
    if n_vid:
        probe_env.close()
    if args.probes_only:  # e.g. to re-render the probe video; probes are seeded, so they repeat exactly
        print(f"probes only: saved {out.parent / probe_env.path.name if n_vid else '(no video)'}", flush=True)
        env.close()
        return
    data = buf.tensors(dev)
    env_of = data["setting"]
    print(f"kept {len(env_of)} probe transitions (contact rate {stats['contact_rate']:.2f}, "
          f"unreachable {stats['unreachable_rate']:.2f}); envs with no kept probe keep the mean latent", flush=True)

    # ---------------------------------------------------------------- 2. fit latents
    def fit(k):
        idx = torch.cat([(env_of == e).nonzero().flatten()[:k] for e in range(n)])
        sub = {key: data[key][idx] for key in ["pts_in", "act_feat", "pts_loss", "R_gt", "t_gt"]}
        z = infer_latents(model, sub, env_of[idx], n, z_mean, steps=args.fit_steps, lr=cfg.latent_lr, l2=cfg.latent_l2)
        has = torch.bincount(env_of[idx], minlength=n) > 0
        return torch.where(has[:, None], z, z_mean.expand(n, -1))

    latents = {}
    for c in args.conditions:
        if c == "mean":
            latents[c] = z_mean.expand(n, -1).clone()
        elif c == "fitted":
            latents[c] = fit(args.probe_pushes)
        elif c == "fitted_N":
            latents[c] = fit(args.oracle_pushes)
        else:
            raise ValueError(f"unknown condition {c}")

    # ---------------------------------------------------------------- 3. MPC episodes
    env.cfg.record_frames = bool(n_vid)
    sampler = ActionSampler(uniform_fraction=args.uniform_fraction, force=(cfg.min_force, cfg.max_force),
                            duration=(cfg.min_duration, cfg.max_duration), height=task.height,
                            uniform_low=task.uniform_box[0], uniform_high=task.uniform_box[1],
                            line_width=task.line_width)
    # a short push in an empty far corner: keeps finished envs still while the others push
    idle = torch.tensor([-0.40, 0.40, 0.035, 1.0, 0.0, 1.0, 0.2], device=dev)
    # stock PushT start (spawn box, random yaw) and goal, the same for every condition
    env.reset(seed=args.seed)
    start = tee_pose(u).cpu()
    goal = torch.cat([u.goal_tee.pose.p[:, :2], u.goal_yaw[:, None]], 1).clone()
    phys = {k: v.cpu() for k, v in u.tee_physics.items()}
    n_probes_used = {"mean": 0, "fitted": args.probe_pushes, "fitted_N": args.oracle_pushes}
    results, curves, per_env = {}, {}, {}
    for c in args.conditions:
        torch.manual_seed(args.seed)  # same MPC randomness for every condition
        obs, _ = env.reset(seed=args.seed, options={"tee_pose": start})
        assert torch.allclose(tee_pose(u)[:, :2].cpu(), start[:, :2], atol=2e-3), "T start not applied"
        cov = coverage(tee_pose(u), goal)
        best_cov = cov.clone()
        done = cov >= DP_SUCCESS_COVERAGE
        pushes_used = torch.full((n,), float(args.max_pushes), device=dev)
        curve, pred_errs, cov_errs, unreach = [cov.mean().item()], [], [], []
        writer, status = None, [("", "")] * n
        if n_vid:
            import imageio
            writer = imageio.get_writer(str(out.parent / f"mpc_push_t_{c}.mp4"), fps=25, macro_block_size=8)
            # start with the probe pushes this condition's latent was fitted on (untinted)
            probe_env.copy_probes(writer, n_probes_used[c])
        t0 = time.time()
        for step in range(args.max_pushes):
            cloud, _ = observed_cloud(obs, cfg.n_in, cfg.table_points, WORKSPACE)
            pose0 = tee_pose(u)
            a, pred_pose, _ = plan(model, cloud, pose0, latents[c], goal, sampler, args.samples, args.horizon,
                                   args.shaping)
            a = torch.where(done[:, None], idle.expand(n, -1), a)
            was_done = done.clone()
            cov_before = cov
            obs, _, _, _, info = env.step(a)
            pose = tee_pose(u)
            cov = coverage(pose, goal)
            pred_cov = coverage(pred_pose, goal)
            on = u.tee.pose.p[:, 2] > 0
            active = ~was_done & on
            pred_errs.append((pred_pose[:, :2] - pose[:, :2]).norm(dim=1)[active])
            cov_errs.append((pred_cov - cov)[active].abs())
            unreach.append(info["push"]["unreachable"][~was_done].float())
            best_cov = torch.maximum(best_cov, cov)
            newly = ~done & ((cov >= DP_SUCCESS_COVERAGE) | ~on)
            pushes_used[newly & on] = step + 1
            done |= newly
            curve.append(cov.mean().item())
            if writer is not None:
                for i in vid_ids:
                    if not was_done[i]:
                        status[i] = (f"push {step + 1}: cov {100 * cov_before[i]:.0f}% -> pred {100 * pred_cov[i]:.0f}%"
                                     f" / got {100 * cov[i]:.0f}%",
                                     ("UNREACHABLE  " if info["push"]["unreachable"][i] else "")
                                     + ("DONE" if cov[i] >= DP_SUCCESS_COVERAGE else "")
                                     + ("OFF TABLE" if not on[i] else ""))
                frames = info["push"]["frames"]
                for s in range(0, frames.shape[0], args.video_stride):
                    tiles = [annotate(frames[s, i].numpy(), [
                        f"env{i} {c}  {phys['mass'][i]:.2f}kg mu {phys['static_friction'][i]:.2f}"
                        f"/{phys['dynamic_friction'][i]:.2f}", status[i][0]], status[i][1], font)
                        for i in vid_ids]
                    writer.append_data(grid(tiles, vid_cols))
            print(f"    {c} push {step + 1}: mean coverage {cov.mean():.2f}, success {done.float().mean():.0%}",
                  flush=True)
            if done.all():
                break
        if writer is not None:
            writer.close()
        on = u.tee.pose.p[:, 2] > 0
        success = (cov >= DP_SUCCESS_COVERAGE) & on
        results[c] = {
            "success_dp_0.95": success.float().mean().item(),
            "success_maniskill_0.90": ((cov >= MANISKILL_SUCCESS_COVERAGE) & on).float().mean().item(),
            "final_coverage_mean": cov[on].mean().item(),
            "best_coverage_mean": best_cov.mean().item(),
            "dp_reward_final": (cov / DP_SUCCESS_COVERAGE).clamp(max=1)[on].mean().item(),
            "pushes_to_success": pushes_used[success].mean().item() if success.any() else float("nan"),
            "off_table": (~on).float().mean().item(),
            "unreachable_rate": torch.cat(unreach).mean().item(),
            "pose_pred_err_cm": 100 * torch.cat(pred_errs).mean().item(),  # predicted vs actual T xy, per push
            "coverage_pred_err": torch.cat(cov_errs).mean().item(),
        }
        curves[c] = curve
        per_env[c] = {"success": success.tolist(), "pushes": pushes_used.tolist(),
                      "final_coverage": cov.tolist(), "best_coverage": best_cov.tolist()}
        print(f"  {c}: {time.time() - t0:.0f} s, success {results[c]['success_dp_0.95']:.0%}", flush=True)
    env.close()

    cov0 = coverage(start.to(dev), goal)
    print(f"\n{n} envs, start coverage {cov0.mean():.2f} (mean), up to {args.max_pushes} pushes")
    print(f"{'latent':10s} {'succ.95':>8s} {'succ.90':>8s} {'final cov':>10s} {'best cov':>9s} {'pushes':>7s} "
          f"{'unreach':>8s} {'pose err cm':>12s} {'cov err':>8s}")
    for c, r in results.items():
        print(f"{c:10s} {r['success_dp_0.95']:8.0%} {r['success_maniskill_0.90']:8.0%} {r['final_coverage_mean']:10.2f} "
              f"{r['best_coverage_mean']:9.2f} {r['pushes_to_success']:7.1f} {r['unreachable_rate']:8.0%} "
              f"{r['pose_pred_err_cm']:12.2f} {r['coverage_pred_err']:8.2f}")
    print("\nmean coverage after each push:")
    for c, cu in curves.items():
        print(f"{c:10s} " + " ".join(f"{x:4.2f}" for x in cu))
    if n_vid:
        print("\nvideos: " + ", ".join(str(out.parent / f"mpc_push_t_{c}.mp4") for c in args.conditions))
    out.write_text(json.dumps({"args": vars(args), "checkpoints": files, "start_coverage": cov0.mean().item(),
                               "results": results, "coverage_curves": curves, "per_env": per_env,
                               "physics": {k: v.tolist() for k, v in phys.items()}}, indent=2))
    print(f"\nsaved {out}  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
