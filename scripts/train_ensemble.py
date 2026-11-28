"""Train an ensemble of dynamics models, either offline on a saved dataset or with online
reward-free curiosity collection (``--curiosity``), and evaluate the averaged prediction.

Each member is trained from scratch with its own seed (initial weights, batch order,
augmentation) and its own latents, on the same train/val split. The ensemble prediction is the
average of the members' predicted point positions (each member moves the block's points with
its predicted rigid motion). After each member, the error of the ensemble so far is printed, so
you can see what each extra member buys.

    python scripts/train_ensemble.py --dataset runs/dynamics1/dataset.pt --out runs/ensemble --members 5
    python scripts/train_ensemble.py --curiosity --env PushBlock-v1 --out runs/hypo1
"""

import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import train_dynamics as T  # noqa: E402
from dynamics_model.data import TransitionBuffer  # noqa: E402
from dynamics_model.model import DynamicsModel, Ensemble, LatentTable, apply_rigid, true_flow_magnitude  # noqa: E402
from env import PushPrimitiveConfig, get_task, make_push_env  # noqa: E402
from env.observation import OBS_MODE  # noqa: E402
from policy.mpc import ActionSampler, curiosity_action  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

BINS = [(0.005, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 10.0)]


@torch.no_grad()
def predicted_points(model, latents, t, idx):
    """Block points moved by the model's predicted motion, (len(idx), N, 3)."""
    model.eval()
    out = []
    for i in range(0, len(idx), 1024):
        b = idx[i:i + 1024]
        R, tr = model(t[model.input_key][b], t["act_feat"][b], latents(t["setting"][b]), act_world=t["action"][b])
        out.append(apply_rigid(t["pts_loss"][b], R, tr))
    return torch.cat(out)


def report(name, pred, gt, mag):
    err = (pred - gt).norm(dim=-1).mean(-1)
    cells = ""
    for lo, hi in BINS:
        m = (mag >= lo) & (mag < hi)
        cells += f"{100 * err[m].mean():8.2f}cm({(err[m] / mag[m]).median():4.2f})"
    moved = mag > 0.005
    print(f"{name:22s} {100 * err.mean():6.2f}cm {100 * err[moved].mean():8.2f}cm{cells}", flush=True)
    return {"val_err_cm": 100 * err.mean().item(), "val_err_moved_cm": 100 * err[moved].mean().item()}


def _task_from_env(name):
    aliases = {"PushBlock-v1": "block", "RollBallPhys-v1": "ball"}
    return get_task(aliases.get(name, name))


def run_curiosity(args):
    """Online reward-free curiosity collection interleaved with warm-started ensemble training."""
    task = _task_from_env(args.env)
    env_slug = {"block": "push_block_v1", "ball": "roll_ball_phys_v1"}[task.name]
    action_sampling = args.action_sampling
    if args.log_uniform_force is not None:  # deprecated CLI compatibility
        action_sampling = "log_uniform" if args.log_uniform_force else "uniform"
    run_name = f"{env_slug}_{action_sampling}"
    out = Path(args.out) / run_name
    out.mkdir(parents=True, exist_ok=True)
    cfg = T.Config(
        task=task.name, seed=args.seed, num_envs=args.num_envs, pool_size=args.num_envs,
        pushes_per_rollout=args.pushes_per_rollout, encoder=args.encoder, residual=args.residual,
        hidden=args.hidden, layers=args.layers, feat_dim=args.feat_dim, patience=10 ** 9,
        **T.task_defaults(task),
    )
    run_metadata = {"mode": "curiosity", "env": task.env_id, "action_sampling": action_sampling,
                    "args": vars(args), "config": asdict(cfg)}
    (out / "config.json").write_text(json.dumps(run_metadata, indent=2))
    pool, pool_t = T.make_physics_pool(cfg)
    (out / "physics_pool.json").write_text(json.dumps(pool, indent=2))
    env = make_push_env(num_envs=cfg.num_envs, obs_mode=OBS_MODE, task=task,
                        push_config=PushPrimitiveConfig(phase_timeout=2.0))
    dev = env.unwrapped.device
    ids = np.arange(cfg.num_envs)
    buf = TransitionBuffer(seed=cfg.seed)
    buf.meta = {"task": task.name, "env": task.env_id, "action_sampling": action_sampling,
                "config": asdict(cfg), "physics_fields": T.PHYSICS_FIELDS}
    sampler = ActionSampler(
        uniform_fraction=cfg.random_uniform_fraction, force=(cfg.min_force, cfg.max_force),
        duration=(cfg.min_duration, cfg.max_duration), height=task.push_height, shape=task.shape,
        sampling_mode=action_sampling,
    )
    stats = {"warm_start": [], "rounds": []}
    log = open(out / "metrics.jsonl", "w")
    rollout = 0

    def emit(record):
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()

    def random_policy(cloud, setting_ids, goal, image=None):
        return sampler(cloud, 1)[:, 0]

    try:
        for _ in range(args.init_rollouts):
            rec = T.run_rollout(env, cfg, pool, pool_t, ids, random_policy, buf, rollout, task)
            rec.update(rollout=rollout, total_transitions=len(buf))
            stats["warm_start"].append(rec)
            emit({"phase": "curiosity_warm_start", **rec})
            rollout += 1

        members = []
        for e in range(args.members):
            torch.manual_seed(args.seed + e)
            kw = T.model_kwargs(cfg, task)
            model = DynamicsModel(**kw).to(dev)
            latents = LatentTable(len(pool), cfg.latent_dim).to(dev)
            optimizer = torch.optim.AdamW([
                {"params": model.parameters(), "lr": cfg.lr, "weight_decay": cfg.weight_decay},
                {"params": latents.parameters(), "lr": cfg.latent_lr, "weight_decay": 0.0},
            ])
            members.append({"model": model, "latents": latents, "optimizer": optimizer,
                            "writer": SummaryWriter(str(out / f"member{e}")), "step": [0],
                            "seed": args.seed + e, "model_kwargs": kw})

        for round_idx in range(args.rounds):
            train_results = []
            for member in members:
                train_results.append(T.train(
                    member["model"], member["latents"], member["optimizer"], buf, cfg, dev,
                    member["writer"], member["step"], max_steps=args.steps_per_round,
                ))

            ensemble = Ensemble([m["model"] for m in members]).eval()
            selected_disagreement = []

            def curiosity_policy(cloud, setting_ids, goal, image=None):
                z = torch.cat([m["latents"](setting_ids) for m in members], dim=-1)
                action, disagreement = curiosity_action(
                    ensemble, cloud, z, sampler, num_samples=cfg.mpc_samples, epsilon=args.epsilon,
                )
                selected_disagreement.append(disagreement)
                return action

            rollout_records = []
            for _ in range(args.rollouts_per_round):
                rec = T.run_rollout(env, cfg, pool, pool_t, ids, curiosity_policy, buf, rollout, task)
                rec.update(rollout=rollout, total_transitions=len(buf))
                rollout_records.append(rec)
                rollout += 1
            mean_disagreement = float(np.mean(selected_disagreement)) if selected_disagreement else 0.0
            round_rec = {
                "round": round_idx,
                "total_transitions": len(buf),
                "mean_selected_disagreement": mean_disagreement,
                "train": train_results,
                "rollouts": rollout_records,
            }
            stats["rounds"].append(round_rec)
            emit({"phase": "curiosity_round", **round_rec})
            del ensemble
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        final_results = []
        for member in members:
            final_results.append(T.train(
                member["model"], member["latents"], member["optimizer"], buf, cfg, dev,
                member["writer"], member["step"], max_steps=args.final_steps,
            ))
            member["writer"].close()

        dataset_name = f"dataset_{env_slug}_{action_sampling}.pt"
        buf.save(out / dataset_name, meta=buf.meta)
        for e, member in enumerate(members):
            torch.save({
                "model": member["model"].state_dict(),
                "latents": member["latents"].state_dict(),
                "encoder": args.encoder,
                "seed": member["seed"],
                "model_kwargs": member["model_kwargs"],
                "task": task.name,
                "env": task.env_id,
                "action_sampling": action_sampling,
                "config": asdict(cfg),
                "physics_pool": pool,
            }, out / f"member{e}" / "model.pt")
        summary = {
            "mode": "curiosity",
            "env": task.env_id,
            "action_sampling": action_sampling,
            "dataset": dataset_name,
            "args": vars(args),
            "config": asdict(cfg),
            "nominal_transitions": cfg.num_envs * cfg.pushes_per_rollout
                                   * (args.init_rollouts + args.rounds * args.rollouts_per_round),
            "kept_transitions": len(buf),
            "stats": stats,
            "final_train": final_results,
        }
        (out / "curiosity_summary.json").write_text(json.dumps(summary, indent=2))
        emit({"phase": "complete", "kept_transitions": len(buf), "dataset": dataset_name})
        print(f"saved {task.env_id} curiosity ensemble and {len(buf)} transitions to {out}", flush=True)
    finally:
        env.close()
        log.close()
        for member in locals().get("members", []):
            member["writer"].close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="runs/dynamics1/dataset.pt")
    ap.add_argument("--out", default=None,
                    help="output root (default: runs/ensemble offline, runs/hypo1 with --curiosity)")
    ap.add_argument("--encoder", default="cross_attn")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20000, help="training steps per member (no early stopping)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--residual", action="store_true", help="residual MLP head (dynamics_model.model)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--feat-dim", type=int, default=128)
    ap.add_argument("--curiosity", action="store_true",
                    help="interleave reward-free ensemble-disagreement collection with training")
    ap.add_argument("--env", default="PushBlock-v1",
                    choices=["block", "ball", "PushBlock-v1", "RollBallPhys-v1"],
                    help="single homogeneous task/environment for --curiosity")
    ap.add_argument("--num-envs", "--num_envs", dest="num_envs", type=int, default=32)
    ap.add_argument("--pushes-per-rollout", "--pushes_per_rollout", dest="pushes_per_rollout", type=int, default=5)
    ap.add_argument("--init-rollouts", "--init_rollouts", dest="init_rollouts", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--rollouts-per-round", "--rollouts_per_round", dest="rollouts_per_round", type=int, default=5)
    ap.add_argument("--steps-per-round", "--steps_per_round", dest="steps_per_round", type=int, default=2500)
    ap.add_argument("--final-steps", "--final_steps", dest="final_steps", type=int, default=10000)
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--action-sampling", "--action_sampling", dest="action_sampling",
                    choices=["uniform", "log_uniform", "multi_scale_regimes"],
                    default="multi_scale_regimes")
    ap.add_argument("--log-uniform-force", "--log_uniform_force", dest="log_uniform_force", default=None,
                    action=argparse.BooleanOptionalAction,
                    help="deprecated compatibility override for --action-sampling")
    args = ap.parse_args()

    if args.out is None:
        args.out = "runs/hypo1" if args.curiosity else "runs/ensemble"

    if args.curiosity:
        run_curiosity(args)
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    buf = TransitionBuffer.load(args.dataset)
    task = get_task(buf.meta.get("task", "block"))
    dev = "cuda"
    t = buf.tensors(dev)
    _, va = buf.split_indices(dev)
    n_settings = int(t["setting"].max()) + 1
    mag = true_flow_magnitude(t["pts_loss"][va], t["R_gt"][va], t["t_gt"][va])
    gt = apply_rigid(t["pts_loss"][va], t["R_gt"][va], t["t_gt"][va])
    print(f"dataset {len(buf)}, val {len(va)}, encoder {args.encoder}, {args.members} members x {args.steps} steps", flush=True)
    header = f"{'':22s} {'val':>8s} {'val moved':>10s}" + "".join(
        f"{f'{100*lo:.1f}-{100*hi:.0f}cm':>16s}" for lo, hi in BINS)

    preds, results = [], {}
    for k in range(args.members):
        seed = args.seed + k
        torch.manual_seed(seed)
        c = T.Config(max_train_steps=args.steps, patience=10 ** 9, encoder=args.encoder, task=task.name,
                     residual=args.residual, hidden=args.hidden, layers=args.layers, feat_dim=args.feat_dim)
        kw = T.model_kwargs(c, task)
        model = DynamicsModel(**kw).to(dev)
        lat = LatentTable(n_settings, c.latent_dim).to(dev)
        opt = torch.optim.AdamW([{"params": model.parameters(), "lr": c.lr, "weight_decay": c.weight_decay},
                                 {"params": lat.parameters(), "lr": c.latent_lr, "weight_decay": 0.0}])
        t0 = time.time()
        T.train(model, lat, opt, buf, c, dev, SummaryWriter(str(out / f"member{k}")), [0])
        torch.save({"model": model.state_dict(), "latents": lat.state_dict(), "encoder": args.encoder, "seed": seed,
                    "model_kwargs": kw, "task": task.name}, out / f"member{k}" / "model.pt")
        preds.append(predicted_points(model, lat, t, va))
        print(f"\nmember {k} trained in {(time.time() - t0) / 60:.1f} min", flush=True)
        print(header, flush=True)
        results[f"member{k}"] = report(f"member {k} alone", preds[-1], gt, mag)
        results[f"ensemble_of_{k + 1}"] = report(f"ensemble of {k + 1}", torch.stack(preds).mean(0), gt, mag)
        (out / "results.json").write_text(json.dumps(results, indent=2))
    print("\ncells: mean error (median error / distance moved)", flush=True)


if __name__ == "__main__":
    main()
