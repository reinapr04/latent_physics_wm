"""Where on the table can the push primitive actually push the object? Places the object on a grid
of positions (one env each), commands a push toward the middle / toward the robot, and prints
contact, the timeout flag and how far the object moved. Run from the repo root:
    python scripts/reach_test.py block ; python scripts/reach_test.py ball"""
import sys, warnings
import torch
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
from env import PushPrimitiveConfig, get_task, make_push_env
from env.observation import OBS_MODE
from train_dynamics import Config, make_physics_pool, task_defaults

task = get_task(sys.argv[1] if len(sys.argv) > 1 else "block")
xs = [-0.25, -0.15, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20]
ys = [0.0, 0.10, 0.20, 0.30]
grid = [(x, y) for y in ys for x in xs]
n = len(grid)
cfg = Config(seed=0, num_envs=n, pool_size=n, task=task.name, **task_defaults(task))
pool, _ = make_physics_pool(cfg)
env = make_push_env(num_envs=n, obs_mode=OBS_MODE, task=task, push_config=PushPrimitiveConfig(phase_timeout=2.0))
u = env.unwrapped
u.set_physics(pool)
env.reset(seed=0, options={"reconfigure": True})
xy = torch.tensor(grid, dtype=torch.float32)
h = task.half_size
for label, target in [("toward the middle (0.05, 0)", torch.tensor([0.05, 0.0])), ("toward the robot (-x)", None),
                      ("away from the robot (+x)", "plusx")]:
    env.reset(seed=0, options={"block_xy": xy})
    pos = u.obj.pose.p[:, :2].cpu()
    if target is None:
        d = torch.tensor([[-1.0, 0.0]]).expand(n, 2)
    elif isinstance(target, str):
        d = torch.tensor([[1.0, 0.0]]).expand(n, 2)
    else:
        d = target - pos
    d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-6)
    p = torch.cat([pos - h * d, torch.full((n, 1), 0.02 if task.shape == "box" else 0.03)], 1)
    a = torch.cat([p, d, torch.full((n, 1), 1.5), torch.full((n, 1), 0.4)], 1).to(u.device)
    _, _, _, _, info = env.step(a)
    moved = 100 * (u.obj.pose.p[:, :2].cpu() - pos).norm(dim=1)
    print(f"\n== {task.name}: push {label}  (contact / timed_out / moved cm)")
    for y in ys:
        row = []
        for x in xs:
            i = grid.index((x, y))
            c, t = bool(info["push"]["made_contact"][i]), bool(info["push"]["timed_out"][i])
            row.append(f"x{x:+.2f}:{'C' if c else '-'}{'T' if t else ' '}{moved[i]:4.1f}")
        print(f"  y={y:.2f}  " + "  ".join(row))
env.close()
