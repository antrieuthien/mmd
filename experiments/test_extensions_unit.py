"""
Unit tests verifying all 3 extensions:
  1. Backward compatibility of CostKinodynamicsAMR & native dt = 5.0 / 63.
  2. Heterogeneous fleet profiles (differential_drive, ackermann, holonomic)
     including Ackermann cusp/reversal penalty and finite gradients.
  3. DynamicObstacle and conflict detection emitting valid MultiPointConstraints.
"""

import os
import sys

_script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.join(_script_dir, "mmd") if os.path.isdir(os.path.join(_script_dir, "mmd")) else os.path.join(os.path.dirname(_script_dir), "mmd")
sys.path.insert(0, base_dir)
sys.path.insert(0, os.path.join(base_dir, "deps", "torch_robotics"))
sys.path.insert(0, os.path.join(base_dir, "deps", "experiment_launcher"))
sys.path.insert(0, os.path.join(base_dir, "deps", "motion_planning_baselines"))

import torch
from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
from mmd.common.kinodynamics import (
    NATIVE_DT_DEFAULT,
    CostKinodynamicsAMR,
    CostKinodynamicsHeterogeneous,
    ROBOT_PROFILES,
    build_kinodynamic_cost,
    evaluate_trajectory_kinodynamics,
)
from mmd.planners.replanning import DynamicObstacle, detect_dynamic_obstacle_conflicts

tensor_args = {"device": "cpu", "dtype": torch.float32}
robot = RobotPlanarDisk(tensor_args=tensor_args)
H = 64
dt = NATIVE_DT_DEFAULT

# 1. Verify backward-compatible CostKinodynamicsAMR
cost_amr = CostKinodynamicsAMR(robot=robot, n_support_points=H, dt=dt, tensor_args=tensor_args)
t = torch.linspace(0, 1, H)
traj_smooth = torch.stack([0.8 * torch.cos(torch.pi * t), 0.8 * torch.sin(torch.pi * t)], dim=-1)
traj_smooth_4d = torch.cat([traj_smooth, torch.zeros_like(traj_smooth)], dim=-1).unsqueeze(0)
assert torch.isfinite(cost_amr.eval(traj_smooth_4d)).all()

# 2. Build a sharp low-speed 90-degree corner (tests holonomic vs ackermann)
x_c = torch.cat([torch.linspace(-0.3, 0.0, 32), torch.zeros(32)])
y_c = torch.cat([torch.zeros(32), torch.linspace(0.0, 0.3, 32)])
traj_corner = torch.stack([x_c, y_c], dim=-1)
traj_corner_4d = torch.cat([traj_corner, torch.zeros_like(traj_corner)], dim=-1).unsqueeze(0)

# Build a 180-degree reversal cusp trajectory (tests Ackermann cusp penalty)
x_rev = torch.cat([torch.linspace(-0.4, 0.4, 32), torch.linspace(0.4, -0.4, 32)])
y_rev = torch.zeros(H)
traj_cusp = torch.stack([x_rev, y_rev], dim=-1)
traj_cusp_4d = torch.cat([traj_cusp, torch.zeros_like(traj_cusp)], dim=-1).unsqueeze(0)

print(f"Native dt: {dt:.6f} s")
print(f"Profiles available: {list(ROBOT_PROFILES.keys())}")

costs_corner = {}
for pname in ["differential_drive", "ackermann", "holonomic"]:
    cost_fn, w = build_kinodynamic_cost(pname, robot, H, dt=dt, tensor_args=tensor_args)
    inp = traj_corner_4d.clone().requires_grad_(True)
    c = cost_fn.eval(inp)
    g = torch.autograd.grad(c, inp)[0]
    assert torch.isfinite(c).all(), f"Non-finite cost for {pname}"
    assert torch.isfinite(g).all(), f"Non-finite grad for {pname}"
    costs_corner[pname] = float(c.item())
    print(f"  [{pname}] corner_cost={c.item():.5f}, grad_norm={torch.linalg.norm(g).item():.4f}, weight={w}")

# Holonomic disables curvature & omega penalties
holo_cost_fn = CostKinodynamicsHeterogeneous(robot, H, dt=dt, profile="holonomic", tensor_args=tensor_args)
assert holo_cost_fn.w_kappa == 0.0 and holo_cost_fn.w_omega == 0.0
assert costs_corner["holonomic"] < costs_corner["ackermann"], "Holonomic should have lower sharp-corner cost than Ackermann!"

# Ackermann cusp reversal test
ack_cost_fn, _ = build_kinodynamic_cost("ackermann", robot, H, dt=dt, tensor_args=tensor_args)
inp_cusp = traj_cusp_4d.clone().requires_grad_(True)
c_cusp = ack_cost_fn.eval(inp_cusp)
g_cusp = torch.autograd.grad(c_cusp, inp_cusp)[0]
assert torch.isfinite(g_cusp).all(), "Non-finite grad on Ackermann cusp!"
eval_cusp = evaluate_trajectory_kinodynamics(traj_cusp, profile="ackermann", dt=dt)
print(f"  [ackermann cusp] cost={c_cusp.item():.5f}, grad_norm={torch.linalg.norm(g_cusp).item():.4f}, cusp_count={eval_cusp['cusp_count']}")
assert eval_cusp["cusp_count"] > 0, "Expected cusp_count > 0 for reversal trajectory!"
assert c_cusp.item() > ack_cost_fn.eval(traj_smooth_4d).item(), "Cusp trajectory must cost more than smooth arc!"

# Holonomic violation rates should be 0 for kappa and omega
eval_holo = evaluate_trajectory_kinodynamics(traj_corner, profile="holonomic", dt=dt)
assert eval_holo["kappa_viol_rate"] == 0.0 and eval_holo["omega_viol_rate"] == 0.0

# 3. DynamicObstacle & conflict detection test
path_straight = torch.stack([torch.linspace(-0.8, 0.8, H), torch.zeros(H)], dim=-1)
obs_crossing = DynamicObstacle(
    name="crossing_amr",
    start_pos=(0.0, -0.5),
    velocity=(0.0, 0.5 / (32 * dt)),
    radius=0.12,
    appear_step=0,
)
conflicts = detect_dynamic_obstacle_conflicts(
    paths_l=[path_straight],
    obstacles=[obs_crossing],
    robot_radius=0.05,
    dt=dt,
    safety_margin=0.04,
)
assert conflicts["affected_agents"] == [0], f"Expected agent 0 affected, got {conflicts['affected_agents']}"
c_list = conflicts["constraints_per_agent"][0]
assert len(c_list) == 1
for t_lo, t_hi in c_list[0].get_t_range_l():
    assert 1 <= t_lo <= H - 2, f"Constraint timestep {t_lo} out of bounds!"
print(f"  [dynamic obstacle] affected={conflicts['affected_agents']}, min_clr={conflicts['min_clearance_per_agent'][0]:.4f}, n_spheres={len(c_list[0].get_q_l())}")

print("[SUCCESS] All extension unit tests passed!")
