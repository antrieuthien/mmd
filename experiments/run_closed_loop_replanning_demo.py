"""
Extension 3 Demo: Real-Time Closed-Loop Warm-Start Replanning.
Runs a nominal 3-robot XECBS plan with kinodynamic guidance, injects a moving
DynamicObstacle guaranteed to intersect Agent 0's nominal path around t=30, and
benchmarks warm-start local diffusion replanning vs. cold-start replanning.
"""

import os
import sys
from datetime import datetime

_script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.join(_script_dir, "mmd") if os.path.isdir(os.path.join(_script_dir, "mmd")) else os.path.join(os.path.dirname(_script_dir), "mmd")
_project_root = os.path.dirname(_script_dir)
os.chdir(os.path.join(base_dir, "scripts", "inference"))
sys.path.insert(0, base_dir)
sys.path.insert(0, os.path.join(base_dir, "deps", "torch_robotics"))
sys.path.insert(0, os.path.join(base_dir, "deps", "experiment_launcher"))
sys.path.insert(0, os.path.join(base_dir, "deps", "motion_planning_baselines"))

import torch
import numpy as np
import matplotlib.pyplot as plt

from mmd.common import get_start_goal_pos_circle
from mmd.common.conflicts import PointConflict
from mmd.common.constraints import MultiPointConstraint
from mmd.common.kinodynamics import NATIVE_DT_DEFAULT
from mmd.config.mmd_params import MMDParams as params
from mmd.planners.multi_agent.cbs import CBS
from mmd.planners.replanning import (
    ClosedLoopWarmStartReplanner,
    DynamicObstacle,
    detect_dynamic_obstacle_conflicts,
)
from mmd.planners.single_agent.mpd_ensemble import MPDEnsemble
from torch_robotics.torch_utils.torch_utils import get_torch_device

output_dir = os.path.join(_project_root, "docs", "extensions_results")
os.makedirs(output_dir, exist_ok=True)

num_agents = 3
dt = NATIVE_DT_DEFAULT
robot_radius = params.robot_planar_disk_radius  # 0.05
profiles = ["differential_drive"] * num_agents

device_str = "cuda" if torch.cuda.is_available() else "cpu"
device = get_torch_device(device_str)
tensor_args = {"device": device, "dtype": torch.float32}

torch.random.manual_seed(24)
start_l, goal_l = get_start_goal_pos_circle(num_agents, 0.8)
start_l = [s.to(**tensor_args) for s in start_l]
goal_l = [g.to(**tensor_args) for g in goal_l]

model_ids = ["EnvEmptyNoWait2D-RobotPlanarDisk"]
transforms = {0: torch.zeros(2, **tensor_args)}
results_dir = os.path.join(base_dir, "scripts", "inference", "results", "ext3_tmp_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(results_dir, exist_ok=True)

common_args = dict(
    planner_alg="mmd",
    use_guide_on_extra_objects_only=params.use_guide_on_extra_objects_only,
    n_samples=params.n_samples,
    start_guide_steps_fraction=params.start_guide_steps_fraction,
    n_guide_steps=params.n_guide_steps,
    n_diffusion_steps_without_noise=params.n_diffusion_steps_without_noise,
    weight_grad_cost_collision=params.weight_grad_cost_collision,
    weight_grad_cost_smoothness=params.weight_grad_cost_smoothness,
    weight_grad_cost_constraints=params.weight_grad_cost_constraints,
    weight_grad_cost_soft_constraints=params.weight_grad_cost_soft_constraints,
    factor_num_interpolated_points_for_collision=params.factor_num_interpolated_points_for_collision,
    trajectory_duration=params.trajectory_duration,
    device=device_str,
    debug=False,
    seed=24,
    results_dir=results_dir,
    trained_models_dir=os.path.join(base_dir, "data_trained_models"),
    n_local_inference_noising_steps=4,
    n_local_inference_denoising_steps=4,
    model_ids=model_ids,
    transforms=transforms,
)

# Disable global flag; pass per-agent profiles explicitly
params.use_kinodynamic_guidance = False
low_level_planner_l = []
for i in range(num_agents):
    args_i = dict(common_args)
    args_i["start_state_pos"] = start_l[i]
    args_i["goal_state_pos"] = goal_l[i]
    args_i["kinodynamic_profile"] = profiles[i]
    low_level_planner_l.append(MPDEnsemble(**args_i))

ref_task = low_level_planner_l[0].task
ref_robot = low_level_planner_l[0].robot

# Step 1: Initial nominal plan via XECBS
cbs = CBS(
    low_level_planner_l,
    start_l,
    goal_l,
    reference_task=ref_task,
    reference_robot=ref_robot,
    is_xcbs=True,
    is_ecbs=True,
    start_time_l=[0] * num_agents,
    runtime_limit=120,
    conflict_type_to_constraint_types={PointConflict: {MultiPointConstraint}},
)

nominal_paths_l, nominal_ct_exp, nominal_status, nominal_coll = cbs.plan(runtime_limit=120)
print(f"\nNominal XECBS plan: status={nominal_status}, collisions={nominal_coll}, ct_exp={nominal_ct_exp}")

# Build nominal batches per agent (ensure every agent has a (B, H, D) batch from its planner)
nominal_batches_l = []
for i in range(num_agents):
    batch_i = low_level_planner_l[i].recent_call_data.trajs_final
    if batch_i is None:
        batch_i = nominal_paths_l[i].unsqueeze(0)
    nominal_batches_l.append(batch_i.detach().clone())

# Step 2: Inject a moving obstacle guaranteed to cross Agent 0's path at t = 30
t_hit = 30
hit_xy = nominal_paths_l[0][t_hit, :2].detach().cpu().numpy()
obs_vel = (0.0, 0.25)  # moves upward at 0.25 m/s
obs_start = (float(hit_xy[0] - obs_vel[0] * t_hit * dt), float(hit_xy[1] - obs_vel[1] * t_hit * dt))
obstacle = DynamicObstacle(
    name="moving_cart",
    start_pos=obs_start,
    velocity=obs_vel,
    radius=0.14,
    appear_step=0,
)
obstacles = [obstacle]

# Confirm conflict exists before replanning
pre_check = detect_dynamic_obstacle_conflicts(
    nominal_paths_l, obstacles, robot_radius=robot_radius, dt=dt, safety_margin=0.04
)
print(f"Pre-replan obstacle conflict check: affected_agents={pre_check['affected_agents']}, min_clr={pre_check['min_clearance_per_agent']}")

replanner = ClosedLoopWarmStartReplanner(safety_margin=0.04, soft_constraint_stride=2)

# Step 3: Benchmark warm_start vs cold_start on the exact same scenario
warm_res = replanner.replan(
    low_level_planner_l=low_level_planner_l,
    start_l=start_l,
    goal_l=goal_l,
    nominal_paths_l=nominal_paths_l,
    nominal_batches_l=nominal_batches_l,
    obstacles=obstacles,
    robot_radius=robot_radius,
    dt=dt,
    mode="warm_start",
    n_noising_steps=4,
    n_denoising_steps=4,
    profiles=profiles,
)

cold_res = replanner.replan(
    low_level_planner_l=low_level_planner_l,
    start_l=start_l,
    goal_l=goal_l,
    nominal_paths_l=nominal_paths_l,
    nominal_batches_l=nominal_batches_l,
    obstacles=obstacles,
    robot_radius=robot_radius,
    dt=dt,
    mode="cold_start",
    n_noising_steps=4,
    n_denoising_steps=4,
    profiles=profiles,
)

speedup = cold_res.replan_time_s / warm_res.replan_time_s if warm_res.replan_time_s > 1e-9 else float("inf")

lines = []
lines.append("=====================================================================================")
lines.append("        EXTENSION 3: CLOSED-LOOP WARM-START VS. COLD-START REPLANNING REPORT         ")
lines.append("=====================================================================================")
lines.append(f"Scenario: Circle (r=0.8), N={num_agents}, Seed=24, dt={dt:.5f} s, robot_radius={robot_radius}")
lines.append(f"Dynamic Obstacle: '{obstacle.name}' start=({obs_start[0]:.3f}, {obs_start[1]:.3f}), vel={obs_vel}, radius={obstacle.radius}")
lines.append(f"Nominal Hit Point (R1, t={t_hit}): ({hit_xy[0]:.3f}, {hit_xy[1]:.3f})")
lines.append(f"Affected Agents: {[a + 1 for a in warm_res.affected_agents]} (0-indexed: {warm_res.affected_agents})")
lines.append("-" * 85)
lines.append(f"{'Metric':<34} | {'Warm-Start (4/4)':<22} | {'Cold-Start (full)':<22}")
lines.append("-" * 85)
lines.append(f"{'Replan Latency (s)':<34} | {warm_res.replan_time_s:<22.3f} | {cold_res.replan_time_s:<22.3f}")
lines.append(f"{'Effective Frequency (Hz)':<34} | {warm_res.effective_hz:<22.2f} | {cold_res.effective_hz:<22.2f}")
lines.append(f"{'Min Obs Clearance Before (m)':<34} | {warm_res.min_obstacle_clearance_before:<22.4f} | {cold_res.min_obstacle_clearance_before:<22.4f}")
lines.append(f"{'Min Obs Clearance After (m)':<34} | {warm_res.min_obstacle_clearance_after:<22.4f} | {cold_res.min_obstacle_clearance_after:<22.4f}")
lines.append(f"{'Obstacle Collisions After':<34} | {warm_res.obstacle_collisions_after:<22} | {cold_res.obstacle_collisions_after:<22}")
lines.append(f"{'Inter-Robot Collisions After':<34} | {warm_res.inter_robot_collisions_after:<22} | {cold_res.inter_robot_collisions_after:<22}")
lines.append("-" * 85)
lines.append(f"Warm-Start Speedup vs. Cold-Start: {speedup:.2f}x")
lines.append("=" * 85)

report_txt = "\n".join(lines)
print("\n" + report_txt)
report_path = os.path.join(output_dir, "closed_loop_replanning_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_txt + "\n")

# Plot comparison figure
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
horizon = nominal_paths_l[0].shape[0]
obs_traj = obstacle.trajectory(horizon, dt=dt).numpy()

fig, axes = plt.subplots(1, 4, figsize=(20, 5.0))

for ax, title, paths in [
    (axes[0], "Nominal Plan (Hits Dynamic Obs)", nominal_paths_l),
    (axes[1], f"Warm-Start Replan ({warm_res.replan_time_s:.2f}s)", warm_res.paths_l),
    (axes[2], f"Cold-Start Replan ({cold_res.replan_time_s:.2f}s)", cold_res.paths_l),
]:
    for i, p in enumerate(paths):
        xy = p[..., :2].detach().cpu().numpy()
        ax.plot(xy[:, 0], xy[:, 1], color=colors[i], linewidth=2.3, label=f"Robot {i+1}")
        ax.scatter(xy[0, 0], xy[0, 1], color=colors[i], marker="o", s=70, edgecolors="black", zorder=5)
        ax.scatter(xy[-1, 0], xy[-1, 1], color=colors[i], marker="X", s=90, edgecolors="black", zorder=5)
    ax.plot(obs_traj[:, 0], obs_traj[:, 1], color="crimson", linestyle="--", linewidth=1.8, label="Moving Obs")
    obs_circle = plt.Circle(obs_traj[t_hit], obstacle.radius, color="crimson", alpha=0.35, label=f"Obs @ t={t_hit}")
    ax.add_patch(obs_circle)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.5)

# Panel 4: Latency & Clearance bars
ax = axes[3]
modes = ["Warm-Start\n(4/4 steps)", "Cold-Start\n(full schedule)"]
latencies = [warm_res.replan_time_s, cold_res.replan_time_s]
clearances = [warm_res.min_obstacle_clearance_after, cold_res.min_obstacle_clearance_after]
x = np.arange(len(modes))
w = 0.35
b1 = ax.bar(x - w / 2, latencies, width=w, color="#1f77b4", label="Latency (s)")
ax.set_ylabel("Replan Latency (s)", color="#1f77b4")
ax.set_xticks(x)
ax.set_xticklabels(modes)
ax2 = ax.twinx()
b2 = ax2.bar(x + w / 2, clearances, width=w, color="#2ca02c", label="Min Clearance After (m)")
ax2.axhline(0.0, color="red", linestyle=":", linewidth=1.2)
ax2.set_ylabel("Min Obs Clearance (m)", color="#2ca02c")
ax.set_title(f"Latency vs. Clearance ({speedup:.2f}x speedup)", fontsize=11, fontweight="bold")
for bar in b1:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.2f}s", ha="center", va="bottom", fontsize=8)
for bar in b2:
    ax2.text(bar.get_x() + bar.get_width() / 2, max(bar.get_height(), 0.0), f"{bar.get_height():.3f}m", ha="center", va="bottom", fontsize=8)
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(output_dir, "closed_loop_replanning_comparison.png")
plt.savefig(fig_path, dpi=200)
plt.close()

print(f"\nSaved report: {report_path}")
print(f"Saved figure: {fig_path}")
