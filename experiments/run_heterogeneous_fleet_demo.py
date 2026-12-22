"""
Extension 2 Demo: Heterogeneous Multi-Robot Fleet (Differential-Drive AMR,
Ackermann Steered Robot, Holonomic Omni/Mecanum) on Circle Intersection (N = 3).
"""

import os
import sys
import time
import pickle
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
from mmd.common.experiments import MultiAgentPlanningSingleTrialConfig
from mmd.common.kinodynamics import (
    NATIVE_DT_DEFAULT,
    ROBOT_PROFILES,
    evaluate_trajectory_kinodynamics,
)
from mmd.config.mmd_params import MMDParams as params
from scripts.inference.inference_multi_agent import run_multi_agent_trial

output_dir = os.path.join(_project_root, "docs", "extensions_results")
os.makedirs(output_dir, exist_ok=True)

num_agents = 3
profiles = ["differential_drive", "ackermann", "holonomic"]
dt = NATIVE_DT_DEFAULT

params.use_kinodynamic_guidance = False  # per-agent profiles override global flag
params.robot_kinodynamic_profiles = None

cfg = MultiAgentPlanningSingleTrialConfig()
cfg.num_agents = num_agents
cfg.instance_name = "ext2_heterogeneous_fleet"
cfg.multi_agent_planner_class = "XECBS"
cfg.single_agent_planner_class = "MPDEnsemble"
cfg.stagger_start_time_dt = 0
cfg.runtime_limit = 180
cfg.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
cfg.render_animation = False
cfg.global_model_ids = [["EnvEmptyNoWait2D-RobotPlanarDisk"]]
cfg.agent_skeleton_l = [[[0, 0]]] * num_agents
cfg.agent_kinodynamic_profiles = profiles

torch.random.manual_seed(24)
cfg.start_state_pos_l, cfg.goal_state_pos_l = get_start_goal_pos_circle(num_agents, 0.8)

t0 = time.time()
run_multi_agent_trial(cfg)
wall_time = time.time() - t0

res_dir = os.path.join(
    base_dir,
    "scripts",
    "inference",
    "results",
    cfg.time_str,
    f"instance_name___{cfg.instance_name}",
    f"num_agents___{num_agents}",
    "planner___XECBS",
    "single_agent_planner___MPDEnsemble",
    "0",
)
with open(os.path.join(res_dir, "results.pkl"), "rb") as fp:
    res = pickle.load(fp)

paths_l = res.agent_path_l
evals = [evaluate_trajectory_kinodynamics(paths_l[i], profile=profiles[i], dt=dt) for i in range(num_agents)]

# Format report
lines = []
lines.append("=====================================================================================")
lines.append("             EXTENSION 2: HETEROGENEOUS MULTI-ROBOT FLEET REPORT                     ")
lines.append("=====================================================================================")
lines.append(f"Scenario: Circle (r=0.8), N={num_agents}, Seed=24, XECBS + MPDEnsemble, dt={dt:.5f} s")
lines.append(f"Success: {res.success_status} | Collisions: {res.num_collisions_in_solution} | CT Exp: {res.num_ct_expansions}")
lines.append(f"Data Adherence: {res.data_adherence * 100:.2f}% | Path Len/Agent: {res.path_length_per_agent:.3f} m")
lines.append(f"Planner Time: {res.planning_time:.2f} s | Wall Time (incl. init): {wall_time:.2f} s")
lines.append("-" * 85)
lines.append(
    f"{'Agent':<7} | {'Profile':<20} | {'Peak |k|':<9} | {'k Viol%':<8} | {'Peak |w|':<9} | {'Peak a':<8} | {'a Viol%':<8} | {'Cusps':<5}"
)
lines.append("-" * 85)
for i, ev in enumerate(evals):
    lines.append(
        f"R{i+1:<6} | {ev['profile_type']:<20} | {ev['peak_kappa']:<9.3f} | {ev['kappa_viol_rate']:<8.2f} | "
        f"{ev['peak_omega']:<9.3f} | {ev['peak_acc']:<8.3f} | {ev['acc_viol_rate']:<8.2f} | {ev['cusp_count']:<5}"
    )
lines.append("=" * 85)
lines.append("\nPhysical Bounds Used:")
for pname in profiles:
    p = ROBOT_PROFILES[pname]
    lines.append(
        f"  - {p.robot_type:<20}: kappa_max={p.kappa_max}, omega_max={p.omega_max}, a_max={p.a_max}, "
        f"v_max={p.v_max}, w_cusp={p.w_cusp}, lambda_kino={p.weight_grad_cost_kino}"
    )

report_txt = "\n".join(lines)
print("\n" + report_txt)
report_path = os.path.join(output_dir, "heterogeneous_fleet_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_txt + "\n")

# Plot trajectories + curvature/acceleration profiles
colors = ["#1f77b4", "#d62728", "#2ca02c"]
labels = [
    "R1: Differential-Drive AMR",
    "R2: Ackermann (L=0.5m, 30 deg)",
    "R3: Holonomic (Omni/Mecanum)",
]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

# Panel 1: 2D Trajectories
ax = axes[0]
for i in range(num_agents):
    xy = paths_l[i][..., :2].detach().cpu().numpy()
    ax.plot(xy[:, 0], xy[:, 1], color=colors[i], linewidth=2.5, label=labels[i])
    ax.scatter(xy[0, 0], xy[0, 1], color=colors[i], marker="o", s=90, edgecolors="black", zorder=5)
    ax.scatter(xy[-1, 0], xy[-1, 1], color=colors[i], marker="X", s=110, edgecolors="black", zorder=5)
circle = plt.Circle((0, 0), 0.8, color="gray", fill=False, linestyle="--", alpha=0.5)
ax.add_patch(circle)
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.set_aspect("equal")
ax.set_title("Heterogeneous Fleet 2D Trajectories", fontsize=12, fontweight="bold")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize=8.5)

timesteps = np.arange(paths_l[0].shape[0]) * dt

# Panel 2: Curvature vs bounds
ax = axes[1]
for i in range(num_agents):
    ax.plot(timesteps, np.abs(evals[i]["kappa"]), color=colors[i], linewidth=2.0, label=f"R{i+1} ({profiles[i]})")
ax.axhline(ROBOT_PROFILES["differential_drive"].kappa_max, color=colors[0], linestyle=":", label="Diff-Drive k_max=2.0")
ax.axhline(ROBOT_PROFILES["ackermann"].kappa_max, color=colors[1], linestyle="--", label="Ackermann k_max=1.15")
ax.set_title("Absolute Curvature |kappa| vs. Bounds", fontsize=12, fontweight="bold")
ax.set_xlabel("Time (s)")
ax.set_ylabel("|kappa| (1/m)")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize=8)

# Panel 3: Linear Acceleration vs bounds
ax = axes[2]
for i in range(num_agents):
    ax.plot(timesteps, evals[i]["a"], color=colors[i], linewidth=2.0, label=f"R{i+1} ({profiles[i]})")
    a_lim = ROBOT_PROFILES[profiles[i]].a_max
    ax.axhline(a_lim, color=colors[i], linestyle=":", alpha=0.8)
ax.set_title("Total Acceleration a vs. Per-Robot Limits", fontsize=12, fontweight="bold")
ax.set_xlabel("Time (s)")
ax.set_ylabel("a (m/s^2)")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize=8)

plt.tight_layout()
fig_path = os.path.join(output_dir, "heterogeneous_fleet_trajectories.png")
plt.savefig(fig_path, dpi=200)
plt.close()

print(f"\nSaved report: {report_path}")
print(f"Saved figure: {fig_path}")
