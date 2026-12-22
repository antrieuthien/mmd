import sys
import os
import time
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
from mmd.common.experiments import MultiAgentPlanningSingleTrialConfig, TrialSuccessStatus
from mmd.common import get_start_goal_pos_circle
from mmd.config.mmd_params import MMDParams as params
from mmd.common.kinodynamics import compute_velocities_and_accelerations
from scripts.inference.inference_multi_agent import run_multi_agent_trial

output_doc_dir = os.path.join(_project_root, "docs", "reproduction_results")
os.makedirs(output_doc_dir, exist_ok=True)

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
num_agents = 3
kappa_max = 2.0
omega_max = 1.5
a_max = 1.2
v_max = 1.0

eval_cases = [
    {"name": "Baseline_MMD", "use_kino": False},
    {"name": "Proposed_KinoGuided_MMD", "use_kino": True},
]

case_data = {}

for case in eval_cases:
    case_name = case["name"]
    use_kino = case["use_kino"]
    
    print(f"\n=======================================================")
    print(f"Executing: {case_name} (use_kinodynamic_guidance={use_kino})")
    print(f"=======================================================")
    
    # Configure parameters
    params.use_kinodynamic_guidance = use_kino
    params.weight_grad_cost_kino = 2e-2
    params.kappa_max = kappa_max
    params.omega_max = omega_max
    params.a_max = a_max
    params.v_max = v_max
    
    cfg = MultiAgentPlanningSingleTrialConfig()
    cfg.num_agents = num_agents
    cfg.instance_name = f"eval_{case_name}"
    cfg.multi_agent_planner_class = "XECBS"
    cfg.single_agent_planner_class = "MPDEnsemble"
    cfg.stagger_start_time_dt = 0
    cfg.runtime_limit = 60 * 3
    cfg.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    cfg.render_animation = True if use_kino else False
    cfg.global_model_ids = [["EnvEmptyNoWait2D-RobotPlanarDisk"]]
    cfg.agent_skeleton_l = [[[0, 0]]] * num_agents
    
    torch.random.manual_seed(24)
    cfg.start_state_pos_l, cfg.goal_state_pos_l = get_start_goal_pos_circle(num_agents, 0.8)
    
    t0 = time.time()
    run_multi_agent_trial(cfg)
    plan_time = time.time() - t0
    
    # Load the resulting paths from results directory
    res_dir = os.path.join(
        base_dir, "scripts", "inference", "results",
        cfg.time_str, f"instance_name___{cfg.instance_name}",
        f"num_agents___{num_agents}", "planner___XECBS",
        "single_agent_planner___MPDEnsemble", "0"
    )
    import pickle
    with open(os.path.join(res_dir, "results.pkl"), "rb") as fp:
        trial_result = pickle.load(fp)
    
    paths_l = trial_result.agent_path_l # list of trajectories [H, 2] or [H, 4]
    
    # Compute Kinodynamic Metrics across agents
    all_kappas = []
    all_omegas = []
    all_accs = []
    all_vels = []
    
    for agent_id, p in enumerate(paths_l):
        p_tensor = p[..., :2].unsqueeze(0).float() # (1, H, 2)
        kino = compute_velocities_and_accelerations(p_tensor, dt=0.1)
        all_kappas.append(kino["kappa"].squeeze(0).detach().cpu().numpy())
        all_omegas.append(kino["omega"].squeeze(0).detach().cpu().numpy())
        all_accs.append(kino["a"].squeeze(0).detach().cpu().numpy())
        all_vels.append(kino["v"].squeeze(0).detach().cpu().numpy())
        
    all_kappas_arr = np.concatenate(all_kappas)
    all_omegas_arr = np.concatenate(all_omegas)
    all_accs_arr = np.concatenate(all_accs)
    
    # Compute metrics
    peak_kappa = float(np.max(np.abs(all_kappas_arr)))
    kappa_viol_rate = float(np.mean(np.abs(all_kappas_arr) > kappa_max) * 100)
    peak_omega = float(np.max(np.abs(all_omegas_arr)))
    omega_viol_rate = float(np.mean(np.abs(all_omegas_arr) > omega_max) * 100)
    peak_acc = float(np.max(np.abs(all_accs_arr)))
    acc_viol_rate = float(np.mean(np.abs(all_accs_arr) > a_max) * 100)
    
    case_data[case_name] = {
        "paths": paths_l,
        "planning_time": round(plan_time, 2),
        "peak_kappa": round(peak_kappa, 3),
        "kappa_viol_rate": round(kappa_viol_rate, 2),
        "peak_omega": round(peak_omega, 3),
        "omega_viol_rate": round(omega_viol_rate, 2),
        "peak_acc": round(peak_acc, 3),
        "acc_viol_rate": round(acc_viol_rate, 2),
        "kappas": all_kappas,
        "omegas": all_omegas,
        "accs": all_accs,
        "res_dir": res_dir
    }

print("\n\n==========================================================================")
print("                   KINODYNAMIC COMPARISON REPORT                          ")
print("==========================================================================")
print(f"{'Metric':<32} | {'Baseline MMD':<16} | {'Proposed Kino-Guided':<16}")
print("-" * 72)
print(f"{'Peak Curvature (1/m)':<32} | {case_data['Baseline_MMD']['peak_kappa']:<16} | {case_data['Proposed_KinoGuided_MMD']['peak_kappa']:<16}")
print(f"{'Curvature Violation Rate (%)':<32} | {case_data['Baseline_MMD']['kappa_viol_rate']:<16} | {case_data['Proposed_KinoGuided_MMD']['kappa_viol_rate']:<16}")
print(f"{'Peak Angular Vel (rad/s)':<32} | {case_data['Baseline_MMD']['peak_omega']:<16} | {case_data['Proposed_KinoGuided_MMD']['peak_omega']:<16}")
print(f"{'Angular Vel Violation Rate (%)':<32} | {case_data['Baseline_MMD']['omega_viol_rate']:<16} | {case_data['Proposed_KinoGuided_MMD']['omega_viol_rate']:<16}")
print(f"{'Peak Acceleration (m/s^2)':<32} | {case_data['Baseline_MMD']['peak_acc']:<16} | {case_data['Proposed_KinoGuided_MMD']['peak_acc']:<16}")
print(f"{'Acceleration Violation Rate (%)':<32} | {case_data['Baseline_MMD']['acc_viol_rate']:<16} | {case_data['Proposed_KinoGuided_MMD']['acc_viol_rate']:<16}")
print(f"{'Planning Time (s)':<32} | {case_data['Baseline_MMD']['planning_time']:<16} | {case_data['Proposed_KinoGuided_MMD']['planning_time']:<16}")

# -------------------------------------------------------------
# PLOT 1: 2D Multi-Robot Trajectories Comparison
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

for idx, (cname, title) in enumerate([("Baseline_MMD", "Baseline MMD (Unconstrained)"), 
                                      ("Proposed_KinoGuided_MMD", "Proposed Kino-Guided MMD (AMR Vi Sai)")]):
    ax = axes[idx]
    paths = case_data[cname]["paths"]
    for i, p in enumerate(paths):
        xy = p[..., :2].detach().cpu().numpy()
        ax.plot(xy[:, 0], xy[:, 1], color=colors[i], linewidth=2.5, label=f"Robot {i+1}")
        ax.scatter(xy[0, 0], xy[0, 1], color=colors[i], marker='o', s=90, edgecolors='black', label="Start" if i==0 else "")
        ax.scatter(xy[-1, 0], xy[-1, 1], color=colors[i], marker='X', s=110, edgecolors='black', label="Goal" if i==0 else "")
    
    # Draw boundary circle
    circle = plt.Circle((0, 0), 0.8, color='gray', fill=False, linestyle='--', alpha=0.5)
    ax.add_patch(circle)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)

plt.tight_layout()
traj_plot_path = os.path.join(output_doc_dir, "kino_vs_baseline_trajectories.png")
plt.savefig(traj_plot_path, dpi=200)
plt.close()
print(f"Saved trajectory comparison plot to: {traj_plot_path}")

# -------------------------------------------------------------
# PLOT 2: Profiles of Curvature, Angular Velocity, Acceleration
# -------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
timesteps = np.arange(64) * 0.1

# Curvature
ax0 = axes[0]
for i in range(num_agents):
    ax0.plot(timesteps, case_data["Baseline_MMD"]["kappas"][i], linestyle='--', color=colors[i], label=f"R{i+1} Baseline" if i==0 else "")
    ax0.plot(timesteps, case_data["Proposed_KinoGuided_MMD"]["kappas"][i], linestyle='-', color=colors[i], linewidth=2, label=f"R{i+1} Kino-Guided" if i==0 else "")
ax0.axhline(kappa_max, color='red', linestyle=':', label=f"kappa_max={kappa_max}")
ax0.axhline(-kappa_max, color='red', linestyle=':')
ax0.set_ylabel("Curvature kappa (1/m)", fontsize=11)
ax0.set_title("Curvature Profiles Comparison Over Time", fontsize=12, fontweight='bold')
ax0.grid(True, alpha=0.3)
ax0.legend(loc='upper right')

# Angular velocity
ax1 = axes[1]
for i in range(num_agents):
    ax1.plot(timesteps, case_data["Baseline_MMD"]["omegas"][i], linestyle='--', color=colors[i])
    ax1.plot(timesteps, case_data["Proposed_KinoGuided_MMD"]["omegas"][i], linestyle='-', color=colors[i], linewidth=2)
ax1.axhline(omega_max, color='red', linestyle=':', label=f"omega_max={omega_max}")
ax1.axhline(-omega_max, color='red', linestyle=':')
ax1.set_ylabel("Angular Vel omega (rad/s)", fontsize=11)
ax1.set_title("Angular Velocity Profiles Over Time", fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper right')

# Linear Acceleration
ax2 = axes[2]
for i in range(num_agents):
    ax2.plot(timesteps, case_data["Baseline_MMD"]["accs"][i], linestyle='--', color=colors[i])
    ax2.plot(timesteps, case_data["Proposed_KinoGuided_MMD"]["accs"][i], linestyle='-', color=colors[i], linewidth=2)
ax2.axhline(a_max, color='red', linestyle=':', label=f"a_max={a_max}")
ax2.axhline(-a_max, color='red', linestyle=':')
ax2.set_ylabel("Linear Acc a (m/s^2)", fontsize=11)
ax2.set_xlabel("Time (seconds)", fontsize=11)
ax2.set_title("Linear Acceleration Profiles Over Time", fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper right')

plt.tight_layout()
profile_plot_path = os.path.join(output_doc_dir, "kino_vs_baseline_profiles.png")
plt.savefig(profile_plot_path, dpi=200)
plt.close()
print(f"Saved profile comparison plot to: {profile_plot_path}")

# Copy the kino-guided animation gif
import shutil
kino_gif_src = os.path.join(case_data["Proposed_KinoGuided_MMD"]["res_dir"], "mmd_single_trial.gif")
kino_gif_dst = os.path.join(output_doc_dir, "kino_guided_multi_robot.gif")
if os.path.exists(kino_gif_src):
    shutil.copy2(kino_gif_src, kino_gif_dst)
    print(f"Copied kino-guided gif to: {kino_gif_dst}")

# Save text report
report_path = os.path.join(output_doc_dir, "kinodynamic_evaluation_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"{'Metric':<32} | {'Baseline MMD':<16} | {'Proposed Kino-Guided':<16}\n")
    f.write("-" * 72 + "\n")
    f.write(f"{'Peak Curvature (1/m)':<32} | {case_data['Baseline_MMD']['peak_kappa']:<16} | {case_data['Proposed_KinoGuided_MMD']['peak_kappa']:<16}\n")
    f.write(f"{'Curvature Violation Rate (%)':<32} | {case_data['Baseline_MMD']['kappa_viol_rate']:<16} | {case_data['Proposed_KinoGuided_MMD']['kappa_viol_rate']:<16}\n")
    f.write(f"{'Peak Angular Vel (rad/s)':<32} | {case_data['Baseline_MMD']['peak_omega']:<16} | {case_data['Proposed_KinoGuided_MMD']['peak_omega']:<16}\n")
    f.write(f"{'Angular Vel Violation Rate (%)':<32} | {case_data['Baseline_MMD']['omega_viol_rate']:<16} | {case_data['Proposed_KinoGuided_MMD']['omega_viol_rate']:<16}\n")
    f.write(f"{'Peak Acceleration (m/s^2)':<32} | {case_data['Baseline_MMD']['peak_acc']:<16} | {case_data['Proposed_KinoGuided_MMD']['peak_acc']:<16}\n")
    f.write(f"{'Acceleration Violation Rate (%)':<32} | {case_data['Baseline_MMD']['acc_viol_rate']:<16} | {case_data['Proposed_KinoGuided_MMD']['acc_viol_rate']:<16}\n")
    f.write(f"{'Planning Time (s)':<32} | {case_data['Baseline_MMD']['planning_time']:<16} | {case_data['Proposed_KinoGuided_MMD']['planning_time']:<16}\n")
print(f"Saved report to: {report_path}")
