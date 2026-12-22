"""
Extension 1 Calibration Sweep: Multi-seed weight sweep for lambda_kino using
native trajectory timestep dt = 5.0 / 63 (~0.079365 s) and singularity-free
curvature guidance.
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
from mmd.common.kinodynamics import NATIVE_DT_DEFAULT, evaluate_trajectory_kinodynamics
from mmd.config.mmd_params import MMDParams as params
from scripts.inference.inference_multi_agent import run_multi_agent_trial

output_dir = os.path.join(_project_root, "docs", "extensions_results")
os.makedirs(output_dir, exist_ok=True)

num_agents = 3
dt = NATIVE_DT_DEFAULT
weights = [0.0, 0.005, 0.015]
seeds = [18, 24, 42]

records = {w: [] for w in weights}

for w_kino in weights:
    for seed in seeds:
        print(f"\n=== Sweep Trial: lambda_kino={w_kino}, seed={seed} ===")
        params.use_kinodynamic_guidance = w_kino > 0.0
        params.weight_grad_cost_kino = w_kino
        params.robot_kinodynamic_profiles = None
        params.kappa_max = 2.0
        params.omega_max = 1.5
        params.a_max = 1.2
        params.v_max = 1.0

        cfg = MultiAgentPlanningSingleTrialConfig()
        cfg.num_agents = num_agents
        cfg.instance_name = f"sweep_w{w_kino}_s{seed}"
        cfg.multi_agent_planner_class = "XECBS"
        cfg.single_agent_planner_class = "MPDEnsemble"
        cfg.stagger_start_time_dt = 0
        cfg.runtime_limit = 180
        cfg.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        cfg.render_animation = False
        cfg.global_model_ids = [["EnvEmptyNoWait2D-RobotPlanarDisk"]]
        cfg.agent_skeleton_l = [[[0, 0]]] * num_agents
        cfg.agent_kinodynamic_profiles = None

        params.seed = seed
        torch.random.manual_seed(seed)
        cfg.start_state_pos_l, cfg.goal_state_pos_l = get_start_goal_pos_circle(num_agents, 0.8)

        run_multi_agent_trial(cfg)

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

        ev_l = [evaluate_trajectory_kinodynamics(p, profile="differential_drive", dt=dt) for p in res.agent_path_l]
        records[w_kino].append({
            "seed": seed,
            "adherence_pct": float(res.data_adherence * 100.0),
            "path_length": float(res.path_length_per_agent),
            "mean_acc": float(res.mean_path_acceleration_per_agent),
            "peak_kappa": float(np.max([e["peak_kappa"] for e in ev_l])),
            "kappa_viol": float(np.mean([e["kappa_viol_rate"] for e in ev_l])),
            "peak_omega": float(np.max([e["peak_omega"] for e in ev_l])),
            "omega_viol": float(np.mean([e["omega_viol_rate"] for e in ev_l])),
            "peak_acc": float(np.max([e["peak_acc"] for e in ev_l])),
            "planning_time": float(res.planning_time),
            "collisions": int(res.num_collisions_in_solution),
        })


def fmt_ms(vals):
    arr = np.array(vals, dtype=float)
    return f"{arr.mean():.3f} +/- {arr.std():.3f}"


lines = []
lines.append("======================================================================================================")
lines.append("             EXTENSION 1: MULTI-SEED KINODYNAMIC CALIBRATION SWEEP (NATIVE dt=5/63 s)                 ")
lines.append("======================================================================================================")
lines.append(f"Scenario: Circle (r=0.8), N={num_agents}, Seeds={seeds}, XECBS + MPDEnsemble, dt={dt:.5f} s")
lines.append("-" * 102)
lines.append(
    f"{'lambda_kino':<12} | {'Adherence (%)':<18} | {'Path Len (m)':<16} | {'Mean Acc':<17} | "
    f"{'Peak |k| (1/m)':<17} | {'k Viol (%)':<15} | {'Peak |w|':<15} | {'Plan Time (s)':<15} | {'Coll':<4}"
)
lines.append("-" * 102)

summary = {}
for w in weights:
    recs = records[w]
    summary[w] = {k: (float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs]))) for k in recs[0] if k != "seed"}
    tot_coll = sum(r["collisions"] for r in recs)
    lines.append(
        f"{w:<12.3f} | "
        f"{summary[w]['adherence_pct'][0]:>6.2f} +/- {summary[w]['adherence_pct'][1]:<6.2f} | "
        f"{summary[w]['path_length'][0]:>5.3f} +/- {summary[w]['path_length'][1]:<6.3f} | "
        f"{summary[w]['mean_acc'][0]:>7.5f} +/- {summary[w]['mean_acc'][1]:<5.5f} | "
        f"{summary[w]['peak_kappa'][0]:>5.2f} +/- {summary[w]['peak_kappa'][1]:<6.2f} | "
        f"{summary[w]['kappa_viol'][0]:>5.2f} +/- {summary[w]['kappa_viol'][1]:<5.2f} | "
        f"{summary[w]['peak_omega'][0]:>5.2f} +/- {summary[w]['peak_omega'][1]:<5.2f} | "
        f"{summary[w]['planning_time'][0]:>5.2f} +/- {summary[w]['planning_time'][1]:<5.2f} | "
        f"{tot_coll:<4}"
    )

lines.append("=" * 102)
lines.append("\nPer-Trial Raw Measurements:")
for w in weights:
    for r in records[w]:
        lines.append(
            f"  w={w:<5} seed={r['seed']} | adh={r['adherence_pct']:.2f}% len={r['path_length']:.3f} "
            f"mean_acc={r['mean_acc']:.6f} peak_k={r['peak_kappa']:.2f} k_viol={r['kappa_viol']:.2f}% "
            f"peak_w={r['peak_omega']:.2f} w_viol={r['omega_viol']:.2f}% peak_a={r['peak_acc']:.2f} "
            f"t={r['planning_time']:.2f}s coll={r['collisions']}"
        )

report_txt = "\n".join(lines)
print("\n" + report_txt)
report_path = os.path.join(output_dir, "calibration_sweep_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_txt + "\n")

# Plot trade-off curves
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
x = np.arange(len(weights))
xlabels = [str(w) for w in weights]

for ax, key, title, ylabel, color in [
    (axes[0], "adherence_pct", "Data Adherence vs. lambda_kino", "Adherence (%)", "#1f77b4"),
    (axes[1], "peak_kappa", "Peak Curvature |kappa| vs. lambda_kino", "Peak |kappa| (1/m)", "#d62728"),
    (axes[2], "planning_time", "Planning Time vs. lambda_kino", "Planning Time (s)", "#2ca02c"),
]:
    means = [summary[w][key][0] for w in weights]
    stds = [summary[w][key][1] for w in weights]
    ax.errorbar(x, means, yerr=stds, fmt="-o", color=color, linewidth=2.2, markersize=8, capsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_xlabel("lambda_kino")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(output_dir, "calibration_sweep_tradeoff.png")
plt.savefig(fig_path, dpi=200)
plt.close()

print(f"\nSaved report: {report_path}")
print(f"Saved figure: {fig_path}")
