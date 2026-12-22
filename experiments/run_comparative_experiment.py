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
from mmd.common.experiments import MultiAgentPlanningSingleTrialConfig, TrialSuccessStatus
from mmd.common import get_start_goal_pos_circle
from scripts.inference.inference_multi_agent import run_multi_agent_trial

# We run a small benchmark matrix: Algorithms = [XECBS, PP], Num_Agents = [2, 3, 4]
experiments = [
    {"method": "XECBS", "num_agents": 2},
    {"method": "PP",    "num_agents": 2},
    {"method": "XECBS", "num_agents": 3},
    {"method": "PP",    "num_agents": 3},
    {"method": "XECBS", "num_agents": 4},
    {"method": "PP",    "num_agents": 4},
]

results = []

for exp in experiments:
    m = exp["method"]
    n = exp["num_agents"]
    print(f"\n==========================================")
    print(f"Running Benchmark: Method={m}, Agents={n}")
    print(f"==========================================")
    
    cfg = MultiAgentPlanningSingleTrialConfig()
    cfg.num_agents = n
    cfg.instance_name = f"bench_{m}_n{n}"
    cfg.multi_agent_planner_class = m
    cfg.single_agent_planner_class = "MPDEnsemble"
    cfg.stagger_start_time_dt = 0
    cfg.runtime_limit = 60 * 2
    cfg.time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    cfg.render_animation = False # skip animation to keep it fast
    cfg.global_model_ids = [["EnvEmptyNoWait2D-RobotPlanarDisk"]]
    cfg.agent_skeleton_l = [[[0, 0]]] * n
    
    torch.random.manual_seed(42)
    cfg.start_state_pos_l, cfg.goal_state_pos_l = get_start_goal_pos_circle(n, 0.8)
    
    t0 = time.time()
    try:
        run_multi_agent_trial(cfg)
        elapsed = time.time() - t0
        status = "SUCCESS"
    except Exception as e:
        elapsed = time.time() - t0
        status = f"ERROR: {e}"
        print(f"Failed with: {e}")
        
    results.append({
        "Method": m,
        "Agents": n,
        "Status": status,
        "Time (s)": round(elapsed, 2)
    })

print("\n\n================ BENCHMARK SUMMARY ================")
print(f"{'Method':<10} | {'Agents':<8} | {'Status':<10} | {'Time (s)':<10}")
print("-" * 46)
for r in results:
    print(f"{r['Method']:<10} | {r['Agents']:<8} | {r['Status']:<10} | {r['Time (s)']:<10}")

output_doc_dir = os.path.join(_project_root, "docs", "reproduction_results")
os.makedirs(output_doc_dir, exist_ok=True)
with open(os.path.join(output_doc_dir, "comparative_benchmark.txt"), "w", encoding="utf-8") as f:
    f.write(f"{'Method':<10} | {'Agents':<8} | {'Status':<10} | {'Time (s)':<10}\n")
    f.write("-" * 46 + "\n")
    for r in results:
        f.write(f"{r['Method']:<10} | {r['Agents']:<8} | {r['Status']:<10} | {r['Time (s)']:<10}\n")
