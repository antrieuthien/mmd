# Multi-Robot Motion Planning with Diffusion Models

Programming Integration Project (CO3101), class CC06, Ho Chi Minh City University of Technology (VNU-HCM).

- **Instructors:** Lê Hồng Trang, Trương Quỳnh Chi
- **Students:** 2412628-Đào Huy Phong, 2452113-Triệu Thiên Ân

This repository builds on [MMD](https://github.com/yoraish/mmd) (Shaoul et al., ICLR 2025), which plans for many robots by combining a single-robot diffusion model with multi-agent path finding search. The original documentation is in [README.md](README.md). Methods and results are in our LaTeX report.

## What we added

| Work | Description | Main code |
|---|---|---|
| Direction 1: kinodynamic guidance | Extra guidance cost for differential-drive limits during denoising | `mmd/common/kinodynamics.py` |
| Direction 2: dynamic-speed retiming | CBS first tries to resolve a conflict by slowing down, waiting or starting later, and replans with diffusion only if that fails | `mmd/planners/multi_agent/dynamic_speed.py`, `mmd/common/time_profile.py` |

Both are **off by default**, so the planner then behaves like the baseline.

## Setup

Follow the installation and download steps in [README.md](README.md). The `data_trained_models/` folder goes in the repository root.

## Quick run

```bash
cd scripts/inference
python3 inference_multi_agent.py
```

The planner, number of robots and map are set at the bottom of the script. Results are saved in `scripts/inference/results/`.

## Direction 1: kinodynamic guidance

To enable it, set `use_kinodynamic_guidance = True` in `mmd/config/mmd_params.py`. The weight is `weight_grad_cost_kino`.

From the repository root:

```bash
python experiments/test_kinodynamics.py          # unit test of the cost
python experiments/run_comparative_experiment.py # baseline: xECBS vs. PP, N = 2, 3, 4
python experiments/run_direction1_evaluation.py  # baseline vs. kino-guided, N = 3
```

## Direction 2: dynamic-speed retiming

Set `params.timing_mode` at the bottom of the script you run:

| Value | Behavior |
|---|---|
| `'off'` | Original planner |
| `'delay'` | Delayed start only |
| `'dynamic'` | Slowdown, wait or delayed start |

It works inside the CBS branching step, so it does not affect PP.

To run a comparison, edit `scripts/inference/launch_multi_agent_experiment.py`, then run it once with `'off'` and once with `'dynamic'`:

```bash
cd scripts/inference
python3 launch_multi_agent_experiment.py
```

All experiments use `XECBS`, `MPDEnsemble`, N = 6, 8, 10, 12 and a 180 s limit.

| Experiment | `instance_name` | `num_trials_per_combination` |
|---|---|---|
| Circle | `EnvEmpty2DRobotPlanarDiskCircle` | 5 |
| Random start/goal | `EnvEmpty2DRobotPlanarDiskRandom` | 10 |
| Circle, NoWait model | `EnvEmptyNoWait2DRobotPlanarDiskCircle` | 5 |
| Conveyor | `EnvConveyor2DRobotPlanarDiskBoundary` | 5 |

## Additional extensions

These are extra work and are not part of the official report.

| Extension | Script |
|---|---|
| Multi-seed sweep of the kinodynamic weight | `experiments/run_direction1_calibration_sweep.py` |
| Heterogeneous fleet (differential-drive, Ackermann, holonomic) | `experiments/run_heterogeneous_fleet_demo.py` |
| Closed-loop warm-start replanning with a moving obstacle | `experiments/run_closed_loop_replanning_demo.py` |

Unit tests: `python experiments/test_extensions_unit.py`
