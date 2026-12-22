"""
Extension 3: Real-Time Closed-Loop Warm-Start Replanning for MMD.
Detects conflicts with dynamic pop-up or moving obstacles and replans only the
affected agents using local diffusion warm-starting (PathBatchExperience) vs.
cold-start sampling from pure Gaussian noise.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import time
import torch

from mmd.common.constraints import MultiPointConstraint
from mmd.common.experiences import PathBatchExperience
from mmd.common.kinodynamics import NATIVE_DT_DEFAULT, evaluate_trajectory_kinodynamics


@dataclass
class DynamicObstacle:
    """Linearly moving or static pop-up circular obstacle."""

    name: str
    start_pos: Tuple[float, float]
    velocity: Tuple[float, float]
    radius: float
    appear_step: int = 0
    end_step: Optional[int] = None

    def position_at(self, t: int, dt: float = NATIVE_DT_DEFAULT, device="cpu", dtype=torch.float32) -> torch.Tensor:
        elapsed_steps = max(0, t - self.appear_step)
        x = self.start_pos[0] + self.velocity[0] * elapsed_steps * dt
        y = self.start_pos[1] + self.velocity[1] * elapsed_steps * dt
        return torch.tensor([x, y], device=device, dtype=dtype)

    def is_active(self, t: int) -> bool:
        if t < self.appear_step:
            return False
        if self.end_step is not None and t > self.end_step:
            return False
        return True

    def trajectory(self, horizon: int, dt: float = NATIVE_DT_DEFAULT, device="cpu", dtype=torch.float32) -> torch.Tensor:
        pts = [self.position_at(t, dt=dt, device=device, dtype=dtype) for t in range(horizon)]
        return torch.stack(pts, dim=0)


def detect_dynamic_obstacle_conflicts(
    paths_l: List[torch.Tensor],
    obstacles: List[DynamicObstacle],
    robot_radius: float,
    dt: float = NATIVE_DT_DEFAULT,
    safety_margin: float = 0.04,
    start_step: int = 0,
) -> dict:
    """
    Detect spatio-temporal conflicts between nominal agent paths and dynamic obstacles.
    Returns:
        {
            "affected_agents": List[int],
            "min_clearance_per_agent": Dict[int, float],
            "constraints_per_agent": Dict[int, List[MultiPointConstraint]],
        }
    """
    affected_agents: List[int] = []
    min_clearance_per_agent: Dict[int, float] = {}
    constraints_per_agent: Dict[int, List[MultiPointConstraint]] = {}

    for agent_id, path in enumerate(paths_l):
        horizon = path.shape[0]
        device = path.device
        dtype = path.dtype
        xy = path[..., :2]

        min_clr = float("inf")
        q_l: List[torch.Tensor] = []
        t_range_l: List[Tuple[int, int]] = []
        radius_l: List[float] = []
        has_conflict = False

        for obs in obstacles:
            threshold = robot_radius + obs.radius + safety_margin
            t_start = max(start_step, obs.appear_step)
            t_end = horizon - 1 if obs.end_step is None else min(horizon - 1, obs.end_step)

            for t in range(t_start, t_end + 1):
                obs_pos = obs.position_at(t, dt=dt, device=device, dtype=dtype)
                dist = float(torch.linalg.norm(xy[t] - obs_pos).item())
                clr = dist - (robot_radius + obs.radius)
                if clr < min_clr:
                    min_clr = clr
                if dist < threshold:
                    has_conflict = True
                # Keep constraints strictly inside [1, H - 2] to preserve start/goal hard conditions
                if 1 <= t <= horizon - 2 and dist < threshold + 0.12:
                    q_l.append(obs_pos)
                    t_range_l.append((t, t + 1))
                    radius_l.append(threshold)

        min_clearance_per_agent[agent_id] = min_clr
        if has_conflict:
            affected_agents.append(agent_id)
            if len(q_l) > 0:
                constraints_per_agent[agent_id] = [
                    MultiPointConstraint(q_l=q_l, t_range_l=t_range_l, radius_l=radius_l, is_soft=False)
                ]
            else:
                constraints_per_agent[agent_id] = []

    return {
        "affected_agents": affected_agents,
        "min_clearance_per_agent": min_clearance_per_agent,
        "constraints_per_agent": constraints_per_agent,
    }


def _count_obstacle_collisions(
    paths_l: List[torch.Tensor],
    obstacles: List[DynamicObstacle],
    robot_radius: float,
    dt: float,
) -> Tuple[int, float]:
    """Return (num_colliding_agent_obs_pairs_steps, global_min_surface_clearance)."""
    coll_count = 0
    min_clr = float("inf")
    for path in paths_l:
        horizon = path.shape[0]
        xy = path[..., :2]
        for obs in obstacles:
            for t in range(horizon):
                if not obs.is_active(t):
                    continue
                obs_pos = obs.position_at(t, dt=dt, device=path.device, dtype=path.dtype)
                dist = float(torch.linalg.norm(xy[t] - obs_pos).item())
                clr = dist - (robot_radius + obs.radius)
                if clr < min_clr:
                    min_clr = clr
                if clr < 0.0:
                    coll_count += 1
    return coll_count, min_clr


def _count_inter_robot_collisions(paths_l: List[torch.Tensor], robot_radius: float) -> int:
    """Count timestep-pair inter-robot collisions (center distance < 2 * robot_radius)."""
    coll = 0
    n = len(paths_l)
    thresh = 2.0 * robot_radius
    for i in range(n):
        for j in range(i + 1, n):
            min_len = min(paths_l[i].shape[0], paths_l[j].shape[0])
            dists = torch.linalg.norm(paths_l[i][:min_len, :2] - paths_l[j][:min_len, :2], dim=-1)
            coll += int((dists < thresh).sum().item())
    return coll


@dataclass
class ReplanningResult:
    mode: str
    paths_l: List[torch.Tensor]
    batches_l: List[torch.Tensor]
    affected_agents: List[int]
    replan_time_s: float
    effective_hz: float
    min_obstacle_clearance_before: float
    min_obstacle_clearance_after: float
    obstacle_collisions_after: int
    inter_robot_collisions_after: int
    per_agent_kino: List[dict] = field(default_factory=list)


class ClosedLoopWarmStartReplanner:
    """
    Closed-loop local diffusion replanner for dynamic obstacles.
    Supports both:
      - mode='warm_start': noises the cached PathBatchExperience for a few steps
        and runs guided denoising locally (low latency, preserves homotopic intent).
      - mode='cold_start': samples from fresh Gaussian noise across the full schedule.
    """

    def __init__(self, safety_margin: float = 0.04, soft_constraint_stride: int = 2):
        self.safety_margin = safety_margin
        self.soft_constraint_stride = soft_constraint_stride

    def build_other_agent_soft_constraints(
        self,
        paths_l: List[torch.Tensor],
        agent_id: int,
        robot_radius: float,
    ) -> List[MultiPointConstraint]:
        """Create soft sphere constraints from all other agents' current trajectories."""
        q_l: List[torch.Tensor] = []
        t_range_l: List[Tuple[int, int]] = []
        radius_l: List[float] = []
        horizon = paths_l[agent_id].shape[0]
        r = robot_radius * 2.4

        for other_id, other_path in enumerate(paths_l):
            if other_id == agent_id:
                continue
            other_xy = other_path[..., :2]
            for t in range(1, min(horizon - 1, other_xy.shape[0]), self.soft_constraint_stride):
                q_l.append(other_xy[t].detach().clone())
                t_range_l.append((t, t + 1))
                radius_l.append(r)

        if not q_l:
            return []
        return [MultiPointConstraint(q_l=q_l, t_range_l=t_range_l, radius_l=radius_l, is_soft=True)]

    def select_best_safe_trajectory(
        self,
        trajs_batch: torch.Tensor,
        obstacles: List[DynamicObstacle],
        other_paths: List[torch.Tensor],
        robot_radius: float,
        dt: float,
    ) -> Tuple[int, torch.Tensor]:
        """
        Pick the collision-free trajectory with shortest path length.
        If none is completely collision-free, pick the one with maximum minimum clearance.
        """
        batch_size, horizon, _ = trajs_batch.shape
        device = trajs_batch.device
        dtype = trajs_batch.dtype

        obs_trajs = [obs.trajectory(horizon, dt=dt, device=device, dtype=dtype) for obs in obstacles]
        obs_active = [
            torch.tensor([obs.is_active(t) for t in range(horizon)], device=device, dtype=torch.bool)
            for obs in obstacles
        ]

        best_safe_idx = None
        best_safe_len = float("inf")
        best_fallback_idx = 0
        best_fallback_clr = -float("inf")

        for b in range(batch_size):
            xy = trajs_batch[b, :, :2]
            min_clr = float("inf")

            for obs, obs_xy, active in zip(obstacles, obs_trajs, obs_active):
                if active.any():
                    dists = torch.linalg.norm(xy[active] - obs_xy[active], dim=-1)
                    clr = float((dists - (robot_radius + obs.radius)).min().item())
                    if clr < min_clr:
                        min_clr = clr

            for o_path in other_paths:
                o_len = min(horizon, o_path.shape[0])
                dists = torch.linalg.norm(xy[:o_len] - o_path[:o_len, :2].to(device=device, dtype=dtype), dim=-1)
                clr = float((dists - 2.0 * robot_radius).min().item())
                if clr < min_clr:
                    min_clr = clr

            if min_clr > best_fallback_clr:
                best_fallback_clr = min_clr
                best_fallback_idx = b

            if min_clr >= 0.0:
                path_len = float(torch.linalg.norm(xy[1:] - xy[:-1], dim=-1).sum().item())
                if path_len < best_safe_len:
                    best_safe_len = path_len
                    best_safe_idx = b

        chosen = best_safe_idx if best_safe_idx is not None else best_fallback_idx
        return chosen, trajs_batch[chosen].detach().clone()

    def replan(
        self,
        low_level_planner_l: list,
        start_l: List[torch.Tensor],
        goal_l: List[torch.Tensor],
        nominal_paths_l: List[torch.Tensor],
        nominal_batches_l: List[torch.Tensor],
        obstacles: List[DynamicObstacle],
        robot_radius: float,
        dt: float = NATIVE_DT_DEFAULT,
        mode: str = "warm_start",
        n_noising_steps: int = 4,
        n_denoising_steps: int = 4,
        profiles: Optional[List[str]] = None,
    ) -> ReplanningResult:
        """
        Execute closed-loop replanning for agents affected by dynamic obstacles.
        """
        if mode not in ("warm_start", "cold_start"):
            raise ValueError(f"Unsupported replanning mode '{mode}'. Use 'warm_start' or 'cold_start'.")

        _, min_clr_before = _count_obstacle_collisions(nominal_paths_l, obstacles, robot_radius, dt)
        conflict_info = detect_dynamic_obstacle_conflicts(
            nominal_paths_l,
            obstacles,
            robot_radius=robot_radius,
            dt=dt,
            safety_margin=self.safety_margin,
        )
        affected_agents = conflict_info["affected_agents"]
        constraints_per_agent = conflict_info["constraints_per_agent"]

        new_paths_l = [p.detach().clone() for p in nominal_paths_l]
        new_batches_l = [b.detach().clone() for b in nominal_batches_l]

        t0 = time.perf_counter()
        for agent_id in affected_agents:
            planner = low_level_planner_l[agent_id]
            prev_noising = getattr(planner, "n_local_inference_noising_steps", n_noising_steps)
            prev_denoising = getattr(planner, "n_local_inference_denoising_steps", n_denoising_steps)
            planner.n_local_inference_noising_steps = n_noising_steps
            planner.n_local_inference_denoising_steps = n_denoising_steps

            constraints_l = list(constraints_per_agent.get(agent_id, []))
            constraints_l.extend(self.build_other_agent_soft_constraints(new_paths_l, agent_id, robot_radius))

            experience = PathBatchExperience(nominal_batches_l[agent_id].clone()) if mode == "warm_start" else None
            try:
                planner_output = planner(
                    start_l[agent_id],
                    goal_l[agent_id],
                    constraints_l=constraints_l,
                    experience=experience,
                )
            finally:
                planner.n_local_inference_noising_steps = prev_noising
                planner.n_local_inference_denoising_steps = prev_denoising

            trajs_batch = planner_output.trajs_final
            other_paths = [new_paths_l[j] for j in range(len(new_paths_l)) if j != agent_id]
            _, best_path = self.select_best_safe_trajectory(
                trajs_batch,
                obstacles=obstacles,
                other_paths=other_paths,
                robot_radius=robot_radius,
                dt=dt,
            )
            new_batches_l[agent_id] = trajs_batch.detach().clone()
            new_paths_l[agent_id] = best_path

        replan_time_s = time.perf_counter() - t0
        effective_hz = 1.0 / replan_time_s if replan_time_s > 1e-9 else float("inf")

        obs_coll_after, min_clr_after = _count_obstacle_collisions(new_paths_l, obstacles, robot_radius, dt)
        inter_coll_after = _count_inter_robot_collisions(new_paths_l, robot_radius)

        per_agent_kino = []
        for idx, p in enumerate(new_paths_l):
            prof = profiles[idx] if profiles is not None and idx < len(profiles) else "differential_drive"
            per_agent_kino.append(evaluate_trajectory_kinodynamics(p, profile=prof, dt=dt))

        return ReplanningResult(
            mode=mode,
            paths_l=new_paths_l,
            batches_l=new_batches_l,
            affected_agents=affected_agents,
            replan_time_s=replan_time_s,
            effective_hz=effective_hz,
            min_obstacle_clearance_before=min_clr_before,
            min_obstacle_clearance_after=min_clr_after,
            obstacle_collisions_after=obs_coll_after,
            inter_robot_collisions_after=inter_coll_after,
            per_agent_kino=per_agent_kino,
        )
