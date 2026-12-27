from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn.functional as F
from mp_baselines.planners.costs.cost_functions import Cost

NATIVE_DT_DEFAULT = 5.0 / 63.0


def compute_velocities_and_accelerations(q_pos, dt=NATIVE_DT_DEFAULT, v0=0.15, eps=1e-6):
    """
    Computes first and second time derivatives of positions along a trajectory.
    q_pos: tensor of shape (..., H, 2) where 2 corresponds to (x, y).
    """
    # Second-order central finite difference for velocity
    vel = torch.zeros_like(q_pos)
    vel[..., 1:-1, :] = (q_pos[..., 2:, :] - q_pos[..., :-2, :]) / (2.0 * dt)
    vel[..., 0, :] = (q_pos[..., 1, :] - q_pos[..., 0, :]) / dt
    vel[..., -1, :] = (q_pos[..., -1, :] - q_pos[..., -2, :]) / dt

    # Central finite difference for acceleration
    acc = torch.zeros_like(q_pos)
    acc[..., 1:-1, :] = (q_pos[..., 2:, :] - 2.0 * q_pos[..., 1:-1, :] + q_pos[..., :-2, :]) / (dt ** 2)
    acc[..., 0, :] = (vel[..., 1, :] - vel[..., 0, :]) / dt
    acc[..., -1, :] = (vel[..., -1, :] - vel[..., -2, :]) / dt

    vx = vel[..., 0]
    vy = vel[..., 1]
    ax = acc[..., 0]
    ay = acc[..., 1]

    # Linear speed v = sqrt(vx^2 + vy^2 + eps)
    v_sq = vx ** 2 + vy ** 2
    v = torch.sqrt(v_sq + eps)

    # Total acceleration norm
    a_sq = ax ** 2 + ay ** 2
    a = torch.sqrt(a_sq + eps)

    # Regularized angular velocity: prevents singularity at standstill (v -> 0)
    cross = vx * ay - vy * ax
    omega = cross / (v_sq + v0 ** 2)

    # Evaluation curvature kappa = omega / max(v, 0.08)
    v_clamped = torch.clamp(v, min=0.08)
    kappa = omega / v_clamped

    # Smooth, singularity-free curvature for backpropagation
    kappa_reg = cross / torch.pow(v_sq + v0 ** 2, 1.5)

    # Tangential acceleration a_tan = (vx * ax + vy * ay) / v
    a_tan = (vx * ax + vy * ay) / v

    # Centripetal / lateral acceleration a_n = |v * omega|
    a_n = torch.abs(v * omega)

    # Cosine of heading change between consecutive velocity vectors (..., H - 1)
    heading_dot = (vel[..., :-1, :] * vel[..., 1:, :]).sum(dim=-1)
    heading_cos = heading_dot / (v[..., :-1] * v[..., 1:] + v0 ** 2)

    return {
        "vel": vel,
        "acc": acc,
        "v": v,
        "a": a,
        "omega": omega,
        "kappa": kappa,
        "kappa_reg": kappa_reg,
        "a_tan": a_tan,
        "a_n": a_n,
        "heading_cos": heading_cos,
    }


@dataclass
class RobotKinodynamicProfile:
    name: str
    robot_type: str  # 'differential_drive' | 'ackermann' | 'holonomic'
    kappa_max: float
    omega_max: float
    a_max: float
    v_max: float
    a_n_max: float
    w_kappa: float
    w_omega: float
    w_acc: float
    w_vel: float
    w_lat: float
    w_cusp: float
    w_jerk: float
    weight_grad_cost_kino: float = 1e-2


ROBOT_PROFILES: Dict[str, RobotKinodynamicProfile] = {
    "differential_drive": RobotKinodynamicProfile(
        name="Differential-Drive AMR",
        robot_type="differential_drive",
        kappa_max=2.0,
        omega_max=1.5,
        a_max=1.2,
        v_max=1.0,
        a_n_max=1.0,
        w_kappa=1.5,
        w_omega=2.0,
        w_acc=2.0,
        w_vel=1.0,
        w_lat=1.5,
        w_cusp=0.0,
        w_jerk=0.01,
        weight_grad_cost_kino=1e-2,
    ),
    "ackermann": RobotKinodynamicProfile(
        name="Ackermann Steered Robot",
        robot_type="ackermann",
        # Wheelbase L = 0.5 m, max steer angle 30 deg -> kappa_max = tan(30 deg)/0.5 ~ 1.15 m^-1
        kappa_max=1.15,
        omega_max=1.0,
        a_max=1.0,
        v_max=1.2,
        a_n_max=0.8,
        w_kappa=3.5,
        w_omega=2.0,
        w_acc=2.0,
        w_vel=1.0,
        w_lat=2.0,
        w_cusp=2.5,
        w_jerk=0.015,
        weight_grad_cost_kino=1.5e-2,
    ),
    "holonomic": RobotKinodynamicProfile(
        name="Holonomic Omni/Mecanum",
        robot_type="holonomic",
        kappa_max=float("inf"),
        omega_max=float("inf"),
        a_max=1.8,
        v_max=1.2,
        a_n_max=float("inf"),
        w_kappa=0.0,
        w_omega=0.0,
        w_acc=1.5,
        w_vel=1.0,
        w_lat=0.0,
        w_cusp=0.0,
        w_jerk=0.005,
        weight_grad_cost_kino=5e-3,
    ),
}


def get_kinodynamic_profile(profile: Union[str, RobotKinodynamicProfile, dict]) -> RobotKinodynamicProfile:
    """Resolve a profile name, dict, or RobotKinodynamicProfile instance."""
    if isinstance(profile, RobotKinodynamicProfile):
        return profile
    if isinstance(profile, str):
        key = profile.lower().strip()
        if key not in ROBOT_PROFILES:
            raise ValueError(f"Unknown kinodynamic profile '{profile}'. Available: {list(ROBOT_PROFILES.keys())}")
        return ROBOT_PROFILES[key]
    if isinstance(profile, dict):
        return RobotKinodynamicProfile(**profile)
    raise TypeError(f"Unsupported profile type: {type(profile)}")


class CostKinodynamicsHeterogeneous(Cost):
    """
    Numerically stable, profile-driven kinodynamic cost function supporting
    heterogeneous multi-robot fleets (differential_drive, ackermann, holonomic).
    Uses Huber (Smooth-L1) penalties averaged over horizon H to prevent gradient explosion.
    """

    def __init__(
        self,
        robot,
        n_support_points,
        dt=NATIVE_DT_DEFAULT,
        profile: Union[str, RobotKinodynamicProfile, dict] = "differential_drive",
        kappa_max: Optional[float] = None,
        omega_max: Optional[float] = None,
        a_max: Optional[float] = None,
        v_max: Optional[float] = None,
        a_n_max: Optional[float] = None,
        w_kappa: Optional[float] = None,
        w_omega: Optional[float] = None,
        w_acc: Optional[float] = None,
        w_vel: Optional[float] = None,
        w_lat: Optional[float] = None,
        w_cusp: Optional[float] = None,
        w_jerk: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(robot, n_support_points, **kwargs)
        p = get_kinodynamic_profile(profile)
        self.profile = p
        self.dt = dt
        self.kappa_max = p.kappa_max if kappa_max is None else kappa_max
        self.omega_max = p.omega_max if omega_max is None else omega_max
        self.a_max = p.a_max if a_max is None else a_max
        self.v_max = p.v_max if v_max is None else v_max
        self.a_n_max = p.a_n_max if a_n_max is None else a_n_max
        self.w_kappa = p.w_kappa if w_kappa is None else w_kappa
        self.w_omega = p.w_omega if w_omega is None else w_omega
        self.w_acc = p.w_acc if w_acc is None else w_acc
        self.w_vel = p.w_vel if w_vel is None else w_vel
        self.w_lat = p.w_lat if w_lat is None else w_lat
        self.w_cusp = p.w_cusp if w_cusp is None else w_cusp
        self.w_jerk = p.w_jerk if w_jerk is None else w_jerk

    def eval(self, trajs, **observation):
        """
        trajs: tensor of shape (..., H, D)
        returns cost: tensor of shape (...)
        """
        q_pos = self.robot.get_position(trajs)
        kino = compute_velocities_and_accelerations(q_pos, dt=self.dt)

        total_cost = torch.zeros(q_pos.shape[:-2], device=q_pos.device, dtype=q_pos.dtype)

        if self.w_kappa > 0.0 and self.kappa_max < float("inf"):
            viol_kappa = torch.relu(torch.abs(kino["kappa_reg"]) - self.kappa_max)
            cost_kappa = F.smooth_l1_loss(viol_kappa, torch.zeros_like(viol_kappa), beta=0.1, reduction="none")
            total_cost = total_cost + self.w_kappa * cost_kappa.mean(dim=-1)

        if self.w_omega > 0.0 and self.omega_max < float("inf"):
            viol_om = torch.relu(torch.abs(kino["omega"]) - self.omega_max)
            cost_om = F.smooth_l1_loss(viol_om, torch.zeros_like(viol_om), beta=0.1, reduction="none")
            total_cost = total_cost + self.w_omega * cost_om.mean(dim=-1)

        if self.w_acc > 0.0 and self.a_max < float("inf"):
            viol_a = torch.relu(kino["a"] - self.a_max)
            cost_a = F.smooth_l1_loss(viol_a, torch.zeros_like(viol_a), beta=0.1, reduction="none")
            total_cost = total_cost + self.w_acc * cost_a.mean(dim=-1)

        if self.w_vel > 0.0 and self.v_max < float("inf"):
            viol_v = torch.relu(kino["v"] - self.v_max)
            cost_v = F.smooth_l1_loss(viol_v, torch.zeros_like(viol_v), beta=0.1, reduction="none")
            total_cost = total_cost + self.w_vel * cost_v.mean(dim=-1)

        if self.w_lat > 0.0 and self.a_n_max < float("inf"):
            viol_lat = torch.relu(kino["a_n"] - self.a_n_max)
            cost_lat = F.smooth_l1_loss(viol_lat, torch.zeros_like(viol_lat), beta=0.1, reduction="none")
            total_cost = total_cost + self.w_lat * cost_lat.mean(dim=-1)

        if self.w_cusp > 0.0:
            # Penalize sharp direction reversals (heading_cos < 0) for Ackermann steering
            viol_cusp = torch.relu(-kino["heading_cos"])
            cost_cusp = F.smooth_l1_loss(viol_cusp, torch.zeros_like(viol_cusp), beta=0.1, reduction="none")
            total_cost = total_cost + self.w_cusp * cost_cusp.mean(dim=-1)

        if self.w_jerk > 0.0:
            acc = kino["acc"]
            jerk = (acc[..., 1:, :] - acc[..., :-1, :]) / self.dt
            jerk_norm = torch.linalg.norm(jerk, dim=-1)
            cost_jerk = F.smooth_l1_loss(jerk_norm, torch.zeros_like(jerk_norm), beta=0.5, reduction="none")
            total_cost = total_cost + self.w_jerk * cost_jerk.mean(dim=-1)

        return total_cost

    def get_linear_system(self, trajs, **observation):
        pass


class CostKinodynamicsAMR(CostKinodynamicsHeterogeneous):
    """
    Backward-compatible kinodynamic cost function for Differential Drive AMR / AGV.
    """

    def __init__(
        self,
        robot,
        n_support_points,
        dt=NATIVE_DT_DEFAULT,
        kappa_max=2.0,
        omega_max=1.5,
        a_max=1.2,
        v_max=1.0,
        a_n_max=1.0,
        w_kappa=1.5,
        w_omega=2.0,
        w_acc=2.0,
        w_vel=1.0,
        w_lat=1.5,
        w_jerk=0.01,
        **kwargs,
    ):
        super().__init__(
            robot=robot,
            n_support_points=n_support_points,
            dt=dt,
            profile="differential_drive",
            kappa_max=kappa_max,
            omega_max=omega_max,
            a_max=a_max,
            v_max=v_max,
            a_n_max=a_n_max,
            w_kappa=w_kappa,
            w_omega=w_omega,
            w_acc=w_acc,
            w_vel=w_vel,
            w_lat=w_lat,
            w_cusp=0.0,
            w_jerk=w_jerk,
            **kwargs,
        )


def build_kinodynamic_cost(
    profile: Union[str, RobotKinodynamicProfile, dict],
    robot,
    n_support_points: int,
    dt: float = NATIVE_DT_DEFAULT,
    tensor_args=None,
) -> Tuple[CostKinodynamicsHeterogeneous, float]:
    """Factory returning (CostKinodynamicsHeterogeneous, weight_grad_cost_kino)."""
    p = get_kinodynamic_profile(profile)
    cost = CostKinodynamicsHeterogeneous(
        robot=robot,
        n_support_points=n_support_points,
        dt=dt,
        profile=p,
        tensor_args=tensor_args,
    )
    return cost, p.weight_grad_cost_kino


def evaluate_trajectory_kinodynamics(
    q_pos: torch.Tensor,
    profile: Union[str, RobotKinodynamicProfile, dict] = "differential_drive",
    dt: float = NATIVE_DT_DEFAULT,
) -> dict:
    """
    Evaluate scalar kinodynamic metrics and time profiles for a single trajectory.
    q_pos: tensor of shape (H, >=2) or (1, H, >=2).
    """
    p = get_kinodynamic_profile(profile)
    with torch.no_grad():
        xy = q_pos[..., :2].detach().float()
        if xy.ndim == 2:
            xy = xy.unsqueeze(0)
        kino = compute_velocities_and_accelerations(xy, dt=dt)

        kappa = kino["kappa"].squeeze(0).cpu().numpy()
        omega = kino["omega"].squeeze(0).cpu().numpy()
        a = kino["a"].squeeze(0).cpu().numpy()
        v = kino["v"].squeeze(0).cpu().numpy()
        heading_cos = kino["heading_cos"].squeeze(0).cpu().numpy()

    import numpy as np

    kappa_viol = 0.0 if p.kappa_max == float("inf") else float(np.mean(np.abs(kappa) > p.kappa_max) * 100.0)
    omega_viol = 0.0 if p.omega_max == float("inf") else float(np.mean(np.abs(omega) > p.omega_max) * 100.0)
    acc_viol = 0.0 if p.a_max == float("inf") else float(np.mean(a > p.a_max) * 100.0)
    vel_viol = 0.0 if p.v_max == float("inf") else float(np.mean(v > p.v_max) * 100.0)
    cusp_count = int(np.sum(heading_cos < 0.0))

    return {
        "profile_type": p.robot_type,
        "profile_name": p.name,
        "peak_kappa": float(np.max(np.abs(kappa))),
        "kappa_viol_rate": kappa_viol,
        "peak_omega": float(np.max(np.abs(omega))),
        "omega_viol_rate": omega_viol,
        "peak_acc": float(np.max(a)),
        "acc_viol_rate": acc_viol,
        "peak_vel": float(np.max(v)),
        "vel_viol_rate": vel_viol,
        "cusp_count": cusp_count,
        "kappa": kappa,
        "omega": omega,
        "a": a,
        "v": v,
    }
