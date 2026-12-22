import sys
import os

_script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.join(_script_dir, "mmd") if os.path.isdir(os.path.join(_script_dir, "mmd")) else os.path.join(os.path.dirname(_script_dir), "mmd")
sys.path.insert(0, base_dir)
sys.path.insert(0, os.path.join(base_dir, "deps", "torch_robotics"))
sys.path.insert(0, os.path.join(base_dir, "deps", "experiment_launcher"))
sys.path.insert(0, os.path.join(base_dir, "deps", "motion_planning_baselines"))

import torch
from torch_robotics.robots.robot_planar_disk import RobotPlanarDisk
from mmd.common.kinodynamics import CostKinodynamicsAMR

tensor_args = {"device": "cpu", "dtype": torch.float32}
robot = RobotPlanarDisk(tensor_args=tensor_args)
n_support_points = 64
dt = 0.1

cost_fn = CostKinodynamicsAMR(
    robot=robot,
    n_support_points=n_support_points,
    dt=dt,
    kappa_max=2.0,
    omega_max=1.5,
    a_max=1.2,
    v_max=1.0,
    tensor_args=tensor_args
)

# Test Case 1: Smooth arc trajectory
t = torch.linspace(0, 1, n_support_points)
x_smooth = 0.8 * torch.cos(torch.pi * t)
y_smooth = 0.8 * torch.sin(torch.pi * t)
traj_smooth = torch.stack([x_smooth, y_smooth], dim=-1).unsqueeze(0) # shape (1, 64, 2)
traj_smooth_4d = torch.cat([traj_smooth, torch.zeros_like(traj_smooth)], dim=-1)

cost_smooth = cost_fn.eval(traj_smooth_4d)
print("Cost for smooth arc:", cost_smooth.item())

# Test Case 2: Infeasible sharp zig-zag trajectory (violates curvature and angular velocity)
x_sharp = torch.linspace(-0.8, 0.8, n_support_points)
y_sharp = torch.zeros(n_support_points)
y_sharp[30:35] = 1.0 # severe spike!
traj_sharp = torch.stack([x_sharp, y_sharp], dim=-1).unsqueeze(0)
traj_sharp_4d = torch.cat([traj_sharp, torch.zeros_like(traj_sharp)], dim=-1)
traj_sharp_4d.requires_grad_(True)

cost_sharp = cost_fn.eval(traj_sharp_4d)
print("Cost for sharp zig-zag:", cost_sharp.item())
assert cost_sharp > cost_smooth, "Sharp trajectory must have much higher cost than smooth arc!"

# Test Autograd
grad = torch.autograd.grad(cost_sharp, traj_sharp_4d)[0]
print("Gradient shape:", grad.shape)
print("Gradient norm:", torch.linalg.norm(grad).item())
assert not torch.isnan(grad).any(), "Gradient must not contain NaN!"
assert not torch.isinf(grad).any(), "Gradient must not contain Inf!"
print("[SUCCESS] Kinodynamic cost and gradient tests passed!")
