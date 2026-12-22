# Hướng 1 & Các Mở Rộng: Kinodynamic Guidance, Heterogeneous Fleet, Closed-Loop Warm-Start Replanning

Gói mã nguồn này chứa toàn bộ hiện thực của **Hướng 1 (Kinodynamic Guidance)** cùng **3 mở rộng tiếp theo** trên nền tảng **MMD** (*Multi-Robot Motion Planning with Diffusion Models*, Shaoul et al., ICLR 2025), tại commit `a9b87a7` (dựa trên commit Hướng 1 `032f591` và upstream `yoraish/mmd` tại `5c2597e`).

---

## 1. Cấu trúc gói mã nguồn

```text
mmd-feat-kinodynamic_guidance/
├── README_KINODYNAMICS.md
├── kinodynamics_changes.patch                # Git diff đầy đủ so với upstream yoraish/mmd (5c2597e)
├── mmd/                                      # Toàn bộ repo mmd tại commit a9b87a7 (210 tệp tracked)
└── experiments/
    ├── test_kinodynamics.py                  # Kiểm thử tương thích ngược CostKinodynamicsAMR
    ├── test_extensions_unit.py               # Kiểm thử đơn vị cho cả 3 mở rộng
    ├── run_comparative_experiment.py         # Benchmark tái hiện MMD-XECBS vs. MMD-PP (N = 2, 3, 4)
    ├── run_direction1_evaluation.py          # Đánh giá đối chứng Hướng 1 (Baseline vs. Kino-Guided, N = 3)
    ├── run_direction1_calibration_sweep.py   # Mở rộng 1: Quét đa seed lambda_kino (dt = 5/63 s gốc)
    ├── run_heterogeneous_fleet_demo.py       # Mở rộng 2: Đội robot hỗn hợp (Diff-Drive, Ackermann, Holonomic)
    └── run_closed_loop_replanning_demo.py    # Mở rộng 3: Tái hoạch định vòng kín Warm-Start vs. Cold-Start
```

---

## 2. Danh sách tệp thêm mới / chỉnh sửa trong `mmd/`

So với upstream `origin/main` (`5c2597e`):

- **Thêm mới**:
  - `mmd/common/kinodynamics.py`:
    - `compute_velocities_and_accelerations` (chuẩn `NATIVE_DT_DEFAULT = 5.0 / 63.0`, thêm `kappa_reg` không kỳ dị và `heading_cos` để phạt đổi chiều/cusp).
    - `RobotKinodynamicProfile`, `ROBOT_PROFILES` (`differential_drive`, `ackermann`, `holonomic`), `get_kinodynamic_profile`.
    - `CostKinodynamicsHeterogeneous` (Huber/Smooth-L1 theo profile từng robot) & lớp tương thích ngược `CostKinodynamicsAMR`.
    - `build_kinodynamic_cost` và `evaluate_trajectory_kinodynamics`.
  - `mmd/planners/replanning.py`:
    - `DynamicObstacle`, `detect_dynamic_obstacle_conflicts`, `ReplanningResult`, `ClosedLoopWarmStartReplanner` hỗ trợ `mode='warm_start'` (`PathBatchExperience`) và `mode='cold_start'`.
- **Chỉnh sửa tích hợp**:
  - `mmd/config/mmd_params.py`: Thêm `use_kinodynamic_guidance`, `weight_grad_cost_kino`, `kappa_max`, `omega_max`, `a_max`, `v_max`, `kinodynamic_profile_default`, `robot_kinodynamic_profiles`.
  - `mmd/common/experiments/experiments.py`: Thêm trường `agent_kinodynamic_profiles` trên config và result.
  - `mmd/planners/single_agent/mpd.py` & `mpd_ensemble.py`: Sử dụng `dt_kino = trajectory_duration / max(n_support_points - 1, 1)` (`5/63 s`) và hỗ trợ truyền `kinodynamic_profile` riêng cho từng agent.
  - `scripts/inference/inference_multi_agent.py`: Chuyển `agent_kinodynamic_profiles[i]` vào từng low-level planner.
- **Bản vá tương thích môi trường (Runtime patches)**:
  - `mmd/common/multi_agent_utils.py`: Fallback `cuda` -> `cpu`.
  - `mmd/datasets/trajectories.py`: Fallback khi gọi `git.Repo(...)` ngoài thư mục repo.
  - `mmd/planners/multi_agent/cbs.py` & `prioritized_planning.py`: Cập nhật `matplotlib.colormaps['tab20']`.

---

## 3. Hướng dẫn cài đặt & dữ liệu

```bash
python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# Linux / macOS: source venv/bin/activate

pip install torch numpy matplotlib einops scipy pandas shapely pyyaml gitpython ConfigArgParse tabulate wandb imageio imageio-ffmpeg torchdiffeq torch-summary tqdm colorama

cd mmd
pip install -e deps/torch_robotics
pip install -e deps/experiment_launcher
pip install -e deps/motion_planning_baselines
pip install -e .
cd ..
```

Giải nén `data_trained_models_small.tar.xz` và `data_trajectories.tar.xz` (từ thư mục `data/` trên Google Drive) vào:
- `mmd/data_trained_models/EnvEmptyNoWait2D-RobotPlanarDisk`
- `mmd/data_trajectories/`

---

## 4. Lệnh chạy kiểm thử & thực nghiệm

```bash
# Kiểm thử đơn vị
python experiments/test_kinodynamics.py
python experiments/test_extensions_unit.py

# Tái hiện baseline & Hướng 1
python experiments/run_comparative_experiment.py
python experiments/run_direction1_evaluation.py

# 3 mở rộng mới (lưu kết quả vào docs/extensions_results/)
python experiments/run_direction1_calibration_sweep.py
python experiments/run_heterogeneous_fleet_demo.py
python experiments/run_closed_loop_replanning_demo.py
```

Hoặc áp dụng riêng bản vá lên upstream `yoraish/mmd` (`5c2597e`):
```bash
cd mmd
git apply ../kinodynamics_changes.patch
```

---

## 5. Kết quả thực nghiệm đã đo thực tế (100% từ log chạy)

### 5.1. Mở rộng 1 — Quét đa seed `lambda_kino` (`dt = 5/63 s`, N = 3, seeds `[18, 24, 42]`, 0 va chạm trên cả 9 trial)
| `lambda_kino` | Adherence (%) | Path Len (m) | Peak `|k|` (1/m) | `k` Viol (%) | Peak `|w|` (rad/s) | Planning Time (s) | Coll |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.000` | `93.40 ± 0.25` | `1.644 ± 0.014` | `34.69 ± 12.98` | `52.26 ± 6.93` | `7.89 ± 1.50` | `10.49 ± 0.06` | `0` |
| `0.005` | `89.76 ± 2.46` | `1.669 ± 0.011` | `46.76 ± 19.15` | `63.37 ± 4.04` | `8.68 ± 1.25` | `14.38 ± 1.59` | `0` |
| `0.015` | `90.28 ± 2.34` | `1.815 ± 0.004` | `95.22 ± 17.74` | `83.16 ± 0.25` | `14.22 ± 0.35` | `14.32 ± 1.59` | `0` |

> **Nhận xét trung thực**: Khi tăng `lambda_kino` trong vòng lặp hướng dẫn diffusion mà không có bước chiếu cứng (hard projection) hoặc lọc thông thấp sau tối ưu, chỉ số độ cong đỉnh và tỷ lệ vi phạm thực tế vẫn **tăng** (do gradient động học xung đột với gradient tránh va chạm/nhiễu khuếch tán làm quỹ đạo dao động tần số cao). Đây là phát hiện định lượng quan trọng cho thấy cần hậu xử lý hoặc chiếu ràng buộc nếu muốn triển khai lên phần cứng thực.

### 5.2. Mở rộng 2 — Đội robot không đồng nhất (N = 3, Circle r = 0.8, seed 24, `dt = 5/63 s`)
Kết quả toàn đội: **SUCCESS**, **0 va chạm**, **0 CT expansions**, Adherence **86.46%**, Path Len/Agent **1.729 m**, Planner Time **13.39 s**.

| Agent | Profile | Peak `|k|` | `k` Viol (%) | Peak `|w|` | Peak `a` | `a` Viol (%) | Cusps |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| R1 | `differential_drive` | `29.584` | `78.12` | `9.222` | `3.757` | `56.25` | `0` |
| R2 | `ackermann` | `114.529` | `89.06` | `14.440` | `6.426` | `82.81` | `1` |
| R3 | `holonomic` | `21.044` | `0.00` | `7.637` | `3.334` | `14.06` | `0` |

### 5.3. Mở rộng 3 — Tái hoạch định vòng kín Warm-Start vs. Cold-Start (moving cart, N = 3, seed 24)
Cả 3 robot đều xung đột với chướng ngại vật động `moving_cart` (`min clearance trước = -0.1900 m`).

| Chỉ số | Warm-Start (4/4 steps) | Cold-Start (full) |
| :--- | :---: | :---: |
| Replan Latency (s) | **5.927** | 16.393 |
| Effective Frequency (Hz) | **0.17** | 0.06 |
| Min Obs Clearance After (m) | +0.0553 | +0.0916 |
| Obstacle Collisions After | **0** | **0** |
| Inter-Robot Collisions After | **0** | **0** |
| **Speedup** | **2.77× nhanh hơn** | 1.00× |

> Lưu ý: Benchmark chạy trên CPU PyTorch nên tần số tuyệt đối là 0.17 Hz; tỷ lệ tăng tốc 2.77× phản ánh trực tiếp lợi thế của local warm-start diffusion so với cold-start.
