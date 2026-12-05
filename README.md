# f1tenth-mppi-stack

独立的 ROS 2 H2H MPPI 包。以 `f1tenth-mppi-h2h` 的 `realcar/1130`（`aad7ecb`）为基线，保留车辆模型、JAX 求解、静态避障、跟车、超车和 switchback。新包名为 `f1tenth_mppi_stack`，主节点为 `/f1tenth_mppi_stack/mppi_node`。

## 构建与启动

在车上，第一次运行 `car build f1tenth_mppi_stack`。启动 `car sick` 和 `car pf` 后，在另一个终端运行：

```bash
car h2h-c final_track_v5
```

`car h2h-c` 默认使用实车输出 `/drive`，按住手柄 deadman（默认按钮 8）才会给出行驶指令。发送零速时转向一起回到 `0 rad`。只验证计算时用 `car h2h-c final_track_v5 dry_run:=true`。赛道名支持 Tab 补全，后面可以传 `h2h:=false`、`a_lat:=2.5` 等 launch 参数。

直接通过 ROS 启动时使用下面的命令：

```bash
cd ~/f1tenth_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select f1tenth_mppi_stack --symlink-install
source install/setup.bash
source ~/jax-env/bin/activate

ros2 launch f1tenth_mppi_stack h2h_car_launch.py track:=final_track_v5
```

`h2h_car_launch.py` 会启动 MPPI 和位姿融合。LiDAR、VESC、手柄和 PF 使用现有的 ROS 话题。PF 仍由你手动选择地图。新的融合里程计是 `/f1tenth_mppi_stack/fused/odom`。显式指定 `dry_run:=true` 时，控制指令发到 `/f1tenth_mppi_stack/drive_dry`，手柄 deadman 同样生效。

可直接使用 `track:=final_track_v5` 或 `track:=final_track_v6`。对应的 CSV 和 apex JSON 已在包内。原版参数入口包括 `h2h`、`h2h_pass`、`switchback`、`role`、`a_lat`、`a_lon`、`v_max` 和 `params`。例如：

```bash
ros2 launch f1tenth_mppi_stack h2h_car_launch.py \
  track:=final_track_v5 h2h:=false a_lat:=2.5 v_max:=6.0

ros2 launch f1tenth_mppi_stack h2h_car_launch.py track:=final_track_v6
```

`final_track_v5/v6` 的 CSV 使用 `v_mps` 表头，沿用原版按曲率和 `a_lat`、`a_lon`、`v_max` 生成速度参考的行为。原版地图和轨迹放在 `maps/`、`waypoints/`。 `h2h_sim_launch.py` 保留原版仿真参数，运行需要 `f1tenth_gym_ros`。

## 模块和配置

| 文件 | 职责 |
|---|---|
| `car_profiles.py` | 原版实车参数、位姿融合及可选延迟和车辆模型配置 |
| `mppi_config.py`、`jax_solver.py`、`vehicle_model.py` | 求解参数、JAX rollout 与代价、车辆转向模型 |
| `waypoints.py`、`reference.py`、`lines.py` | 轨迹读取、速度参考、apex 线 |
| `obstacle_grid.py`、`detour.py` | 地图和 LiDAR 栅格、绕障和窄通道 |
| `opponent_tracking.py`、`tactics.py` | 对手追踪、跟车、超车和 switchback |
| `ros_node.py`、`pose_fusion_node.py` | ROS 输入输出、控制循环、位姿融合 |

源码位于 `f1tenth_mppi_stack/f1tenth_mppi_stack/`。C 内核位于包的 `native/`。开发工具位于仓库根目录的 `scripts/`。从仓库根目录运行：

```bash
python3 scripts/optimize_raceline.py --help
python3 scripts/make_apex_lines.py --help
python3 scripts/benchmark_detour.py --iterations 120
python3 scripts/benchmark_obstacle_grid.py --iterations 120
```

`scripts/offline.py` 和 `scripts/benchmark.py` 保留了早期单车原型的实验入口，原型代码在 `scripts/prototype/`。H2H 实际绕障及栅格的测量使用上面两个 benchmark。

## C 后端对照

H2H launch 默认用 C 计算绕障动态规划、障碍栅格和相关查询。MPPI 求解器沿用 JAX。C 内核来自原仓库的 `experiment/native-detour`（`d76b6dd`）。做性能对照时，可用 `native_detour:=false` 和 `native_grid:=false` 分别切回原版实现。

用 `race3_0004` 做只读对照：

```bash
source /opt/ros/jazzy/setup.bash
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 scripts/benchmark_obstacle_grid.py \
  --iterations 120 --bag "$HOME/f1tenth_ws/bags/race3_0004" --bag-limit 360 \
  --map f1tenth_mppi_stack/maps/final_track.yaml \
  --waypoints f1tenth_mppi_stack/waypoints/final_track_v5_raceline.csv
```

| Jetson 上的阶段 | Python P50 / P95 | C P50 / P95 |
|---|---:|---:|
| 障碍记忆更新 | 1.55 / 1.67 ms | 0.45 / 0.54 ms |
| 地图先验局部栅格（含距离变换） | 3.67 / 3.82 ms | 1.03 / 1.24 ms |
| 录制扫描上的绕障规划 | 10.41 / 10.99 ms | 3.00 / 3.34 ms |

360 组扫描和位姿的栅格以及其中 120 条绕障规划逐项一致。表中是各阶段的单独计时，两条路径的完整控制周期需在同样的工况下对照。

启用 C 后，节点复用 Foxglove 的固定赛道线条，并在对手预测为空时省去对手代价。用 `race3_0004` 的 135–147 秒回放，控制回调 P50 从 25.2 ms 降到 20.7 ms，P95 从 28.9 ms 降到 23.6 ms。对照中 239 条速度和转向指令一致，64 步有对手进入预测。

C 绕障的曲率代价在弯限以内直接返回零，超限时只计算超限一侧。动态规划提前跳过累计代价已经达到当前最优值的候选，因为曲率代价只会增加总成本。Jetson 上用 `race3_0004` 对照两版 C 绕障，500 次规划的 P50 从 3.16 ms 降到 2.11 ms，P95 从 3.83 ms 降到 2.37 ms。两版产生的侧向偏移、可行标志和曲率限速逐项一致。
