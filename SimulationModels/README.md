# SimulationModels

本目录用于存放**外部机器人与资产模型**（支持 MuJoCo MJCF `.xml`、URDF `.urdf` 以及配套 `.obj`/`.stl` 网格和纹理），通过 `PythonBackend/app/simulation/assets_loader.py` 与 MuJoCo 4.0.1 `MjSpec.from_file()` / `attach()` 无缝装配到实验台工作区。

## 1. 内置与自带样本模型

- **`eai_a6`（内置代码装配）**：
  - 由 `PythonBackend/app/simulation/model_builder.py` 基于 `mujoco.MjSpec` 动态装配（6-DOF 工业机械臂 + 两指平行夹爪 + 对称等式约束 + PBR 材质 + `top_cam`/`side_cam`/`wrist_cam`）。
- **`robots/eai_a7_mesh/`（自建开源 7-DOF 冗余网格臂样本）**：
  - 目录包含 `profile.json`、`robot.xml` 及 5 个自建开源 `.obj` 网格（`meshes/*.obj`），覆盖：
    - 7-DOF 冗余运动学（带零空间次级任务投影）；
    - 视觉网格（`group="0"`、`contype="0"`）与碰撞包络体（`group="3"`）分离；
    - 2D 纹理（`a7_carbon_tex`）、`ellipsoid` 装饰件与原生 PBR 材质；
    - 通过 `GET /api/assets/mesh/{hash}`（`EAIM` v1 紧凑二进制）与 `GET /api/assets/texture/{hash}`（PNG）实时同步至 Godot 客户端渲染。

## 2. 接入自定义外部机器人（如 MuJoCo Menagerie / URDF）

在 `SimulationModels/robots/<your_robot>/` 下放入 MJCF（如 `robot.xml` / `panda.xml`）或 URDF 文件及对应网格即可被 `GET /api/robots` 自动发现，并在 Godot 3D 工具条下拉框或 `POST /api/robot/load` 一键热切换。

可选提供 `profile.json` 以显式声明关节、执行器、夹爪模式（`parallel_two_finger` / `tendon_single` / `none`）、`tcp_site` 与 `home_qpos`；省略时加载器会自动从模型中推断关节、限位与末端 `tcp` site。

```json
{
  "profile_id": "my_robot",
  "name": "My 7-DOF Arm",
  "model_file": "robot.xml",
  "arm_joints": ["j1", "j2", "j3", "j4", "j5", "j6", "j7"],
  "arm_actuators": ["a1", "a2", "a3", "a4", "a5", "a6", "a7"],
  "gripper": { "mode": "none" },
  "tcp_site": "tcp",
  "home_qpos": [0, 0.5, 0, -1.5, 0, 1.0, 0]
}
```

## 3. 导出当前完整场景 XML（调试用）

```python
from app.simulation.scene import build_preset
from app.simulation.model_builder import build_mjcf
open("robot_scene.xml", "w", encoding="utf-8").write(build_mjcf(build_preset("basic")))
```
