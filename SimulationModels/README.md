# SimulationModels

本目录不再存放手写模型文件：整台机械臂、夹爪、实验台与实验物体的 MJCF 由代码**运行时生成**，
保证「模型参数」与「后端代码」只有一份来源。

- 生成器：`PythonBackend/app/simulation/model_builder.py`
  - `build_mjcf(scene)` → 完整 `<mujoco>` XML 字符串（交给 `mujoco.MjModel.from_xml_string` 编译）
  - `robot_metadata()` → 前端使用的关节限位、连杆尺寸、相机等元数据
- 场景定义：`PythonBackend/app/simulation/scene.py`（`basic / pick_place / stacking / vision / random_<seed>`）
- 几何来源：全部为本项目自建（圆柱、胶囊、球、箱体），**不包含任何第三方商业机器人模型**
- 显示几何：后端通过 `Simulator.display_model()` 把 MuJoCo 实际几何（类型/尺寸/位姿/rgba/材质）导出给客户端，
  客户端只负责按世界位姿摆放，不重复定义尺寸

如需导出可独立查看的模型文件（例如给 MuJoCo Studio 打开），可运行：

```python
from app.simulation.scene import build_preset
from app.simulation.model_builder import build_mjcf
open("robot_scene.xml", "w", encoding="utf-8").write(build_mjcf(build_preset("basic")))
```

`robot/`、`objects/`、`scenes/`、`cameras/` 子目录保留作为后续导入外部模型（如 URDF/MJCF 资产）的预留位置；
当前版本没有使用它们。
