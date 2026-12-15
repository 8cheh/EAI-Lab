# 架构说明 · 具身智能实验室

本文说明系统如何分层、每个文件负责什么、数据怎样流动、线程与锁怎样组织，以及关键设计取舍与已知限制。

配套文档：[`API.md`](API.md)（协议权威）、[`Installation.md`](Installation.md)（部署与排查）、[`UserGuide.md`](UserGuide.md)（界面操作）、[`DevelopmentPlan.md`](DevelopmentPlan.md)（阶段与偏差）。

---

## 1. 分层与职责边界

```text
┌──────────────────────────── 表现层（客户端）────────────────────────────┐
│ GodotClient\  （Godot 4.7.2 / GDScript / Forward+（Vulkan））              │
│ 职责：3D 显示、控件交互、把后端返回的位姿套到节点、显示 FPS/内存/日志    │
│ 禁止：任何物理计算、任何"本地预测"的关节或物体位置                       │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ HTTP /api/* + WebSocket /ws（协议 1.0，仅回环）
┌────────────────────────────────▼────────────────────────────────────────┐
│ 接口层  app\api\server.py · app\api\script_runner.py                    │
│ 职责：路由、参数解析、统一响应包装、WebSocket 广播、IDE 子进程           │
│ 禁止：业务判断；所有业务都转调 Laboratory                                │
└────────────────────────────────┬────────────────────────────────────────┘
┌────────────────────────────────▼────────────────────────────────────────┐
│ 门面层  app\lab.py（Laboratory）                                        │
│ 职责：把仿真/运动学/规划/视觉/示教/训练/推理/回放/节点/科研数据编排起来  │
│ 职责：把底层异常翻译成带 code 的 LabError（ik_failed / not_found ...）   │
└───┬──────────┬──────────┬──────────┬──────────┬──────────┬─────────────┘
    │          │          │          │          │          │
┌───▼────┐┌────▼─────┐┌───▼──────┐┌──▼───────┐┌─▼───────┐┌─▼────────────┐
│仿真域  ││运动学/规划││视觉域    ││学习域    ││数据域   ││任务域        │
│MuJoCo  ││FK/IK/轨迹 ││RGB-D 检测││BC 训练/推││SQLite + ││Benchmark/课程│
│唯一物理││           ││          ││理        ││文件     ││              │
│状态源  ││           ││          ││          ││         ││              │
└────────┘└───────────┘└──────────┘└──────────┘└─────────┘└──────────────┘

          不变量：物理状态只有一份，只由 MuJoCo 产生；
                  运动学读 MuJoCo 的 site/刚体结果，不自建 DH 表；
                  视觉的输入只有图像 + 深度 + 相机内外参，不读物体真值。
```

关键边界（在代码注释里也明确写了）：

- `app\simulation\simulator.py` 顶部：*「任何其他模块（含前端）都不得自行计算关节位置或物体运动。」*
- `GodotClient\lab_view.gd` 顶部：*「每帧只把 state.bodies 的世界位姿套到节点上——本端不做任何物理计算。」*
- `app\simulation\renderer.py`：图像与物理状态来自同一个 `MjData`，所以图像中的物体位置与仿真一致。
- `app\vision\detector.py`：`detect()` 的签名里没有物体真值参数，`tests\test_vision.py::test_detection_does_not_read_ground_truth` 会篡改真值来证明这一点。

---

## 2. 模块清单（逐文件）

### 2.1 后端入口与配置

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `PythonBackend\main.py` | 命令行入口 | `--host/--port/--scene/--no-realtime/--log-level`；创建 `Laboratory` 后交给 `create_app`；`uvicorn.run(..., ws_ping_interval=20, ws_ping_timeout=20)`；退出时 `lab.shutdown()` |
| `PythonBackend\requirements.txt` | 固定版本依赖 | mujoco 4.0.1 / numpy 2.5.5 / fastapi 0.165.0 / uvicorn 0.54.0 / torch 2.15.0 / opencv-python 5.1.0.95 / psutil / pytest |
| `PythonBackend\robotics_api.py` | 薄入口 | 让 IDE 脚本能 `from robotics_api import robot`（re-export 自 `app\userapi\robotics_api.py`） |
| `PythonBackend\app\config.py` | 路径 + 全局设置 | `EAI_LAB_ROOT`、`EAI_LAB_DATA`、`EAI_PORT`、`EAI_LOW_END`；导入时即创建 `Data\` 下 9 个子目录；`Settings` 默认 control 100 Hz、physics dt 0.002、state 30 Hz、视觉 320×240（上限 640）、脚本超时 120 s |

### 2.2 接口层

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `app\api\server.py` | FastAPI 应用与全部 REST/WS | `create_app(lab)`；启动时挂 5 组监听器（状态→`state`、日志→`log`、勋章→`medal`、节点→`flow`、IDE 输出→`ide_output`）；CORS 只允许本机来源白名单（`SETTINGS.cors_origins` + `localhost`/`127.0.0.1` 任意端口；服务只监听回环）；`LabError` 统一异常处理器；`_dispatch()` 实现 WebSocket 上的等价命令；`_ok/_err` 负责响应包装 |
| `app\api\script_runner.py` | 用户脚本执行 | `subprocess.Popen([sys.executable, "-u", 脚本])`；`cwd=后端根`、`PYTHONPATH` 注入、`EAI_SERVER` 注入；stdout/stderr 各一个读线程逐行回传；超时 `terminate()` → 1.5 s 后 `kill()`；状态机 `idle/running/done/stopped/timeout/failed` |

### 2.3 仿真域（MuJoCo 4.0.1 唯一物理权威）

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `app\simulation\math3d.py` | 统一 SE(3)/SO(3) 数学核 | 唯一四元数 `(w,x,y,z)`、内旋 `XYZ` 欧拉角、旋转矩阵、`rotvec` 与 `SLERP` 实现，消除跨模块数学实现漂移 |
| `app\simulation\robot_profile.py` | `RobotProfile` 与 `RobotBinding` | 支持任意 N-DOF 机械臂、3 种夹爪策略（`parallel_two_finger`/`tendon_single`/`none`）、8 类语义角色（`robot_base`/`robot_arm`/`robot_gripper`/`table`/`floor`/`object`/`zone`/`decor`）与静态刚体表 |
| `app\simulation\assets_loader.py` | 外部 MJCF / URDF 加载器 | 扫描 `SimulationModels\robots\<name>\`，自动读取 `profile.json` 或推断关节/执行器/TCP site，利用 `MjSpec.from_file()` + `attach()` 装配到工作台 |
| `app\simulation\backend.py` | `PhysicsBackend` 抽象基类 | 预留 MJX / 多臂后端扩展契约 |
| `app\simulation\model_builder.py` | `MjSpec` 组合式场景编译器 | 底层基于 MuJoCo 4.0.1 `mujoco.MjSpec` 装配（保留 `build_mjcf(scene)` 兼容）；落实 `model.opt.timestep = physics_dt`；腕部小惯量轴按临界阻尼标定（`armature=0.08, damping=[1.4,0,0], kp=360, kv=18`）；补齐 PBR 材质与两指对称等式约束 `eq_gripper_symmetry` |
| `app\simulation\scene.py` | 场景/物体/目标区数据类与预设 | 7 种颜色、4 种形状；预设 basic / pick_place / stacking / vision / random_*；实验台顶面 z=0、地面 z=−0.74 |
| `app\simulation\simulator.py` | `MuJoCoSimulator`（线程安全） | 继承 `PhysicsBackend`；支持 `set_object_pose()` / `update_zone()` **零重编译热更新**；单次 `mj_contactForce` 遍历同时产出语义 `collision`/`grasp`/`debug.contacts`；支持 `dynamic_bodies_only` 与可选 `ctrl_filter` |
| `app\simulation\display_exporter.py` | DisplayModel v2 导出器与 `AssetRegistry` | 导出 `schema_version=2`、`scene_revision`、视觉/碰撞分层（`is_visual`/`is_collision`/`group`）、原生 PBR 材质、全部 `cameras`/`lights`、PNG 纹理及 `EAIM` v1 紧凑二进制 Mesh（SHA-256 哈希缓存） |
| `app\simulation\engine.py` | 100 Hz 仿真线程 + 锁解耦离屏渲染线程 | 物理线程 `mujoco-sim` 与渲染线程 `mujoco-render` 解耦：渲染线程持有独立私有 `_render_data`，极短 `sim.lock`（<0.05 ms）状态拷贝后在锁外执行 `mj_forward` 与 OpenGL 渲染；维护单调 `scene_revision` 并广播 `scene_model` 与 `debug` 事件；重建模型时平滑投递 `rebuild` 指令不杀线程 |
| `app\simulation\renderer.py` | RGB-D / 分割 / 点云离屏渲染 | 按 `(width, height)` 复用单个 `mujoco.Renderer` FBO（3 相机同分辨率零重复分配）；动态遍历 `range(model.ncam)`；优先读原生 `cam_intrinsic`/`cam_sensorsize` 回退 `cam_fovy`；新增 `render_segmentation()` 与向量化 `depth_to_pointcloud()` |

### 2.4 运动学与规划

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `app\kinematics\kinematics.py` | 通用 N-DOF FK / IK / 碰撞检测 | 基于 `RobotProfile` 支持任意 N-DOF（含 7-DOF 冗余臂零空间次级任务投影）；私有 `MjData` 求解 FK/IK 与 `is_state_colliding(q)`；阻尼最小二乘 + 6 次回溯线搜索 + 多种子 + `ik_closest()` |
| `app\planning\planning.py` | N-DOF 轨迹生成与 3D 预览导出 | 关节五次多项式与笛卡尔逐点 `ik_closest` 均从 `RobotProfile` 读速度/加速度上限；摘要附带降采样 `tcp_path`（≤64 点）供 Godot 3D 视口渲染轨迹预览线 |
| `app\robot\controller.py` | 轨迹执行与夹爪 | 每控制周期按 `t=(tick−start_tick)/100` 采样轨迹写执行器目标；从 `RobotProfile` 读取自由度与最大开口；`apply_direct(q, gripper)` 供策略推理直接写目标 |

### 2.5 视觉域

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `app\vision\detector.py` | 颜色/形状/三维定位 | 颜色阈值**不是手写死区间**：由 `scene.COLOR_RGB` 的标称色 × 一组亮度增益（0.45…2.2）生成光照变体的 HSV 包络与 RGB 原型集，先按最近原型归类再叠加 HSV 掩膜（这样能分开色相重叠的橙/黄）；`SAT_MIN=0.28`、`VAL_MIN=0.12` 直接排除白桌面/灰机械臂/地面；`EXCLUDED_COLORS=("gray",)`；去噪用「开运算找种子 + 形态学重建」保住 12×12 像素的立方体顶面；轮廓筛选 80–20000 px、掩膜内有效深度 ≥5 点、要求比周围背景凸出 ≥8 mm（排除与桌面齐平的目标区圆盘）；形状判定：矩形度 ≥0.88 判立方体，否则用掩膜内深度四分位距 ≥4 mm 区分球冠（球）与平顶（圆柱），圆度只作辅助；输出 `pos_world` 为可见表面点 |
| `app\vision\geometry.py` | 坐标变换 | `pixel_to_camera`（针孔反投影）、`camera_to_world`、`pixel_depth_to_world`、`world_to_pixel`、`world_to_base`（本项目世界系 = 基座系，偏置常数保留接口） |

### 2.6 示教、学习、回放

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `app\demonstration\recorder.py` | 示教录制 | 挂在引擎的 tick 监听上（100 Hz）；每帧 `t/q/qd/tcp/gripper/action_q/action_gripper/objects/bodies`；`action_q` 取执行器当前目标（`sim.current_targets()`），`action_gripper` 取当前夹爪指令；写 `Data\demonstrations\demo_<时间戳>.jsonl.gz`，结构 header / frame… / footer；暂停期间不记帧；一帧都没有时拒绝保存并报错 |
| `app\learning\dataset.py` | 数据解析与切分 | `OBS_DIM_BASE=13`（q6 + tcp.pos3 + tcp.euler3 + gripper1）、`OBS_DIM_VELOCITY=19`（+qd6）、`ACT_DIM=7`（action_q6 + action_gripper1）；坏行跳过并计数，结构性错误（文件不存在/无 header/维度错）抛明确异常；`split_train_val` 按 episode 分组（同一段示教不会同时落在训练与验证集），无 episode 标识时退化为顺序切分并在文档注明；`Normalizer` 只用训练集统计量 |
| `app\learning\model.py` | 网络与模型文件 | `BCPolicy`：`Linear(obs_dim→256)→ReLU→Linear(256→256)→ReLU→Linear(256→act_dim)`；检查点 `format="eai_bc_policy"`、`format_version=1`，含 `state_dict`、归一化 mean/std、元数据；读取优先 `weights_only=True`；结构不符/权重不匹配直接抛错，绝不返回随机初始化的“模型” |
| `app\learning\trainer.py` | 后台真实训练 | 默认 `epochs=30, batch_size=64, lr=1e-3, val_ratio=0.2, hidden=(256,256), seed=0`；CPU，`torch.set_num_threads(2)`（仅训练时设置）；`start()` 立即返回，daemon 线程训练；`stop()` 是协作式请求；损失/梯度出现 NaN/Inf 立即置 `failed`；每个 epoch 回调进度供前端轮询 |
| `app\learning\inference.py` | 策略推理封装 | `PolicyRunner` 从 `.pt` 载入（默认 CPU），校验观测维度 13/19；`build_obs(snapshot)` 顺序与训练严格一致；`act()` 输出 7 维动作；不导入仿真引擎，动作通过回调交给调用方执行 |
| `app\learning\rl.py` | 强化学习（PPO） | 自实现 PPO（Actor-Critic 19/25→128→64、GAE、clip=0.2、4 epochs、minibatch 256、lr 3e-4）；`RLEnv` 直接 `Simulator(realtime=False)` 步进 MuJoCo（100 Hz 控制、5 物理步/动作、观测 q6+qd6+tcp3+target3+gripper1，动作 6 关节增量 ±0.08 rad），任务 `reach`（TCP 到随机点 ≤15 mm）与 `push`（方块进目标区 ≤30 mm）；`RLTrainer` 后台线程训练、每 update 落 `Data/logs/rl_train_*.json`、结束保存 `Data/models/rl_*.pt` 并用确定性策略真跑 eval；`load_policy()` 供推理 |
| `app\replay\store.py` | 回放存储 | 与示教同格式（`jsonl.gz`，header/frame/footer），写 `Data\runs\replay_<时间戳>_<n>f.jsonl.gz` 并登记到 `replays` 表；`read_frames(start, count)` 分页读取 |

### 2.7 编程、任务、数据

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `app\flows\engine.py` | 节点流程 | 12 种节点：`start`、`end`、`joint_move`、`cartesian_move`、`gripper`、`wait`、`detect`、`get_object_pos`、`vision_pick`、`condition`、`loop`、`place_at`；端口约定 `out` / `true`,`false` / `body`,`done`；执行前 `validate()` 检查（流程图非空、必须含 start 与 end 节点、节点类型已知、每条连线两端都存在）；执行在独立 daemon 线程，逐节点广播 `flow` 状态；`to_python()` 生成等价脚本 |
| `app\tasks\benchmark.py` | 6 个标准任务 | `single_grasp`、`pick_place`、`multi_grasp`、`precision_place`、`vision_grasp`、`stack3`；每个任务先装载对应预设并物理静置 60 步；判定阈值：放置 30 mm、精确放置 10 mm、堆叠要求 3 个物体 z 间隔 >18 mm；结果写 `benchmarks` 表；连续 3 次成功、刷新最短耗时、误差 <10 mm 会触发对应勋章 |
| `app\tasks\curriculum.py` | 4 阶段 16 课 | 初级（关节/FK/IK/轨迹）、中级（夹爪/抓取/放置/堆叠）、高级（RGB/深度/视觉抓取/伺服）、进阶（示教/数据集/训练/推理）；每课的 `check` 读 `lab.stats` 的真实计数器或仿真状态 |
| `app\data\db.py` | SQLite | 单连接 `check_same_thread=False` + `RLock` 串行化；`PRAGMA journal_mode=WAL`、`synchronous=NORMAL`；`executescript(_SCHEMA)` 幂等建表；JSON 字段统一存 TEXT |
| `app\data\medals.py` | 18 枚勋章 | 5 类：基础工程 4、操作技术 4、机器视觉 3、AI 研究 4、科研突破 3；`award()` 只从真实事件调用，已拥有则返回 None；授予后通过监听器广播 WebSocket `medal` |

### 2.8 门面

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `app\lab.py` | 业务门面（880+ 行） | 组合 `SimulationEngine / Kinematics / RGBDRenderer / DemonstrationRecorder / BCTrainer / PolicyRunner / ReplayStore / FlowEngine / MedalService / Database`；提供 `controller` 只读别名（默认返回 `engine.controller`，可被测试替换，节点流程的停止/错误路径用它）；维护 `stats` 计数器（fk_calls、ik_calls、ik_success、trajectories、grasps、places、stacks、detections、depth_locations、vision_grasps、demos、trains、model_loads、inferences、benchmarks）——课程与勋章都以它为依据；`vision_pick()` 是抓取主流程；`model_infer()` 暂停主循环后手动步进物理，做到「策略推理 = 真实步进」 |

### 2.9 客户端（Godot 4.7.2 模块化渲染引擎）

| 文件 | 职责 | 关键点 |
| --- | --- | --- |
| `GodotClient\project.godot` | 项目配置 | `config/features=("4.7","Forward Plus")`；默认均衡画质（MSAA 2x、关 FXAA、2048 软阴影）；2D/3D 物理对客户端无意义（3D gravity 0） |
| `main.tscn` / `main.gd` | 主界面 | 左侧 3D 视口工具条（环绕/俯视/自由/腕部 + 物体标签 + 4 档统一画质 + 视图调试菜单 + 机器人热切换器 + 演示）+ 右侧 11 标签页；基于 `scene_revision` 与 WS `scene_model` 精准同步场景；支持 `F` 聚焦与 `0` 复位视角 |
| `lab_view.gd` | 3D 显示门面（<250 行） | 轻量对外兼容门面，协调 `GodotClient\render\` 全部 9 个渲染子系统，严守客户端零物理计算红线 |
| `render\coordinate_bridge.gd` | 严密坐标变换核 | 统一 MuJoCo (Z-up) ↔ Godot (Y-up) 点/矢量/四元数共轭/几何局部变换（含 `plane` / `ellipsoid` / `mesh`）与 MuJoCo 相机局部变换 |
| `render\asset_cache.gd` | 资产与 PBR 材质池 | 按内容哈希缓存 `EAIM` v1 二进制网格（CCW→CW + Y-up 预变换）与 PNG 纹理；异步拉取时提供 AABB 占位盒；完整遵循 `geom.pbr` |
| `render\scene_graph_renderer.gd` | 场景图渲染器 | 构建 7 种几何与视觉/碰撞分层（支持碰撞线框切换）；按需启用接触阴影；维护 TCP 彗尾、3D 标签与拾取用本地 AABB |
| `render\state_interpolator.gd` | 时间戳状态插值器 | 容量 8 帧的 `sim_time` 环形缓冲 + 60/120 FPS Lerp/Slerp，消除 15/30 Hz 阶梯抖动；`reset`/revision 变化/回放立即 Snap 零拖影 |
| `render\render_pipeline_manager.gd` | 统一 4 档画质管线 | 极速(0)/均衡(1)/真实(2)/影视(3) 四档统一管理缩放/AA/阴影/SSAO/SDFGI/SSR/接触阴影；自动适配 Forward+ 与 Compatibility 并联动 `low_end_mode` |
| `render\camera_rig.gd` | 专业仿真相机系统 | 脏标记+指数阻尼 Orbit / 中键或 Shift+右键 Pan / 聚焦(F) / 复位(0)；动态挂载全部 `display.cameras` |
| `render\physics_debug_overlay.gd` | 物理调试覆盖层 | 接触力矢量箭头（按需 WS 订阅）、碰撞红光脉冲（`material_overlay`）、世界/TCP 三轴 Gizmo、规划轨迹 3D 预览、RL 目标球 |
| `render\viewport_interaction.gd` | 3D 视口直接交互 | 纯客户端射线-AABB 点击拾取（与 `scene_editor.gd` 双向同步）+ `Alt+左键` 桌面拖拽并调用 `/api/scene/object` 热更新 |
| `render\environment_builder.gd` | 3 种环境风格与布景 | `studio`（深色实验室）/ `white_cyc`（科研白棚）/ `minimal`（极简视口）一键切换，含 HDRI、灯光、桌架、底座状态环与 CC0 道具 |
| `ui\pip_vision_overlay.gd` | PiP MuJoCo 画中画 | 3D 视口右上角可开关小窗，轮询 `/api/vision/stream` 实时预览 MuJoCo 真实 RGB / 深度成像 |
| `autoload\api.gd` | 网络层 | `WebSocketPeer` 连 `/ws`（v1 兼容 + v2 扩展：`scene_model`/`debug`/`settings`/`subscribe`），自动协商 `dynamic_bodies_only` |
| `autoload\app_state.gd` | 共享状态 | 缓存最新 `state`、`model`、`scene_revision`、`settings`、`debug_markers`、`selected_object_id` 与回放帧 |
| `tabs\*.gd`（11 个） | 各功能页 | `planning_tab` 规划后直接下发 `tcp_path` 到 3D 轨迹预览；`control_tab` 与 `scene_editor` 支持双向物体选中同步与 N-DOF |
| `ui\ui_kit.gd` | 控件工厂与全局 Theme | 深色工程主题（卡片/分节标题/主次按钮/输入框/页签/滑杆/图表）+ 统一配色、`SystemFont` 字体链 |
| `ui\api_util.gd` | 响应解析 | 兼容「裸 JSON」与 `{ok, result}` 两种返回，统一错误文本 |
| `ui\chart.gd` | 曲线图 | 训练 loss 曲线（支持对数纵轴） |
| `ui\node_canvas.gd` | 节点画布 | 自绘节点框/端口/贝塞尔连线；左键拖动、单击选中、双击开参数面板、连线与中键平移 |

---

## 3. 数据流

### 3.1 状态流（后端 → 客户端）

```text
mujoco-sim 线程（100 Hz）
  controller.tick()  →  写入 data.ctrl（位置伺服目标）
  sim.step_once()    →  mj_step × 5（0.002 s × 5 = 10 ms/控制周期）
  step_counter % 3 == 0
        ↓
  sim.snapshot()
     joints[6]{pos,vel,target,limit}  gripper{opening,command}
     tcp{pos,quat,euler}              objects[]{id,name,kind,color,size,pos,quat}
     bodies[]{name,pos,quat}          collision{count,pairs[]}  grasp{...}
        ↓  + controller.state()（motion: kind/label/progress/done/error）
  WebSocketHub.broadcast({"type":"state","data":snap}, droppable=True)
        ↓
  api.gd 解析 → AppState.state_changed → lab_view.apply_state(snap)
        ↓
  仅把 bodies[i].pos/quat 套到同名 Node3D；TCP 绿点用 tcp.pos
```

另有一条旁路：新客户端连上 `/ws` 时先收到 `hello`（协议版本、机器人元数据与显示几何、设置）和一份完整 `state`，随后进入 30 Hz 推送。

### 3.2 命令流（客户端 → 物理）

```text
界面操作
 ├─ 高频/单次控制（关节、末端、夹爪、停止、回位、暂停/单步）→ WS {"type":"cmd"} → _dispatch()
 └─ 配置/查询/长任务（视觉采集、示教、训练、回放、流程、课程）→ HTTP /api/*
        ↓
  Laboratory 方法（参数校验 → 调域对象 → 结构化错误）
        ↓
  RobotController.move_j / move_l / move_velocity
        ↓  规划（五次多项式 或 笛卡尔逐点 IK）
  MotionState{trajectory,start_tick}
        ↓  每个控制周期
  traj.sample(t) → sim.set_joint_targets(q) → data.ctrl
        ↓
  MuJoCo 位置伺服（kp/kv 见 MJCF）驱动关节；完成后 _finish_motion() 广播 motion_done
```

要点：`move_l` 在**下发前**就把整条笛卡尔轨迹解算完（逐点 IK），失败则整条拒绝并返回 `cartesian_ik_failed` / `joint_discontinuity`，不会出现“走到一半才发现不可达”。

### 3.3 图像流（渲染 → 视觉 → 抓取）

```text
GET /api/vision/capture?camera=top_cam&width=320&height=240&detect=true
        ↓
Laboratory.capture_rgbd()
  renderer.render(sim.data, camera, w, h)      # 真实离屏渲染
  → rgb (H×W×3 uint8)、depth (H×W float32，米)
  → intrinsics{fx,fy,cx,cy}、cam_pos、cam_rot
        ↓
VisionDetector.detect(rgb, depth, intrinsics, cam_pos, cam_rot)
  HSV/原型分类 → 形态学重建 → 轮廓筛选（面积、深度点数、凸出量）
  → 每个候选：颜色、形状、bbox、质心像素、深度中位数、置信度
  → pixel_to_camera → camera_to_world → pos_world（可见表面点）
        ↓
（可选）POST /api/vision/pick {color, shape}
  选取目标 → tool-down 四元数（最小旋转） → IK 预抓取位姿
  → move_l 上方 → move_l 抓取高度 → gripper close → 0.5 s → move_l 抬升 0.10 m
  → 校验：真实接触（fl_geo/fr_geo ↔ obj_*）+ 物体 z 抬升 >20 mm
```

另：`/api/vision/capture` 会把深度转成 JET 伪彩色并输出统计（最小/最大距离、有效像素比例），RGB 图上由后端画出检测框。

### 3.4 示教 → 训练 → 推理 → 回放

```text
示教：demo.start → tick 监听逐帧收集 → demo.stop → Data\demonstrations\*.jsonl.gz + demonstrations 表
        ↓
训练：POST /api/training/start {demo_ids, config}
  BCTrainer（daemon 线程）
   load_episodes → build_arrays（X 13 维 / Y 7 维）→ 按 episode 切分 → Normalizer.fit(训练集)
   → 每 epoch：前向 / 反向 / 优化器更新 / 验证集前向 → 曲线回调
   → save_policy → Data\models\bc_<时间戳>.pt
        ↓
落库：POST /api/training/commit → models 表 + training_runs 表 + 勋章 first_bc_train
        ↓
推理：POST /api/models/{id}/load → PolicyRunner
      POST /api/models/{id}/infer {steps:200, hz:10}
   暂停主仿真循环 → 循环：snapshot → 13 维观测 → 策略输出 7 维 → apply_direct(6 关节 + 夹爪)
                              → 手动 mj_step × decimation → 记录该帧（含 bodies）
   → 结束：评估物体位移（>30 mm 视为“模型真的动了场景”）
   → ReplayStore.save → replays 表
        ↓
回放：GET /api/replays/{id}/frames?start&count → 时间轴播放/单步（只驱动 3D 显示）
```

---

## 4. 通信协议摘要

完整字段与错误码见 [`API.md`](API.md)，这里只列结构与约束：

- **基地址**：`http://127.0.0.1:8765`（仅回环）；WebSocket `ws://127.0.0.1:8765/ws`。协议版本 `1.0`，服务版本 `0.1.0`。
- **响应包装**：命令类 POST 返回 `{"ok":true,"result":{...}}` 或 `{"ok":false,"error":{"message","code","detail"}}`；多数 GET 直接返回数据本体（客户端 `api_util.gd` 两种都兼容）。
- **WebSocket 服务端消息**：`hello`（连接即发：协议、`robot` 元数据 + `display` 几何 + `settings`）、`state`（快照，目标 30 Hz，实现约 33 Hz）、`log`、`medal`、`flow`（节点执行状态）、`ide_output`、`response`（命令应答）、`pong`。
- **WebSocket 客户端消息**：`{"type":"ping","id":n}`、`{"type":"hello","client":"godot"}`、`{"type":"cmd","id":"c1","cmd":"robot.move_j","args":{...}}`。
- **WS 命令集**：`state`、`robot.move_j`、`robot.move_l`、`robot.gripper`、`robot.stop`、`robot.home`、`sim.pause`、`sim.reset`、`sim.step`、`vision.detect`、`demo.start`、`demo.stop`、`flow.run`、`flow.stop`。
- **REST 分组**：基础（health/state/robot-model/perf/logs/events/settings）、机器人（joints/joint/cartesian/velocity/gripper/stop/home）、仿真（pause/reset/step）、运动学与规划（fk/ik/plan）、场景（scene/presets/object）、视觉（capture/detect/pick/servo）、示教（start/pause/resume/stop/cancel/status/list/delete）、训练与模型（start/status/stop/commit/runs、models/load/infer）、回放（list/frames）、流程（CRUD/run/stop/status/to_python/node_defs）、IDE（run/stop/status/example）、科研（experiments/runs/medals/benchmarks/courses）。
- **单位**：后端内部与协议长度用米、角度用弧度；界面显示毫米与度（客户端负责换算）。
- **错误码**：`bad_argument`、`bad_request`、`ik_failed`、`planning_failed`、`cartesian_ik_failed`、`joint_discontinuity`、`unsafe_velocity`、`not_found`、`vision_unavailable`、`learning_unavailable`、`motion_failed`、`timeout`、`connection_failed` 等（详见 API.md 第 6 节）。

---

## 5. 数据库表结构

位置：`Data\database\eai_lab.sqlite3`，WAL 模式，单连接 + `RLock`。JSON 一律存 TEXT，读出时反序列化。表由 `_SCHEMA` 幂等创建（`CREATE TABLE IF NOT EXISTS`），没有版本号表。

| 表 | 字段（要点） | 用途 |
| --- | --- | --- |
| `experiments` | `id PK`、`name`、`scene_json`、`params_json`、`notes`、`created_at`、`updated_at` | 实验配置（当前场景快照 + 参数 + 备注） |
| `runs` | `id PK`、`experiment_id`、`kind`、`label`、`started_at`、`ended_at`、`success`、`score`、`metrics_json`、`error`、`log_json` | 一次运行记录（可挂到实验下） |
| `demonstrations` | `id PK`、`name`、`task`、`created_at`、`n_frames`、`duration_s`、`file_path`、`scene_json`、`meta_json`、`success` | 示教索引（文件本体在 `Data\demonstrations\`） |
| `models` | `id PK`、`name`、`created_at`、`path`、`kind`（`bc`）、`meta_json`、`train_loss`、`val_loss`、`epochs`、`dataset_id` | 模型库；只有经 `/api/training/commit` 登记后才出现 |
| `training_runs` | `id PK`、`model_id`、`started_at`、`ended_at`、`status`、`config_json`、`curve_json`、`final_train_loss`、`final_val_loss`、`error` | 训练历史（含逐 epoch 曲线） |
| `medals` | `key PK`、`name`、`awarded_at`、`note` | 已授予勋章（未授予的不落库，接口按定义表补全） |
| `benchmarks` | `id PK`、`task`、`created_at`、`success`、`duration_s`、`error_m`、`metrics_json`、`run_id` | Benchmark 每次尝试的成败/耗时/误差 |
| `flows` | `id PK`、`name UNIQUE`、`updated_at`、`json` | 节点流程（同图可任意客户端打开） |
| `logs` | `id PK`、`ts`、`level`、`source`、`message`、`extra_json` | 运行日志（`/api/logs` 读它） |
| `replays` | `id PK`、`name`、`created_at`、`file_path`、`n_frames`、`meta_json` | 回放索引（文件在 `Data\runs\`） |
| `lessons` | `id PK`、`passed`、`evidence`、`updated_at` | 课程完成状态（重启后保留；未通过的课不落库） |

共 11 张表。索引：`idx_runs_started(runs.started_at)`、`idx_demos_created(demonstrations.created_at)`。

首次启动时 `app\config.py` 还会创建：`Data\database`、`demonstrations`、`models`、`logs`、`exports`、`flows`、`experiments`、`runs`、`scripts`。

---

## 6. 线程模型

```text
主线程（uvicorn / asyncio 事件循环）
 ├─ REST 请求：同步函数在默认线程池执行（LabError → HTTP 400 JSON）
 ├─ WebSocket：接受连接、hello、逐条处理 cmd；广播由事件循环调度
 └─ 广播入口：引擎/勋章/流程/脚本的输出回调 → hub.broadcast() → asyncio.Queue(64) → _drain 协程
        （状态帧 droppable=True，队列满时直接丢弃；其它消息满时挤掉最旧一条，保证不阻塞仿真线程）

mujoco-sim（daemon 线程，100 Hz）
 ├─ controller.tick() → 采样轨迹/速度模式 → sim.set_joint_targets
 ├─ sim.step_once() → mj_step ×5
 └─ 每 3 个周期 → sim.snapshot() → 广播 state（拿 Simulator.lock）

训练线程（`bc-trainer`，daemon）
 └─ 真实 PyTorch 前向/反向/验证；torch 线程数 2；状态用 RLock 保护，前端轮询 /api/training/status

流程执行线程（FlowEngine，daemon）
 └─ 逐节点调用 Laboratory（真实运动/视觉），广播 flow 状态

脚本子进程（IDE）
 ├─ 独立进程（不是线程），stdout/stderr 各一个读线程 → ide_output
 └─ 超时 → terminate → 1.5 s → kill

同步等待（调用方线程）
 └─ controller.wait_motion(timeout) 轮询 motion.kind == idle（示教流程、Benchmark、视觉抓取都用它）
```

锁与一致性：

- `Simulator.lock`（`RLock`）：所有读 `qpos/qvel/xpos/site_xpos` 与 `mj_step` 都在锁内；`snapshot()` 在锁内一次性取完，避免前端读到半更新状态。
- `RobotController.lock`（`RLock`）：运动状态机与执行器写入。
- `Database._lock`（`RLock`）：单连接串行化，`check_same_thread=False`。
- `FlowEngine` / `BCTrainer` / `DemonstrationRecorder` 各自持有 `RLock` 保护自身状态。
- IK/FK 使用独立的 `MjData`（`Kinematics.data`），不进实时仿真锁路径。
- 视觉渲染由独立线程 `mujoco-render` 执行：仅在极短 `Simulator.lock`（<0.05 ms）内把状态拷贝至私有 `_render_data`，随后在锁外执行 `mj_forward` 与 OpenGL 渲染，不阻塞 100 Hz 物理步进；`RGBDRenderer` 按 `(width, height)` 复用单个 FBO。

已知的时序特性（不是缺陷，但影响使用）：

- 状态推送实现为「每 3 个控制周期一次」，即约 **33 Hz**，配置项 `state_hz=30` 是目标值。
- 录制挂在 100 Hz 控制周期上，所以示教帧率是 100 Hz；暂停仿真时不会产生帧。
- 策略推理期间会临时暂停主仿真循环，由推理循环手动步进物理，结束后恢复原暂停状态。

---

## 7. 设计取舍

### 7.1 为什么物理只放在 MuJoCo

自建 DH 正运动学 + 自写动力学很容易与渲染、接触、夹爪状态脱节。这里把 MuJoCo 作为**唯一**状态来源：FK 直接读 site 位姿，IK 也在 MuJoCo 模型上迭代（雅可比由 `mj_jacSite` 给出），接触力由 `mj_contactForce` 给出，前端只显示。代价是必须持有 `MjModel/MjData` 且模型重建时要同步重建 `Kinematics` 与渲染器（`SimulationEngine.rebuild_scene` 已处理）。

### 7.2 IK：阻尼最小二乘 + 回溯线搜索 + 多种子

- 阻尼最小二乘（`Jᵀ(JJᵀ+λ²I)⁻¹e`）在奇异附近比伪逆稳定，配合自适应阻尼（失败时 ×2.5，成功后 ×0.8，上限 1.0）能贴近限位工作。
- 回溯线搜索（步长 1.0 起对半缩 6 次，只在综合误差下降时接受）避免大跳步把解甩到另一个分支。
- 多种子（6 个预置工作位形 + 当前位形）显著提升收敛率；笛卡尔轨迹用 `ik_closest`（按关节行程归一化后取离上一点最近的收敛解）保证分支连续，再叠加 0.45 rad 跳变硬阈值——**宁可拒绝轨迹，也不下发会甩腕的路径**。
- 失败一定返回结构化原因（不可达 / 奇异 / 未收敛 + 末端误差），不返回“看起来差不多”的解。

### 7.3 视觉：传统方法而非学习

选择 HSV 阈值 + 轮廓 + 深度几何，理由是：可解释、CPU 上毫秒级、不需要训练数据，且**可以证明不读真值**（测试里篡改真值后结果不变）。为在 320×240 下稳定工作做了三件事：① 阈值由标称色生成而非手调；② 形态学重建替代开运算，避免吃掉 12×12 像素的小顶面；③ 用深度四分位距区分球冠与平顶圆柱（圆度在 11 像素尺度上不可靠）。代价是：只认高饱和颜色（灰色被排除）、坐标是表面点、对强反光/遮挡敏感。

### 7.4 行为克隆：小 MLP + 低维观测

观测只用 `q + tcp.pos + tcp.euler + gripper`（13 维），不接图像。原因：本机只有 CPU 核显，端到端视觉策略在几百帧数据上既训不动也评估不了；低维观测能让「训练是否真的收敛」在几分钟内看出来。这一取舍的边界很清楚：策略学的是「关节空间的动作分布」，不是「看图像做决策」；视觉部分由传统检测器承担。推理时客户端默认请求 200 步、10 Hz（`/api/models/{id}/infer` 的 `steps`/`hz` 参数可调）。

### 7.5 为什么最终是 Godot

原设计目标是 Unity，但本机没有 Unity 安装与许可证。Godot 4.7.2 单文件运行时（约 173 MB，无需安装）、GDScript 热改即跑、Forward+（Vulkan） 在核显上可用，能在不牵动后端协议的前提下完成同样的「3D 显示 + 控件面板」。因为客户端只消费 JSON 状态与图像，引擎替换成本被限制在表现层——这也是把 Unity 列为后续路线的前提。

### 7.6 抓取不绑定物体

夹爪闭合后**不做**父子节点绑定或位置吸附：抓没抓住由真实接触（`fl_geo/fr_geo` ↔ `obj_*`）与物体真实位移（抬升 >20 mm）判定。这样“抓失败”是可见、可统计的，而不是被吸附掩盖。

---

## 8. 已知限制

1. **Unity 客户端未交付**：本机无 Unity/许可证，首版为 Godot；Unity 版本不在仓库中。
2. **未生成独立 exe**：导出模板（约 1.2 GB）未能下载；仓库也没有 `export_presets.cfg`，导出前需先建 `Windows Desktop` 预设。该流程未在本机验证。
3. **灰色物体检测**：`gray` 没有饱和色相，颜色通道继续按背景排除；另有 `_detect_uncolored` 用真实深度凸起分割（桌面上方 2.5~6.8 cm、工作区 ROI），排除已识别彩色物体与机械臂自身（当前 TCP、固定底座）后，把剩下的连通域按形状分类为 cube/sphere/cylinder，颜色记为 `gray`。
4. **视觉坐标是可见表面点**：`pos_world` 为像素质心 + 深度的反投影点，不是几何中心；`top_cam` 水平偏差中位约 4.5 mm、`wrist_cam` 约 6.45 mm。
5. **强化学习（PPO）已内置**：支持 `reach` 与 `push` 任务（`push` 回合重置已走零重编译热更新，奖励已加靠近塑形，成功率仍依赖训练预算），实时推理 `rl_play` 可同步向 3D 视口推送发光目标球标记。
6. **无自动示教数据增强**：没有时间缩放、镜像、加噪等增强。
7. **支持单机多模型热切换与动态相机**：通过 `SimulationModels/robots/` 支持任意 N-DOF 外部 MJCF/URDF 网格机械臂在线热切换（内置 6-DOF `eai_a6` 与 7-DOF 网格样本 `eai_a7_mesh`），支持动态相机发现与 RGB-D/实例分割/点云/低延迟 JPEG 流。
8. **脚本执行不是安全沙箱**：IDE 脚本以当前用户权限运行，可访问文件与网络；仅做到超时终止与输出回显。
9. **仅在 Windows 上测试**：未在 Linux/macOS 验证。
10. **Benchmark 数值依赖硬件与运行时状态**：不对成功率/耗时作承诺；`benchmarks` 表里既能查到成功也能查到失败记录。
11. **低配置模式全栈联动**：`low_end_mode` 切换通过 WS `settings` 实时同步到后端状态频率（15↔30 Hz）、视觉分辨率（240×180↔320×240）、训练线程数与 Godot 渲染管线预设（极速 0 ↔ 均衡 1），同时支持在 3D 工具条手动覆盖 0/1/2/3 四档画质。
12. **课程界面**：16 课与接口已实现；客户端在「实验数据」页提供课程子页（非独立顶栏标签）。
13. **客户端标签页脚本缺失时的降级**：`main.gd` 的 `_build_tabs()` 在 `res://tabs/xxx.gd` 不存在时插入占位文本（并提示“该模块界面脚本尚未生成，后端功能可通过 REST/WebSocket 使用”），不会崩溃——这是容错，不代表该页可用。
14. **客户端图标 / 导出预设**：仓库已包含 `GodotClient/icon.svg` 与 `export_presets.cfg`（导出仍依赖本机 Godot 导出模板）。
15. **未测得具体帧率**：只提供状态栏实时 FPS 显示，文档不承诺数值。
16. **Benchmark 目标与预设的错配已修复**：早期 `vision_grasp` 因目标写死 `green`+`sphere`、`vision` 预设里没有绿色球体而失败；后续已按预设对齐目标，历史失败记录仍保留在 `benchmarks` 表中用于对照，不应再视为当前缺陷。

---

## 9. 后续扩展

**强化学习（已实现 PPO；后续可扩展）**

- 环境封装：`SimulationEngine` + `step_manual()` 已能提供「同步步进 + 结构化观测」，可直接包成 `reset()/step(action)` 接口。
- 动作执行：`RobotController.apply_direct(q, gripper)` 已绕过规划直接写执行器，适合连续动作的 RL 策略。
- 策略抽象：`PolicyRunner` 的 `build_obs/act/rollout` 形态与 BC 无关，换成 RL 策略只需提供同样的 13→7 映射。
- 训练：需要新增训练器（PPO/SAC 等）、奖励函数、并行环境与经验存储；`learning\trainer.py` 目前只有 `BCTrainer`。

**Unity 客户端**

- 协议已与引擎解耦（HTTP + WebSocket，协议 1.0），Unity 侧只需实现：`hello` 解析、`state` 驱动 Transform、`cmd` 发送、REST 调用与图像 base64 解码。
- 需注意坐标约定：后端是 Z-up（米）、界面是毫米/度，客户端要像 `lab_view.gd` 的 `MJ_BASIS` 那样做坐标系旋转。

**导出构建**

- 下载 4.7.2.stable 导出模板 → 编辑器创建 `Windows Desktop` 预设 → `--headless --export-release`（步骤见 `Installation.md` 第 10 节）。
- 若要分发，还需决定后端随包方案（当前 `start_project.bat` 假定源码目录结构，exe 化后应改为「先起后端再起客户端」的引导器或服务化）。

**更多视觉算法**

- 点云配准或 PCA 估计物体完整位姿（消除「表面点 vs 中心」偏差）；多视角融合（top_cam + wrist_cam 同时观测）；6D 抓取位姿评估；更多几何形状（长方体/圆柱盘/薄片）的深度模板匹配。

**工程性改进（当前已知）**

- `low_end_mode` 已联动分辨率/状态频率/训练线程，并驱动 Godot 画质档位（MSAA/SSAO/SSR/SDFGI/阴影）；`script_max_memory_mb` 由 IDE 执行器按 RSS 强制终止超限脚本；SQLite 使用 `PRAGMA user_version` 做 schema 版本标记。
