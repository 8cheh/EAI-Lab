# 开发计划与完成情况 · 具身智能实验室

本文按阶段（0–7）列出目标、实际完成情况（**已完成 / 部分 / 未做**）、与原计划的偏差，以及后续路线。判断依据是仓库里的代码与实测结果，不按“计划写了什么”来宣称完成。

> 说明：仓库中没有更早的计划文档留存，因此阶段划分按最终交付的模块组织（阶段 0 基建 → 阶段 7 交付），每阶段都给出可核对的文件与实测证据。凡是没做过验证的，状态一律标「未做」或「部分」，并在备注里写清原因。

---

## 1. 阶段总览

| 阶段 | 主题 | 目标 | 状态 |
| --- | --- | --- | --- |
| 0 | 工程基建 | 目录结构、配置、启动脚本、依赖锁定、测试入口 | **已完成** |
| 1 | 仿真核心 | MuJoCo 唯一物理权威、自建六轴臂与夹爪、场景、100 Hz 引擎、状态快照 | **已完成** |
| 2 | 运动学与规划 | FK / IK、关节与笛卡尔轨迹、控制器 | **已完成** |
| 3 | 视觉 | RGB-D 真实渲染、颜色/形状识别、三维定位 | **已完成**（有明确能力边界） |
| 4 | 抓取与示教 | 视觉引导抓取、示教录制、回放存储 | **已完成** |
| 5 | 模仿学习 | 数据集、行为克隆训练、模型保存、策略推理 | **已完成** |
| 6 | 服务与交互 | HTTP/WebSocket 服务、11 页客户端、节点编程、Python IDE、Benchmark、课程与勋章 | **部分**（课程只有接口） |
| 7 | 交付 | 一键启动、依赖锁定、测试、文档、独立 exe、Unity 客户端 | **部分**（exe 与 Unity 未交付） |

---

## 2. 阶段 0 · 工程基建

**目标**：确定目录与运行方式，锁定依赖版本，让「拿到仓库 → 一条命令装好 → 一台机器跑起来」可复现。

**实际完成**

- 目录：`PythonBackend\`（后端 + venv + tests）、`GodotClient\`（客户端）、`Scripts\`（4 个 bat）、`Docs\`、`Data\`（运行期数据）、`tools\godot\`（运行时）、`SimulationModels\`（预留）。
- 配置集中在 `PythonBackend\app\config.py`：项目根自动探测、`Data\` 9 个子目录自动创建、`EAI_PORT` / `EAI_LAB_ROOT` / `EAI_LAB_DATA` / `EAI_LOW_END` 环境变量覆盖。
- 依赖锁定 `PythonBackend\requirements.txt`（13 个包，含测试依赖），本机实测安装版本：Python 3.12.13、MuJoCo 4.0.1、NumPy 2.5.5、PyTorch 2.15.0+cpu、FastAPI 0.165.0、uvicorn 0.54.0、OpenCV 5.1.0。
- 脚本：`setup.bat`（建 venv + 装依赖 + 检查 Godot，含镜像回退）、`start_backend.bat`、`start_project.bat`（起后端 → 轮询健康检查 60 s → 起客户端）、`run_tests.bat`。
- 测试入口可用：`pytest tests -q` → **75 passed, 2 warnings in 16.29s**（7 个测试文件：api / vision / learning / flows / planning / sim_core / storage）。

**状态：已完成。**

---

## 3. 阶段 1 · 仿真核心

**目标**：物理只由 MuJoCo 产生；自建机械臂可用；场景可切换；固定控制频率推进；对外提供结构化状态。

**实际完成**

- `app\simulation\model_builder.py` 用代码生成 MJCF：六轴工业臂（J1–J6，限位 ±170°/−160°…85°/±150°/±180°/±120°/±180°）、两指平行夹爪（单指行程 28 mm、最大开口 56 mm）、实验台、地面、目标区、两台相机（`top_cam`、`wrist_cam`）、TCP site（`link6 + 55 mm`）。**不含第三方商业机器人模型**，最大臂展 1.085 m。
- 物理参数：`timestep=0.002`、`integrator=implicitfast`、椭圆锥、`impratio=12`、阴影贴图 1024。
- `simulator.py`：`RLock` 保护的 `snapshot()`（关节/夹爪/TCP/物体/刚体/碰撞/抓取）、真实接触力（`mj_contactForce`）、碰撞摘要（排除手指-物体正常接触）、`display_model()` 给前端渲染用的几何清单。
- `engine.py`：100 Hz 仿真线程（`mujoco-sim`），每控制周期 5 个物理步，每 3 个周期广播一次状态；落后 5 个周期自动重置节拍；暂停/单步/重置可用。
- 场景：`basic` / `pick_place` / `stacking` / `vision` / `random_<种子>`（固定种子可复现），物体 7 色 4 形状。

**实测**：`GET /api/state` 返回 6 关节、TCP、物体、碰撞字段；`/api/health` 报 `control_hz=100.0`、`physics_dt=0.002`。

**状态：已完成。**

---

## 4. 阶段 2 · 运动学与规划

**目标**：FK 与 MuJoCo 一致；IK 在不可达/奇异时明确失败；轨迹满足速度/加速度限制，笛卡尔路径不出现分支跳变。

**实际完成**

- FK 直接读 MuJoCo site 位姿；附带可操作度与雅可比条件数。
- IK：阻尼最小二乘 + 回溯线搜索（6 次对半）+ 自适应阻尼 + 6 个预置种子 + 当前位形；失败返回 `ik_failed` 并带 `reachable` / `singular` / 末端误差 / 迭代次数；`ik_closest()` 供笛卡尔逐点求解保持分支连续。
- 轨迹：关节五次多项式（时长由速度/加速度限制反推，峰值速度 1.875·|Δq|/T）；笛卡尔直线（位置线性插值 + slerp + 6 mm 逐点 IK），任一点失败 → `cartesian_ik_failed`，相邻关节跳变 >0.45 rad → `joint_discontinuity`。
- 控制器：按控制周期采样轨迹写执行器目标，支持关节/笛卡尔/速度/夹爪/停止/回位；速度模式自动夹紧限位。

**实测**：`POST /api/kinematics/ik` 目标 (0.35, −0.10, 0.16) m → 收敛，位置误差 **0.446 mm**，3 次迭代；目标 (1.6, 0, 0.5) m → HTTP 400 结构化错误（超出工作空间）。

**状态：已完成。**

---

## 5. 阶段 3 · 视觉

**目标**：图像来自真实渲染；检测只用图像与深度（不读真值）；输出颜色、形状与三维位置；失败要能解释。

**实际完成**

- `renderer.py`：MuJoCo 离屏渲染 RGB + 深度（`enable_depth_rendering`），内参由 fovy 推导。
- `detector.py`：颜色阈值由标称色 × 亮度增益生成（非手写区间）；最近原型 + HSV 掩膜；开运算 + 形态学重建去噪（保住 12×12 像素的立方体顶面）；轮廓筛选（面积、有效深度点数、相对背景凸出 ≥8 mm）；形状判定用矩形度与深度四分位距。
- 测试 `tests\test_vision.py` 专门验证「不读真值」：篡改场景与 `qpos` 中的真值后，检测结果不变。

**实测**（`pytest tests/test_vision.py -s` 摘要，top_cam 320×240、6 个物体）：检测 6/6，定位水平误差中位 **4.47 mm**、最大 **5.17 mm**，形状正确率 **6/6**；腕部相机检测 5/5、定位中位 **6.45 mm**。

**能力边界（已写进文档）**：不检测灰色（与桌面/机械臂同色，按背景排除）；`pos_world` 是可见表面点而非几何中心。

**状态：已完成**（边界属于设计取舍，不是未完成项）。

---

## 6. 阶段 4 · 抓取与示教

**目标**：用视觉结果完成真实抓取；抓取成败可验证；示教数据逐帧可复现。

**实际完成**

- `lab.py vision_pick()`：识别 → 三维定位 → 最小旋转的 tool-down 姿态 → IK → 上方接近 → 下降到抓取高度 → 闭合 → 抬升 0.10 m → 以**真实接触**（`fl_geo/fr_geo` ↔ `obj_*`）与**真实位移**（>20 mm）校验；不做父子绑定。
- 视觉伺服 `vision_servo()`：图像反馈迭代，步长上限 25 mm，只修正 xy。
- `recorder.py`：100 Hz 逐帧录制，格式 `header/frame…/footer`，字段 `t/q/qd/tcp/gripper/action_q/action_gripper/objects/bodies`；暂停不记帧；无帧拒绝保存。
- `replay\store.py`：同格式回放，分页读取。

**实测**：视觉引导抓取流程在运行实例上走通（勋章 `first_grasp`、`first_vision_grasp` 于 23:47:40 由真实事件授予）；示教文件的读写、解析与格式由 `tests\test_learning.py` 的示教数据夹具（`demo_paths`）覆盖，界面录制流程为手动验证。

**状态：已完成。**

---

## 7. 阶段 5 · 模仿学习

**目标**：用真实示教训练一个策略，loss 曲线真实，模型可加载并真实驱动机器人；不做假曲线、不返回随机模型。

**实际完成**

- 数据：13 维观测（q6 + tcp.pos3 + tcp.euler3 + gripper1）/ 7 维动作（action_q6 + action_gripper1）；按 **episode 分组**切分训练/验证；`Normalizer` 只用训练集统计量。
- 模型：MLP 13→256→256→7（ReLU，回归输出）；`.pt` 检查点含结构、权重、归一化参数、元数据；读取优先 `weights_only=True`；结构或权重不符立即报错。
- 训练：后台线程、CPU、`torch.set_num_threads(2)`、默认 30 epochs / batch 64 / lr 1e-3 / val_ratio 0.2；NaN/Inf 立即失败；`stop()` 协作式停止。
- 推理：`PolicyRunner` 逐帧观测→动作；`lab.model_infer()` 暂停主循环、手动步进物理、逐帧记录（含 `bodies`）并落回放。

**实测**：`tests\test_learning.py::test_trainer_real_training_and_inference` 真实训练 + 推理通过；合成数据 3 epoch 的 train loss 从 **0.298716** 降到 **0.017157**。

**状态：已完成。**

---

## 8. 阶段 6 · 服务与交互

**目标**：一套本机协议覆盖所有功能；客户端可用；节点编程与 IDE 真实执行；Benchmark / 课程 / 勋章有真实判定。

**实际完成**

- 服务：`api\server.py` **70 条 REST 路由 + 1 个 WebSocket**（`hello/state/log/medal/flow/ide_output/response/pong`）；`LabError` 统一转 HTTP 400 + `{ok:false,error:{message,code,detail}}`。
- 客户端（Godot 4.7.2）：左侧 3D（几何来自后端 `display.bodies`）+ 右侧 **11 个标签页**（机器人控制 / 运动学 / 轨迹规划 / RGB-D 视觉 / Python IDE / 图形化编程 / 示教系统 / AI 训练 / 训练回放 / 实验数据 / 勋章墙）+ 状态栏（连接、仿真时间、运动进度、碰撞、FPS、后端内存/线程）；四种视角与快捷键；断线 2 s 自动重连。
- 节点编程：**12 种节点**（开始/结束/关节运动/末端运动/夹爪/等待/物体识别/获取物体位置/视觉引导抓取/条件/循环/放置到目标），可保存/加载/执行（真实调用后端）/生成 Python，执行状态经 WS 实时上色。
- Python IDE：独立子进程、超时强制结束、stdout/stderr 实时回显；示例脚本来自 `/api/ide/example`。
- Benchmark：6 个任务，先静置 60 步再计时，结果写 SQLite。
- 课程：4 阶段 16 课，判定读 `lab.stats` 真实计数器（`/api/courses`）。
- 勋章：18 枚 / 5 类，只由真实事件授予（`/api/medals` + WS `medal`）。

**实测**：`/api/flows/node_defs` 返回 12 种；`/api/courses` 返回 16 课；`/api/medals` 返回 18 枚（当时已获 11 枚，全部由真实操作触发）；`/api/perf` 报内存 368.5 MB、49 线程。

**未完成的部分**

- **课程没有客户端页面**：只有 REST 接口与判定逻辑，客户端 11 页里没有「课程」页（见 §10 偏差 5）。
- **客户端没有自动化测试**：`tests\` 只覆盖后端（api / vision / learning / flows / planning / sim_core / storage）；Godot 侧靠手动运行验证，未做 UI 自动化。

**状态：部分。**

---

## 9. 阶段 7 · 交付

**目标**：一键启动、可分发、有文档、有可复现的测试。

**实际完成**

- 一键启动：`Scripts\start_project.bat`（起后端 → 健康检查 → 起客户端），本机可用。
- 测试：75 个后端用例通过（16.29 s，2026-11-20 00:06 实测）。
- 文档：`README.md`、`Docs\Architecture.md`、`Docs\Installation.md`、`Docs\UserGuide.md`、`Docs\DevelopmentPlan.md`（本文件）+ 既有 `Docs\API.md`。
- 数据：SQLite 11 张表 + 4 类文件（示教 / 模型 / 回放 / IDE 脚本），WAL 模式，备份与恢复步骤已写入安装文档。

**未完成的部分**

- **未生成独立 exe**：本机网络无法下载约 1.2 GB 的 Godot 导出模板；仓库也没有 `export_presets.cfg`。导出步骤写进 `Installation.md` 第 10 节并标注「未在本机验证」。
- **Unity 客户端未交付**：无 Unity 安装、无许可证。
- **未在 Windows 之外验证**。
- **未宣称任何 FPS 数字**：客户端状态栏有实时 FPS，但只做过功能性运行，没有做帧率基准测试。

**状态：部分。**

---

## 10. 与原计划的偏差

| # | 计划 | 实际 | 原因 | 影响与处理 |
| --- | --- | --- | --- | --- |
| 1 | 渲染/交互客户端用 **Unity** | 首版改为 **Godot 4.7.2（GDScript，Forward+（Vulkan））**，位置 `GodotClient\`。**Unity 客户端未交付** | 本机未安装 Unity，也没有 Unity 许可证 | 协议（HTTP + WebSocket 1.0）与引擎解耦，客户端只消费 JSON 与图像；Unity 列为后续路线（`Architecture.md` §9）。文档在 README 第 1 节和限制清单里显著说明 |
| 2 | 交付**独立 exe** | 只有 `start_project.bat` + Godot 运行时启动，没有 exe | 本机网络无法下载约 **1.2 GB** 的导出模板；另外仓库缺 `export_presets.cfg`，导出前需先建 `Windows Desktop` 预设 | 导出步骤写入 `Installation.md` 第 10 节并标注**未在本机验证**；分发时仍需先起后端 |
| 3 | 节点类型按 **11 种** 规划 | 实际 **12 种**：在 11 种之外多出 `place_at`「放置到目标」（参数 `position` / `release_height`） | 抓取后需要一个可复用的放置节点 | `/api/flows/node_defs` 返回 12 个键：start、end、joint_move、cartesian_move、gripper、wait、detect、get_object_pos、vision_pick、condition、loop、place_at；文档统一按 12 种描述 |
| 4 | 课程（16 课）有图形界面 | 只交付 REST 接口（`/api/courses`、`/api/courses/{id}/check`）与真实判定逻辑，客户端没有课程页 | 阶段 6 的界面工作量集中在 11 个主功能页 | 在 README 的「尚未实现」、Architecture 限制、UserGuide §6.1 中如实说明查看方式（PowerShell/REST） |
| 5 | 低配置模式自动降配 | 早期 `low_end_mode` 默认开启并对外上报，但不联动其它参数；后续已修复：启动时与 `POST /api/settings` 切换时都会同步状态频率（15↔30 Hz）和视觉默认分辨率（240×180↔320×240），训练仍固定 2 线程 | 各模块先按固定参数实现，标志位保留给后续联动 | 该历史差异已修复，当前文档按联动后的实际行为描述 |
| 6 | 训练线程数可配（`config.training_threads`） | `BCTrainer` 硬编码 `torch.set_num_threads(2)`；`settings.training_threads`、`script_max_memory_mb` 只声明未使用 | 先保证低配机器能训 | 在 Architecture「后续改进」中列为待打通项 |
| 7 | 状态推送 30 Hz | 配置 `state_hz=30`，实现是「每 3 个控制周期发一次」→ 约 **33 Hz** | `round(100/30)=3` 的整除实现最简单 | 文档写「目标 30 Hz，实现约 33 Hz」，不假装精确 |
| 8 | 视觉用学习方法 | 用 HSV + 轮廓 + 深度的传统方法 | 可解释、CPU 毫秒级、能证明不读真值 | 能力边界（灰色不识别、表面点坐标）写进限制 |
| 9 | Benchmark 给出“标准成绩” | 只提供**真实运行记录**，数值随运行时状态变化；同一任务既有成功也有失败（见下） | 数值本来就依赖硬件与场景状态 | README 第 10.4 节如实列记录并声明不作成功率/性能承诺 |
| 10 | 6 个 Benchmark 全部可跑通 | 早期 `vision_grasp` 因任务定义错配必然失败，`stack3` 缺少记录；后续已修复目标与预设错配，`stack3` 也已有验证记录。历史失败记录仍保留用于对照 | 任务定义与场景预设曾未对齐（实现缺陷）；另外两项受抓取/放置策略与复杂度影响 | 历史记录保留，当前能力状态以 README / Verification 为准 |

### 10.1 真实基准数据（同为 `benchmarks` 表记录，2026-11-19 23:51–23:59）

| 时间 | 任务 | 结果 | 耗时 | 误差 |
| --- | --- | --- | --- | --- |
| 23:51:13 | `pick_place`（阈值 30 mm） | 未达标 | 20.379 s | 262.9 mm |
| 23:52:59 | `single_grasp` | 成功 | 10.227 s | —— |
| 23:53:23 | `pick_place` | 未达标 | 23.513 s | 38.2 mm |
| 23:53:46 | `precision_place`（阈值 10 mm） | 成功 | 23.482 s | 3.2 mm |
| 23:54:30 | `pick_place` | 成功 | 25.047 s | 27.8 mm |
| 23:54:55 | `precision_place` | 未达标 | 24.762 s | 68.4 mm |
| 23:57:25 | `pick_place` | 成功 | 33.151 s | 8.9 mm |
| 23:57:58 | `precision_place` | 成功 | 32.836 s | 8.3 mm |
| 23:58:05 | `vision_grasp` | 未达标 | 0.386 s | —— |
| 23:59:06 | `multi_grasp` | 未达标 | 60.688 s | —— |

这些数字说明三件事：判定读真实物体位姿（**不会为了让任务通过而放宽阈值**）；同一任务的成败与误差随运行时状态变化（`pick_place` 既有 8.9 mm 成功也有 38.2 mm 失败），所以文档不作成功率承诺；`vision_grasp` 的 0.386 s 失败是一个**任务定义缺陷**（目标写死 `green`+`sphere`，而 `vision` 预设里绿色是立方体、球体是蓝/黄色），不是视觉模块故障——记录保持原样，缺陷记在生产计划偏差与已知限制里。

> 这批记录采集于 `benchmark.py` 最后一轮调优（23:59）之前，之后的数值会不同；记录本身不修改，作为当时的真实证据保留。

---

## 11. 后续路线

按优先级与依赖关系排列：

### 11.1 强化学习（未实现，接口位置已存在）

- 现状：只有行为克隆。没有 RL 训练器、环境封装、奖励函数、并行环境、经验回放。
- 可复用：`SimulationEngine.step_manual()`（同步步进）、`RobotController.apply_direct()`（绕过规划直接写目标）、`PolicyRunner` 的 `build_obs/act` 形态、`/api/models/{id}/infer` 的真实回合执行与逐帧记录。
- 需要新增：`gym` 风格环境（reset/step/观测/终止条件）、奖励（距离/抓取/放置/时间惩罚）、训练器（PPO/SAC）、并行 worker（多进程各自起 MuJoCo）、评估与回放对接。

### 11.2 Unity 客户端

- 协议已与引擎解耦，Unity 侧只需实现：`hello` 解析、`state` 驱动 Transform、`cmd` 发送、REST 调用、base64 图像解码。
- 必须处理坐标约定：后端 Z-up（米）→ Unity Y-up（米），界面显示毫米/度；可参考 `lab_view.gd` 的 `MJ_BASIS` 做法。
- 需要 Unity 许可证与安装（本机目前都没有，是硬前提）。

### 11.3 导出构建

1. 在网络可用时下载 4.7.2.stable 导出模板并安装到 `%APPDATA%\Godot\export_templates\4.7.2.stable\`；
2. 在编辑器创建 `Windows Desktop` 预设并提交 `GodotClient\export_presets.cfg`；
3. `godot --headless --path GodotClient --export-release "Windows Desktop" build\EAI-Lab.exe`；
4. 补一个引导器：先起后端（或把后端打包成单文件/服务），健康检查通过后再起客户端；客户端端口改为可配置（配置文件或命令行参数）。

### 11.4 更多视觉算法

- **深度分割**替代颜色分割，从而识别灰色/低饱和物体；
- **位姿估计**（PCA 主轴、点云配准、模板匹配）以得到几何中心与姿态，消除「表面点 vs 中心」偏差；
- **多视角融合**（top_cam + wrist_cam 同时观测，或移动腕部相机多帧融合）；
- **6D 抓取位姿评估**（候选位姿 + 干涉/可达性打分）；
- 需要时再考虑小型学习型检测器（CPU 推理），但必须保留「不读真值」的可验证性。

### 11.5 工程与体验

- 修 `vision_grasp` 的任务定义（改成 `green` + `cube`，或给 `vision` 预设加绿色球体），并补一条覆盖 6 个 Benchmark 定义的单元测试（目标颜色/形状必须在对应预设里存在）；
- ~~`low_end_mode` 真正联动分辨率/频率/线程，而不是标志位~~（分辨率/频率已联动，线程联动仍待实现）；
- `state_hz` 与实现对齐（改为可整除频率或按时间戳节流）；
- `training_threads`、`script_max_memory_mb` 落地（后者要配合进程内存限制）；
- 课程页面（16 课的进度与判定展示）；
- 补齐 `icon.svg`，把 `export_presets.cfg` 入库；
- 多机器人 / 多相机同步采集（当前单实例、单帧）；
- 脚本隔离（受限用户、容器或 Windows Job Object 限权）——当前的「非沙箱」是明确写进文档的限制。

---

## 12. 完成度小结

- **核心链路（仿真 → 运动学/规划 → 视觉 → 抓取 → 示教 → 训练 → 推理 → 回放）已全线打通**，并有后端自动化测试（75 通过）与实测数值支撑。
- **对外承诺的口径**：只说代码里能找到、且实测过的能力；Unity、exe、RL、多机多相机、安全沙箱、Windows 之外的平台，一律标为未实现/未验证。
- **最需要补齐的四件事**：修 `vision_grasp` 的任务定义（1 行改动 + 一条校验测试）、导出构建（含预设提交）、课程界面、Benchmark 的通过率优化（改策略而非改判定）。
