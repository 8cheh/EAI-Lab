# 具身智能实验室 EAI-Lab

**Embodied AI Laboratory** —— 面向机器人教学与入门科研的 Windows 桌面应用。在一台普通笔记本上完成「机械臂控制 → 运动学与轨迹规划 → RGB-D 视觉 → 视觉引导抓取 → 示教采集 → 行为克隆训练 → 策略推理 → 回放分析」的完整闭环。所有状态、图像与数值都来自本机真实的 MuJoCo 物理仿真与真实 PyTorch 训练：不做动画演示，不伪造数据。

简体中文界面，后端默认仅监听本机回环地址 `127.0.0.1:8765`，不依赖任何云服务。硬件要求低，显卡加载不是必须的。

![License](https://img.shields.io/badge/License-MIT-green) ![Python](https://img.shields.io/badge/Python-3.12-blue) ![Godot](https://img.shields.io/badge/Godot-4.7-478CBF) ![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.1-orange) ![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)

---

## 界面一览

| | |
| --- | --- |
| <img src="Docs/screenshots/main-3d.png" width="480"/> | <img src="Docs/screenshots/vision.png" width="480"/> |
| *3D 实验室视图与关节控制（MuJoCo 100 Hz 位姿伺服）* | *RGB-D 视觉：离屏渲染采集、HSV+轮廓检测、世界坐标反投影* |
| <img src="Docs/screenshots/train.png" width="480"/> | <img src="Docs/screenshots/rl.png" width="480"/> |
| *行为克隆训练：勾选示教数据、设置超参、真实 loss 曲线* | *强化学习 PPO：真实 MuJoCo 环境上训练 reach/push 任务* |
| <img src="Docs/screenshots/ide.png" width="480"/> | <img src="Docs/screenshots/replay.png" width="480"/> |
| *Python IDE：脚本独立子进程运行，超时强制结束* | *训练回放：按时间轴播放/单步，含关节、夹爪、物体位姿* |

---

## 核心特性

| 模块 | 能力 |
| --- | --- |
| 物理仿真 | 自建六轴臂 + 平行夹爪 + 实验台 MJCF，100 Hz 控制 / 2 ms 物理步；暂停 / 单步 / 重置 / 多场景预设 |
| 运动学 | FK（含可操作度与条件数）；阻尼最小二乘 IK + 回溯线搜索 + 多种子最近解，失败返回结构化原因 |
| 轨迹规划 | 关节五次多项式；笛卡尔直线（逐点 IK，姿态 slerp，关节跳变拒绝） |
| RGB-D 视觉 | MuJoCo 离屏渲染真实 RGB + 深度（top/side/wrist 三相机）；HSV+轮廓检测、形状分类、像素+深度反投影定位；视觉引导抓取与视觉伺服 |
| 示教采集 | 100 Hz 逐帧录制 `jsonl.gz`（含 bodies 位姿） |
| 学习 | 行为克隆 MLP（真实 PyTorch CPU 训练、loss 曲线、模型落库）；**自实现 PPO 强化学习**（reach/push 真实任务，GAE+clip）；策略推理逐帧驱动真实物理 |
| 回放分析 | 逐帧落盘、分页读取、按时间轴播放/单步 |
| 编程 | 图形化节点编程（12 种节点，真实执行，可转 Python）；Python IDE 子进程运行 |
| 科研管理 | 6 个标准 Benchmark、4 阶段 16 课课程（按真实统计判定）、18 枚勋章（仅真实事件授予） |
| 数据 | SQLite（WAL）11 张表；实验/示教/模型/训练/基准/回放全记录 |
| 客户端 | Godot 4.7 Forward+（Vulkan）3D 实验室布景，11 个标签页，四种视角，深色工程主题，新手引导 |

---

## 技术架构

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  Godot 4.7.2 客户端（GDScript · Forward+（Vulkan） · 1600x900 可缩放）      │
│  GodotClient/                                                            │
│   · 左侧 3D 实验室视图（只把后端给的世界位姿套到节点上，零物理计算）      │
│   · 右侧 11 个标签页（控制/运动学/规划/视觉/IDE/节点/示教/训练/回放/数据/勋章）│
│   · 底部状态栏（连接、仿真时间、运动进度、碰撞、FPS、后端内存与线程）      │
└───────────────┬──────────────────────────────────┬───────────────────────┘
                │ HTTP  GET/POST /api/*            │ WebSocket /ws
                │ (配置、查询、单次命令)           │ (state 30Hz / log / medal / flow / ide_output)
┌───────────────▼──────────────────────────────────▼───────────────────────┐
│  FastAPI + uvicorn                    PythonBackend/app/api/server.py    │
│   · REST 路由 + WebSocket 广播中心（同进程唯一状态）                      │
│   · ScriptRunner：用户脚本独立子进程（超时强制结束、stdout/stderr 回显）  │
└───────────────┬──────────────────────────────────────────────────────────┘
                │ 只调用门面方法，不直接碰 MuJoCo 之外的东西
┌───────────────▼──────────────────────────────────────────────────────────┐
│  Laboratory 门面  PythonBackend/app/lab.py                               │
│   仿真 / 运动学 / 规划 / 视觉 / 示教 / 训练 / 推理 / 回放 / 节点 / 科研数据 │
└──┬────────────┬─────────────┬──────────────┬──────────────┬───────────────┘
   │            │             │              │              │
┌──▼─────────┐┌─▼───────────┐┌▼────────────┐┌▼────────────┐┌▼──────────────┐
│ MuJoCo 4.0.1││ Kinematics  ││ Vision      ││ Learning    ││ Data (SQLite)  │
│ 唯一物理权威││ DLS-IK/FK   ││ RGB-D 检测  ││ BC 训练/推理││ 11 张表 + 文件 │
│ 100Hz 控制  ││ 多种子+线搜 ││ HSV+轮廓+深度││ MLP 13→7    ││ WAL 模式       │
│ 2ms 物理步  ││             ││ 真实离屏渲染││ 真实 PyTorch││                │
└─────────────┘└─────────────┘└─────────────┘└─────────────┘└────────────────┘
```

三条主数据流：

1. **状态流**：仿真线程 100 Hz 推进物理（每控制周期 5 个 2 ms 物理步）→ 每 3 个控制周期生成一次快照（目标 30 Hz）→ WebSocket `state` → 客户端把 `bodies[].pos/quat` 直接套到 3D 节点。
2. **命令流**：界面操作 → REST 或 WebSocket `cmd` → `Laboratory` 方法 → `RobotController`（轨迹采样写执行器目标）→ MuJoCo `data.ctrl`。物理状态只有一份。
3. **图像流**：MuJoCo 离屏渲染器输出真实 RGB + 深度 → `VisionDetector` 做颜色分割、轮廓与深度分析 → 反投影出基座系世界坐标 → 交给 IK 与抓取流程。

接口字段与错误码见 [Docs/API.md](Docs/API.md)；分层职责、线程模型、数据库表结构见 [Docs/Architecture.md](Docs/Architecture.md)。

---

## 目录结构

```text
EAI-Lab/
├─ README.md                     本文件
├─ Docs/
│  ├─ API.md                     接口文档（协议权威）
│  ├─ Architecture.md            架构与模块说明
│  ├─ Installation.md            安装、启动、环境变量、导出 exe
│  ├─ UserGuide.md               界面、快捷键、11 个标签页、实验流程
│  ├─ Verification.md            逐项验收清单与真实测试数据
│  ├─ E2E_ML_Report.md           示教→训练→推理→回放全链路验收报告
│  ├─ Extra_Verification.md      补充功能验收报告
│  ├─ DevelopmentPlan.md         阶段计划、完成情况与偏差
│  └─ screenshots/               README 用截图
├─ PythonBackend/
│  ├─ main.py                    后端入口（--host/--port/--scene/--no-realtime/--log-level）
│  ├─ requirements.txt           固定版本依赖
│  ├─ robotics_api.py            IDE 脚本使用的客户端库入口
│  ├─ app/
│  │  ├─ config.py               路径与全局设置
│  │  ├─ lab.py                  Laboratory 门面（业务方法唯一实现处）
│  │  ├─ api/server.py           FastAPI 路由 + WebSocket
│  │  ├─ api/script_runner.py    IDE 子进程执行器
│  │  ├─ simulation/             MJCF 生成、MuJoCo 封装、100 Hz 仿真线程、RGB-D 离屏渲染
│  │  ├─ kinematics/             FK / DLS-IK / ik_closest
│  │  ├─ planning/               五次多项式关节轨迹 + 笛卡尔直线轨迹
│  │  ├─ robot/                  轨迹按周期下发、夹爪、停止、速度模式
│  │  ├─ vision/                 颜色/形状/三维定位（只看图像与深度，不读真值）
│  │  ├─ demonstration/          示教录制（100 Hz → jsonl.gz）
│  │  ├─ learning/               BC 数据集/模型/训练/推理 + PPO 强化学习
│  │  ├─ replay/                 回放逐帧落盘与分页读取
│  │  ├─ flows/                  节点流程校验/执行/转 Python（12 种节点）
│  │  ├─ tasks/                  6 个标准 Benchmark、4 阶段 16 课课程
│  │  ├─ data/                   SQLite 11 张表 + 18 枚勋章
│  │  └─ userapi/                用户脚本 API（urllib 调本机 REST）
│  └─ tests/                     pytest 测试（121 个用例，12 个 test_*.py；it_*.py 为手动集成脚本）
├─ GodotClient/
│  ├─ project.godot              Godot 4.7 项目（Forward+、1600x900）
│  ├─ main.tscn / main.gd        主界面：3D 子视口 + 11 标签页 + 状态栏
│  ├─ lab_view.gd                3D 显示、环境、四种视角、腕部相机、目标区
│  ├─ assets/                    CC0 资源：HDRI + 工业道具 glTF
│  ├─ autoload/                  WebSocket/HTTP 客户端（断线 2 s 重连）、共享状态
│  ├─ tabs/                      11 个标签页脚本
│  └─ ui/                        ui_kit / api_util / chart / node_canvas / scene_editor
├─ Scripts/                      构建/启动脚本（setup、start_project、build_* 等）
├─ Installer/                    安装器源码（install.bat/ps1、Setup.cs、卸载脚本、安装说明）
├─ SimulationModels/             预留目录（MJCF 由 model_builder.py 在内存生成）
└─ Data/                         运行期数据（首次启动自动创建，不入库）
```

---

## 快速开始（源码运行）

### 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Windows 10 / 11 64 位（**仅在 Windows 上测试过**） |
| Python | 3.12.x（推荐 3.12.13） |
| 显卡 | 支持 OpenGL/Vulkan 的显卡即可，**不需要 NVIDIA 独显**（训练纯 CPU，不使用 CUDA） |
| 内存 | 8 GB 以上可用 |
| 磁盘 | 约 1.5 GB（venv 约 919 MB，其中 torch 513.5 MB；Godot 运行时约 173 MB） |

### 安装

一键安装：

```bat
Scripts\setup.bat
```

脚本依次：检测 `python`（要求 3.12.x）→ 在 `PythonBackend/.venv` 创建虚拟环境 → 安装固定版本依赖（直连 PyPI 失败时自动改用清华镜像）→ 检查 Godot 运行时。

手动等价命令：

```bat
python -m venv PythonBackend\.venv
PythonBackend\.venv\Scripts\python.exe -m pip install --upgrade pip
PythonBackend\.venv\Scripts\python.exe -m pip install -r PythonBackend\requirements.txt
```

主要依赖（全部为实测安装版本）：`mujoco==4.0.1`、`numpy==2.5.5`、`torch==2.15.0+cpu`、`fastapi==0.165.0`、`uvicorn==0.54.0`、`opencv-python==5.1.0.95`、`pydantic==2.14.4`、`websockets==17.4`、`psutil==7.2.2`。

### 启动

1. 下载 [Godot 4.7.2 标准版（非 .NET）](https://godotengine.org/download/windows/)，解压到 `tools/godot/Godot_v4.7.2-stable_win64.exe`（放置方式与校验见 [Docs/Installation.md](Docs/Installation.md)）。
2. 一键启动：

```bat
Scripts\start_project.bat
```

脚本会：① 启动后端；② 轮询 `http://127.0.0.1:8765/api/health`（最多 60 秒）等待就绪；③ 启动 Godot 客户端。

也可以分开启动：

```bat
:: 只启动后端
Scripts\start_backend.bat

:: 启动客户端
tools\godot\Godot_v4.7.2-stable_win64.exe --path GodotClient --resolution 1600x900
```

后端冒烟检查（PowerShell）：

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/health
```

正常运行时应返回 `status = running`、`control_hz = 100`、`physics_dt = 0.002`、`features.vision/learning = true`。客户端状态栏显示 `● 已连接 1.0` 即连接成功，断线时每 2 秒自动重连。

---

## 安装包（GitHub Releases）

**安装包不进仓库**（约 443 MB，超过 GitHub 单文件 100 MB 限制），请在 [Releases](https://github.com/8cheh/EAI-Lab/releases/latest) 下载 `EAI-Lab-Setup-v1.1.zip`。

- 安装包**自带 Godot 4.7.2 运行时 + Python 3.12 环境 + MuJoCo/PyTorch 等全部依赖**，目标机器无需预装任何环境；解压后约 1.0 GB。
- 安装：解压 zip 到本地磁盘 → 双击其中的 `setup.exe`（无需管理员权限，默认装到 `%LOCALAPPDATA%\Programs\EAI-Lab`，可改路径）→ 安装完成后双击安装目录下的 `start-lab.bat` 启动（自动后台起后端、等待健康检查、打开 3D 客户端，关闭客户端时自动结束后端）→ 卸载运行安装目录下 `uninstall.bat`。
- 安装器提供原生向导界面与真实解压进度，但**未做代码签名**；首次运行如遇 SmartScreen，点「更多信息 → 仍要运行」。
- 仓库内 `Installer/` 是安装器源码（`Setup.cs` 向导程序 + `install.ps1` 脚本版），`Scripts/build_installer.ps1`、`Scripts/build_setup_exe.ps1`、`Scripts/build_source_zip.ps1` 是构建脚本，可自行重新打包。
- 移动安装目录后需重新运行一次 `setup.exe` 修正 Python 路径。

---

## 使用流程

一条能在界面上完整走通的路径（每一步都对应真实后端调用）：

1. **关节控制**：`机器人控制` 页拖动 J1–J6 滑块（支持实时拖动），点「应用全部关节」；状态栏出现运动进度，3D 视图中的机械臂随之运动（MuJoCo 执行的是位置伺服，不是播放动画）。
2. **运动学验证**：`运动学` 页点「计算当前位姿 FK」，再输入目标点（默认 350, -100, 160 mm）点「求解 IK」，成功后点「执行 IK 结果」。
3. **轨迹规划**：`轨迹规划` 页分别试关节五次多项式与笛卡尔直线；笛卡尔规划逐点求解 IK，失败会明确报错（不可达 / 奇异 / 关节跳变）。
4. **视觉识别**：`RGB-D 视觉` 页选 `top_cam` 与 320×240，点「抓取 RGB-D 图像」，看 RGB、深度伪彩色与检测列表（颜色、形状、像素、深度、世界坐标、置信度）。
5. **视觉引导抓取**：选颜色/形状，点「视觉引导抓取」，机器人依次执行：移动到目标上方 → 下降到抓取高度 → 闭合 → 抬升 → 以真实接触与位移校验是否抓起。
6. **Benchmark**：`实验数据` → `Benchmark` 页选任务运行；成功率、耗时、误差写入 SQLite。
7. **示教**：`示教系统` 页填任务名，点「开始录制」，操作机械臂完成任务，再「结束并保存」；数据落 `Data/demonstrations/*.jsonl.gz`（100 Hz 逐帧）。
8. **训练**：`AI 训练` 页勾选示教数据，设置 epochs/batch_size/lr/val_ratio，点「开始训练」，观察真实 train/val loss 曲线；训练结束自动落库，模型存 `Data/models/*.pt`。
9. **推理与回放**：在模型库点「加载模型」「策略推理」，机器人由策略网络逐帧驱动；推理过程自动存为回放，到 `训练回放` 页按时间轴播放或单步查看。

课程与勋章的判定都读真实统计（例如「成功抓取次数 ≥ 1」「训练次数 ≥ 1」），不提供手动勾选完成。界面细节、快捷键与 11 个标签页逐一说明见 [Docs/UserGuide.md](Docs/UserGuide.md)。

---

## 实测数据

以下数字均为开发机上的一次真实运行记录（AMD Ryzen 7 8845HS / Radeon 780M 核显 / 32 GB / 无独显 / Windows 11；2026-11-19 ~ 11-20）。Benchmark 与训练数值依赖硬件与运行时状态，**不作性能或成功率承诺**。

### pytest

```text
110 passed, 1 warning in 49.88s
```

110 个用例全部通过（含 API、仿真核心、运动学、规划、视觉、学习、节点流程、存储层；含 16 项鲁棒性回归、3 项灰色视觉抓取回归）。

### 视觉实测（`test_vision.py` 打印摘要）

```text
top_cam 320x240 检测数: 6（blue, green, orange, purple, red, yellow）
定位误差(水平): 中位 4.47 mm，最大 5.17 mm
形状正确率: 100%（6/6）
wrist_cam 检测数: 5，定位中位 6.45 mm
```

### Benchmark（调优后，同一批次连续运行 6/6 全部通过）

| 任务 | 结果 | 耗时 | 误差/说明 |
| --- | --- | --- | --- |
| `single_grasp` 单物体抓取 | ✅ | 11.31 s | 抬起红色立方体 |
| `pick_place` 抓取并放置 | ✅ | 24.62 s | 误差 3.60 mm（阈值 30 mm） |
| `precision_place` 精确放置 | ✅ | 24.18 s | 误差 3.60 mm（阈值 10 mm） |
| `vision_grasp` 视觉引导抓取 | ✅ | 28.57 s | 绿色立方体，仅用 RGB-D |
| `multi_grasp` 多物体抓取 | ✅ | 92.94 s | 3/3（被遮挡物体跳过并继续） |
| `stack3` 连续堆叠 | ✅ | 111.54 s | 三层高度 15.9 / 47.9 / 79.9 mm |

### 示教 → 训练 → 推理 → 回放全链路（独立脚本实测，9/9 步通过）

| 环节 | 实测 |
| --- | --- |
| 示教 | 2689 帧 / 26.88 s；视觉抓取接触力 6.49 N、抬升 0.097 m、落位误差 3.1 mm |
| 训练 | 8 epoch / 4.23 s，train loss 0.083040→0.000037，val 0.006577→0.000396 |
| 推理 | 60 步 @10 Hz，机械臂真实运动，但物体位移 0 → 判定失败（BC 闭环局限，见 Docs/E2E_ML_Report.md） |
| 回放 | 60 帧字段齐全；重启后端后示教/模型/回放/勋章全部保留 |

### 强化学习（PPO）实测

- 配置：600 updates / 1024 steps，回合 400 步、成功阈值 2 cm、CPU 2 线程，训练 **337.94 s**。
- 训练回合成功率：前 20 轮均值 **2% → 后 20 轮均值 90%**。
- **确定性策略评估（10 回合）：成功率 100%，平均回报 37.36**。
- 严格原始规格（200 步上限 / 1.5 cm 阈值）：10 回合 80%（seed 2024）、换 seed 777 再 10 回合 70%。
- 训练吞吐：约 1,818 真实 MuJoCo 环境步/秒。
- 早期 300 updates 配置 eval 为 0% 的对照记录也保留——RL 结果对回合长度/阈值/奖励设计敏感，不是"一次就收敛"。

### 性能

| 指标 | 实测 |
| --- | --- |
| 客户端 FPS | 1600×900 + Forward+（SSAO/Glow/SSR/软阴影）下稳定 **60**（首帧加载除外） |
| 状态推送 | 约 33 Hz |
| 客户端静态内存 | 约 258 MB |
| 后端内存 / 线程 | 368 MB / 约 49 |

逐项验收清单、截图证据与失败原因见 [Docs/Verification.md](Docs/Verification.md) 与 [Docs/Extra_Verification.md](Docs/Extra_Verification.md)。

---

## 已知限制（如实说明）

以下区分已实现功能、实测结果与尚未验证的能力；一次成功或失败的记录都不代表普遍保证。

### 客户端、平台与交付

- **没有 Unity 客户端**：原计划中的 Unity 客户端未交付，当前客户端是 Godot；后端使用 HTTP/WebSocket 协议，但协议解耦不等于 Unity 客户端已经实现。
- **没有独立导出的 Godot 客户端**：开发机未能下载 Godot 导出模板，因此没有生成独立客户端可执行文件。仓库包含 `GodotClient/export_presets.cfg` 和 `Scripts/build_export.bat`，但安装导出模板后的导出流程尚未在开发机验证。此处指独立客户端导出，不代表没有安装包；安装包见上文 Releases，导出步骤见 [Docs/Installation.md](Docs/Installation.md) 第 10 节。
- **仅验证过 Windows**：项目脚本、路径与运行时按 Windows 组织；Linux、macOS 等平台未测试。
- **课程没有图形界面**：课程与判定接口已实现，但 Godot 客户端没有课程页面；可通过 REST API 使用。

### 仿真、视觉与安全边界

- **仿真规模有限**：当前为单机器人、三相机；RGB-D 按请求逐帧采集，未实现多机器人或同步多相机采集。
- **视觉不是通用识别**：识别采用颜色、轮廓和深度规则。灰色物体通过深度凸起检测；目前记录的抓取验证是一个 40 mm 灰色立方体抬升 97.9 mm，不应据此推断对任意灰色物体都有效。
- **坐标是可见表面点，不是物体中心**：`pos_world` 由像素质心和深度反投影得到；实测水平偏差中位数为 `top_cam` 约 4.5 mm、`wrist_cam` 约 6.45 mm。抓取流程会根据模型尺寸补偿夹取高度，但该坐标不能直接当作几何中心。
- **IDE Python 脚本不在安全沙箱中运行**：脚本以当前用户权限在子进程中执行，可访问本机文件和网络；目前有超时终止和输出回显，但没有文件、网络或权限隔离。

### 学习能力与实测范围

- **行为克隆闭环尚未证明能完成任务**：当前 BC 策略使用 13 维关节、末端位姿和夹爪状态观测，不输入图像。本次单条示教的闭环测试中，机械臂有运动但物体位移为 0，任务失败；原因分析见 [Docs/E2E_ML_Report.md](Docs/E2E_ML_Report.md)。目前也没有自动示教数据增强（如时间缩放、镜像或加噪）。
- **PPO 结果依赖具体任务和配置**：reach 的一次确定性评估记录为 10 回合成功率 100%；push 在记录的 600 updates 训练后评估仍为 0%，未收敛。该结果不代表其他配置或任务的表现；真实硬件部署和 sim2real 尚未验证。
- **Benchmark 与性能数据不是保证值**：README 和验证文档中的数据来自特定硬件、场景和运行时状态；同一任务可能出现不同耗时、误差或成败，不构成通用性能或成功率承诺。详见 [Docs/Verification.md](Docs/Verification.md) 与 [Docs/Extra_Verification.md](Docs/Extra_Verification.md)。

---

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [Docs/API.md](Docs/API.md) | REST / WebSocket 接口、字段、错误码、文件格式（协议权威） |
| [Docs/Architecture.md](Docs/Architecture.md) | 分层与职责边界、逐文件模块说明、数据流、线程模型、数据库表、设计取舍 |
| [Docs/Installation.md](Docs/Installation.md) | 系统要求、Python 与 venv、Godot 放置、启动脚本、端口与环境变量、导出 exe（未验证） |
| [Docs/UserGuide.md](Docs/UserGuide.md) | 界面布局、3D 视角与快捷键、11 个标签页逐一说明、示例实验流程 |
| [Docs/Verification.md](Docs/Verification.md) | 逐项验收清单、真实测试与 Benchmark 数值、截图证据、未通过项原因 |
| [Docs/E2E_ML_Report.md](Docs/E2E_ML_Report.md) | 示教→训练→推理→回放全链路验收报告 |
| [Docs/Extra_Verification.md](Docs/Extra_Verification.md) | 补充功能验收报告（视觉伺服、场景编辑、示教暂停/继续等） |
| [Docs/DevelopmentPlan.md](Docs/DevelopmentPlan.md) | 阶段计划、完成情况与偏差、后续路线 |

项目自有说明：机械臂几何、质量、惯量与关节限制由 `PythonBackend/app/simulation/model_builder.py` 生成 MJCF，**不含任何第三方商业机器人模型**；行为克隆模块另有说明 `PythonBackend/app/learning/README.md`。

---

## 致谢

- [MuJoCo](https://mujoco.readthedocs.io/) —— 物理仿真
- [Godot Engine](https://godotengine.org/) —— 3D 客户端
- [PyTorch](https://pytorch.org/) —— 训练与推理
- [Poly Haven](https://polyhaven.com/) —— CC0 HDRI 与工业道具资产
- FastAPI、uvicorn、OpenCV、NumPy 及 requirements.txt 中所有开源依赖

## 贡献者

GitHub 仓库主页的 Contributors 卡片只展示部分名单；这里列出当前完整贡献者名单，完整记录见 [GitHub Contributors](https://github.com/8cheh/EAI-Lab/graphs/contributors)：

- [8cheh](https://github.com/8cheh)
- [Chaos3773-ai](https://github.com/Chaos3773-ai)
- [cursoragent](https://github.com/cursoragent)
- [Copilot](https://github.com/apps/copilot-swe-agent)

## 许可证

本项目以 [MIT License](LICENSE) 发布。仓库中的 CC0 资产（`GodotClient/assets/`）遵循其各自的 CC0 授权。

##说明

已经被现在可怕的AI借过了，震惊瘫坐！大家当个教学项目玩玩吧。
