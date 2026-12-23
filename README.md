# 具身智能实验室 EAI-Lab

**Embodied AI Laboratory** 是一个面向机器人教学与入门实验的桌面仿真项目。它把 MuJoCo 物理仿真、机器人控制、RGB-D 视觉和机器学习流程整合在本机应用中，适合用来探索机器人软件的基本工作流。

项目由 **Godot 4 客户端**和 **Python 后端**组成。后端通过 MuJoCo 推进仿真并提供 HTTP/WebSocket 接口；客户端负责 3D 场景和交互。运行项目不需要真实机器人或云服务。

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Godot 4.7](https://img.shields.io/badge/Godot-4.7-478CBF.svg)](https://godotengine.org/)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows-lightgrey.svg)](Docs/Installation.md)

> **项目状态：** 当前主要面向 Windows 10/11。它是一个教学与仿真项目，不是硬件控制器；真实机器人部署、sim-to-real 迁移及非 Windows 平台尚未验证。行为克隆和强化学习的效果取决于数据与训练配置，不保证策略可以完成任意任务。

## 项目预览

以下为 Godot 客户端连接本地 MuJoCo 后端运行时采集的截图；RGB-D 画面包含本次运行生成的图像与识别结果。

| 3D 实验室与控制 | RGB-D 视觉与识别 |
| --- | --- |
| ![3D 实验室视图](Docs/screenshots/main-3d.png) | ![RGB-D 视觉界面](Docs/screenshots/vision.png) |
| 示教录制 | Python IDE 实际运行 |
| ![示教录制界面](Docs/screenshots/demo.png) | ![Python IDE 运行输出](Docs/screenshots/ide.png) |

## 功能

- **仿真与控制：** MuJoCo 六轴机械臂和夹爪，可暂停、单步、复位并控制关节或末端运动。
- **运动学与规划：** 正向/逆向运动学、关节轨迹和笛卡尔直线轨迹。
- **视觉：** 从 MuJoCo 相机获取 RGB-D 图像，以颜色、轮廓和深度信息进行目标检测与定位，并支持视觉引导操作。
- **示教与学习：** 记录演示数据，运行行为克隆训练与策略推理；另提供 PPO 强化学习实验。
- **实验工具：** 节点流程、Python 脚本 IDE、训练回放、实验数据、Benchmark、课程与勋章。

仿真与学习能力仍有已知限制：例如当前视觉方法不是通用目标识别；行为克隆闭环任务能力有限；PPO 的不同任务可能有不同训练结果。详情请见[验证报告](Docs/Verification.md)和[机器学习端到端报告](Docs/E2E_ML_Report.md)。

## 快速开始

### 环境要求

- Windows 10/11 64 位
- Python 3.12.x
- Godot 4.7.2 标准版（非 .NET 版）
- 建议至少 8 GB 可用内存

### 安装与启动

1. 克隆仓库，并在项目根目录运行依赖安装脚本：

   ```bat
   git clone https://github.com/8cheh/EAI-Lab.git
   cd EAI-Lab
   Scripts\setup.bat
   ```

   脚本会在 `PythonBackend\.venv` 创建虚拟环境并安装 Python 依赖。Godot 不包含在仓库中；按脚本提示下载 Godot 4.7.2 标准版，并解压到：

   ```text
   tools\godot\Godot_v4.7.2-stable_win64.exe
   ```

2. 启动后端和客户端：

   ```bat
   Scripts\start_project.bat
   ```

脚本会先启动后端并等待健康检查通过，再打开 Godot 客户端。也可以从 [GitHub Releases](https://github.com/8cheh/EAI-Lab/releases/latest) 获取已发布的安装包。

### 单独启动后端

若只需调用后端 API，安装依赖后可在项目根目录运行：

```bat
PythonBackend\.venv\Scripts\python.exe PythonBackend\main.py
```

默认地址为 `http://127.0.0.1:8765`。可通过 `http://127.0.0.1:8765/api/health` 检查服务状态。默认仅监听本机回环地址；服务没有身份验证，不要在不可信网络中启用远程监听。

## 开发与测试

在 Windows 上运行自动化测试：

```bat
Scripts\run_tests.bat
```

测试覆盖后端 API、仿真、运动学、规划、视觉、学习、流程和数据存储。`PythonBackend/tests/it_*.py` 与 `smoke_sim.py` 是手动集成脚本，不属于默认 pytest 收集范围。

## 文档

- [安装、配置与故障排查](Docs/Installation.md)
- [用户指南](Docs/UserGuide.md)
- [REST 与 WebSocket API](Docs/API.md)
- [系统架构](Docs/Architecture.md)
- [验证记录与已知问题](Docs/Verification.md)
- [示教、训练、推理与回放报告](Docs/E2E_ML_Report.md)
- [补充验证](Docs/Extra_Verification.md)
- [开发计划](Docs/DevelopmentPlan.md)

## 仓库结构

```text
EAI-Lab/
├── PythonBackend/     FastAPI 服务、MuJoCo 仿真、学习模块与测试
├── GodotClient/       Godot 桌面客户端
├── Docs/              用户、开发与验证文档
├── Scripts/           安装、启动、测试与构建脚本
├── Installer/         Windows 安装器源码
├── SimulationModels/  仿真模型相关文件
└── Data/              运行时数据目录
```

## 安全说明

后端默认只绑定 `127.0.0.1`，且没有认证机制。启动参数 `--allow-remote` 会允许监听非回环地址，仅应在受控网络中谨慎使用。IDE 中运行的 Python 脚本以当前用户权限执行，并非沙箱；只运行可信脚本。

## 许可证与致谢

本项目以 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) 发布；该许可证不是 OSI 认可的开源许可证。项目使用 [MuJoCo](https://mujoco.readthedocs.io/)、[Godot Engine](https://godotengine.org/)、[PyTorch](https://pytorch.org/) 及 `PythonBackend/requirements.txt` 中列出的开源依赖。部分客户端资源为 CC0，详见 [`GodotClient/assets/README.md`](GodotClient/assets/README.md)。

如果你需要商用或者其他涉及盈利的事情，请联系huangbache@outlook.com。合作也可以发送到这个邮箱。

## 欢迎点赞喵

<a href="https://www.star-history.com/?type=date&repos=8cheh%2FEAI-Lab">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=8cheh/EAI-Lab&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=8cheh/EAI-Lab&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=8cheh/EAI-Lab&type=date&legend=top-left" />
 </picture>
</a>
