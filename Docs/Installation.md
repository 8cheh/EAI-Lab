# 安装与部署 · 具身智能实验室

面向 Windows 10/11 64 位。全部离线可跑，只有安装阶段需要网络。本文中的命令都在项目根目录 `<项目根>` 下执行（路径可不同，脚本按自身位置定位根目录）。

---

## 0. 一键安装包（推荐，已实测）

`build\EAI-Lab-Setup-v1.0.zip`（339.4 MB，sha256 `D8F00194…`）自带 **Godot 4.7.2 + Python 3.12 + MuJoCo/PyTorch 等全部依赖**，目标机器无需预装任何环境：

1. 把 zip 解压到本地磁盘，进入 `EAI-Lab-Setup-v1.0\`；
2. 双击 `install.bat`，按回车使用默认目录（`%LOCALAPPDATA%\Programs\EAI-Lab`）或输入其他路径；
3. 安装程序解压 payload（实测 13.9 s）、把 venv 的 `pyvenv.cfg` 指向包内 `PythonRuntime`、创建桌面/开始菜单快捷方式；
4. 双击桌面「具身智能实验室」→ `start-lab.bat` 自动启动后端并打开客户端（首次约 25 s 内就绪）；关闭客户端自动结束后端；
5. 卸载：安装目录 `EAI-Lab\uninstall.bat`（会删除 Data 数据，需保留先备份）。

> 该安装包是「脚本安装器 + 压缩负载」，不是带签名的 MSI/独立 exe：本机下载 Godot 导出模板（1222 MB）实测约 15 KB/s，且无代码签名证书。首次运行如遇 SmartScreen，点「更多信息 → 仍要运行」。

下面的第 1–11 节是**从源码运行**的完整步骤（开发/demo 用）。

---

## 1. 系统要求

| 项目 | 最低要求 | 说明 |
| --- | --- | --- |
| 操作系统 | Windows 10 64 位 / Windows 11 | 只在 Windows 上验证过 |
| CPU | 4 核以上 x86-64 | 物理仿真与训练都是 CPU 负载 |
| 内存 | 8 GB 可用 | 本机实测后端常驻约 368 MB（`GET /api/perf`），另加 Godot 客户端与 Python 进程 |
| 显卡 | 支持 OpenGL 3.3 的集成显卡即可 | **不需要 NVIDIA 独显**；不启用 CUDA |
| 磁盘 | 约 1.5 GB | 本机实测：虚拟环境 919 MB（其中 torch 513.5 MB）、Godot 运行时 173 MB，其余为源码与数据 |
| 显示 | 1280×720 以上 | 默认窗口 1600×900，界面可缩放 |
| 字体 | 系统中文字体（微软雅黑等） | 客户端字体链首选 Microsoft YaHei |

本机参考配置（文档中所有实测数字都来自这台机器）：AMD Ryzen 7 8845HS / Radeon 780M 核显 / 32 GB LPDDR5-6400 / 无独显 / Windows 11。

---

## 2. 安装 Python 3.12

1. 从 <https://www.python.org/downloads/windows/> 下载 **Python 3.12.x**（推荐 3.12.13，与本项目一致）的 64 位安装包。
2. 安装时勾选 **Add python.exe to PATH**。
3. 验证：

```bat
python --version
```

应输出 `Python 3.12.x`。

说明：本项目虚拟环境由 Python 自带的 `venv` 创建，不依赖 conda。若机器上装了多个 Python，请确保 `python` 指向 3.12（`where python` 可看顺序）。

---

## 3. 创建虚拟环境并安装依赖

### 3.1 一键安装（推荐）

```bat
Scripts\setup.bat
```

脚本行为（与 `Scripts\setup.bat` 一致）：

1. 检查 PATH 中是否有 `python`；打印检测到的版本，并提示建议 3.12.x。
2. 若 `PythonBackend\.venv\Scripts\python.exe` 不存在则 `python -m venv PythonBackend\.venv`，已存在则跳过。
3. `pip install --upgrade pip`，然后 `pip install -r PythonBackend\requirements.txt`；**直连 PyPI 失败时自动改用清华镜像**重试。
4. 检查 `tools\godot\Godot_v4.7.2-stable_win64.exe`；缺失时打印下载地址。

### 3.2 手动安装

```bat
cd /d <项目根>
python -m venv PythonBackend\.venv
PythonBackend\.venv\Scripts\python.exe -m pip install --upgrade pip
PythonBackend\.venv\Scripts\python.exe -m pip install -r PythonBackend\requirements.txt
```

网络慢或需要镜像时：

```bat
PythonBackend\.venv\Scripts\python.exe -m pip install -r PythonBackend\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3.3 依赖清单（固定版本，本机实测安装成功）

```text
mujoco==4.0.1            numpy==2.5.5          fastapi==0.165.0
starlette==1.10.0        uvicorn==0.54.0       pydantic==2.14.4
websockets==17.4         opencv-python==5.1.0.95
torch==2.15.0            psutil==7.2.2
pytest==9.2.0            pytest-asyncio==1.5.0  httpx==0.28.1
```

装完自检：

```bat
PythonBackend\.venv\Scripts\python.exe -c "import mujoco,numpy,torch,fastapi,uvicorn,cv2; print(mujoco.__version__, numpy.__version__, torch.__version__, fastapi.__version__, uvicorn.__version__, cv2.__version__)"
```

本机输出：`4.0.1 2.5.5 2.15.0+cpu 0.165.0 0.54.0 5.1.0`。`torch` 为 **CPU 版**（`torch.cuda.is_available()` 为 `False`，这是预期行为）。

---

## 4. 安装 Godot 4.7.2

客户端需要 **Godot 4.7.2 标准版（非 .NET 版）**。无需安装，解压即用。

### 4.1 下载

官方发布页：<https://github.com/godotengine/godot/releases/tag/4.7.2-stable>

下载 `Godot_v4.7.2-stable_win64.exe.zip`（标准版；**不要**选 `mono` / `.NET` 版本）。

### 4.2 放置路径

解压到项目下的 `tools\godot\`，最终结构：

```text
tools\godot\Godot_v4.7.2-stable_win64.exe
tools\godot\Godot_v4.7.2-stable_win64_console.exe   （同压缩包内，可选）
```

本机实测：主程序约 173 MB（180,858,888 字节），`Console.exe` 约 193 KB。

### 4.3 校验版本

```bat
tools\godot\Godot_v4.7.2-stable_win64_console.exe --version
```

应输出：`4.7.2.stable.official.ed1daf0bf`。版本号不一致（例如 4.6、4.8）可能出现 `.tscn` 格式或渲染器选项差异，建议严格用 4.7.2。

> 说明：`GodotClient\` 中没有 `icon.svg`（`project.godot` 里引用了 `res://icon.svg`）。该资源只用于窗口图标；若需要图标，把一个 `icon.svg` 放进 `GodotClient\` 即可。

---

## 5. 启动脚本用法

| 脚本 | 作用 |
| --- | --- |
| `Scripts\setup.bat` | 建 venv、装依赖、检查 Godot（见第 3 节） |
| `Scripts\start_backend.bat` | 只启动后端：设置 `PYTHONIOENCODING=utf-8`，运行 `PythonBackend\main.py %*`，窗口保持打开 |
| `Scripts\start_project.bat` | **完整启动**：新窗口起后端 → 每 2 s 请求 `/api/health`，最多 30 次（60 s）→ 就绪后启动 Godot 客户端 |
| `Scripts\run_tests.bat` | 设置 `PYTHONPATH` 与编码后运行 `pytest PythonBackend\tests -q`，可追加参数 |

### 5.1 完整启动

```bat
Scripts\start_project.bat
```

成功后有两个窗口：`EAI-Lab 后端`（控制台日志）与 Godot 客户端窗口。客户端状态栏显示 `● 已连接 1.0` 即连通。

### 5.2 分别启动

```bat
:: 1) 后端（第一个窗口）
Scripts\start_backend.bat

:: 2) 客户端（第二个窗口）
tools\godot\Godot_v4.7.2-stable_win64.exe --path GodotClient --resolution 1600x900
```

### 5.3 透传后端参数

`start_backend.bat` 会把参数原样传给 `main.py`：

```bat
Scripts\start_backend.bat --port 8766 --scene vision --log-level warning
```

`main.py` 支持的参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 监听地址（默认仅本机回环） |
| `--port` | `8765` | 端口 |
| `--scene` | `basic` | 启动场景：`basic` / `pick_place` / `stacking` / `vision` / `random_<种子>` |
| `--no-realtime` | 关 | 不用实时节拍，仿真尽可能快（测试/基准用） |
| `--log-level` | `info` | uvicorn 日志级别 |

### 5.4 就绪检查

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/health
```

正常返回（本机实测）：`status = running`、`server_version = 0.1.0`、`protocol_version = 1.0`、`sim.control_hz = 100.0`、`sim.physics_dt = 0.002`、`low_end_mode = true`、`features.vision = true`、`features.learning = true`。

---

## 6. 端口与环境变量

### 6.1 端口

- 后端默认 **8765**，只监听 `127.0.0.1`（不对外网开放）。
- 客户端端口写死在 `GodotClient\autoload\api.gd` 的 `DEFAULT_PORT = 8765`。**如果改后端端口，必须同时改这一项**，否则客户端连不上（目前没有界面配置项）。
- WebSocket 路径为 `/ws`，与 REST 共用同一端口。

### 6.2 环境变量

| 变量 | 读取位置 | 作用 |
| --- | --- | --- |
| `EAI_PORT` | `app\config.py` | 覆盖后端端口（与 `--port` 等效；同时存在时命令行参数再覆盖一次） |
| `EAI_LAB_ROOT` | `app\config.py` | 覆盖项目根目录（默认自动从 `PythonBackend` 向上找同时含 `PythonBackend\` 与 `Data\` 的目录） |
| `EAI_LOW_END` | `app\config.py` | 设为 `0` / `false` / `False` 时关闭低配模式并恢复 30 Hz / 320×240（默认开启，对应 15 Hz / 240×180）；设为 `1` / `true` / `True` 时开启低配模式 |
| `EAI_LAB_DATA` | `app\config.py` | 覆盖数据目录（默认 `<root>\Data`） |
| `EAI_SERVER` | `app\userapi\robotics_api.py` | 供 IDE 用户脚本使用，指定后端地址；IDE 执行器（`api\script_runner.py`）会按当前实际端口把它注入子进程 |
| `PYTHONIOENCODING` | 启动脚本 | 设为 `utf-8`，避免中文日志乱码 |
| `PYTHONPATH` | `run_tests.bat` / 脚本执行器 | 需要包含 `PythonBackend`（运行 pytest 与用户脚本时自动设置） |

示例（PowerShell）：

```powershell
$env:EAI_PORT = "8766"
$env:EAI_LOW_END = "0"
PythonBackend\.venv\Scripts\python.exe PythonBackend\main.py
```

---

## 7. 数据库与数据目录

### 7.1 位置

```text
Data\
├─ database\eai_lab.sqlite3          主数据库（另有 -wal / -shm 两个附属文件）
├─ demonstrations\*.jsonl.gz         示教数据
├─ models\*.pt                       策略模型
├─ runs\*.jsonl.gz                   回放数据
├─ logs\  exports\  flows\  experiments\  scripts\
```

这些目录在首次导入 `app\config.py` 时自动创建（`Data\database`、`demonstrations`、`models`、`logs`、`exports`、`flows`、`experiments`、`runs`、`scripts`）。数据库为 **WAL 模式**，表由代码幂等创建（10 张业务表，字段见 `Architecture.md` 第 5 节）。

### 7.2 备份

**推荐**：先停后端（在「EAI-Lab 后端」窗口按 `Ctrl+C` 或关闭窗口），再把整个 `Data\` 目录复制走。至少要复制数据库三个文件（缺 `-wal` 会丢掉最近提交）：

```powershell
# 确认后端已停止后执行
Copy-Item -Recurse -Force Data "D:\backup\EAI_Data_$(Get-Date -Format yyyyMMdd_HHmm)"
```

**在线备份**（后端运行中，使用 SQLite 的 backup 语义）：

```powershell
PythonBackend\.venv\Scripts\python.exe -c "import sqlite3; src=sqlite3.connect(r'Data\database\eai_lab.sqlite3'); dst=sqlite3.connect(r'D:\backup\eai_lab_backup.sqlite3'); src.backup(dst); dst.close(); src.close()"
```

### 7.3 恢复 / 升级

- **恢复**：停后端 → 用备份的 `eai_lab.sqlite3`（以及 `demonstrations`、`models`、`runs`）覆盖 `Data\` 对应位置 → 再启动。若覆盖了数据库但没覆盖模型/示教文件，`models`、`demonstrations` 表中会出现“文件不存在”的记录，需一并恢复。
- **升级**：本项目**没有数据库迁移版本表**，表结构由 `CREATE TABLE IF NOT EXISTS` 创建，因此：
  1. 升级前按上节备份 `Data\`；
  2. 更新代码后直接启动，新表/新列不会被自动加到已有表上（若新版本增加了列，需要手工 `ALTER TABLE` 或重建数据库）；
  3. 确认不需要旧记录时，最干净的做法是停后端 → 删除 `Data\database\eai_lab.sqlite3*` → 启动（自动重建空库；示教/模型文件不会自动删除）。
- **清理**：勋章、Benchmark 记录、训练历史都在数据库里；示教与模型是独立文件。只想重置数据库时删 `.sqlite3`、`.sqlite3-wal`、`.sqlite3-shm` 三个文件。

---

## 8. 故障排查

### 8.1 后端起不来 / 端口被占用

```powershell
netstat -ano | findstr :8765
Invoke-RestMethod http://127.0.0.1:8765/api/health
```

若 8765 被占用，换端口（`EAI_PORT=8766` 或 `--port 8766`），并同步修改客户端 `GodotClient\autoload\api.gd` 的 `DEFAULT_PORT`。若后端窗口闪退，把 `start_backend.bat` 留在前台看报错（该脚本最后有 `pause`）。

### 8.2 客户端连不上后端

1. 先用上面的 `/api/health` 确认后端在跑；
2. 看客户端是 8765、后端是不是换了端口；
3. 看客户端状态栏文字（会显示 `Api.last_error`，例如「无法连接后端 ws://127.0.0.1:8765/ws（错误码 …）」）；
4. 看 Godot 日志：`%APPDATA%\Godot\app_userdata\具身智能实验室\logs\`；
5. 客户端每 2 秒自动重连，后端恢复后无需重启客户端；若仍不行，重启客户端进程（目前没有手动重连按钮，`api.gd` 暴露了 `reconnect_now()` 但界面未使用）。

### 8.3 3D 视图黑屏 / 渲染失败 / 视觉采集失败

Godot 与 MuJoCo 的离屏渲染都走 OpenGL：

- 确认在物理机上运行（远程桌面 RDP 会话常常没有可用的 OpenGL 上下文）；
- 更新显卡驱动；集成显卡也能跑，但驱动过旧会直接失败；
- 可显式指定渲染后端：`tools\godot\Godot_v4.7.2-stable_win64.exe --path GodotClient --rendering-driver opengl3`；
- 视觉页报「采集失败」时先看后端窗口的异常：`mujoco.Renderer` 创建失败通常也是 OpenGL 环境问题；
- 自动化测试中出现 `GLFWError: WGL: Failed to make context current` 属无显示上下文环境的告警，测试仍会通过（本机 pytest 即出现该告警）。

### 8.4 依赖安装失败

- **torch 下载慢/中断**：用镜像（见 3.2）；或先只装 CPU 版 wheel；重跑 `setup.bat` 时会跳过已经满足的依赖。
- **OpenCV 导入报 DLL 缺失**：安装/修复 Microsoft Visual C++ 2015-2022 Redistributable（x64）。
- **pip 报 SSL/代理错误**：检查代理与证书；脚本已内置清华镜像回退。
- **venv 建在不同盘**：可正常工作，但备份/迁移时整目录带 `pyvenv.cfg` 一起搬；换 Python 版本后建议删除 `.venv` 重建。

### 8.5 中文乱码

- 批处理已 `chcp 65001` 并设置 `PYTHONIOENCODING=utf-8`；
- 在旧版控制台或某些终端里仍可能乱码，可换 Windows Terminal；
- 数据库与文件均为 UTF-8（`json.dumps(..., ensure_ascii=False)`）。

### 8.6 性能与资源

- `GET /api/perf` 可看后端内存（`memory_mb`）、线程数、控制频率、`low_end_mode`；本机实测：368.5 MB / 49 线程。
- 客户端状态栏显示实时 FPS（≥28 显示绿色，否则黄色）与后端内存/线程。
- 长时间使用后若内存增长明显，重启后端（`Ctrl+C` 或关闭窗口后重新 `start_project.bat`）。已保存的示教、模型、训练记录与勋章都在磁盘上；但**进行中的训练、未保存的录制的示教、以及 `lab.stats` 计数器（课程判定用）会丢失**，后者重启后从 0 开始。
- 训练是 CPU 密集型，`BCTrainer` 只开 2 个线程；同时跑仿真 + 训练会变慢，属正常现象。

### 8.7 录制示教提示没有帧

录制挂在 100 Hz 控制周期上；仿真处于暂停状态时不会产生帧，后端会明确拒绝保存。先恢复仿真再录，也不要在录制期间切换场景。

---

## 9. 运行测试

```bat
Scripts\run_tests.bat
```

等价命令：

```powershell
cd PythonBackend
$env:PYTHONPATH="PythonBackend"
& ".venv\Scripts\python.exe" -m pytest tests -q
```

本机实测输出（2026-11-20 00:06）：`75 passed, 2 warnings in 16.29s`（退出码 0）。测试不需要启动后端，也不占用 8765 端口（用 `TestClient` 在进程内跑 FastAPI 生命周期）。

> **注意测试的副作用**：`tests\conftest.py` 已把 `get_db()` 单例重定向到 pytest 临时目录，自动回归测试（`test_*.py`）不再写入真实数据库；`pytest tests` 也只收集 `test_*.py`，`it_*.py` / `smoke_sim.py` 是需要真实后端的手动集成脚本，用 `python tests\it_xxx.py` 单独运行，它们仍可能写入真实 `Data\`。`tests\test_learning.py` 的真实训练默认把模型写到 `Data\models\`（不会登记进 `models` 表）。节点流程测试会在结束时删掉自己建的 `pytest_flow`。想要干净环境时先备份 `Data\`，跑完再按需清理。

---

## 10. 导出独立 exe（**未在本机验证**）

> **状态说明**：本机网络无法下载约 1.2 GB 的 Godot 导出模板，所以这条流程**没有实际执行过**。以下步骤按 Godot 4.x 官方导出流程编写，供网络可用时使用。仓库当前也**没有** `export_presets.cfg`，必须先生成预设。

### 10.1 安装导出模板

1. 打开 Godot 4.7.2 编辑器 → 菜单 `编辑器` → `管理导出模板`（Manage Export Templates）→ `下载并安装`；
2. 或手动下载 `Godot_v4.7.2-stable_export_templates.tpz`，解压后放到：

```text
%APPDATA%\Godot\export_templates\4.7.2.stable\
```

该目录下应能看到 `windows_release_x86_64.exe` 等文件。

### 10.2 创建导出预设

1. 用编辑器打开 `GodotClient\project.godot`；
2. `项目` → `导出` → `添加…` → 选择 **Windows Desktop**（预设名称保持默认的 `Windows Desktop`，命令里要用到）；
3. 导出路径设为 `build/EAI-Lab.exe`（相对项目目录），其余默认即可；
4. 保存后会生成 `GodotClient\export_presets.cfg`（可提交入库）。

### 10.3 命令行导出

```bat
cd /d GodotClient
..\tools\godot\Godot_v4.7.2-stable_win64.exe --headless --export-release "Windows Desktop" build\EAI-Lab.exe
```

等价的 `--path` 写法（在任意目录执行）：

```bat
tools\godot\Godot_v4.7.2-stable_win64.exe --headless --path GodotClient --export-release "Windows Desktop" build\EAI-Lab.exe
```

成功后在 `build\` 下得到 `EAI-Lab.exe`（以及 `EAI-Lab.pck`，视“嵌入 PCK”选项而定）。

### 10.4 分发注意

- exe 只包含 **客户端**。后端仍需 Python 环境：先启动 `PythonBackend\main.py`（或 `start_backend.bat`），再运行 `EAI-Lab.exe`。
- 若要“双击即用”，需要额外做引导器（先起后端、等健康检查通过，再起客户端），或把后端打包成服务/单文件；这一层目前没有实现。
- 客户端端口固定 8765，分发给别人时注意别与其它服务冲突。

---

## 11. 卸载

1. 关闭后端与客户端窗口；
2. 删除整个项目目录即可（所有运行数据都在 `Data\` 下，想保留记录就先备份 `Data\`）；
3. 项目不写注册表、不装系统服务；唯一的外部痕迹是 Godot 的编辑器/运行日志目录 `%APPDATA%\Godot\`（可自行删除）。
