# 验证记录 · 具身智能实验室

本文只记录**实际执行过**的验证：命令、真实输出、实测数值与证据文件。未执行的项目明确标为「未验证」，不把设计目标写成结论。

- 验证时间：2026-11-19 23:00 ~ 2026-11-20 00:30（本机时区 Asia/Shanghai）
- 环境：Windows 11 26H2 / AMD Ryzen 7 8845HS / Radeon 780M / 32 GB / 无独显
- 后端环境：Python 3.12.13、MuJoCo 4.0.1、FastAPI 0.165.0、uvicorn 0.54.0、PyTorch 2.15.0+cpu、OpenCV 5.1.0、NumPy 2.5.5
- 客户端：Godot 4.7.2.stable（Forward+（Vulkan））

---

## 1. 自动化测试

命令：

```bat
cd PythonBackend
set PYTHONPATH=PythonBackend
.venv\Scripts\python.exe -m pytest tests -q
```

结果：**108 passed, 1 warning in 62.55s**（新增 `test_gray_vision.py` 3 项灰色视觉抓取回归；此前 105 项含 `test_robustness.py` 16 项鲁棒性）。

| 测试文件 | 用例数 | 覆盖内容 |
| --- | --- | --- |
| `test_api.py` | 14 | FastAPI 生命周期、状态字段、FK/IK、不可达错误、关节运动、夹爪、暂停单步、规划、笛卡尔运动、场景预设、视觉采集、节点流程 CRUD/执行/代码生成、勋章与课程 |
| `test_sim_core.py` | 10 | 4 个预设编译、自由落体（落点 0.019971 m，偏差 0.029 mm）、限位夹紧、跟踪误差 0.00376 rad、碰撞检测（9 对机械臂-实验台）、reset、快照字段 |
| `test_planning.py` | 7 | 五次多项式端点/速度上限、速度倍率、IK 误差 0.932 mm、不可达报错、`ik_closest` 连续性（相邻 0.05–0.19 rad）、笛卡尔轨迹末端误差 0.398 mm、超远目标拒绝 |
| `test_vision.py` | 15 | 6 物体检测全中、形状 6/6、top_cam 定位中位 4.47 mm / 最大 5.17 mm、wrist_cam 6.45 mm、不读真值、几何投影闭合 |
| `test_learning.py` | 9 | 示教解析、13/7 维、按 episode 切分、归一化持久化、真实训练 loss 下降、参数确实改变、NaN/坏数据显式失败 |
| `test_flows.py` | 8 | 校验、顺序/条件/循环执行、错误流程（中文原因、无线程逃逸）、停止、代码生成 |
| `test_storage.py` | 12 | 11 张表 CRUD、Benchmark 成功率、勋章只授一次（18 枚/5 类）、课程检查、日志 |
| `test_extra_api.py` | 9 | 视觉伺服、场景物体 CRUD、示教暂停/继续/取消/删除、脚本停止与错误、训练停止、回放分页、节点循环、WebSocket、Benchmark |
| `test_rl.py` | 5 | RL 环境 reset/step 形状与有限性、PPO 2 updates 真实训练 loss、曲线、模型保存、`load_policy` 输出 6 维 [-1,1]、eval 可跑 |

---

## 2. 核心实测数值

| 项目 | 实测值 | 来源 |
| --- | --- | --- |
| 模型编译 | nq=36、nu=8、nbody=20（basic 场景） | `tests/smoke_sim.py` |
| 最大臂展 | 1.085 m（元数据与 MJCF 一致） | `/api/robot/model` |
| FK | 读取 MuJoCo site 位姿，home TCP (0.364, 0, 0.059) | smoke |
| IK 收敛 | 目标 (0.35, −0.10, 0.16) → 误差 **0.47 mm**，14 次迭代 | smoke / pytest |
| IK 不可达 | (1.6, 0, 0.5) → `reachable=false`，中文提示「距基座 1676 mm > 最大臂展 1085 mm」 | smoke / pytest |
| 关节控制 | 目标 0.5 rad → 实际 0.500 rad | smoke |
| 笛卡尔运动 | 目标 (0.32, −0.05, 0.20) → 末端误差 < 20 mm（验收断言），轨迹末端 0.398 mm | pytest |
| 夹爪 | 张开 56 mm / 闭合 0 mm（指令与实测） | smoke |
| 真实抓取 | 接触力 **10.2 N**、抬升 **97 mm**、物体 id 由接触对识别 | `tests/it_pick_live.py` |
| 视觉定位 | top_cam 320×240：中位 4.47 mm、最大 5.17 mm；形状 6/6 | `test_vision.py` |
| 并发生成图像 | 6 个并发 `/api/vision/capture` 全部返回 10 KB PNG、4 个检测、0.68–0.69 s（专用渲染线程） | `tests/it_render_concurrent.py` |
| 视觉伺服 | 129.8 → 92.1 → 68.6 → 32.8 → 13.4 → **7.7 mm** 收敛（<10 mm）；俯视被遮挡时自动切换 `side_cam` | `tests/it_servo_side2.py` |
| RL 实机演示 | `POST /api/rl/play`：策略实时驱动 MuJoCo 机械臂追随机目标，实测 14 步 / 0.22 s 到达，末端误差 17.5 mm，生成回放 #11 | `it_rl_play` 实测（见 `benchmarks` 表 `rl_play_reach`） |
| UI 精修 | 页签序号+图标、实验流程 5 步条、工具分组、任务/运动卡片、整窗状态栏、等宽数字、空状态、tooltip、页签淡入；11 页无裁切，稳定 60 FPS / 490–492 draw call / 257.8 MB | `polish_full.png`、`polish_tab0/3/6/7/10.png`、`Data/logs/perf_polish.csv` |
| 安装包 | `build\EAI-Lab-Setup-v1.0.zip`（339.4 MB，sha256 `D8F00194…`）实测：解压安装 13.9 s、`start-lab.bat -TestOnly` 25.2 s 后端就绪、退出无残留进程 | 见本节第 7 小节 |
| 客户端性能 | 1600×900：稳定 **60 FPS**、33 Hz 状态、263 draw call、721 对象、200 MB 静态内存 | `Data/logs/perf_20s.csv` |
| 课程进度持久化 | 通过 7/16 课，重启后端后仍为 7/16 且 evidence 标「历史记录」 | `/api/courses` 重启前后对比 |
| 低配置模式 | `POST /api/settings` 真实生效：30 Hz 模式实测 **29.5 Hz**、15 Hz 模式 **14.5 Hz**；视觉默认 320×240 ↔ 240×180 | `tests/it_ws_rate2.py` |
| 工业资产（CC0） | 下载并集成 Poly Haven HDRI（`studio_small_08_1k.hdr`，1.51 MB）+ 5 件工业/实验室道具（货架/油桶/警示牌/台钳/本生灯，共 8.24 MB）；纯视觉、无碰撞体，FPS 59–61、draw call +14 | `lab_assets_1.png`、`Data/logs/perf_assets.csv`、`GodotClient/assets/README.md` |
| 强化学习（PPO） | 600 updates 真实训练：平均回报前5轮 -7.74 → 后5轮 +38.39，训练成功率前20轮 2% → 后20轮 90%；**确定性策略 eval 10/10 成功**（平均回报 37.36，平均回合 63.1 步）；严格 200 步/1.5 cm 规格另测 80%（seed 2024）/70%（seed 777）；模型 `rl_20261120_124651.pt`（128 KB，sha256 41718079…），吞吐 614,400 步/337.9 s | `Data/logs/rl_train_20261120_124114.json` |
| 示教录制 | 2681 / 2689 / 532 帧等多段真实录制，jsonl.gz | `Data/demonstrations/` |
| 行为克隆 | 8 epoch / 2689 帧：train **0.08304 → 0.000037**，val **0.006577 → 0.000396** | `tests/it_ml_e2e.py` |
| 策略推理 | 60 步 @10 Hz：关节最大变化 0.534 rad，仿真 6.0 s，回放 60 帧（含 bodies/action_q） | `it_ml_e2e` 报告 |
| 推理时间尺度 | 40 步 @10 Hz → `sim_duration_s` **4.03 s**（每动作 0.1 s 仿真） | `tests/it_infer_check3.py` |
| 模型持久化 | 模型保存到 `Data/models/bc_*.pt`（约 290 KB），load 返回 obs_dim=13 / act_dim=7 | REST |
| 科研数据 | SQLite 11 张表；实验/示教/模型/训练/勋章/Benchmark 已落库 | `/api/*` |
| 勋章 | 已获得 **15/18**（GUI 验收的长程推理推动物体触发 `first_model_inference`；其余为抓取、放置 3.2 mm、视觉抓取、示教、训练、模型加载、Benchmark 记录、高精度等） | `/api/medals` |
| 后端资源 | 368.5 MB 常驻、约 49 线程、控制 100 Hz、物理步长 0.002 s | `/api/perf` |
| 客户端帧率 | 1600×900 窗口下状态栏 **FPS 60**（MSAA 4x + FXAA、4096 阴影图） | GUI 截图 |

---

## 2.5 示教 → 训练 → 模型 → 推理 → 回放 全链路（独立脚本，端口 8797）

`PythonBackend/tests/it_ml_e2e.py`（脚本自管后端启停与重启，硬拒 8765）最终一轮 **9/9 步通过，退出码 0**：

| 环节 | 真实结果 |
| --- | --- |
| 示教 | demo id=6，**2689 帧 / 26.88 s / 1,974,070 B**；`vision_pick(red,cube)` 接触力 6.492 N、抬升 0.0974 m；搬运后落位误差 **3.1 mm**；100.04 帧/秒 |
| 文件校验 | 2691 行 = header + 2689 frame + footer；footer `{"success":true,"n":2689,"duration_s":26.88}`；9 个字段维度全部通过（bodies=16、objects=1） |
| 训练 | run_id=8，8 epoch，**4.23 s**；train 0.083040→**0.000037**，val 0.006577→**0.000396**（逐 epoch 真实曲线） |
| 模型 | model_id=6，`Data/models/bc_20261120_002511.pt`（289,511 B），obs 13 / act 7 |
| 推理 | 60 步 @10 Hz，6.041 s；机械臂真实被驱动（关节最大变化 0.534 rad），但物体位移 0 → **success=false**（BC 闭环未完成任务，见第 6 节） |
| 回放 | id=6 / 60 帧，字段齐全（q=6、bodies=16、action_q=6） |
| 持久化 | 停后端→重启（uptime 43.47→0.36 s）后 demos/models/training/runs/replays/勋章全部仍在，文件在磁盘 |

同一脚本在 8791 的两次运行因**并行验证进程互相抢占端口/被 taskkill** 而中断（连接重置），最终改用隔离端口 8797 取得上述干净数据；这是环境争用，不是系统缺陷。

---

## 3. Benchmark 实测（真实物理 + 真实视觉）

任务与判定见 `PythonBackend/app/tasks/benchmark.py`；每次运行都记录到 SQLite `benchmarks` 表。

| 任务 | 最终一次结果 | 耗时 | 误差/说明 |
| --- | --- | --- | --- |
| 单物体抓取 `single_grasp` | ✅ 成功 | 11.31 s | 抬起红色立方体 |
| 抓取并放置 `pick_place` | ✅ 成功 | 24.62 s | 放置误差 **3.60 mm**（阈值 30 mm） |
| 精确放置 `precision_place` | ✅ 成功 | 24.18 s | 误差 **3.60 mm**（阈值 10 mm） |
| 视觉引导抓取 `vision_grasp` | ✅ 成功 | 28.57 s | 绿色立方体，仅用 RGB-D |
| 多物体抓取 `multi_grasp` | ✅ 成功 | 92.94 s | 3/3：红立方体、绿立方体、橙圆柱；两个球体被遮挡时跳过 |
| 连续堆叠 `stack3` | ✅ **通过** | 111.54 s | 三层 z = 15.9 / 47.9 / 79.9 mm（层差 32 mm）；修复了堆叠区筛选阈值把底层立方体排除的 bug |

同批次连续运行 **6/6 全部通过**（`tests/it_benchmarks.py`，记录见 `benchmarks` 表 id 40–46）。
说明：Benchmark 库中同一任务包含早期调参阶段的失败记录（例如 `pick_place` 4 次尝试 2 次成功），这是保留的真实实验数据，不删除、不修饰。

---

## 4. 桌面客户端（Godot）验证

验证方式：真实启动 Godot 客户端（1600×900，后端 127.0.0.1:8765 运行中），逐页截图并用 `read_image` 检查渲染结果；交互通过界面按钮与真实后端完成。

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| 窗口启动 | ✅ 11/11 页逐页启动、截图、`read_image` 目检；11 份日志 0 条 SCRIPT ERROR / Parse Error（GUI 验收代理） | `Data/logs/godot_final_0..10.log`、`ui_final_0..10.png` |
| 3D 视图 | ✅ 机械臂、实验台、彩色物体、四种视角；几何方向/颜色/比例与 MuJoCo 一致 | `Data/logs/ui_final.png` |
| 光照/画质 | ✅ Forward+（Vulkan）+ SSAO + Glow + SSR + PCSS 软阴影 + ACES + 轻雾：1600×900 稳定 60 FPS，513 draw call、234 MB | `final_lab_4.png`、`Data/logs/perf_final.csv` |
| 实验室布景 | ✅ 墙板/踢脚线/窗/顶部灯带/静电垫+安全边/设备机柜/墙面信息屏/桌面金属包边/桌腿/底座状态灯环/物体标签开关 | `final_lab_4.png` |
| UI 主题 | ✅ 全套深色工程主题（卡片、分节标题、主/次按钮、输入框、SpinBox 箭头、页签、滑杆、滚动条、弹窗、图表）；4K 缩放下 11 页无裁切 | `final_train_tab.png` |
| 顶部标题栏 | ✅ 品牌 + 场景/物体数 + 连接状态 + FPS + 勋章进度胶囊 | `final_lab_4.png` |
| 新手引导 | ✅ 首次启动欢迎引导、左上角「新手任务 1/6」实时打勾、运动中横幅、绿色末端轨迹、一键「演示动作」 | `ui_welcome2.png`、`ui_trail3.png` |
| 关节滑块 | ✅ 实时拖动（约 0.15 s 节流，速度 2.5）直接驱动机械臂，无需再点「应用」 | `ui_trail3.png` |
| RGB-D 视觉页 | ✅ 真实 MuJoCo 图像 + 深度伪彩色 + 检测框 + 内参 + 检测列表 | `ui_tab0.png`、`final_tab3.png` |
| 机器人控制页 | ✅ 关节滑块/角度、末端读数、夹爪、暂停/单步/重置、碰撞提示均为真实状态 | `ui_ctrl.png` |
| 运动学/规划页 | ✅ FK/IK 结果、轨迹规划与执行进度 | `ui_kin.png` |
| Python IDE | ✅ 示例脚本在独立子进程运行，实时输出、退出码 0 | `ui_ide_run.png`、`godot_ide*.log` |
| AI 训练 | ✅ 4 段真实示教（2687–2696 帧）可勾选；历史训练记录 #6（done, 8 epochs）真实 loss 曲线：train 0.1288→4e−5、val 0.0033→4.8e−4 | `final_tab7.png` |
| 勋章墙 | ✅ 15/18（83.3%），分类进度、已获得彩色 + 时间、未获得灰色（GUI 验收代理逐张核对） | `final_tab10.png`、`ui_final_10.png` |
| 节点/示教/回放/实验数据 | ✅ 节点流程保存/加载/运行/生成 Python、示教录制 id 8（370 帧）、训练 3 轮 + 模型入库、回放第 1/21 帧 3D 姿态明显不同、新建实验 id 1 | `ui_nodes_run.png`、`ui_demo.png`、`ui_train.png`、`ui_replay0/20.png`、`ui_data.png` |
| 场景与物体编辑器 | ✅ 预设切换、物体列表、选中/移动/新增/删除、刷新；实测 4→5→4 与坐标精确匹配 | `scene_ui_5.png` |
| 课程界面 | ✅ 实验数据页新增「课程」分页：按 4 阶段显示 16 课、完成状态、证据、逐课检查；进度 7/16 重启后保留 | `course_ui_3.png` |
| 布局修复 | ✅ 右栏由约 505 px 恢复到约 730 px，11 个短标题标签一次全部可见；节点画布加宽 | `ui_layout.png` |

> 客户端不参与任何物理计算：每帧只把后端 `state.bodies` 的世界位姿套到节点；关节角、碰撞、抓取状态全部来自 MuJoCo。

---

## 5. 逐项对照「严格验收标准」

### 仿真
- [x] MuJoCo 后端能独立启动（`python PythonBackend/main.py`，`/api/health` 返回 running）
- [x] 客户端能连接后端（WS hello + 30 Hz state；断开时状态栏红色提示并自动重连）
- [x] 机械臂状态同步正确（截图中 J2=52°/J3=115° 与 home 的 0.9/2.0 rad 一致）
- [x] 六个关节可控制（关节页、REST、Python API、节点流程均已实测）
- [x] 夹爪可控制（56 mm ↔ 0 mm）
- [x] 物体参与真实物理（自由落体测试落点偏差 0.029 mm）
- [x] 碰撞检测正常（9 对机械臂-实验台接触、真实接触力）
- [x] 可完成抓取与释放（10.2 N、抬升 97 mm；放置误差 8.28 mm）

### 运动学
- [x] FK 可用（MuJoCo site 位姿）
- [x] IK 可用（DLS + 线搜索 + 多种子，0.47–0.93 mm）
- [x] 关节限制有效（越界夹紧 + 策略写入限幅）
- [x] 轨迹规划可用（五次多项式、笛卡尔逐点 IK）
- [x] 不可达目标有明确错误（HTTP 400 + 中文原因 + reachable/singular 字段）

### 视觉
- [x] 真实 RGB 图像（MuJoCo 离屏渲染，专用渲染线程）
- [x] 真实深度数据（`enable_depth_rendering`）
- [x] 识别实验物体（HSV + 轮廓 + 形状；6/6）
- [x] 三维位置估计（4.47 mm 中位误差）
- [x] 视觉引导抓取（仅用图像与深度，抓取成功）
- [x] 视觉伺服（闭环 xy 收敛到 7.7 mm，俯视被遮挡自动切换侧视相机）

### 编程
- [x] Python 脚本真实执行（独立子进程，输出实时回显）
- [x] 脚本可控制机械臂（`from robotics_api import robot`，示例脚本驱动真实运动）
- [x] 脚本错误可见（stderr 输出、退出码、超时强制结束）
- [x] 脚本可停止（`/api/ide/stop` 后保持 state=stopped、last_error=用户手动停止，不再被覆盖为 failed）
- [x] 节点流程可执行（顺序/条件/循环/错误路径均有测试）
- [x] 节点与 Python 使用同一控制 API（都调用 Laboratory/Controller）

### AI
- [x] 记录真实示教数据（2681 / 2689 / 532 帧等）
- [x] 从数据集读取样本（jsonl.gz 解析测试）
- [x] PyTorch 训练实际运行（CPU，真实 loss 曲线，8 epoch 4.23 s）
- [x] 显示真实训练损失（0.083 → 0.000037，val 0.0066 → 0.0004）
- [x] 保存模型权重（`Data/models/bc_*.pt`）
- [x] 加载模型（obs 13 / act 7，meta 含 config/demo_ids）
- [x] 模型实际控制机械臂（关节最大变化 0.534 rad，仿真 6 s）
- [x] 训练过程回放（60 帧，含 bodies/action_q/model_action，t 为仿真时间）

### 科研管理
- [x] 实验配置保存（`experiments`）
- [x] 算法参数保存（`training_runs.config_json`）
- [x] 训练曲线保存（`training_runs.curve_json`）
- [x] 模型权重保存（文件 + `models` 表）
- [x] 实验日志保存（`logs` 表 + 文件）
- [x] 重启后数据仍在：完整停止后端 → 重新启动 → demos=3、models=4、training=6、replays=4、勋章 14/18、Benchmark 25 条与停止前一致；回放 3 的 80 帧仍可读；ML E2E 脚本在 8797 上同样验证了重启持久化
- [x] 勋章按真实事件授予（当前 15/18，均有真实操作触发；`first_model_inference` 由 GUI 验收的一次 60 步推理触发——判定规则是"物体位移 > 3 cm"，该次蓝圆柱被推离 3005 mm，属于真实物理事件，但**并不等于抓取任务成功**，见第 6 节）

### 性能
- [x] 低画质/低配置模式（`POST /api/settings` 真实切换状态 30↔15 Hz、视觉 320×240↔240×180，实测 29.5 / 14.5 Hz）
- [x] 可降低传感器分辨率（320×240 / 640×480）
- [x] 可暂停/停止训练（`/api/training/stop` 返回 stopped，并写入 `training_runs`（status=stopped、ended_at 非空）；停止后 commit 返回 400 `no_model`）
- [x] 默认不启动大型模型（MLP 13→7、CPU 2 线程）
- [x] 内存与帧率已记录（后端 368 MB、客户端 60 FPS @1600×900）
- [x] 后端断开时不会产生虚假机器人状态（客户端显示未连接并停止更新 3D 状态）

---

## 6. 已知未通过 / 未验证

1. ~~**连续堆叠 `stack3` 未通过**~~ **已修复并通过**：根因是堆叠区筛选条件 `z > 0.02` 把底层立方体（中心 0.016 m）排除，导致第二/三块按"地面"高度放置；改为 `z > 0.008` 后三层一次成功（15.9/47.9/79.9 mm）。
2. ~~**行为克隆闭环完不成任务**~~ **已在 M3（BC v2）修复并实测达标**：新增 32 维 `task_state`（相对几何 + 6D 姿态 + 触觉）、前瞻 `delta_q`（以 `action_q[t+k] - q[t]` 为监督目标）、按回合切分、批量专家采集、`TaskEvaluator` 严格判定与闭环执行子步线性插值，未见随机种子闭环成功率实测 **20/20（100%）**，见第 9 节。
3. **视觉不检测灰色物体**（灰色被作为背景排除）。
4. **视觉坐标是可见表面点**（非几何中心），抓取高度用模型尺寸补偿。
5. **Unity 客户端未交付**（本机无 Unity 与许可证，见 README）。
6. **未生成独立 exe**（Godot 导出模板 1.2 GB 未下载；`export_presets.cfg` + `build_export.bat` 已备好，导出流程未验证）。
7. **脚本执行不是安全沙箱**（独立子进程，但以当前用户权限运行）。
8. ~~**强化学习 reach 已收敛，push 仍未验证**~~ **已在 M4A 修复并完成双固定种子复测**：PPO 补齐超时截断自举（`terminated` vs `truncated`）、`RunningMeanStd` 在线观测归一化与固定 `eval_seed` 确定性评估，并重构 `push` 环境（闭合指同步重置、25 维相对几何观测、桌面 Z 带 `[46, 105]` mm 贴面背后推点 3D 塑形与 3 维 `ee_delta` 雅可比 DLS 控制）；固定双种子实测 `reach` **100% / 100%**、`push` **85% / 80%**，且 `/api/rl/play` 连续 `push` 5/5、`reach` 5/5 全部通过，见第 9 节。更难的抓取类 RL 与域随机化仍未做。
9. **仅 Windows 实测**。
10. **训练状态不会自动 commit**：`/api/training/status` 只读，必须由前端/脚本在 `done` 后显式调用 `/api/training/commit`（设计选择，避免隐式写库）。
11. **多示教分组切分、训练中断链路、commit 幂等性**未做专项验证；推理成功率统计（多回合）未做。
12. **自动化全链路脚本 `tests/it_ml_e2e.py` 在 8791 的三次尝试中两次失败**：原因是本机同时存在多个验证进程抢同一端口（其中一个被外部 `taskkill`，导致连接重置），换隔离端口 8797 后 9/9 通过。属环境争用，不是系统缺陷。干净复跑：先确认没有其他后端进程，再执行 `python PythonBackend/tests/it_ml_e2e.py --port 8797`。

### 6.1 本轮发现并已修复的缺陷（回归记录）

| 编号 | 现象 | 修复 |
| --- | --- | --- |
| B1 | `/api/training/commit` 永远 `saved=false`，模型不落库、训练记录永久 running | 改读 `BCTrainer.result()`，并用 `status()` 顶层字段兜底 |
| B2 | 推理期间场景被重建时 `object_displacement` 静默变空 | 按物体名对齐，消失物体返回 `null`，同时返回 `scene_changed` |
| B3 | 推理暂停后 `step_once()` 不推进物理，机械臂实际没动 | 改为 `step_once(force=True)` |
| B5 | 模型 meta 缺 `obs_dim/act_dim`、`demo_ids` 恒为空 | commit 时写入结构、数据集与示教 id |
| B7 | 推理每动作只推进 0.05 s 仿真，与 100 Hz 示教时间尺度不一致 | 每动作推进 `1/hz` 秒仿真，回放 `t` 改为仿真时间 |
| B4 | `/api/replays/{id}/frames` 带 `{ok,result}` 包装，与其它 GET 不一致 | 保持接口不变，在 `Docs/API.md` 明确标注 |
| — | 视觉采集跨线程黑图/0 检测（GL 上下文线程绑定） | 渲染集中到专用渲染线程，6 并发验证通过 |
| — | 节点流程停止/错误路径崩溃（`lab.controller` 不存在） | 补 `Laboratory.controller` 属性 + 兜底 |
| — | 腕部 J4/J6 阶跃导致 MuJoCo 数值发散 | 腕部单独低增益 + armature，策略写入限幅 |
| — | 夹持力过大把物体挤出夹爪 | 夹爪力限制 32 N，释放高度由夹持偏移反推 |
| — | 归一化 std≈0 使 val_loss 爆到 4.6e4 | 小方差维阈值 1e-2 |
| — | 桌面竖立/无光照（3D 显示几何轴向错误、build 删除灯光） | 网格轴向修正 + 只重建 bodies 子树 |
| — | 右栏被 `split_offset` 钳制到 505 px、11 个标签只显示 5 个 | 改用 HBoxContainer + stretch_ratio（约 55% / 45%），标签用短标题 |
| — | 视觉偶发 HTTP 500 / 全黑帧（并发或场景重建后） | 渲染失败或空帧/黑帧自动重建渲染器并重试一次；8 并发取图全部有效 |
| — | GUI 验收修复的 9 个界面缺陷（关节面板未挂载、列表被按钮截断、节点画布被挤、loss 图重叠、`<null>` 显示等） | 由 GUI 验收代理在 `tabs/` 与 `ui/` 内修复，11 页复测通过 |
| D1 | `/api/ide/stop` 后状态被后台线程覆盖为 failed/exit 1 | 记录"用户停止"标志，泵线程据此保留 stopped；stop 等待收尾 |
| D2 | `/api/training/stop` 与 commit(no_model) 不写 `training_runs`，记录永久 running | 停止时写 stopped，commit 无模型时写 failed；commit 幂等 |
| — | 训练停在 running 状态时立即 commit 返回 busy | stop 轮询等待训练线程收尾（最多 3 s）后返回终态 |
| — | 课程进度随后端重启清零 | 新增 `lessons` 表持久化完成状态与证据 |
| — | 堆叠/放置释放时先夹紧再松开（`gripper(0.012)` 小于物体宽度） | 改为"物体宽度 + 8 mm"分阶段张开；放置误差 8.9→3.6 mm |
| — | 视觉伺服未抬升就贴到物体，相机全被夹爪遮挡而丢目标 | 先在 0.20 m 安全高度做 xy 闭环；丢失目标时返回部分收敛记录而非 400 |
| — | 俯视相机在接近时被机械臂遮挡 | 新增 57° 侧视 `side_cam`，伺服按 top → side → wrist 自动切换 |
| — | 堆叠判定 `z > 0.02` 把底层立方体（中心 0.016 m）排除，第二/三块按地面高度放置 | 阈值改为 0.008，`stack3` 三层一次通过 |
| — | 把 RL 策略实时驱动 UI 时无入口 | 新增 `/api/rl/play`（实时 snapshot 观测 + 策略动作 + 回放录制）与训练页「RL 实机演示」 |
| — | 页眉/页签/空状态/等宽数字等 UI 粗糙 | UI 精修：页签序号+图标、流程条、卡片、整窗状态栏、空状态、tooltip、淡入；60 FPS 不变 |
| — | **场景编辑器新建的灰色方块无法视觉抓取**（灰色被颜色通道当背景排除，视觉页选「灰色」始终找不到目标） | 新增 `VisionDetector._detect_uncolored`：对灰色/无饱和色物体改用真实深度分割——桌面上方 2.5~6.8 cm、工作区 ROI 内的凸起像素，挖掉已识别彩色物体与机械臂自身（当前 TCP、固定底座），剩余连通域按矩形度/深度起伏分类为 cube/sphere/cylinder，颜色记为 gray。实测：新增 40 mm 灰色立方体 → `vision/detect` 返回 `gray cube (0.537,0.101,0.040)` → `/api/vision/pick` 抓取成功、夹持力 8.04 N、抬升 97.9 mm（截图 `gray_grasp.png`） |
| — | **拖拽关节滑块时客户端显示「未连接」，松手后滑块回到拖拽前的角度** | 根因：客户端用二进制帧发 WebSocket 命令，服务端 `receive_text()` 收到 binary 抛 `KeyError('text')` 并断开连接，客户端重连后状态又把滑块覆盖回旧值。修复：① 客户端改用 `send_text` 文本帧；② 服务端改用 `ws.receive()` 同时兼容 text/bytes 并正确处理 disconnect；③ 拖动及停止后 1.5 s 内不用 state 覆盖该关节滑块/输入框。实测连续 40 次拖动命令连接保持 connected=true，机械臂实际跟随（截图 `fix_drag_ui.png`） |

---

## 7. 安装包验收（`EAI-Lab-Setup-v1.0.zip`）

| 项目 | 实测 |
| --- | --- |
| 交付物 | `build\EAI-Lab-Setup-v1.0.zip`，**339.7 MB**，sha256 `421473BB1D57E388A11450DC619398B46714B4639F1CB411540AAE6E501ED93E` |
| 内容 | `install.bat` / `install.ps1` / `payload.zip`（339.4 MB）/ `README-install.txt` |
| payload 内容 | 自带 Godot 4.7.2（173 MB）、Python 3.12.13 运行时（63 MB）、venv（766 MB，已去 `__pycache__`/`torch/include`）、后端/客户端/文档，解压后 992 MB |
| 安装（最终 zip 实测） | 解压 zip → `install.ps1 -InstallDir D:\\EAI_Lab_Test6 -Silent`：**13.9 s** 完成，`pyvenv.cfg home` 已指向安装目录内 `PythonRuntime`，桌面/开始菜单快捷方式创建成功 |
| 启动 | 安装目录 `start-lab.bat -TestOnly`：**25.2 s** 内后端 `/api/health=running`，场景 basic；退出后无残留 python 进程 |
| 客户端 | 用安装目录内 Godot 对安装目录内工程 `--headless --quit-after 30`：解析 0 错误（6.7 s） |
| 依赖 | 安装包不依赖本机 Python/Godot/MuJoCo/PyTorch；测试机直接以包内运行时启动成功 |
| 未做 | 带签名的 MSI/EXE（无证书）与导出的独立 exe（Godot 导出模板 1222 MB 实测约 15 KB/s，需约 22 小时）；安装包形式为「脚本安装器 + 压缩负载」 |
| 其它限制 | push RL 环境已实现但 600 updates 训练后 eval 仍为 0%（回报长期为 0，未收敛），如实标注，不计入通过项 |

---

## 8. 鲁棒性专项（第三轮）

### 8.1 自动化混沌测试（`tests/it_robust_chaos.py`，对真实运行中的 8765 后端）

覆盖：机器人控制/场景/视觉/规划/回放/课程/基准/节点/IDE/训练/RL 的 60+ 种非法输入，未知路由与方法，12 轮并发请求，WebSocket 畸形消息（非 JSON、合法 JSON 但非对象、未知命令、二进制帧）与 300 条命令压力。

最终结果：**正常请求 33 次、发现问题 0 个**；WS 畸形消息后连接保持，压力测试收到 400 条响应。报告：`Data/logs/robust_http_report.json`。

本轮修复的真实缺陷：

| # | 现象 | 修复 |
| --- | --- | --- |
| R1 | WebSocket 收到合法 JSON 但非对象（`[1,2,3]`、`"x"`、`123`）时服务端 `AttributeError`，整条连接断开 | 先校验 `isinstance(msg, dict)`，非对象返回中文错误并继续；单条消息处理再包一层 try/except |
| R2 | 二进制 WebSocket 帧（旧客户端 `put_packet`）触发 `KeyError('text')` 断连（即拖拽滑块“未连接”根因） | 服务端 `ws.receive()` 同时兼容 text/bytes；客户端改用 `send_text` |
| R3 | 参数类型错误泄露英文或 500：`robot/joints` 的 q 非数字、`robot/cartesian` 的 euler/quat 非法、`kinematics/ik` 的 seed 非法 | `Laboratory._as_float_array` 统一校验并抛中文 `LabError`；速度/四元数/姿态均校验 |
| R4 | `/api/robot/joint` 索引越界（如 9/-1）返回 500 IndexError | 路由先校验索引 0..5，中文 400 |
| R5 | 未知路由/错误方法/缺请求体返回 FastAPI 英文 `{"detail": ...}` | 全局异常处理器：404/405/参数校验/未捕获异常都返回中文 `{ok:false,error:{...}}`，500 只给通用中文并写后端日志 |
| R6 | 流程图 `graph` 非对象或 nodes 非对象数组导致 500 AttributeError；流程名可为空或含 `../` | FlowEngine 校验类型并返回中文错误；`flow_save` 校验名称非空/≤120 字符/无路径字符 |
| R7 | `POST /api/scene/object {op:add}` 缺 kind/color 时静默添加默认物体 | 明确要求 kind 与 color，缺则中文 400（并清理了混沌测试留下的空名流程记录） |
| R8 | 客户端命令回调无超时兜底：后端重启/丢响应时界面永久“等待中” | `Api` 增加 15 s 命令超时与断线批量失败回调；发送失败立即回调错误 |
| R9 | 客户端收到非字典 WS 消息/畸形 state 数据可能产生脚本错误 | `_handle_packet` 类型保护，state 仅接受字典 payload |

### 8.2 客户端长跑 + 断线重连（`Scripts/robust_client_test.ps1` 与分步实测）

- 客户端 headless 长跑：`EAI_TAB_CYCLE=1` 自动轮流切换 11 个标签页多轮 + `EAI_DRAG_TEST=1` 连续 40 次拖动命令。
- 结果：11 页全部切换无 `SCRIPT ERROR`（0 条）；拖动全程 `connected=true`（修复前会反复断开）。
- 断线重连：后端运行中 `connected=true states=210+` → 强杀后端 → 客户端 `connected=false`（state 冻结）→ 重启后端 → 自动重连 `connected=true`，`states` 从 266 继续增长到 666，**全程 0 脚本错误**。

### 8.3 回归

`pytest tests` 全量：**108 passed**（`tests/test_robustness.py` 16 项覆盖 R1–R7 与 WS 二进制/畸形消息；`tests/test_gray_vision.py` 3 项覆盖灰色物体检测/无彩色误检/真实抓取）。

---

## 9. M1–M4 改进里程碑实测记录（2026-12-26）

- 运行环境：Windows / Python 3.13.16 / MuJoCo 4.0.1 / PyTorch CPU（2 线程）/ Godot 4.7.2.stable

### 9.1 全量自动化测试

```powershell
cd PythonBackend
.\.venv\Scripts\python.exe -m pytest tests -q
```

- 结果：**182 passed, 0 failed in 86.89s**（在既有测试基础上新增 `test_task_scenes.py` 10 项、`test_bc_closed_loop.py` 4 项、`test_rl_reproducible.py` 4 项，全部通过）。

### 9.2 M1 & M2：声明式任务引擎、避障规划、多视角防遮挡与 5 个物理 Benchmark

新增声明式任务引擎（`app/tasks/task_spec.py`：`TaskSpec` / `EpisodeTracker` / `TaskEvaluator` / `materialize_scene`）、静态工装障碍（`FixtureSpec` 与机械臂-障碍物碰撞分类）、Bi-RRT-Connect 避障规划（`/api/plan/collision_free`）、多视角防遮挡检测（`/api/vision/detect_multiview`）与 5 个新预设场景，实测 5 个新增物理 Benchmark **5/5 全部通过**：

| Benchmark 任务 | 场景预设 | 实测结果 | 关键物理指标 |
| --- | --- | --- | --- |
| `occluded_grasp` | `clutter_occluded` | ✅ 通过 | 多视角防遮挡定位与抓取，误差 **3.7 mm**，障碍碰撞 **0** |
| `obstacle_pick_place` | `obstacle_transport` | ✅ 通过 | 越障搬运放置误差 **6.0 mm**，障碍碰撞 **0** |
| `color_sorting` | `sorting` | ✅ 通过 | 四色目标区分类 **4/4**，障碍碰撞 **0** |
| `peg_insertion` | `peg_insertion` | ✅ 通过 | XY 误差 **4.5 mm**，轴线倾角 **0.0°** |
| `push_goal` | `push_goal` | ✅ 通过 | 推至目标区误差 **14.3 mm**，物体峰值高度 **20.3 mm**（全程未抬离桌面） |

### 9.3 M3：BC v2 真实 MuJoCo 闭环验证

- **批量专家示教采集**（`app/learning/demo_collector.py`，经 `TaskEvaluator` 严格检验）：`pick_place` **40/40（100%，4.55 s）**、`push_goal` **5/5（100%，0.74 s）**、`obstacle_pick_place` **5/5（100%，0.74 s）**。
- **BC v2 闭环评测**（40 条随机化示教 `seeds 0..39` 训练 80 epochs，未见测试种子 `200..219` 共 20 回合，子步线性插值 + `TaskEvaluator` 严格判定）：
  - 10 Hz `RECOMMENDED_BC_CONFIG`（CPU 训练 11.1 s）：**20/20（100%）**，平均 **31.9 步**，落位误差 **1.1–23.4 mm**（中位约 5.5 mm，阈值 45 mm）。
  - 20 Hz `stride=1`（CPU 训练 18.3 s）：**20/20（100%）**，平均 **60.25 步**。
- 回归测试：`pytest tests/test_bc_closed_loop.py -v` **4/4 passed**（16.92 s），覆盖 32/38 维对齐、按回合切分、3 任务批量采集、32 条示教现训并在 10 个未见种子上达标（≥70%）及 REST 全链路。

### 9.4 M4A：PPO `reach` & `push` 固定双种子实训复测与 `rl_play`

- 底层修复：GAE 严格区分 `terminated` 与 `truncated`（超时截断按真实末态自举且不跨回合泄漏优势）、`RunningMeanStd` 在线观测归一化及 v2 检查点序列化、固定 `eval_seed` 逐回合确定性评估。
- `push` 环境重构：闭合指同步重置（`qpos/qvel/ctrl` + `mj_forward`）、v2 25 维相对几何观测（含 `p_behind - tcp`、单位推向与前后投影）、桌面 Z 带 `[46, 105]` mm 贴面背后推点（`32 mm`）3D 势能塑形 + 防悬停惩罚、`action_mode="ee_delta"`（3 维 TCP 增量经 6D 雅可比 DLS 映射到真实 `data.ctrl[:6]`）。
- **固定双种子 CPU 实测（每种子按固定 `eval_seed` 评估 20 个未见回合，并校验 `load_policy` 重载结果一致）**：

| 任务 | 训练配置 | 训练种子 | 训练耗时 (CPU) | 固定 `eval_seed` 成功率 (20 回合) | 重载复测成功率 | 平均终末误差 | 平均回合步数 | 验收目标 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `reach` | `RECOMMENDED_CONFIGS["reach"]`（300 updates, `joint_delta`, `v2`, `obs_rms`） | `seed=0` | 88.8 s | **100.0%（20/20）** | **100.0%** | 17.5 mm | 32.6 | ≥ 90% ✅ |
| `reach` | 同上 | `seed=1` | 83.4 s | **100.0%（20/20）** | **100.0%** | 17.1 mm | 33.2 | ≥ 90% ✅ |
| `push` | `RECOMMENDED_CONFIGS["push"]`（250 updates, `ee_delta`, `v2`, `behind_3d`, `obs_rms`） | `seed=0` | 198.5 s | **85.0%（17/20）** | **85.0%** | 34.1 mm | 50.1 | ≥ 75% ✅ |
| `push` | 同上 | `seed=1` | 190.4 s | **80.0%（16/20）** | **80.0%** | 46.9 mm | 39.0 | ≥ 75% ✅ |

- **实时仿真演示（`Laboratory.rl_play`，同一实例内先跑 `push` 5 回合紧接跑 `reach` 5 回合）**：
  - `push`（`seeds 2000..2004`）：**5/5（100%）**，物体距目标区 **10.7–29.3 mm**（18–45 步）；
  - `reach`（`seeds 1000..1004`）：**5/5（100%）**，末端误差 **16.7–19.2 mm**（6–35 步，含夹爪张开同步修复）。
- 回归测试：`pytest tests/test_rl_reproducible.py -v` **4/4 passed**（5.37 s）。

### 9.5 M4B：Godot 客户端联动与无头验收

- 更新 `GodotClient/render/scene_graph_renderer.gd`（多色目标区与标签着色）、`GodotClient/ui/scene_editor.gd`（声明式任务进度显示与按种子重置 `/api/task/reset`）、`GodotClient/tabs/train_tab.gd`（专家批量采集、BC v2 选项、`/api/models/{id}/eval` 多回合闭环评测与 RL `reach/push` 实机演示）。
- 离线无头验证：`render_v2_smoke.tscn` 输出 `RENDER_V2_SMOKE integration=false failures=0`；`EAI_TAB_CYCLE=1` 11 页轮切退出码 `0`（0 条 `SCRIPT ERROR` / `Parse Error`）。
- 在线集成无头验证（`main.py --port 8789 --scene sorting`）：`EAI_TAB_CYCLE=1` 11 页 `connected=true` 全程 0 报错；`EAI_RENDER_INTEGRATION=1` 输出 `RENDER_V2_SMOKE integration=true failures=0`。

### 9.6 实机手动测试核查与 10 项联调缺陷修复回归

针对用户真实运行前后端联调发现的 10 项问题（P0×2、P1×4、P2×4）完成定向修复并补充回归测试：
- **P0 修复**：修复 `Laboratory.rl_play("push")` 调用不存在方法 `self.load_scene` 的 500 崩溃（改为 `self.load_preset("push_goal")`）；修复 `GodotClient/tabs/train_tab.gd` 中 `_eval_rl` / `_play_rl` 误用 `r.get("result", {})` 解包 `ApiUtil.post` 导致结果恒显示 `0% / 0 步` 的问题（改为 `not bool(r.get("ok", false))` + `ApiUtil.result_of(r)`）。
- **P1 修复**：`model_infer` 在任务已处于 `satisfied=True` 或物体掉落时自动重置（避免刚跑完评测/示教后 5 步 0 位移假成功），默认步数调至 80 步；WS `state` 实时附带 `task_eval`；`reset_task` 热更新目标区与 `rl_play("push")` 随机目标区后递增 `scene_revision` 并推送 `scene_model`；`scene_graph_renderer.gd` 跳过与 `scene.zones` 重叠的 `zone_*` 静态体消除双层渲染发暗/闪烁。
- **P2 修复**：`train_tab.gd` 修正 `collect_count_spin`（默认 32、步进 1）与 `epochs_spin`（步进 1）量化偏移、示教列表改用限高滚动容器、RL 模型卡改显示评估成功率/回报/误差、顶部 RL 按钮按所选任务筛选最新模型并按任务选 `eval_seed` 与默认步数上限；`rl_play("reach")` 改用纳秒级种子、要求目标距当前 TCP ≥ 0.10 m 并在实时模式下短暂保留目标球；`data_tab.gd` 对嵌套 `metrics.task_eval` 格式化摘要并开启自动换行。
- **复测结果**：全量 `pytest tests -q` **183 passed, 0 failed in 81.87s**（覆盖全部新增回归）；Godot 离线/在线 `render_v2_smoke.tscn` 均为 `failures=0`（含 `zone_0` 去重断言），在线 `EAI_TAB_CYCLE=1` 11 页轮切 `connected=true` 全程 0 脚本错误。
