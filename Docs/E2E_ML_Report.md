# 具身智能实验室 · ML 全链路 E2E 验收报告

> 链路：**示教 → 训练 → 模型 → 推理 → 回放**（真实 MuJoCo 4.0.1 物理 + 真实 PyTorch 2.15.0 CPU 训练）
> 验收人：ML 流水线验收工程师（独立端口后端，不接触用户实例 127.0.0.1:8765）
> 报告时间：2026-11-20 00:26（Asia/Shanghai）
> 脚本：`PythonBackend/tests/it_ml_e2e.py`（本次唯一新增代码，未修改 `app/` 下任何文件）

---

## 一、结论摘要

**最终一轮验收（00:24:31 起，端口 8797，退出码 0）9/9 步全部通过，链路端到端可用。**
其中"推理是否把物体搬动"这一项**如实为失败**（`success=false`，物体位移 0.0 m），因此 `first_model_inference` 勋章未获得——这与后端判定逻辑（位移 > 3 cm 才算成功）一致，不是接口故障。

| # | 步骤 | 结果 | 关键真实数据 |
|---|---|---|---|
| 1 | 场景切 `pick_place` + `home` | ✅ | 物体 red_cube @ (0.46, 0, 0.02)；home 后 TCP (0.3620, 0.0000, 0.0564) |
| 2 | 示教采集（视觉抓取→搬运→放置） | ✅ | **demo id=6，2689 帧，26.88 s，1 974 070 字节**；抓取抬升 0.0974 m；落位误差 3.1 mm |
| 3 | 示教文件结构校验 | ✅ | 2691 行 = header 1 + frame 2689 + footer 1；字段/维度全部符合 |
| 4 | 行为克隆训练（8 epoch） | ✅ | **run_id=8**，train_loss 8.30e-02→**3.67e-05**，val_loss 6.58e-03→**3.96e-04**，耗时 4.23 s |
| 5 | 模型落库 / 加载 / 闭环推理 | ✅ | **model_id=6**，`Data\models\bc_20261120_002511.pt`(289 511 B)，obs_dim=13 / act_dim=7；推理 60 步 6.04 s，**success=false，位移 0.0 m** |
| 6 | 回放帧校验 | ✅ | **replay id=6**，60 帧；取 50 帧字段齐全；随机抽查第 2 帧 q 长度 6、bodies 16 |
| 7 | 勋章与科研数据落库 | ✅ | 已获得 14/18；训练记录 run 8=done、curve 8 轮；benchmark id=27 |
| 8 | 后端重启后 SQLite 持久化 | ✅ | 重启前后 uptime 43.47 s → 0.36 s；demo/model/run/replay/勋章全部留存，文件均在磁盘 |

**勋章**：`first_demo`、`first_bc_train`、`first_model_load` 均已获得（**授予时间早于本轮正式验收**，见 §四「环境侧问题 E3」），`first_model_inference` **未获得**（推理未成功，符合条件）。

**发现的问题**：1 个曾阻断全链路的 P0（`/api/training/commit` 永远 `saved=false`，已由另一并行会话在 `app/lab.py` 修掉，本轮回归通过）、1 个仍存在的 P1（推理期间场景被重建时 `object_displacement` 静默变空）、1 个曾存在的 P1（推理时物理不推进，`step_once()` 未带 `force=True`，已被修掉）、4 个 P2/P3（B4 响应包装不一致、B5 模型元数据缺失、B6 BC 策略完不成任务、B7 动作保持时长与训练不一致）。详见 §四。

---

## 二、运行环境与执行方式

### 2.1 代码版本（本轮验收实际加载的进程）

脚本在开跑前后各抓一次 `PythonBackend/app/**/*.py` 的 mtime，本轮两次一致（`code_changed_during_run=[]`），即下面的版本就是被验收的版本：

| 文件 | mtime | 备注 |
|---|---|---|
| `app/api/server.py` | 2026-11-20 00:02:20 | REST 入口 |
| `app/lab.py` | 2026-11-20 **00:21:54** | 训练/模型/推理门面（含 commit 修复） |
| `app/learning/trainer.py` | 2026-11-19 23:27:54 | BCTrainer（`status()` **不含** `result` 键，只有 `model_path`） |
| `app/learning/dataset.py` | 2026-11-20 00:12:48 | 示教解析/切分/归一化 |
| `app/learning/inference.py` | 2026-11-19 23:38:51 | PolicyRunner |
| `app/demonstration/recorder.py` | 2026-11-19 23:43:50 | 示教录制（100 Hz tick） |
| `app/replay/store.py` | 2026-11-19 23:24:22 | 回放 jsonl.gz 读写 |
| `app/data/db.py` | 2026-11-19 23:23:24 | SQLite（WAL） |
| `app/simulation/simulator.py` | 2026-11-20 00:04:23 | MuJoCo 快照 |
| `app/tasks/benchmark.py` | 2026-11-20 00:18:54 | Benchmark |

> ⚠️ **环境事实**：验收期间 `app/` 源码被**另一个并行会话**持续修改（`lab.py` 00:15:51→00:21:54、`dataset.py` 00:12:48、`benchmark.py` 00:14:11→00:18:54、`server.py` 00:02:20）。我本人没有改动 `app/` 任何文件。这也解释了为什么：同一个 `POST /api/training/commit` 在 00:18（旧进程=旧代码）失败、在 00:24（新进程=新代码）成功。

### 2.2 端口与进程管理

* 任务书指定 **8791**。实际过程：
  * 第 1 轮（00:17:44，8791）：采用的后端进程启动于 00:05:56，进程内是**旧版 lab.py**（commit bug 仍在）→ 训练完成但提交失败。
  * 第 2 轮（00:19:53，8791）：新进程、新代码，链路首次打通到推理，但推理过程中**场景被外部客户端重建**（对象 id 变化），且回放接口包装问题导致脚本误判 → 该轮数据只作为缺陷证据使用。
  * 第 3 轮（00:22:32，8791）：示教第 10.76 s 时后端被**外部 taskkill**（`ConnectionResetError [WinError 10054]`，随后 `/api/health` 拒绝连接 `[WinError 10061]`）。原因是另一并行验收会话同样在 8791 上起停后端（其后端随后出现在 8795）。
  * **最终轮（00:24:31，隔离端口 8797）**：clean run，9/9 通过，退出码 0。
* 脚本自管后端生命周期：端口空闲则 `subprocess` 启动；被占用则接管；重启验证时先按「监听端口 → PID → 命令行必须含 `main.py` 且含目标端口」核对，再 `taskkill /PID <pid> /T /F`；结束时停止。**脚本硬拒绝 `http://127.0.0.1:8765`**（`FORBIDDEN_BASE`），全程未向用户实例发过一个请求。
* 后端日志：`Data/logs/it_ml_e2e_backend_1.log`、`it_ml_e2e_backend_2.log`。

### 2.3 证据文件（本次真实产出）

| 文件 | 内容 |
|---|---|
| `Data/logs/it_ml_e2e_result.json` | 全量结构化证据（每步返回值、轮询时间线、loss 曲线、勋章、持久化、代码快照） |
| `Data/logs/it_ml_e2e_tables.md` | 报告用表格（数值与 JSON 完全一致，本报告表格即来源于此） |
| `Data/logs/it_ml_e2e_backend_1.log` / `_2.log` | 后端进程的 stderr（实测只落了一条 GLFW 告警，见 E4）；结构化日志在 SQLite `logs` 表 |
| `Data/demonstrations/demo_20261120_002506.jsonl.gz` | 本轮示教数据（1 974 070 字节） |
| `Data/models/bc_20261120_002511.pt` | 本轮模型（289 511 字节） |
| `Data/runs/replay_20261120_002518_60f.jsonl.gz` | 本轮推理回放（60 帧） |
| `Data/database/eai_lab.sqlite3`（WAL） | SQLite 落库结果 |

---

## 三、分步真实结果

### 3.1 步骤 1：场景切换与复位

```
POST /api/scene/preset {"name": "pick_place"}
  → name=pick_place，objects=[red_cube @ (0.46, 0, 0.02)]，zones=[place_zone @ (0.32,-0.20,0.001) r=0.06]
POST /api/robot/home → label=回到初始位姿，轨迹时长 0.35 s
复位后关节 q = [0.0000, 0.9062, 2.0006, 0.0000, 0.2400, 0.0000] rad
复位后 TCP   = [0.3620, 0.0000, 0.0564] m，夹爪开口 56.0 mm
```

### 3.2 步骤 2：示教采集（真实抓取-搬运-放置）

`POST /api/demos/start {"task":"pick_place","meta":{"operator":"PythonBackend/tests/it_ml_e2e.py",...}}` 之后依次执行**真实动作**（每一步都等 MuJoCo 真的走完）：

| 时刻 (s) | 累计帧数 | 动作 | 说明 |
|---|---|---|---|
| 0.00 | 0 | 开始录制 | 100 Hz tick 逐帧记录 |
| 11.39 | 1079 | `robot.vision_pick(color="red", shape="cube")` | 检测→深度定位→IK→接近→夹紧→抬升 |
| 12.89 | 1229 | `move_l` 抬升到 z=0.20 | 工具轴朝下 |
| 17.68 | 1692 | `move_l` 搬运到放置区上方 (0.32, −0.20) | |
| 23.74 | 2268 | `move_l` 下降到释放高度 z=0.045 | |
| 24.10 | 2303 | `gripper.open()` | 释放物体 |
| 27.98 | 2684 | `move_l` 抬升到 z=0.16 | |
| — | 2689 | `POST /api/demos/stop {"success": true}` | 落库 |

**抓取证据（`grasp_check`）**：`contact=true, object_ids=["ab75774a2c"], force_n=6.492, lifted=true, lift_m=0.0974`，log=`["已到达目标上方","已下降到抓取高度","已抬升"]`。

**物体位置轨迹**：抓取前 `(0.4600, 0.0000, 0.0200)` → 抬起后 `(0.4542, 0.0000, 0.1160)` → 放下后 `(0.3169, −0.2004, 0.0200)`；相对放置区中心 (0.32, −0.20) 误差约 **3.1 mm**（放置半径 0.06 m）。

**示教记录（真实返回值）**

| 项目 | 值 |
|---|---|
| demo id | **6** |
| 名称 | `demo_20261120_002506` |
| 任务 | `pick_place` |
| 帧数 | **2689**（≥ 300 要求，实测约 100.04 帧/秒） |
| 仿真时长 | **26.88 s**（墙钟 29.27 s，含 HTTP 往返） |
| 文件 | `Data\demonstrations\demo_20261120_002506.jsonl.gz` |
| 文件大小 | 1 974 070 字节 |
| success | true |
| `/api/demos` 复查 | id=6 存在，n_frames=2689，success=1 |

### 3.3 步骤 3：示教文件结构校验

gzip 解压后共 **2691 行**（header 1 + frame 2689 + footer 1）。

**第 1 行 header**
```json
{"type": "header", "name": "demo_20261120_002506", "task": "pick_place",
 "created_at": 1795105506.542, "robot": {"joints": ["J1","J2","J3","J4","J5","J6"]},
 "scene": {"name": "pick_place", "objects": [{"name": "red_cube", ...}]},
 "meta": {"operator": "PythonBackend/tests/it_ml_e2e.py", "purpose": "ML 全链路验收：视觉抓取→搬运→放置"},
 "n_hint": 2689}
```

**第 2 行 frame（真实数值）**
```json
{"type": "frame", "t": 0.01,
 "q":  [0.0000, 0.9079, 2.0007, 0.0000, 0.2400, 0.0000],
 "qd": [0.0000, 0.0156, 0.0015, 0.0000, -0.0000, 0.0000],
 "tcp": {"pos": [0.3615, 0.0000, 0.0557], "quat": [-0.0035, 0.0000, 1.0000, 0.0000],
         "euler": [3.1416, -0.0070, 3.1416]},
 "gripper": 0.05599809860090189,
 "action_q": [0.0000, 0.9044, 2.0004, 0.0000, 0.2400, 0.0000],
 "action_gripper": 0.05599809860090189,
 "objects": [{"id": "ab75774a2c", "pos": [0.4600, 0.0000, 0.0200], "quat": [...]}],
 "bodies": [16 项：table / leg_-1_-1 / leg_-1_1 / ...]}
```

**最后 1 行 footer**
```json
{"type": "footer", "success": true, "n": 2689, "duration_s": 26.88}
```

**校验结果（全部通过）**

| 校验项 | 结果 |
|---|---|
| 第 1 行为 `type=header`，含 `task/created_at/scene/robot/n_hint` | ✅ |
| `header.robot.joints` = 6 个关节名 | ✅ |
| 最后 1 行为 `type=footer`，`success=true` | ✅ |
| `footer.n` 与接口 `n_frames` 一致（2689） | ✅ |
| frame 含 `t/q/qd/tcp/gripper/action_q/action_gripper/objects/bodies` | ✅ 9/9 |
| 维度：q=6、qd=6、action_q=6、tcp.pos=3、tcp.quat=4、tcp.euler=3、objects=1、bodies=16 | ✅ |
| `gripper`、`action_gripper` 为数值 | ✅ |

**示教数据统计（从上述文件直接计算）**

| 统计项 | 值 |
|---|---|
| `\|action_q − q\|` 均值 / 最大 | **0.00190 rad / 0.00492 rad** |
| 准静止帧（相邻帧 max\|Δq\| < 1e−3） | 1926 / 2689 = **71.6 %** |
| gripper 开口范围 | 0.0211 – 0.0560 m |
| TCP 范围 | x 0.317–0.455，y −0.200–0.003，z 0.038–0.198 m |
| 物体 z 范围 / 抬升帧数 / 末帧 z | 0.0189–0.1800 m / 1323 帧（>0.05 m）/ 0.0200 m |
| 首帧 q / 末帧 q | `[0, 0.908, 2.001, 0, 0.240, 0]` / `[-0.556, 0.643, 1.995, -0.016, 0.540, -0.543]` |

> 这组数字在 §4 B6 中用于解释"为什么 BC 策略闭环推理不能完成任务"。

### 3.4 步骤 4：行为克隆训练

```
POST /api/training/start {"demo_ids":[6], "config":{"epochs":8,"batch_size":64,"lr":0.001}}
  → run_id=8, demo_count=1,
    config={"epochs":8,"batch_size":64,"lr":0.001,"val_ratio":0.2,"hidden":[256,256],"seed":0}
GET /api/training/status 每 0.5 s 轮询 → 9 次
  "running" → "done（训练完成：8/8 轮，模型已保存到 ...bc_20261120_002511.pt）"
```

**真实 loss 曲线（每个 epoch 都来自真实前向/反向/优化器更新）**

| epoch | train_loss | val_loss |
|---|---|---|
| 1 | 0.083040 | 0.006577 |
| 2 | 0.005539 | 0.001039 |
| 3 | 0.001457 | 0.000857 |
| 4 | 0.000422 | 0.000817 |
| 5 | 0.000137 | 0.000660 |
| 6 | 0.000066 | 0.000500 |
| 7 | 0.000045 | 0.000427 |
| 8 | 0.000037 | 0.000396 |

| 训练元数据 | 值 |
|---|---|
| 耗时 | 墙钟 **4.23 s**，后端自计 **3.812 s** |
| 样本 | n_train=**2151**，n_val=**538**，n_episodes=**1** |
| obs_dim / act_dim | 13 / 7 |
| device | cpu |
| 提交 | `POST /api/training/commit` → `saved=true, model_id=6` |

> val 集是**同一条示教的后 20 % 帧**（单 episode 走 `split_train_val` 的顺序切分退化分支），所以 val_loss 只反映"示教尾段（搬运/放置）"的拟合，不代表泛化能力。

### 3.5 步骤 5：模型记录、加载与闭环推理

```
GET /api/models
  → id=6, name=bc_20261120_002511, kind=bc, epochs=8,
    train_loss=3.6671531670655664e-05, val_loss=0.0003960438596983146
    path=Data\models\bc_20261120_002511.pt（289 511 字节，exists=true）
    meta={n_train:2151, n_val:538, demo_ids:[]}   ← obs_dim/act_dim 为 None（见 §4 B5）
POST /api/models/6/load → obs_dim=13, act_dim=7, val_loss=0.000396...
推理前场景物体：[("ab75774a2c", (0.3169, -0.2004, 0.0200))]
POST /api/models/6/infer {"steps":60, "hz":10.0}
  → steps=60, success=false, elapsed_s=6.0412（客户端墙钟 6.07 s）
    object_displacement={"ab75774a2c": 0.0} m
    replay={"id":6, "path":"...replay_20261120_002518_60f.jsonl.gz", "n_frames":60}
```

推理协议（如实记录）：**不做场景复位**，直接以"示教末态"为初始状态，策略在 6 s 内真实推进 60 个 10 Hz 决策步（每步 `apply_direct` 写执行器 + `decimation` 次 `mj_step(force=True)`）。

结果：机械臂确实被策略驱动了（60 步内关节最大变化 **0.534 rad**，TCP 从 (0.3236, −0.2006, 0.1601) 移到 (0.4399, −0.0078, 0.1624)），但物体**一动不动**（0.0 m），因此 `success=false`，`first_model_inference` 未授予。

### 3.6 步骤 6：回放校验

```
GET /api/replays → id=6, name="策略推理 bc_20261120_002511", n_frames=60,
                   meta={model_id:6, success:false, steps:60, hz:10.0}
GET /api/replays/6/frames?start=0&count=50
  → 返回 50 帧，total=60，字段齐全 [t,q,qd,tcp,gripper,action_q,action_gripper,objects,bodies]
    首帧 t=0.002 q=[-0.5525, 0.6331, 1.9880, -0.0165, 0.5313, -0.5389]
         tcp.pos=(0.3236, -0.2006, 0.1601)
         objects=[("ab75774a2c", (0.3169, -0.2004, 0.0200))]
         bodies=16（帧内另有 obs / model_action 字段）
随机抽查第 2 帧：q 长度=6，bodies=16，objects=1，action_q 长度=6   ✅
```

**回放诊断**（由帧序列计算）：

| 项 | 值 |
|---|---|
| `\|action_q − q\|` 均值 / 最大 | 0.007344 / 0.038024 rad |
| 60 步内关节最大位移 | 0.533941 rad |
| TCP 起点 → 终点 | (0.3236, −0.2006, 0.1601) → (0.4399, −0.0078, 0.1624) |
| 物体 id 是否稳定 | 是（60 帧全为 `ab75774a2c`） |
| 帧内物体最大坐标变化 | **0.0 m** |

### 3.7 步骤 7：勋章与科研数据落库

```
GET /api/medals → earned 14/18
  first_demo             earned=true  awarded_at 2026-11-20 00:09:38  note="2681 帧"
  first_bc_train         earned=true  awarded_at 2026-11-20 00:12:37  note="val_loss=46735.66406"
  first_model_load       earned=true  awarded_at 2026-11-20 00:13:00  note="bc_20261120_001300"
  first_model_inference  earned=false （本轮推理 success=false）
GET /api/training/runs → run_id=8: status=done, curve=8 轮,
                         final_train_loss=3.6671531670655664e-05,
                         final_val_loss=0.0003960438596983146, model_id=6
GET /api/benchmarks → 共 27 条，其中 model_id=6 的 policy_inference 记录 1 条：
   id=27, success=0, duration_s=6.041，metrics={"displacement":{"ab75774a2c":1.35e-14},"model_id":6}
```

> 上表是**最终验收那一刻**的真实快照。此后为定位 B7 又做了一次 `record=false` 的 20 步推理测量，因此现在库里 `benchmarks` 共 28 条、`model_id=6` 的 policy_inference 记录为 2 条（新增 id=28，00:28:14，2.001 s；不产生回放）。

**勋章全量状态（14 已得 / 18）**：

| key | 名称 | 分类 | 获得时间 | 备注 |
|---|---|---|---|---|
| first_fk | 正运动学入门 | 基础工程 | 23:44:37 | |
| first_ik | 逆运动学入门 | 基础工程 | 23:44:37 | |
| first_robot_control | 初次操纵机械臂 | 基础工程 | 23:44:37 | |
| first_trajectory | 轨迹规划入门 | 基础工程 | 23:44:37 | |
| first_detect | 首次识别物体 | 机器视觉 | 23:44:53 | |
| first_depth_locate | 首次深度定位 | 机器视觉 | 23:47:30 | |
| first_grasp | 首次成功抓取 | 操作技术 | 23:47:40 | |
| first_vision_grasp | 首次视觉引导抓取 | 机器视觉 | 23:47:40 | |
| benchmark_record | 刷新 Benchmark 记录 | 科研突破 | 23:52:59 | single_grasp: 10.23 s |
| first_place | 首次精准放置 | 操作技术 | 23:53:46 | 误差 3.2 mm |
| high_precision | 高精度操作 | 科研突破 | 23:53:46 | precision_place 误差 3.2 mm |
| **first_demo** | 首次示教采集 | AI 研究 | **00:09:38** | 2681 帧（彩排记录，见 E3） |
| **first_bc_train** | 首次行为克隆训练 | AI 研究 | **00:12:37** | val_loss=46735.66406（并行会话） |
| **first_model_load** | 首次加载模型 | AI 研究 | **00:13:00** | bc_20261120_001300（并行会话） |
| *(first_model_inference)* | 首次模型推理任务 | AI 研究 | **未获得** | 需要推理 success=true |

> 勋章是**幂等、先到先得**的（`medals.key` 主键，已存在不再授予）。`Data/database` 被用户实例（8765）与多个验收后端共享，因此上表三条 AI 勋章的授予时间都早于本轮正式验收开始时间（00:24:31）——本轮只能验证"已获得"，不能声称"本轮授予"。

### 3.8 步骤 8：后端重启后的 SQLite 持久化

```
重启前后端 uptime = 43.47 s
已终止后端进程 pid=14776（命令行含 main.py 且含目标端口 8797，已核对）
后端已停止（/api/health 不可达）
已启动后端进程 pid=12132 → 重启完成：uptime=0.36 s，scene=basic
```

| 检查项 | 重启后结果 |
|---|---|
| `GET /api/demos` | 5 条；目标 demo **6 存在**（n_frames=2689，success=1，文件存在=true） |
| `GET /api/models` | 6 条；目标 model **6 存在**（path 存在，文件存在=true） |
| `GET /api/training/runs` | 8 条；目标 run **8 存在**（status=done，curve=8 轮，model_id=6） |
| `GET /api/replays` | 6 条；目标 replay **6 存在** |
| `GET /api/medals` | 14/18；`first_demo/first_bc_train/first_model_load` 仍为 true，`first_model_inference` 仍为 false，`awarded_at` 未变 |
| 磁盘文件 | `demo_20261120_002506.jsonl.gz`、`bc_20261120_002511.pt` 均存在 |

> 上表条数是**最终验收那一刻（00:25:25）**的快照；共享 DB 之后会被其它会话继续写入（00:28 已多出 demo 7 / run 9 / model 7），不影响本轮结论。

结论：**SQLite（WAL）+ 磁盘文件在"进程被 taskkill /F 后重启"的情况下数据完整**（重启后 uptime 归零，确属新进程）。

---

## 四、发现的问题

### B1（P0，曾阻断全链路；已由并行会话修复，本轮回归通过）

**`POST /api/training/commit` 永远返回 `saved=false`，训练成果无法落库。**

* **现象（00:18:20，旧版代码进程）**：
  ```json
  {"saved": false,
   "status": {"state": "done", "epoch": 8, "epochs": 8,
              "train_loss": 0.00010680802473067414,
              "val_loss": 0.01071012535546967,
              "curve": [ ... 8 轮 ... ],
              "message": "训练完成：8/8 轮，模型已保存到 ...bc_20261120_001817.pt",
              "model_path": "...\\Data\\models\\bc_20261120_001817.pt"}}
  ```
* **后果（真实可查）**：
  * 模型文件已生成（`Data\models\bc_20261120_001817.pt`，289 511 字节），但 `models` 表**没有对应行** → 无法 `load` / `infer` / 回放，`first_bc_train` 不授予；
  * `training_runs` 里 **id=5 永久停在 `status=running`、`ended_at=NULL`、`model_id=NULL`**（现在仍在库里）；
  * 后续 5/6/7 步全部无法进行。
* **定位（旧代码）**：`app/lab.py::training_commit` 从 `self._trainer.status()` 里取 `st.get("result")`，但 `BCTrainer.status()` **不返回 `result` 键**（`app/learning/trainer.py:265-285`），结果在 `BCTrainer.result()` 里；模型路径实际在 `status["model_path"]`。所以 `model_path` 恒为 None → 早退 `{"saved": False, ...}`。
* **另一处不一致**：`training_commit` 的 docstring 写"（由 API 层在 poll 到 done 时调用）"，但 `app/api/server.py` 的 `GET /api/training/status` 只返回状态、**从不调用 commit**。即"轮询到 done 自动落库"的设计意图在 API 层没有接线。
* **当前状态**：`app/lab.py` 于 00:15:51 / 00:21:54 被**另一并行会话**改动（改为 `result = self._trainer.result() or {}`，回退 `st.get("model_path")`，无模型时抛 `LabError(no_model)`）。本轮（00:24:31，新进程）用同一条命令序列回归：`commit → saved=true, model_id=6`，`training_runs.id=8 → done`。
* **建议**：
  1. 在 `tests/` 里补一条 API 级回归：`training/start → 轮询 done → training/commit` 断言 `saved=true` 且 `models` 表新增行；
  2. commit 幂等性：重复 POST 会重复插入 `models` 行（未验证，见 §五）；
  3. 失败/未提交的训练应把 `training_runs` 置为 `failed/aborted` 并写 `error`，不要永久停在 `running`。

### B2（P1，仍存在）推理期间物体集合变化时，`object_displacement` 静默变空

* **现象（00:20:40，model 4）**：
  ```json
  "object_displacement": {},   "success": false
  ```
  而回放帧显示推理开始时场景里有 1 个物体（id `2f7e6f87e4`）。
* **根因**：`app/lab.py::model_infer` 用 `init_objects` / `final_objects` 两个快照按 **object_id** 求交集：
  `moved = {oid: ... for oid in init_objects if oid in final_objects}`。
  该次推理进行到第 **52/60 帧**时，场景被外部客户端 `POST /api/scene/preset` 重建（对象 id 变成 `459ed92270`，位置回到 (0.46, 0, 0.02)），前后 id 不重合 → 交集成空集 → `{}`；`success = any(...)` 恒 False。
* **证据**：`replay_20261120_002040_60f.jsonl.gz` 第 0–51 帧 objects 全为 `2f7e6f87e4`，第 52 帧起变为 `459ed92270`；`benchmarks` id=25 的 `metrics.displacement={}`；后端 `logs` 表 00:20:39 有 `加载场景预设 pick_place`（不是我发的，我本轮只在 00:20:00 发过一次）。
* **影响**：无法区分"物体没动"和"统计失效"；benchmark 指标失真。
* **建议**：按 `name` 对齐并显式给出 `missing`/`rebuilt` 标记；或推理期间对场景变更加锁/拒绝（`load_preset` 在 infer 进行中返回 409）。

### B3（P1，曾存在；已修复）推理时物理根本没有推进

* **旧代码**：`sim.set_paused(True)` 之后调用 `sim.step_once()`（默认 `force=False`，`app/simulation/simulator.py:220-227` 在 `paused` 时直接 return），因此推理"循环 60 次但物理一步没走"，策略动作只写进执行器、机械臂不动。
* **证据**：并行会话 00:13:04 / 00:13:28 的两次推理（40 步 @10 Hz，benchmark 记录耗时 4.01 s / 4.00 s）位移**恰好为 0.0**（浮点全零），与"物理未推进"一致；当前 `app/lab.py` 已改为 `sim.step_once(force=True)`，本轮 60 步耗时 6.04 s、关节真实变化 0.534 rad。
* **证据等级**：旧代码阅读 + 并行会话旁证。我的第 1 轮断在 B1、第 2 轮被 B2 干扰，因此**没有**在旧版进程上直接复现这一条。

### B4（P2）`GET /api/replays/{id}/frames` 返回 `{"ok":true,"result":...}` 包装，与其它 GET 不一致

* `GET /api/demos`、`/api/models`、`/api/training/runs`、`/api/medals`、`/api/replays` 都直接返回裸结构；只有 `/api/replays/{id}/frames`（以及 `/api/vision/*`）走 `_ok()` 包装。
* **实际踩坑**：我的脚本第一版按裸结构取 `page["frames"]` → `None` → 误判"回放前 50 帧为空"（该轮因此记了一个假失败）。客户端必须对这两个端点特殊处理。
* **建议**：统一响应包装，或在 `Docs/API.md` 明确标注哪些端点带包装。

### B5（P2）`models.meta` 缺 `obs_dim`/`act_dim`，且 `demo_ids` 恒为空

* **现象**：`GET /api/models` → `meta={"n_train":2151,"n_val":538,"demo_ids":[]}`，`obs_dim=None`、`act_dim=None`；而 `POST /api/models/6/load` 能返回 `obs_dim=13, act_dim=7`。
* **定位**：`training_commit` 里 `"demo_ids": getattr(self._trainer, "demo_ids", [])` —— `BCTrainer` 只有 `demo_paths`，没有 `demo_ids`，所以永远是 `[]`；`obs_dim/act_dim` 在 `result` 里但没写进 meta。
* **影响**：模型 → 示教的数据集溯源断了（"这个模型是哪几条示教训出来的"无法回答）。
* **建议**：`demo_ids` 用 `training_commit` 的入参（`lab.training_start` 的 `demo_ids`）落库；meta 里补 `obs_dim/act_dim`。

### B6（P3，算法/数据层结论，不是接口 bug）8 epoch 单条示教的 BC 策略闭环推理无法完成任务

* **事实**：`success=false`，物体位移 0.0 m；60 步内机械臂确实在动（关节最大变化 0.534 rad），TCP 从放置区上方 (0.3236, −0.2006, 0.1601) 扫回 home 一侧 (0.4399, −0.0078, 0.1624)，**始终没碰到**放在 (0.32, −0.20) 的立方体。
* **可解释的原因**（均有数据支撑）：
  1. **动作标签与观测同刻**：录制器写 `action_q = sim.current_targets()`（同一 tick 的执行器目标），实测示教里 `|action_q − q|` 只有 **0.0019 rad（max 0.0049）** → BC 学到的近似是"目标 = 当前状态"的恒等映射 + 一点点前馈，闭环时只会小步漂移；
  2. **观测里没有物体/目标信息**：13 维 = q(6)+tcp.pos(3)+tcp.euler(3)+gripper(1)，策略无法知道自己相对立方体的位置，也就无法纠错；
  3. **单条示教 + 顺序切分**：val 集只是同一条示教的尾段（2151/538），val_loss 不能说明泛化；
  4. 示教中 **71.6 % 的帧是准静止**（抓取阶段速度限幅导致），"停留"样本占主导，策略更容易学到"保持/回退到平均姿态"。
* **建议**：多条示教 + 打乱/分组切分；观测加入物体与目标的相对位姿；动作改成"下一控制周期的目标"或关节增量；训练足够多 epoch 后按多 episode 统计成功率，而不是单次 60 步。

### B7（P3）推理时"一个策略动作"保持的仿真时长与录制/训练不一致

* **代码**：`Simulator.decimation = round((1/control_hz)/physics_dt) = round(0.01/0.002) = 5`（`app/simulation/simulator.py:80`）；一次 `step_once()` 已推进 `decimation=5` 个物理步；而 `model_infer` 对**每个动作**调用 `sim.step_once(force=True)` **5 次**（`app/lab.py:758-759`）→ 每个动作推进 25 × 0.002 = **0.05 s** 仿真时间。
* **实测（00:28:14，model 6，`{steps:20, hz:10, record:false}`，benchmark id=28）**：
  `/api/state.sim_time` 从 **0.0300 s → 1.0800 s**，即 **Δ=1.05 s / 20 步 = 0.0525 s 每步**（理论 0.05 s）；墙钟耗时 2.02 s → 推理期间**仿真只以约 0.5 倍实时推进**。
* **对照**：示教录制与训练是 100 Hz，每个动作在仿真里只保持 **0.01 s**。因此推理时每个动作被多保持约 5 倍，而 10 Hz 的节奏又要求 0.1 s/动作——两边都不对齐。
* **影响**：策略闭环的动态与训练分布不同（再叠加 B6 的恒等映射问题），会放大状态漂移；同时"10 Hz、60 步"实际只覆盖约 3 s 仿真时间，不是 6 s。
* **附带**：推理回放帧里的 `t` 是**墙钟**相对时间（`time.time()-t0`），不是 `sim_time`，复盘时无法直接得到每步对应的仿真时刻，建议补 `sim_time` 字段。
* **建议**：把"动作保持时长"显式参数化（= 1/训练控制频率，或 = 1/推理 hz），并写进回放元数据。

### 环境侧问题（不是后端代码 bug，但直接影响验收）

**E1 并发的源码修改**：验收期间 `app/` 被另一会话反复改动（见 §2.1 的 mtime 表：`lab.py` 00:15:51→00:21:54、`dataset.py` 00:12:48、`benchmark.py` 00:18:54）。**同一个请求在不同时间点行为不同**，因此本报告所有结论都绑定"某一时刻的进程 + 源码快照"。第 1 轮验收（00:18）跑的是 00:05:56 启动的旧进程，这正是 B1 被观测到、而第 4 轮通过的原因。

**E2 端口 8791 被并行会话争用**：第 3 轮验收在示教第 10.76 s 时后端被外部 `taskkill`，脚本收到 `ConnectionResetError [WinError 10054]`，随后 `/api/health` 连接被拒（`[WinError 10061]`）；同一时段 8795 上出现另一后端，`logs` 表也有大量非我发起的 `加载场景预设` 记录。最终轮改用隔离端口 **8797** 才拿到干净数据（脚本 `--port/--base-url` 可参数化，默认仍是任务书的 8791）。

**E3 共享 SQLite 导致勋章归属不可复现**：`Data/database/eai_lab.sqlite3` 被用户实例（8765）和多个验收后端共享，勋章"先到先得"。
* `first_demo`（00:09:38，note "2681 帧"）是我在 00:09 做**动作彩排**时触发的一次真实录制（demo id=1，26.80 s / 2681 帧，彩排结束后按"非交付数据"删除，勋章行保留）；
* `first_bc_train`（00:12:37）/`first_model_load`（00:13:00）由并行会话的训练/加载触发；
* 因此本轮（00:24:31 起）对这三枚勋章**只能验证"已获得"**，不能声称"由本轮授予"。`first_model_inference` 仍未获得，与 `success=false` 一致。

**E4 观测到的两条工程细节（不影响结论）**：
* 后端进程 stdout 被 Python 块缓冲，`taskkill /F` 时缓冲区丢失，所以 `Data/logs/it_ml_e2e_backend_*.log` 几乎为空；**结构化日志实际写在 SQLite `logs` 表**（例如 `00:25:07 训练完成，模型已保存：...bc_20261120_002511.pt`）。建议后端以 `PYTHONUNBUFFERED=1`/`flush=True` 启动，或改用 `logging` 落文件。
* 后端启动时 stderr 有一条 `GLFWError: (65544) WGL: Failed to make context current: 请求的资源在使用中`（`glfw/__init__.py:917`）。本轮视觉链路（`/api/vision/pick`、`/api/vision/capture` 渲染 RGB-D）全程正常，判断为多后端/多进程争用 GL 上下文时的告警，未观察到功能影响。

---

## 五、未实现 / 未验证项

1. **`training/status` 自动 commit 未实现**（B1 附带）：docstring 声称"由 API 层在 poll 到 done 时调用"，`server.py` 并未接线，客户端必须显式 `POST /api/training/commit`。
2. **`training_commit` 幂等性未验证**：重复 POST 是否插入重复 `models` 行、是否重算 `training_runs` 未测。
3. **训练中断链路未验证**：`POST /api/training/stop` 后的 `state=stopped` 是否落库、`training_runs` 是否结束未测。
4. **失败的 commit 不会清理 `training_runs`**：库里 id=1、id=5 两条永久 `running` 的记录（来自两次失败的落库），没有任何接口能把它们置为失败/结束。
5. **多示教训练与分组切分未验证**：本轮按任务书只用 1 条示教，`split_train_val` 走顺序切分退化分支；多 episode 分组切分（含 val 至少 1 个 episode）没有跑过。
6. **推理成功率统计未做**：只有 1 次 60 步/10 Hz 的闭环推理；未做多 episode、多次重复的成功率评估，也未验证更长步数（默认 200 步）的耗时与漂移。
7. **推理中途场景变更的防护未实现**（B2）：目前不会拒绝/加锁，只会让位移统计变空。
8. **模型文件生命周期未验证**：删除/覆盖同一路径后 `load` 的行为、`models` 表与磁盘不一致时的报错路径未测。
9. **前端联调未覆盖**：本次只用 HTTP REST + `app/userapi/robotics_api.py`（RobotAPI），未涉及 Godot 客户端、WebSocket 推送、IDE 脚本运行器。
10. **性能未测**：低端模式下 100 Hz 录制可稳定跑满（实测 100.04 帧/秒），但 CPU 占用、并发多后端的影响未量化。

---

## 六、本次运行产生的数据（真实落库）

| 类型 | id | 归属 | 说明 |
|---|---|---|---|
| demonstration | **6** | 本轮最终验收 | 2689 帧 / 26.88 s / success |
| training_run | **8** | 本轮最终验收 | done，curve 8 轮，model_id=6 |
| model | **6** | 本轮最终验收 | `bc_20261120_002511.pt`，8 epoch |
| replay | **6** | 本轮最终验收 | 60 帧策略推理回放 |
| benchmark | **27** | 本轮最终验收 | policy_inference，success=0，6.041 s |
| benchmark | **28** | B7 定量测量 | 00:28:14，`steps=20, hz=10, record=false`，2.001 s，用于测 Δsim_time |
| demonstration | 3 / 4 / 5 | 我的前几轮尝试 | 2687 / 2696 / 2692 帧（用于迭代脚本与缺陷取证） |
| training_run | 5 / 6 / 7 | 我的前几轮尝试 | 5=卡在 running（B1 证据），6/7=done |
| model | 4 / 5 | 我的前几轮尝试 | 4=被 B2 污染的那次推理所用模型 |
| replay | 4 / 5 | 我的前几轮尝试 | 60 帧各一段 |
| 孤立文件 | — | 我的第 1 轮 | `Data\models\bc_20261120_001817.pt`（289 511 B，**无 DB 行**，B1 的直接证据） |
| demonstration / model / training_run / replay / benchmark | 2；1–3；1–4；1–3；17–19 等 | **并行会话** | 非本轮产物，未删除、未改动 |
| demonstration 7 / training_run 9 / model 7 | — | **并行会话（报告整理期间新增）** | 00:28 之后由另一会话写入，与本轮验收无关 |

> 说明：为让本轮证据可归属，我在 00:10 删除了彩排产生的 `demo id=1`（及其文件）；其余历史行（含并行会话的行）一律保留。表格是**报告定稿时**的库内快照（00:29），共享 DB 里可能继续出现并行会话的新行。

---

## 七、复现命令

```powershell
cd <项目根>
$env:PYTHONPATH = "PythonBackend"
$env:PYTHONIOENCODING = "utf-8"

# 推荐：隔离端口，脚本自管后端（启动 → 流程 → 重启验证 → 停止），不碰 8765
& "PythonBackend\.venv\Scripts\python.exe" PythonBackend\tests\it_ml_e2e.py `
    --port 8797 --base-url http://127.0.0.1:8797

# 任务书默认端口 8791（该端口被其它会话占用时会失败，请先确认 8791 空闲）
& "PythonBackend\.venv\Scripts\python.exe" PythonBackend\tests\it_ml_e2e.py
```

* 退出码 `0` = 9 个阶段全部通过；`1` = 有阶段失败（失败原因会写进 `Data/logs/it_ml_e2e_result.json` 的 `failures`）。
* 常用参数：`--min-frames`（默认 300）、`--epochs`（8）、`--batch-size`（64）、`--lr`（0.001）、`--infer-steps`（60）、`--infer-hz`（10）、`--keep-backend`（保留后端便于排查）。
* 脚本行为要点：拒绝 `127.0.0.1:8765`；按"端口 → PID → 命令行"核对后才 `taskkill`；每步失败只记错误并跳过依赖它的后续步骤，仍会完成勋章与持久化检查。

---

## 附录：本轮验收时间线（00:24:31 – 00:25:26，端口 8797）

| 时刻 | 事件 |
|---|---|
| 00:24:31 | 脚本启动，拒绝 8765，源码快照（lab.py 00:21:54） |
| 00:24:38 | 后端就绪（新进程，uptime 0.4 s） |
| 00:24:39 | 场景 → pick_place，home（TCP 0.3620, 0, 0.0564） |
| 00:25:06 | 示教录制结束：demo 6 / 2689 帧 / 26.88 s |
| 00:25:07 | 训练开始（run 8） |
| 00:25:12 | 训练完成（4.23 s），commit → model 6 |
| 00:25:18 | 推理完成：60 步 / 6.04 s / success=false；回放 6 落盘 |
| 00:25:19 | 回放帧校验通过（50 帧、随机第 2 帧） |
| 00:25:19 | 勋章/训练记录/benchmark 校验通过 |
| 00:25:20 | 停后端（taskkill，已核对命令行）→ 端口释放 |
| 00:25:25 | 重启后端（uptime 0.36 s）→ 四类数据 + 文件全部留存 |
| 00:25:26 | 停止后端，写证据文件，退出码 0 |
