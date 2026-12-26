# API 文档 · 具身智能实验室

后端：`PythonBackend/main.py`（FastAPI + WebSocket + MuJoCo + PyTorch）
默认地址：`http://127.0.0.1:8765`（仅回环，不对外网开放）
协议版本：`1.0`

---

## 1. 总览

| 通道 | 用途 |
| --- | --- |
| REST `/api/*` | 配置、查询、单次命令（同步返回） |
| WebSocket `/ws` | 高频状态推送（30 Hz）、日志、IDE 输出、训练进度、节点执行状态、勋章事件 |
| 用户脚本 `robotics_api` | 在 IDE 中写的 Python 通过该库调用 REST（`app/userapi/robotics_api.py`） |

统一返回约定：

```json
{ "ok": true, "result": { ... } }
{ "ok": false, "error": { "message": "中文错误说明", "code": "ik_failed", "detail": {...} } }
```

状态快照（`GET /api/state`）：

```json
{
  "sim_time": 12.34, "step": 1234, "paused": false,
  "joints": [{"name":"J1","pos":0.1,"vel":0.0,"target":0.1,"limit_min":-2.967,"limit_max":2.967}],
  "gripper": {"opening_m": 0.056, "command_m": 0.056},
  "tcp": {"pos":[0.36,0.0,0.06], "quat":[0,0,0,1], "euler":[3.14,0.0,3.14]},
  "objects": [{"id":"ab12","name":"red_cube","kind":"cube","color":"red","size":0.04,
               "pos":[0.42,-0.12,0.02],"quat":[1,0,0,0]}],
  "bodies": [{"name":"link2","pos":[...],"quat":[...]}],
  "collision": {"count":0,"pairs":[]},
  "grasp": {"contact":false,"object_ids":[],"force_n":0.0,"opening_m":0.056},
  "motion": {"kind":"idle","label":"","active":false,"progress":0.0,"done":true,"error":null},
  "grasp_check": null,
  "last_vision": null
}
```

单位：长度 **米**，角度 **弧度**（界面显示为毫米/度），时间 **秒**。

---

## 2. WebSocket `/ws`

### 2.1 服务端 → 客户端

| type | 说明 |
| --- | --- |
| `hello` | 连接建立后立即发送：协议版本、`protocol_v2: true`、`scene_revision`、机器人元数据、DisplayModel v2、设置 |
| `scene_model` | **v2 主动推送**：场景重建、热更新目标区或切换机器人时立即广播 `{type:"scene_model", v:"2.0", revision, data:{robot,display,cameras,scene,scene_revision}}` |
| `state` | 仿真状态快照（含 `scene_revision`、`server_ts`、`robot_profile`、`dof`、`task_eval`、可选 `debug.contacts` 与 `debug_markers`） |
| `debug` | **v2 调试标记更新**：`{type:"debug", v:"2.0", data:{type:"debug", markers:{trajectory?, rl_target?}, ts}}` |
| `settings` | **v2 设置变更广播**：`POST /api/settings` 后推送 `{low_end_mode, state_hz, vision_width, vision_height}` |
| `subscribe_ack` | 对客户端 `subscribe` 订阅配置的确认回执 |
| `log` | 运行日志 `{level, source, message, sim_time}` |
| `medal` | 新的勋章：`{key,name,category,description,icon,color,note}` |
| `flow` | 节点执行状态：`{node_id,status,message,step,error}`，status ∈ running/done/error/finished/stopped |
| `ide_output` | IDE 输出：`{stream:"stdout"|"stderr"|"system", line, done?, exit_code?, state?}` |
| `response` | 对 `cmd` 的应答：`{id, ok, result}` 或 `{id, ok:false, error:{...}}` |
| `pong` | 心跳应答 |

`hello` 示例：

```json
{"type":"hello","v":"1.0","server":"0.1.0",
 "robot":{"robot":{...},"display":{"bodies":[...]},"cameras":{...},"scene":{...}},
 "settings":{"control_hz":100,"state_hz":15,"low_end_mode":true}}
```

`display`（`schema_version: 2`，向后兼容 v1 `bodies`）包含：
- `scene_revision`、`robot_profile`
- `bodies[]`：每个刚体带 `id / name / parent / role / static / pos / quat / geoms[]`；每个几何带 `type`（`box/sphere/capsule/cylinder/ellipsoid/plane/mesh`）、`size / pos / quat / group / is_visual / is_collision / rgba / material / pbr{metallic,roughness,specular,emission,tex_hash} / mesh_hash`
- `meshes` / `textures`：按内容 SHA-256 哈希索引的资源清单（对应 `/api/assets/mesh/{hash}` 与 `/api/assets/texture/{hash}`）
- `cameras[]` 与 `lights[]`：全部 MuJoCo 相机（含局部 `pos/quat/fovy/projection/intrinsics_320x240`）与灯光定义

### 2.2 客户端 → 服务端

```json
{"type":"ping","id":1}
{"type":"hello","v":"1.0","client":"godot"}
{"type":"subscribe","dynamic_bodies_only":true,"debug":{"contacts":true,"frames":false,"trajectory":true}}
{"type":"cmd","id":"c1","cmd":"robot.move_j","args":{"q":[0,0.9,2.0,0,0.24,0],"speed":1.0}}
```

支持的命令：`state`、`robot.move_j`、`robot.move_l`、`robot.gripper`、`robot.stop`、
`robot.home`、`sim.pause`、`sim.reset`、`sim.step`、`vision.detect`、`demo.start`、
`demo.stop`、`flow.run`、`flow.stop`。

---

## 3. REST 接口

### 3.1 基础

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 健康检查、版本、场景、特性开关 |
| GET | `/api/state` | 状态快照 |
| GET | `/api/robot/model` | 关节限制、连杆尺寸、相机内参、DisplayModel v2、当前场景与 `scene_revision` |
| GET | `/api/robots` | 列出全部可用机器人配置（内置 `eai_a6` + `SimulationModels/robots/` 外部 MJCF/URDF 模型）及当前 `profile_id` |
| POST | `/api/robot/load` | `{profile_id:"eai_a7_mesh"}` 或 `{path:"..."}` 在线热切换机器人模型并广播 WS `scene_model` |
| GET | `/api/assets/mesh/{mesh_hash}` | 下载 `EAIM` v1 小端二进制网格（`Cache-Control: immutable`） |
| GET | `/api/assets/texture/{tex_hash}` | 下载 PNG 纹理字节（`Cache-Control: immutable`） |
| GET | `/api/perf` | 控制频率、内存/线程、低配置模式 |
| GET | `/api/logs?limit=200` | 数据库中的历史日志 |
| GET | `/api/events` | 本次会话日志（环形缓冲） |
| GET | `/api/settings` | 低配置模式、视觉分辨率、可用颜色 |
| POST | `/api/settings` | `{low_end_mode:bool}` 真实切换：状态推送 30↔15 Hz、视觉默认 320×240↔240×180；`{state_hz:1..60}` 单独调速 |

### 3.2 机器人控制

| 方法 | 路径 | 参数 |
| --- | --- | --- |
| POST | `/api/robot/joints` | `{q:[6], speed:1.0}` 关节空间运动（自动夹紧限位） |
| POST | `/api/robot/joint` | `{index, delta}` 或 `{index, value, speed}` |
| POST | `/api/robot/cartesian` | `{position:[3], euler:[3]?, quat:[4]?, speed:0.1}` 笛卡尔直线 |
| POST | `/api/robot/velocity` | `{velocities:[6]}` 关节速度控制 |
| POST | `/api/robot/gripper` | `{action:"open"|"close"}` 或 `{opening_m:0.03}` |
| POST | `/api/robot/stop` | 中断运动并保持位置 |
| POST | `/api/robot/home` | 回初始位姿 |

### 3.3 仿真

| 方法 | 路径 | 参数 |
| --- | --- | --- |
| POST | `/api/sim/pause` | `{paused:true}`（省略则切换） |
| POST | `/api/sim/reset` | 重置到场景初始状态 |
| POST | `/api/sim/step` | `{n:1}` 暂停时单步 |

### 3.4 运动学与规划

| 方法 | 路径 | 参数 | 说明 |
| --- | --- | --- | --- |
| POST | `/api/kinematics/fk` | `{q?}` | 返回 pos/quat/euler/manipulability/condition |
| POST | `/api/kinematics/ik` | `{position, euler?, quat?, seed?}` | 阻尼最小二乘；失败返回 `ik_failed` 且带 `reachable/singular/message` |
| POST | `/api/plan/joint` | `{q, speed}` | 五次多项式轨迹摘要（附降采样 `tcp_path` ≤64 点供 3D 预览） |
| POST | `/api/plan/cartesian` | `{position, euler?, speed, check_obstacles?}` | 逐点 IK 的笛卡尔轨迹摘要（附 `tcp_path`；默认拒绝穿透静态工装障碍的直线轨迹） |
| POST | `/api/plan/collision_free` | `{q?\|position?, euler?, quat?, speed?, seed?, max_iters?, include_objects?}` | Bi-RRT-Connect 关节空间避障规划 + 路径捷径平滑（真实 MuJoCo 碰撞检测） |
| POST | `/api/plan/execute` | `{}` | 执行最近一次规划的完整轨迹 |

### 3.5 场景与任务引擎

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/scene` | 当前场景（物体、目标区 `zones` 含多色与标签、静态障碍 `fixtures`、声明式任务 `task`） |
| GET | `/api/scene/presets` | 预设名称列表（默认字符串数组，兼容旧前端）；传 `?details=true` 返回含中文标题与挑战说明的对象数组 |
| POST | `/api/scene/preset` | `{name:"basic"\|"pick_place"\|"stacking"\|"vision"\|"clutter_occluded"\|"obstacle_transport"\|"sorting"\|"peg_insertion"\|"push_goal"\|"random_7"}` |
| POST | `/api/scene` | 直接提交完整场景 JSON |
| POST | `/api/scene/object` | `{op:"add"\|"remove"\|"move", ...}` |
| GET | `/api/task/status` | 当前场景声明式任务（`TaskSpec`）与实时 `TaskEvaluator` 判定结果（`satisfied / progress / predicates / metrics`）及回合追踪统计 |
| POST | `/api/task/spec` | `{task:{...}}` 覆盖或设置当前场景的声明式任务规格（校验 7 种原子谓词） |
| POST | `/api/task/reset` | `{seed?:int, randomize?:bool, object_jitter_xy?:float, zone_jitter_xy?:float}` 按固定种子与随机扰动重建/热重置场景与任务追踪器 |

### 3.6 视觉

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/vision/capture?camera=top_cam&width=320&height=240&detect=true` | 真实 RGB-D 渲染 + 检测；`rgb_png_b64`、`depth_png_b64`、`detections` |
| GET | `/api/vision/detect?color=red&shape=cube` | 仅返回检测结果 |
| GET | `/api/vision/detect_multiview?color=red&shape=cube&cameras=top_cam,side_cam,wrist_cam&allow_active_scan=false` | 多视角防遮挡融合检测（俯视遮挡时自动融合侧视/腕部视角并做斜视半宽补偿） |
| POST | `/api/vision/pick` | `{color, shape, approach_h, camera, multiview?, avoid_obstacles?}` 视觉引导抓取（可选多视角防遮挡与 Bi-RRT 避障接近） |
| POST | `/api/vision/servo` | `{color, shape, iterations, tolerance}` 简单视觉伺服：先抬到 0.20 m 安全高度做 xy 闭环，相机按 `top_cam → side_cam → wrist_cam` 自动回退；返回 `converged / lost_target / history[{iteration,error_m,camera}] / final_error_m / camera_used`；已推进若干轮后丢失目标会返回部分结果而不是 400 |
| GET | `/api/vision/stream?camera=wrist_cam&width=320&height=240&mode=jpeg&channel=rgb&quality=80` | 低延迟实时相机画面流；默认单帧 `image/jpeg`（支持 `channel=rgb\|depth`），`mode=mjpeg` 时以 `multipart/x-mixed-replace` 持续推送 |
| GET | `/api/vision/segmentation?camera=top_cam&include_image=true` | 返回 MuJoCo 实例分割掩膜与可见实体清单（按 `geom` id/name/role 统计像素面积） |
| GET | `/api/vision/pointcloud?camera=top_cam&stride=4&max_depth=3.0` | 返回世界坐标系降采样彩色点云（`points[N][3]` + `colors[N][3]`） |

检测结果字段：

```json
{"color":"red","shape":"cube","bbox":[x,y,w,h],"pixel":[u,v],
 "depth_m":1.03,"pos_cam":[...],"pos_world":[0.42,-0.12,0.02],
 "area_px":420,"confidence":0.87}
```

### 3.7 示教

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/demos/start` | `{task:"pick_place"}` 开始录制 |
| POST | `/api/demos/pause` / `/resume` | 暂停/继续 |
| POST | `/api/demos/stop` | `{success:true}` 结束并保存 |
| POST | `/api/demos/cancel` | 丢弃 |
| GET | `/api/demos/status` | 录制状态 |
| GET | `/api/demos` | 示教列表（含帧数、时长、文件路径） |
| DELETE | `/api/demos/{id}` | 删除示教与文件 |
| POST | `/api/demos/collect_batch` | `{task:"pick_place"\|"push_goal"\|"obstacle_pick_place", n_episodes?:20, base_seed?:0, randomize?:true, object_jitter_xy?, zone_jitter_xy?}` 离线 MuJoCo 批量专家示教采集（经 `TaskEvaluator` 严格验证后入库） |

### 3.8 训练与模型

| 方法 | 路径 | 参数 |
| --- | --- | --- |
| POST | `/api/training/start` | `{demo_ids:[1,2], config:{epochs,batch_size,lr,val_ratio,hidden,obs_mode?,action_mode?,lookahead_steps?,stride?,filter_idle?,normalize_actions?,use_layernorm?,obs_noise_std?}}`；默认对含任务上下文的示教启用 BC v2（`task_state` 32 维 + 前瞻 `delta_q` + 按回合切分） |
| GET | `/api/training/status` | 实时状态：`{state,epoch,epochs,train_loss,val_loss,curve,...}` |
| POST | `/api/training/stop` | 停止训练：等待线程收尾（≤3 s）后返回终态 `stopped`，并写入 `training_runs`（status=stopped、ended_at）|
| POST | `/api/training/commit` | 训练结束后写入模型库与训练记录（含 `obs_mode / action_mode / policy_hz / split_info / best_val_loss`） |
| GET | `/api/training/runs` | 历史训练（含曲线） |

### 强化学习（PPO）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/rl/tasks` | 可用 RL 任务：`reach` / `push`（含中文说明） |
| POST | `/api/rl/start` | `{task:"reach"\|"push", seed:0, config:{total_updates?, steps_per_update?, normalize_obs?, eval_seed?, env?:{action_mode?, obs_version?, action_repeat?, push_shaping_mode?, ...}}}` 启动后台 PPO 训练（按任务自动继承 `RECOMMENDED_CONFIGS[task]`；内含超时截断自举与在线 `RunningMeanStd` 观测归一化） |
| GET | `/api/rl/status` | `{state, update, total_updates, curve:[{update,mean_return,success_rate,actor_loss,value_loss}], episodes, steps, elapsed_s, model_path, eval}` |
| POST | `/api/rl/stop` | 请求停止（当前 rollout 结束后停止） |
| POST | `/api/rl/commit` | 把训练产出的 `.pt` 登记进模型库（`kind=rl`，记录 `action_mode / obs_version / action_repeat / eval_seed`），并写一条 `rl_reach` / `rl_push` Benchmark 记录（成功=eval 成功率 >50%）|
| POST | `/api/rl/infer` | `{model_id?:int, task?:"reach"\|"push", episodes?:10, eval_seed?:int}` 加载已登记的 RL 模型（未传 `model_id` 时可按 `task` 选取该任务最新模型），按检查点环境配置在 `RLEnv` 里真跑新回合评估（传 `eval_seed` 可确定性复测）；返回 `{model_id, model, task, action_mode, obs_version, eval_seed, eval:{success_rate, mean_return, mean_length, mean_final_distance_m, returns}}` |
| POST | `/api/rl/play` | `{model_id?:int, task?:"reach"\|"push", steps?:int, record?:true, seed?:int, realtime?:true}` 把 RL 策略接到**实时** MuJoCo 仿真，同时支持 `reach`（TCP 误差 ≤20 mm，未传 `steps` 默认 400）与 `push`（自动切 `push_goal`、闭合指同步重置、热更新目标区并推送 `scene_model`、`ee_delta` 3 维雅可比 DLS / `joint_delta` 推物至目标区 ≤30 mm，未传 `steps` 默认 120）；返回 `{model_id, model, task, action_mode, obs_version, success, final_distance_m, target, object_pos?, steps, elapsed_s, replay}` 并记回放 |
| GET | `/api/models` | 模型列表 |
| POST | `/api/models/{id}/load` | 加载 BC 模型（返回 `obs_dim / act_dim / obs_mode / action_mode / policy_hz`） |
| POST | `/api/models/{id}/infer` | `{steps:200, hz?:10, record?:true, reset_before?:bool, seed?:int}` 真实策略回合（在每个策略步的物理子步内线性插值执行器目标）；`reset_before` 省略时若任务已处于 `satisfied=True` 或物体掉落桌面则自动重置（返回 `auto_reset`），避免 0 位移假成功；对声明式任务场景由 `TaskEvaluator` 严格判定 `success` 并返回 `eval_mode` 与 `task_eval` |
| POST | `/api/models/{id}/eval` | `{episodes?:10, eval_seed?:1000, randomize?:true, max_steps?:120, object_jitter_xy?, preset?}` 在固定未见种子集上运行多回合真实 MuJoCo 闭环评估并按 `TaskEvaluator` 统计任务完成率，返回 `{success_rate, successes, episodes, mean_steps, elapsed_s, per_episode}` |

### 3.9 回放

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/replays` | 回放文件列表 |
| GET | `/api/replays/{id}/frames?start=0&count=300` | 分页读取逐帧数据（关节/夹爪/物体/动作）。注意：该接口返回 `{"ok":true,"result":{"frames":[...],"total":N,...}}` 包装，与 `/api/replays` 等裸列表接口不同 |

### 3.10 节点流程

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/flows` | 已保存流程 |
| POST | `/api/flows` | `{name, graph}` 保存（返回校验错误列表） |
| GET | `/api/flows/{name}` | 读取 |
| DELETE | `/api/flows/{name}` | 删除 |
| POST | `/api/flows/run` | `{graph}` 或 `{name}` 执行 |
| POST | `/api/flows/stop` | 停止 |
| GET | `/api/flows/status` | 执行状态 |
| POST | `/api/flows/to_python` | 生成等价 Python 代码 |
| GET | `/api/flows/node_defs` | 节点定义（类型、端口、默认参数） |

### 3.11 Python IDE

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/ide/run` | `{code:"...", timeout_s?}` 独立进程执行 |
| POST | `/api/ide/stop` | 终止进程；状态保持 `stopped`（不会随后被标记为 failed），`last_error=用户手动停止` |
| GET | `/api/ide/status` | 运行状态与退出码 |
| GET | `/api/ide/example` | 示例脚本 |

### 3.12 科研数据

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET/POST | `/api/experiments` | 实验配置列表/新建 |
| GET | `/api/runs` | 运行记录 |
| GET | `/api/medals` | 勋章墙（含获得时间与条件） |
| GET | `/api/benchmarks?task=` | 任务列表、历史记录、成功率统计 |
| POST | `/api/benchmarks/run` | `{task:"pick_place"}` 执行标准任务 |
| GET | `/api/courses` | 固定课程与完成状态（通过后写入 `lessons` 表，重启保留） |
| POST | `/api/courses/{id}/check` | 单独检查某课，通过则持久化 |

---

## 4. 用户脚本 API（robotics_api）

```python
from robotics_api import robot

robot.move_j([0, 0.9, 2.0, 0, 0.24, 0])      # 关节运动（阻塞到完成）
robot.gripper.open()
robot.move_l(position=[0.35, -0.10, 0.20], orientation=[3.14, 0, 0])
robot.gripper.close()
print(robot.positions())                      # 当前关节角（弧度）
print(robot.tcp())                            # 末端位姿
dets = robot.detect(color="red", shape="cube")  # 真实 RGB-D 识别
robot.vision_pick(color="red", shape="cube")
robot.benchmark("pick_place")
```

`RobotError` 携带 `code`（`ik_failed`、`not_found`、`motion_failed`、`timeout` 等）。
脚本在独立子进程中运行（超时强制结束、输出实时回显），但**不是安全沙箱**：
它以当前用户身份运行，可访问本机文件与网络。

---

## 5. 示教 / 回放文件格式（`*.jsonl.gz`）

```text
{"type":"header","task":"pick_place","created_at":1712345678.0,"scene":{...},"n_hint":600}
{"type":"frame","t":0.0,"q":[6],"qd":[6],
 "tcp":{"pos":[3],"quat":[4],"euler":[3]},"gripper":0.056,
 "action_q":[6],"action_gripper":0.056,
 "objects":[{"id":"...","pos":[3],"quat":[4]}]}
...
{"type":"footer","success":true,"n":600,"duration_s":5.99}
```

行为克隆观测支持两种模式：
- **BC v2（`obs_mode="task_state"`，推荐）**：`q(6) + tcp.pos(3) + rot6d(6) + gripper(1) + grasp_contact(1) + obj_pos(3) + goal_pos(3) + (obj-tcp)(3) + (goal-tcp)(3) + (goal-obj)(3)` = **32 维**（启用 `include_qd=true` 时追加 `qd(6)` 共 38 维）；动作默认 `action_mode="delta_q"`（前瞻 `k` 步目标关节增量 `action_q[t+k] - q[t]` + 目标夹爪开度，共 7 维，带动作归一化与 LayerNorm）。
- **BC v1（`obs_mode="proprio"`，向后兼容）**：`q(6) + tcp.pos(3) + tcp.euler(3) + gripper(1)` = **13 维**；动作 `action_mode="raw"` = `action_q(6) + action_gripper(1)` = 7 维。

---

## 6. 错误码

| code | 含义 |
| --- | --- |
| `bad_argument` / `bad_request` | 参数错误 |
| `ik_failed` | IK 未收敛/不可达/奇异（detail 含误差与是否可达） |
| `planning_failed` / `cartesian_ik_failed` | 轨迹规划失败（detail 含失败位置） |
| `joint_discontinuity` | 笛卡尔路径上 IK 分支跳变 |
| `unsafe_velocity` | 速度超安全上限 |
| `not_found` | 目标物体/示教/模型/回放不存在 |
| `vision_unavailable` / `learning_unavailable` | 对应模块未就绪（会如实报错，不会伪造结果） |
| `motion_failed` / `timeout` | 运动失败/等待超时 |
| `connection_failed` | 脚本连不上后端 |
