# 额外功能验收报告（Extra Verification）

- 验收对象：`<项目根>` 后端（FastAPI + MuJoCo + PyTorch），本轮只测此前未专项验证的链路。
- 验收时间：2026-11-20 01:28 ~ 01:39（Asia/Shanghai）
- 结论：**9 个用例全部通过（9 passed）**；实测中发现 **2 个真实缺陷 + 1 个接口语义不一致**，另有若干行为边界需要说明。缺陷只记录，未修改 `app/` 任何代码。
- 测试文件：[`test_extra_api.py`](../PythonBackend/tests/test_extra_api.py)
- 实测数据：[`extra_api_20261120_013848.json`](../Data/logs/extra_api_20261120_013848.json)
- 最终命令与输出：

```bat
cd PythonBackend
set PYTHONPATH=PythonBackend
.venv\Scripts\python.exe -m pytest tests/test_extra_api.py -q
```

```text
.........                                                                [100%]
9 passed, 1 warning in 50.14s
```

> 另做了一次带 `--durations=12` 的全量复跑：**9 passed in 55.37s**，用于取分项耗时。两次全量均为 9/9，通过结果可重复。

---

## 1. 环境与测试方法

### 1.1 硬件 / 系统

| 项目 | 值 |
| --- | --- |
| 机型 | HONOR FMI-XX / BACHE_RONGYAO（14 英寸 MagicBook，主板 M1040） |
| CPU | AMD Ryzen 7 8845HS（8C/16T） |
| GPU | Radeon 780M 核显（无独显 / 无 CUDA） |
| 内存 | 32 GiB LPDDR5-6400（板载） |
| 系统 | Windows 11 家庭中文版 26H2，Build 26300.9974 |
| 后端进程 | 测试期间 127.0.0.1:8765 另有一个后端实例在运行；**本测试从未连接它，也没有停止它** |

### 1.2 软件版本（实测）

Python 3.12.13；MuJoCo 4.0.1；FastAPI 0.165.0；Starlette 1.10.0；pytest 9.2.0；PyTorch 2.15.0+cpu；OpenCV 5.1.0.95；NumPy 2.5.5；httpx 0.28.1。

### 1.3 隔离方式（不污染真实科研数据）

在 `tests/test_extra_api.py` 的会话 fixture 中：

1. `Database(tmp_path/extra_api.sqlite3)` 注入 `Laboratory(db=...)`，**真实 SQLite 未被访问/写入**；
2. `app.demonstration.recorder.DEMO_DIR → tmp_path/demonstrations`；
3. `app.api.script_runner.SCRIPT_DIR → tmp_path/scripts`；
4. `lab.replays.base_dir → tmp_path/runs`；
5. 训练配置显式传入 `model_dir → tmp_path/models/...`；
6. 用 `create_app(lab)` + `fastapi.testclient.TestClient` 在进程内启动完整 ASGI 生命周期（lifespan、引擎线程、路由、WebSocket 全部真实），**不占用端口**，因此不会与 8765 冲突。

> 任务允许 “TestClient 或独立进程 + HTTP”，并说明 TestClient 端口无关，故本报告选用 TestClient；没有另起 8799 的 uvicorn。网络监听层（uvicorn/CORS）因此不在本轮验证范围内，见第 5 节。

测试只写入了允许的路径：`PythonBackend/tests/test_extra_api.py`、`Data/logs/extra_api_20261120_013848.json`、本报告。

---

## 2. 分项实测结果

### 2.1 视觉伺服 `POST /api/vision/servo`

场景 `vision`（6 个物体），真实 RGB-D 渲染 + HSV/轮廓检测 + 真实笛卡尔微调。

| 调用 | 结果 |
| --- | --- |
| `tolerance=2.0, iterations=3` | `converged=true`，`history` 仅 1 条，首轮误差 **0.102902 m ≤ 2.0**，耗时 **3.500 s**（含先抬升到安全高度 z=0.20） |
| `tolerance=0.01, iterations=3` | 3 轮，误差 **0.102902 → 0.070165 → 0.043688 m**，每轮严格下降；`converged=false`，`final_error_m=0.043688 m`，耗时 **5.375 s** |

- history 每项含 `iteration`、`error_m`、`target[3]`、`tcp[3]`（新版本还含 `camera`），断言全部满足。
- `final_error_m` 为数值且等于最后一条 history 的 `error_m`。
- 结论：闭环方向正确、误差单调下降；但 **3 轮 / 1 cm 容差无法收敛**（每轮最多 40 mm，初始 103 mm），这是当前参数下的真实性能，不是异常。若产品承诺 “3 轮收敛到 1 cm”，则属于指标不匹配。

### 2.2 场景物体 CRUD 与预设

| 操作 | 实测 |
| --- | --- |
| basic 初始 | 4 个物体 |
| `add` purple sphere (0.33, 0.21) | 5 个；`pos=[0.33,0.21,0.02]`，`kind_zh=球体`、`color_zh=紫色` |
| `move` → (0.36, 0.24, 0.02) | 返回场景与 `GET /api/scene` 的 `pos` 均精确匹配 `[0.36,0.24,0.02]` |
| `remove` | 回到 4 个，目标 id 消失 |
| 非法 kind=`banana` | HTTP **400**，`code=bad_object`，消息「未知物体类型：banana」 |
| 非法 color=`pink` | HTTP **400**，`code=bad_object`，消息「未知颜色：pink（可选 …）」 |
| 非法 op=`explode` | HTTP **400**，`code=bad_argument`，消息「未知操作 explode」 |
| remove 不存在的 id | HTTP **400**，`code=not_found` |
| preset 切换 | `vision=6`、`pick_place=1`、`stacking=3`、`random_7=5`、`basic=4`，与 `GET /api/scene` 一致 |
| 未知 preset=`ghost` | HTTP **400**，`code=unknown_preset`，中文消息 |

说明：`random_7` 的 `7` 是**随机种子**（`random_<seed>`），固定生成 5 个物体；不是 “7 个物体”。

### 2.3 示教录制：start / pause / resume / stop / delete / cancel

| 步骤 | 实测 |
| --- | --- |
| start | `recording=true`，`frames=0` |
| pause 后等 1 s | 帧数 **24 → 24**，完全不变 |
| resume 后 | 帧数继续增长到 **101** |
| stop(success=true) | **101 帧 / 2.01 s**，文件存在且 >0 字节，DB 列表 +1，列表帧数/路径与返回值一致 |
| DELETE | DB 列表 -1，文件被删除（`deleted_file_removed=true`） |
| cancel | `recording=false`，DB 不新增；示教目录文件数不变 |
| 保留示教（供训练/回放） | id=2，**221 帧 / 2.20 s**，文件 66,735 B，可被训练器真实读取（训练成功即证明格式可读） |

示教文件全部落在临时目录，真实 `Data/demonstrations` 未写入。

### 2.4 Python 脚本执行 `POST /api/ide/run`

| 场景 | 实测 |
| --- | --- |
| `print('hello')` | 0.218 s 内结束；`state=done`，`exit_code=0`，脚本文件写入隔离目录 |
| `while True: pass` → stop | stop 返回 `state=stopped, exit_code=null`；约 **0.016 s** 后状态变为 **`failed`, `exit_code=1`, `last_error="脚本退出码 1"`**；进程确实结束 |
| `raise RuntimeError('boom')` | `state=failed`，`exit_code=1`，`last_error="脚本退出码 1"` |
| 空脚本 | HTTP 400，`code=bad_argument`，消息「脚本内容为空」 |

> stop 后最终状态不是 `stopped` 而是 `failed`，且 `last_error` 从 “用户手动停止” 被覆盖为 “脚本退出码 1”。这是缺陷 **D1**（见第 4 节），不是测试等待不足：已等到 `exit_code` 被 _pump 线程写回并稳定。

### 2.5 训练停止与 commit

用真实示教（id=2，221 帧）启动真实 PyTorch 训练，`epochs=200`：

| 步骤 | 实测 |
| --- | --- |
| start → 等 1.0 s | `state=running`，`epoch=0`（数据加载 + 模型构建约 1 s，尚未完成第 1 轮） |
| `POST /api/training/stop` | 接口立即返回；轮询 **1.25 s** 后 `state=stopped`，`epoch=0`，`model_path=null` |
| `POST /api/training/commit`（stopped 且无模型） | HTTP **400**，`code=no_model`，中文「训练未产出模型（state=stopped）：训练在开始前被停止」；**不是 500** |
| 二次验证：start 后立即 stop | `state=stopped`，`model_path=null`，commit 同样 400/`no_model` |
| 数据库 `training_runs` | **两条被停止的训练（id=1,2）永远保持 `status="running"`、`ended_at=NULL`**，只有走完 commit 的 id=3 是 `done` |

直接查询隔离 SQLite 的证据：

```text
id=1 status=running  ended_at=NULL  model_id=NULL
id=2 status=running  ended_at=NULL  model_id=NULL
id=3 status=done     ended_at=...   model_id=1
```

这是缺陷 **D2**：`/api/training/stop` 与 `commit → no_model` 都不会把训练记录收尾。

### 2.6 回放生成与分页

本轮没有现成回放，按任务要求真实走了一遍 “训练 2 epochs → commit → 30 步策略推理（record=true）→ 回放”：

| 项目 | 实测 |
| --- | --- |
| 训练 | run_id=3，2 epochs，model_id=1，`bc_...pt` 写入临时模型目录 |
| 推理 | `steps=30, hz=20`，耗时 **1.547 s**，`sim_duration_s=1.52`；`success=false`（2 epochs 的 BC 策略未完成搬移任务，属真实结果） |
| 回放 | replay id=1，**30 帧**，`total=30` |
| 第 1 页 `start=0,count=10` | 10 帧，`t=0.05 … 0.50` |
| 第 2 页 `start=10,count=10` | 10 帧，`t=0.55 … 1.00` |
| 分页正确性 | 两页 `t` 集合交集 **0**；`t2[0] > t1[-1]`；`total` 两页一致 |
| 越界页 `start=30` | `frames=[]`，`total=30` |
| 字段 | 每帧含 `t/q/qd/tcp/gripper/action_q/action_gripper/objects/bodies/obs/model_action`；q=6、qd=6、tcp 含 pos/quat/euler、obs=13、model_action=7、bodies 非空 |

### 2.7 节点流程：保存 / 读取 / 运行 / 删除 / 不可达

循环流程：`start → loop(count=2) [body: wait(0.15) → loop] → wait(0.05) → end`

| 项目 | 实测 |
| --- | --- |
| 保存 | `errors=[]`，返回 id |
| `GET /api/flows/{name}` | 返回 `json` 与保存的 graph **完全一致** |
| 运行 | 0.422 s 结束，`error=null`；`executed=[lp,wb,lp,wb,lp,wd]`，循环体 wait **2 次**，loop 节点 3 次，done 后 wait 1 次 |
| 不可达 `cartesian_move [2,0,0.5]` | `running=false`；`error="节点执行异常：LabError: 笛卡尔轨迹在路径 8% 处 IK 失败：IK 未收敛：末端误差 3.4 mm（可能受关节限制约束）"`，含中文 |
| DELETE | `deleted=true`；之后 GET 返回 **400** + `code=not_found`（不是 404，见 D3） |

### 2.8 WebSocket（可选）

`TestClient.websocket_connect("/ws")`：

- 收到 `hello`：`v=1.0`、`server=0.1.0`，含 `robot.display` 与 settings；
- 收到 `state`：6 个关节、19 个 bodies；
- 发 `{"type":"ping","id":"ping-1"}` → 收到 `pong`，id 一致；
- 发 `{"type":"cmd","id":"cmd-1","cmd":"robot.home"}` → 收到 `response ok=true`，`result.kind=joint`。

WebSocket 路由、hub 广播、命令分发均真实工作；其余广播类型（log/medal/flow/ide_output）未逐一验证。

### 2.9 Benchmark `precision_place`（最后执行）

| 项目 | 实测 |
| --- | --- |
| 任务 | 真实场景重建 + 真实视觉抓取 + 真实物理放置 |
| 结果 | **success=true**，`duration_s=23.858`（HTTP 墙钟 23.875 s） |
| 精度 | 落点误差 **3.601 mm**（阈值 10 mm），`final_pos=[0.317217, -0.202286, 0.019971]`，`zone=[0.32,-0.20,0.001]` |
| 数据库 | `/api/benchmarks` 记录数 **1 → 2**（+1）；`precision_place` 的 `stats.attempts=1` |

注意：运行前 DB 里已有 1 条 `policy_inference` 记录，是 2.6 节 `model_infer` 自动写入的（`Lab.model_infer` 每次推理都会写 Benchmark 表），所以 “before=1” 不是预置数据，也不影响 “+1” 断言。

---

## 3. 汇总

| # | 功能 | 结果 | 关键数值 |
| --- | --- | --- | --- |
| 1 | 视觉伺服 | ✅ | 3 轮误差 0.1029→0.0702→0.0437 m；宽松容差首轮收敛 |
| 2 | 场景 CRUD / preset | ✅ | 4→5→4；非法参数均 400 中文；preset 6/1/3/5/4 |
| 3 | 示教全流程 | ✅ | 暂停 24→24；resume/stop 101 帧；删除文件；cancel 不落库 |
| 4 | Python IDE | ✅（状态语义有缺陷） | hello 0；无限循环 stop 后 failed/exit 1；异常 failed/1 |
| 5 | 训练停止 / commit | ✅（DB 有缺陷） | stopped/epoch 0；commit 400 no_model；training_runs 仍 running |
| 6 | 回放分页 | ✅ | 30 帧；两页各 10；t 不重叠；全字段齐全 |
| 7 | 节点流程 | ✅ | wait×2；不可达中文错误；DELETE 后 400 not_found |
| 8 | WebSocket | ✅ | hello/state/pong/robot.home ok |
| 9 | Benchmark | ✅ | precision_place 成功，23.858 s，误差 3.60 mm |

---

## 4. 发现的缺陷

### D1（中）：`POST /api/ide/stop` 的状态被 `_pump` 线程覆盖，用户停止显示为 `failed`

**复现步骤**

1. `POST /api/ide/run {"code":"while True:\n    pass\n"}`；
2. 等 0.5 s，确认 `/api/ide/status` 的 `running=true`；
3. `POST /api/ide/stop`；
4. 立即读响应：`{"state":"stopped","exit_code":null,...}`；
5. 等约 16–60 ms 再读 `GET /api/ide/status`：`{"state":"failed","exit_code":1,"last_error":"脚本退出码 1",...}`。

**期望**：手动停止后状态保持 `stopped`（可带真实退出码），`last_error` 为“用户手动停止”。
**实际**：`stop()` 返回后状态先短暂为 `stopped`，随即被后台 `_pump` 线程按退出码改写为 `failed`；最终 `last_error` 是“脚本退出码 1”。按 `script_runner.py` 的代码路径，`stop()` 先写入“用户手动停止”，随后被 `_pump` 覆盖。
**证据**：最终结果 JSON 中 `ide.stop_call_state="stopped"`、`stop_call_exit_code=null`、`stop_state="failed"`、`stop_exit_code=1`、`stop_last_error="脚本退出码 1"`。

**根因猜测**（`PythonBackend/app/api/script_runner.py`）：
- `stop()` 在 `_terminate(proc)` 后立即把 `self._state="stopped"` 并返回，此时 `_pump` 线程尚未 `proc.wait()` 完成；
- `_pump()` 结束时无条件执行 `self._state = "timeout" if timed_out else ("done" if code == 0 else "failed")` 和 `self._last_error = f"脚本退出码 {code}"`，覆盖手动停止语义；
- `stop()` 返回的 `exit_code` 也还是 `None`。

**影响**：前端会把用户主动停止显示为“失败”；“停止”与“异常退出”无法区分；停止响应里拿不到退出码。
**建议**：增加 `_user_stopped` 标志，`_pump` 在标志置位时保持 `state="stopped"`（仍记录退出码与“用户手动停止”），或在 `stop()` 中同步 `wait` 到进程回收后再返回最终状态。未修改代码。

---

### D2（中）：`/api/training/stop` 与 `commit(no_model)` 不更新 `training_runs`，记录永久 `running`

**复现步骤**

1. `POST /api/training/start {"demo_ids":[2],"config":{"epochs":200,"batch_size":32,"val_ratio":0.2,"hidden":[256,256],"model_dir":"..."}}`；
2. 1 s 后 `POST /api/training/stop`；
3. 轮询 `/api/training/status` 得到 `state="stopped"`、`epoch=0`、`model_path=null`；
4. `GET /api/training/runs`：该 run 的 `status` 仍为 `"running"`、`ended_at=null`、`error=null`；
5. `POST /api/training/commit` → 400 `no_model`；该 run 与另一条被 stop 的 run 仍是 `running`。

**证据**（隔离 SQLite 直接查询）：

```text
id=1 status=running  ended_at=NULL  model_id=NULL
id=2 status=running  ended_at=NULL  model_id=NULL
id=3 status=done     ended_at=...   model_id=1
```

**根因猜测**（`PythonBackend/app/lab.py`）：
- `Laboratory.training_stop()` 只调用 `self._trainer.stop()`，没有写数据库；
- 唯一调用 `db.finish_training(...)` 的地方在 `training_commit()` 里，而且要求 `model_path` 存在；
- `commit` 在 `no_model` 分支直接 `raise LabError`，走不到 `finish_training`；
- 因此只要用户不 commit（或 commit 被 400 拒绝），`training_runs` 永远保持 `running`，`ended_at/error` 也不落库。

**影响**：科研数据/训练历史与真实状态不一致；重启后仍显示“训练中”；统计训练次数、成功率、失败原因都会被污染。本次实测中这些行直到测试结束都保持 `running`，且代码里没有其它收尾路径。
**建议**：在训练线程离开 `running` 时（stop / failed / no-model）统一调用 `db.finish_training(status=...)`，或在 `training_status()` 轮询发现终态时落库；`no_model` 分支也应把该 run 标记为 `stopped`/`failed` 并写 `error`。未修改代码。

---

### D3（低）：`GET /api/flows/{name}` 删除后返回 400，不是 404

**现象**：`DELETE /api/flows/pytest_loop` 成功；随后 `GET /api/flows/pytest_loop` 返回 HTTP **400**，`code="not_found"`，消息「流程 pytest_loop 不存在」。
**影响**：任务允许 “404/错误”，功能上可接受；但与 REST 语义不一致，前端若按 404 分支处理会走错分支。
**根因猜测**：全局 `LabError → _err()` 统一映射成 400；没有按 `exc.code == "not_found"` 映射 404。

---

### 非缺陷但需要知道的行为边界

1. **视觉伺服 3 轮不收敛**：`iterations=3, tolerance=0.01` 从 102.9 mm 只降到 43.7 mm。代码每轮最多修正 40 mm，3 轮不可能到 1 cm；这是参数限制，不是实现错误。
2. **`random_7` 是种子不是数量**：`build_preset("random_7")` 生成 5 个物体（`preset_random(n=5, seed=7)`），与名称字面容易误解；文档写的是 `random_<种子>`。
3. **`policy_inference` 也写 Benchmark 表**：`Lab.model_infer` 每次推理都会 `db.add_benchmark("policy_inference", ...)`，所以 Benchmark 页面/记录数会把推理回合和标准任务混在一起；本轮 2.6 节的推理生成了一条记录，导致 2.9 节运行前 `records=1`。

---

## 5. 未验证项

1. **真实 uvicorn 网络层 / 独立端口 8799**：本轮按任务允许项使用 TestClient（进程内 ASGI），未验证 socket 监听、uvicorn `ws_ping_interval/ws_ping_timeout`、CORS 预检、真实并发 HTTP；路由与 lifespan 与真实服务相同，但网络层不能算已验证。
2. **127.0.0.1:8765 正在运行的实例**：按用户要求未连接、未停止；因此没有在该实例上复现任何结果，也不能确认它与本轮源码完全相同。
3. IDE：脚本超时（`timeout_s`）路径、stdout/stderr 逐行 WebSocket 推送（`ide_output`）、脚本内调用 `robotics_api` 控制机械臂。
4. 训练：完成 ≥1 epoch 后停止并保存部分模型、对部分模型 commit、训练失败（NaN）状态、多示教分组切分。
5. 节点流程：运行中 `stop`、非法 graph 的保存错误、`to_python` 生成代码执行。
6. 场景：`POST /api/scene` 直接提交完整 JSON、带自定义 `size` 的 add、非法 `move` 参数、删除不存在的物体以外错误。
7. 视觉：wrist_cam/side_cam 回退与中途丢失目标的 `lost_target` 分支（代码已有，但本轮未制造遮挡场景）。
8. WebSocket：log/medal/flow/ide_output 广播、非法消息、未知命令的错误响应。
9. Benchmark：其余任务、多次运行成功率/稳定性、`single_grasp`；本轮只跑了一次 `precision_place`（通过）。
10. 回放：大于 30 帧的文件、`count=0`/负 `start`/不存在的 replay_id 等边界。
11. 示教：高负载下帧率稳定性、暂停计时精度；本轮只验证帧数不增加/恢复增长。
12. 真实数据库/真实文件目录的持久化（本轮全部隔离），以及重启后数据仍在——这些在既有 `Docs/Verification.md` 中已有部分记录，但不在本轮范围。

---

## 6. 证据与复现

| 内容 | 路径 |
| --- | --- |
| 测试源码 | [`PythonBackend/tests/test_extra_api.py`](../PythonBackend/tests/test_extra_api.py) |
| 实测结果 JSON | [`Data/logs/extra_api_20261120_013848.json`](../Data/logs/extra_api_20261120_013848.json) |
| 复现命令 | 见文首 |
| 隔离临时目录 | `PythonBackend/pytest-of-huang/pytest-28/extra_api0/`（pytest 临时目录，非真实 Data） |
| 隔离 SQLite | `.../extra_api0/extra_api.sqlite3`（training_runs 证据见 D2） |

### 环境过程注记（不影响上述结论）

- 01:32:55–01:33:35 期间观察到 `app/simulation/simulator.py` 处于并行编辑的中间状态（新增 `CAMERA_NAMES` 使用但 import 尚未补齐），第一次收集用例时报 `NameError: name 'CAMERA_NAMES' is not defined`；01:33:35 该文件被外部进程补上 import 后恢复正常。最终全量测试运行在稳定版本上：`lab.py` 01:34:52、`simulator.py` 01:33:35、`scene.py` 01:33:40、`benchmark.py` 01:33:35。该 `NameError` 属于并行编辑的瞬态，不计入交付缺陷。
- 测试期间观察到 8765 端口在 01:33–01:36 一度无监听、01:36:30 左右被其他进程重新拉起；**不是本测试的操作**（本测试没有创建任何 socket 连接，也没有执行 taskkill）。
- 全量测试的 1 个 warning 来自 Starlette/httpx 的弃用提示，不影响断言；pytest-asyncio 的配置告警来自环境插件，与测试逻辑无关。
