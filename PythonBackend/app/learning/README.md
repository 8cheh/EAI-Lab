# app/learning —— 行为克隆（Behavior Cloning）

本目录实现从真实示教数据训练 6 关节机械臂 + 夹爪的行为克隆策略，全部在本机 CPU
上用 PyTorch 完成真实前向/反向/优化器更新，不包含任何预置曲线或伪造 epoch。

```
app/learning/
├── dataset.py   示教解析、观测/动作数组、按 episode 切分、Normalizer
├── model.py     BCPolicy MLP、save_policy / load_policy
├── trainer.py   BCTrainer（后台线程训练、状态轮询、NaN 失败、模型保存）
└── inference.py PolicyRunner（build_obs / act / rollout）
```

## 1. 示教数据

每个 episode 是一个 gzip 压缩的 JSON Lines 文件（`.jsonl.gz`），格式：

```json
{"type":"header","task":"pick_place","created_at":1700000000.0,"scene":{...},"robot":{"joints":["J1","J2","J3","J4","J5","J6"]},"n_hint":600}
{"type":"frame","t":0.01,"q":[6],"qd":[6],"tcp":{"pos":[3],"quat":[4],"euler":[3]},"gripper":0.04,"action_q":[6],"action_gripper":0.04,"objects":[...]}
{"type":"footer","success":true,"n":600}
```

`app/demonstration/recorder.py` 录制的文件可直接使用。解析策略：

- 非法 JSON、字段缺失、维度不符、NaN/Inf 的“坏行”会被跳过并记录在
  `episodes_meta[i]["skipped"]`（最多 100 条），`n_skipped_lines` 给出总数；
- 文件不存在、不是 gzip、缺少 header 等结构性错误会抛出明确异常；
- 每帧会被附加 `_episode` / `_episode_index` / `_frame_index` 三个内部字段。

```python
from app.learning.dataset import load_episodes, build_arrays, split_train_val, Normalizer

frames, episodes = load_episodes(["a.jsonl.gz", "b.jsonl.gz"])
X, Y, meta = build_arrays(frames)                  # X:(N,13) Y:(N,7) float32
Xtr, Ytr, Xva, Yva = split_train_val(
    X, Y, val_ratio=0.2, seed=0, episodes=meta["episodes"]
)
normalizer = Normalizer.fit(Xtr)                    # 只用训练集统计量
normalizer.save("normalizer.npz")
```

- 观测 `X` 默认 13 维：`q(6) + tcp.pos(3) + tcp.euler(3) + gripper(1)`；
  `build_arrays(..., include_velocity=True)` 追加 `qd(6)`，共 19 维。
- 动作 `Y` 7 维：`action_q(6) + action_gripper(1)`。
- `split_train_val` 按 episode 分组，同一段示教不会同时进入训练集和验证集。
  若没有 `episodes` 标识（或只有 1 个 episode），退化为“顺序分段”，并在
  docstring 中说明该退化不能防止相邻帧泄漏。

## 2. 模型

```python
from app.learning.model import BCPolicy, save_policy, load_policy

policy = BCPolicy(obs_dim=13, act_dim=7, hidden=(256, 256))  # ReLU，末层线性
save_policy("policy.pt", policy, normalizer, {"note": "demo"})
policy, normalizer, meta = load_policy("policy.pt")
```

`.pt` 检查点包含网络结构、`state_dict`、归一化 mean/std 与训练元数据；
`load_policy` 以 `weights_only=True`（torch 支持时）读取，加载后为 `eval()`。

## 3. 训练

```python
from app.learning.trainer import BCTrainer

trainer = BCTrainer(
    demo_paths,
    {"epochs": 30, "batch_size": 64, "lr": 1e-3, "val_ratio": 0.2,
     "hidden": (256, 256), "seed": 0, "weight_decay": 0.0},
    on_progress=lambda snapshot: print(snapshot["epoch"], snapshot["train_loss"]),
)
trainer.start()                    # 后台线程训练，立即返回
status = trainer.wait(timeout=600) # 可选：等待结束，返回最终状态
result = trainer.result()          # 训练结果（含 model_path / losses / curve）
```

- 训练线程执行真实 mini-batch 前向、反向、Adam 更新与验证集前向；
- CPU 训练，构造时调用 `torch.set_num_threads(2)`；
- `status()` 返回
  `{"state","epoch","epochs","train_loss","val_loss","curve","message","elapsed_s",`
  `"model_path","device"}`；`state` 在运行时为 `running`，结束后为
  `done / stopped / failed`，尚未 `start()` 时为 `idle`（额外便利值）；
- `curve` 每项为 `{"epoch", "train_loss", "val_loss"}`，全部来自实际计算；
- `stop()` 只发出请求，线程在当前 mini-batch 后退出；若已完成至少 1 轮，
  会保存部分模型并把状态置为 `stopped`；
- 损失或梯度出现 NaN/Inf 时立即把状态置为 `failed`，消息包含原因，不保存坏模型；
- 早停默认关闭；传入 `"early_stopping_patience": 5` 才启用；
- 模型默认保存到 `<项目根>/Data/models/bc_<YYYYmmdd_HHMMSS>.pt`，可用
  `"model_dir"` 覆盖（测试用）。

`result()` 返回：

```python
{
  "model_path", "train_loss", "val_loss", "epochs", "curve",
  "n_train", "n_val", "device", "configured_epochs", "early_stopped",
  "stopped", "n_episodes", "obs_dim", "act_dim", "elapsed_s", "callback_errors"
}
```

## 4. 推理

```python
from app.learning.inference import PolicyRunner

runner = PolicyRunner("Data/models/bc_xxx.pt")
obs = runner.build_obs(snapshot, ["J1", "J2", "J3", "J4", "J5", "J6"])
action = runner.act(obs)           # (7,) float32
actions = runner.rollout(
    apply_action=engine.apply_action,   # 执行动作并返回执行后的 snapshot
    n_steps=100, hz=10.0, obs0=obs,
)
```

`build_obs` 从 `Simulator.snapshot()` 读取 `joints[].pos`、`tcp.pos`、
`tcp.euler`、`gripper.opening_m`，顺序与训练完全一致；缺字段/NaN 会显式报错。
`rollout` 不依赖引擎：`apply_action(action7)` 负责执行并返回新观测
（snapshot 字典或数组）；若它返回 `None`，必须同时提供 `obs_provider`。
默认 `realtime=True`，按 `hz` 的节拍 sleep（离线批量生成可设 `realtime=False`）。

## 5. 测试

```powershell
cd PythonBackend
$env:PYTHONPATH="PythonBackend"
& .venv\Scripts\python.exe -m pytest tests/test_learning.py -q
```

测试生成 5 段 × 60 帧合成示教，训练 3 个 epoch，验证 loss 下降、参数确实改变、
模型文件存在、推理形状与量级、以及坏数据/NaN 等显式异常。
