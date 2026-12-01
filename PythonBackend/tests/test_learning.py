"""行为克隆学习模块的 pytest 测试。

这些测试使用“程序生成的合成示教”驱动真实的 PyTorch 训练：

* 5 个 episode × 60 帧，动作 = 当前关节角 + 小幅正弦，写入临时 ``.jsonl.gz``；
* 训练 3 个 epoch，检查真实 loss 曲线、参数更新、模型文件与推理；
* 额外覆盖坏数据、分组切分、归一化持久化、stop、NaN 失败等边界情况。

测试不伪造 epoch、不写预置曲线；所有 loss 都来自 BCTrainer 的实际训练。
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch 未安装，跳过行为克隆测试")

from app.learning.dataset import (  # noqa: E402
    Normalizer,
    build_arrays,
    load_episodes,
    split_train_val,
)
from app.learning.model import BCPolicy, load_policy  # noqa: E402
from app.learning.trainer import BCTrainer  # noqa: E402
from app.learning.inference import PolicyRunner  # noqa: E402

JOINT_NAMES = ["J1", "J2", "J3", "J4", "J5", "J6"]
N_EPISODES = 5
N_FRAMES = 60
TASK = "pick_place"


# ----------------------------------------------------------------- 合成示教
def _make_episode_data(seed: int, n_frames: int = N_FRAMES):
    """生成一段确定性的合成轨迹；动作确实是 q + 小幅正弦。

    关节与末端基准取仿真器的 HOME 位姿附近，使训练分布与真实
    ``Simulator.snapshot()`` 接近，便于验证推理接口的量级。
    """
    rng = np.random.default_rng(seed)
    home_q = np.array([0.0, 0.90, 2.00, 0.0, 0.24, 0.0])
    q0 = home_q + rng.uniform(-0.1, 0.1, size=6)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    joint_phase = np.arange(6) * 0.17
    header = {
        "type": "header",
        "task": TASK,
        "created_at": 1_700_000_000.0 + seed,
        "scene": {"name": "test_scene", "objects": ["cube"]},
        "robot": {"joints": list(JOINT_NAMES)},
        "n_hint": n_frames,
    }
    frames = []
    for i in range(n_frames):
        t = i / 50.0
        angle = 2.0 * math.pi * 0.4 * t + phase + joint_phase
        q = q0 + 0.15 * np.sin(angle)
        qd = 0.15 * 2.0 * math.pi * 0.4 * np.cos(angle)
        action_q = q + 0.03 * np.sin(2.0 * math.pi * 0.7 * t + phase)
        gripper = 0.04 + 0.004 * math.sin(2.0 * math.pi * 0.3 * t + phase)
        action_gripper = float(np.clip(gripper + 0.002 * math.cos(2.0 * math.pi * 0.3 * t), 0.0, 0.056))
        frame = {
            "type": "frame",
            "t": round(t, 5),
            "q": [float(v) for v in q],
            "qd": [float(v) for v in qd],
            "tcp": {
                "pos": [
                    0.3635 + 0.02 * math.sin(2.0 * math.pi * 0.4 * t + phase),
                    0.02 * math.cos(2.0 * math.pi * 0.4 * t + phase),
                    0.0587 + 0.03 * math.sin(2.0 * math.pi * 0.4 * t + phase),
                ],
                "quat": [1.0, 0.0, 0.0, 0.0],
                "euler": [
                    3.1416 + 0.05 * math.sin(2.0 * math.pi * 0.4 * t),
                    0.01 + 0.05 * math.cos(2.0 * math.pi * 0.4 * t),
                    3.1416 + 0.02 * math.sin(2.0 * math.pi * 0.4 * t),
                ],
            },
            "gripper": float(gripper),
            "action_q": [float(v) for v in action_q],
            "action_gripper": action_gripper,
            "objects": [
                {"id": "cube_0", "pos": [0.4, 0.0, 0.1], "quat": [1.0, 0.0, 0.0, 0.0]}
            ],
        }
        frames.append(frame)
    footer = {"type": "footer", "success": True, "n": n_frames}
    return header, frames, footer


def _write_episode(path: Path, seed: int, n_frames: int = N_FRAMES) -> Path:
    header, frames, footer = _make_episode_data(seed, n_frames)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(header, ensure_ascii=False) + "\n")
        for frame in frames:
            handle.write(json.dumps(frame, ensure_ascii=False) + "\n")
        handle.write(json.dumps(footer, ensure_ascii=False) + "\n")
    return path


@pytest.fixture(scope="module")
def demo_paths(tmp_path_factory) -> list[str]:
    directory = tmp_path_factory.mktemp("bc_demos")
    paths = []
    for seed in range(N_EPISODES):
        paths.append(str(_write_episode(directory / f"episode_{seed}.jsonl.gz", seed)))
    return paths


# ------------------------------------------------------------------ 数据层
def test_load_episodes_and_build_arrays(demo_paths):
    frames, episodes_meta = load_episodes(demo_paths)

    assert len(episodes_meta) == N_EPISODES
    assert len(frames) == N_EPISODES * N_FRAMES
    assert sum(meta["n_frames"] for meta in episodes_meta) == N_EPISODES * N_FRAMES

    for meta in episodes_meta:
        assert meta["header"]["type"] == "header"
        assert meta["footer"] is not None and meta["footer"]["type"] == "footer"
        assert meta["footer"]["success"] is True
        assert meta["task"] == TASK
        assert Path(meta["path"]).exists()
        assert meta["n_skipped_lines"] == 0

    episode_ids = {frame["_episode"] for frame in frames}
    assert len(episode_ids) == N_EPISODES
    for frame in frames:
        assert frame["_episode"] in episode_ids
        assert isinstance(frame["_frame_index"], int)

    X, Y, meta = build_arrays(frames)
    assert X.shape == (N_EPISODES * N_FRAMES, 13)
    assert Y.shape == (N_EPISODES * N_FRAMES, 7)
    assert X.dtype == np.float32 and Y.dtype == np.float32
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    assert meta["obs_dim"] == 13
    assert meta["act_dim"] == 7
    assert len(meta["feature_names"]) == 13
    assert len(meta["action_names"]) == 7
    assert len(meta["episodes"]) == N_EPISODES * N_FRAMES

    first = frames[0]
    assert np.allclose(X[0, 0:6], first["q"], atol=1e-6)
    assert np.allclose(X[0, 6:9], first["tcp"]["pos"], atol=1e-6)
    assert np.allclose(X[0, 9:12], first["tcp"]["euler"], atol=1e-6)
    assert np.isclose(X[0, 12], first["gripper"], atol=1e-6)
    assert np.allclose(Y[0, 0:6], first["action_q"], atol=1e-6)
    assert np.isclose(Y[0, 6], first["action_gripper"], atol=1e-6)

    X_vel, Y_vel, meta_vel = build_arrays(frames, include_velocity=True)
    assert X_vel.shape == (N_EPISODES * N_FRAMES, 19)
    assert Y_vel.shape == Y.shape
    assert meta_vel["obs_dim"] == 19
    assert np.allclose(X_vel[0, 13:19], first["qd"], atol=1e-6)


def test_split_train_val_groups_by_episode(demo_paths):
    frames, _ = load_episodes(demo_paths)
    X, Y, meta = build_arrays(frames)

    X_train, Y_train, X_val, Y_val = split_train_val(
        X, Y, val_ratio=0.2, seed=0, episodes=meta["episodes"]
    )
    assert len(X_train) + len(X_val) == len(X)
    assert len(X_train) == len(Y_train)
    assert len(X_val) == len(Y_val)
    assert len(X_val) == N_FRAMES          # 整段 60 帧的 episode 进入验证集
    assert len(X_train) == N_EPISODES * N_FRAMES - N_FRAMES
    assert X_train.dtype == np.float32 and X_val.dtype == np.float32

    # 用完整行值反查 episode，确认训练/验证没有共享任何 episode
    row_to_episode = {}
    for row, episode in zip(X, meta["episodes"]):
        row_to_episode.setdefault(tuple(np.round(row, 6)), episode)
    train_episodes = {row_to_episode[tuple(np.round(row, 6))] for row in X_train}
    val_episodes = {row_to_episode[tuple(np.round(row, 6))] for row in X_val}
    assert len(train_episodes) == 4
    assert len(val_episodes) == 1
    assert train_episodes.isdisjoint(val_episodes)

    # 同一 seed 结果可复现
    X_train2, Y_train2, X_val2, Y_val2 = split_train_val(
        X, Y, val_ratio=0.2, seed=0, episodes=meta["episodes"]
    )
    assert np.array_equal(X_train, X_train2)
    assert np.array_equal(Y_train, Y_train2)
    assert np.array_equal(X_val, X_val2)
    assert np.array_equal(Y_val, Y_val2)

    # 没有 episode 标识时退化为顺序分段（docstring 已说明）
    X_train3, Y_train3, X_val3, Y_val3 = split_train_val(X, Y, val_ratio=0.2, seed=0)
    assert len(X_val3) == N_FRAMES
    assert len(X_train3) == N_EPISODES * N_FRAMES - N_FRAMES


def test_normalizer_roundtrip_and_persistence(demo_paths, tmp_path):
    frames, _ = load_episodes(demo_paths)
    X, Y, meta = build_arrays(frames)
    X_train, _, X_val, _ = split_train_val(X, Y, val_ratio=0.2, seed=0, episodes=meta["episodes"])

    normalizer = Normalizer.fit(X_train)
    assert normalizer.dim == 13
    transformed = normalizer.transform(X_train)
    assert transformed.shape == X_train.shape
    assert transformed.dtype == np.float32
    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-3)
    restored = normalizer.inverse_transform(transformed)
    assert np.allclose(restored, X_train, atol=1e-4)

    path = tmp_path / "normalizer.npz"
    saved = normalizer.save(path)
    assert Path(saved).exists()
    loaded = Normalizer.load(path)
    assert np.allclose(loaded.mean, normalizer.mean)
    assert np.allclose(loaded.std, normalizer.std)
    assert np.allclose(loaded.transform(X_val), normalizer.transform(X_val))

    with pytest.raises(ValueError):
        Normalizer.fit(np.empty((0, 13), dtype=np.float32))
    with pytest.raises(ValueError):
        normalizer.transform(np.zeros((2, 12), dtype=np.float32))


def test_skips_bad_lines(tmp_path):
    path = tmp_path / "mixed_bad.jsonl.gz"
    header, frames, footer = _make_episode_data(seed=99, n_frames=3)
    broken_frame = dict(frames[1])
    broken_frame.pop("q")  # 缺字段 -> 跳行
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps(header) + "\n")
        handle.write(json.dumps(frames[0]) + "\n")
        handle.write("{ this is not json\n")
        handle.write(json.dumps(frames[2]) + "\n")
        handle.write(json.dumps(broken_frame) + "\n")
        handle.write(json.dumps(footer) + "\n")

    loaded_frames, episodes_meta = load_episodes([path])
    assert len(loaded_frames) == 2
    assert episodes_meta[0]["n_skipped_lines"] == 2
    assert len(episodes_meta[0]["skipped"]) == 2


def test_explicit_errors_instead_of_silent_returns(tmp_path):
    with pytest.raises(TypeError):
        load_episodes(None)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        load_episodes([tmp_path / "missing.jsonl.gz"])
    with pytest.raises(TypeError):
        build_arrays(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_arrays([])
    with pytest.raises(ValueError):
        split_train_val(np.zeros((4, 13), dtype=np.float32), np.zeros((3, 7), dtype=np.float32))
    with pytest.raises(ValueError):
        split_train_val(np.zeros((4, 13), dtype=np.float32), np.zeros((4, 7), dtype=np.float32), val_ratio=1.5)
    # 非 gzip 文件：明确 ValueError
    not_gzip = tmp_path / "not_gzip.jsonl.gz"
    not_gzip.write_text("这不是 gzip 数据", encoding="utf-8")
    with pytest.raises(ValueError):
        load_episodes([not_gzip])
    # 缺少 header：明确 ValueError
    no_header = tmp_path / "no_header.jsonl.gz"
    with gzip.open(no_header, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "footer", "success": False, "n": 0}) + "\n")
    with pytest.raises(ValueError):
        load_episodes([no_header])
    # 损坏的模型文件：明确 ValueError
    broken_model = tmp_path / "broken.pt"
    broken_model.write_text("not a torch checkpoint", encoding="utf-8")
    with pytest.raises(ValueError):
        load_policy(broken_model)
    with pytest.raises(FileNotFoundError):
        load_policy(tmp_path / "missing.pt")
    # 训练器配置/路径的显式异常
    with pytest.raises(TypeError):
        BCTrainer(None, {})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BCTrainer([], {})
    with pytest.raises(ValueError):
        BCTrainer([tmp_path / "dummy.jsonl.gz"], {"epochs": 0})
    with pytest.raises(ValueError):
        BCTrainer([tmp_path / "dummy.jsonl.gz"], {"val_ratio": 1.0})
    with pytest.raises(ValueError):
        BCPolicy(obs_dim=0)


# ------------------------------------------------------------------- 训练
def test_trainer_real_training_and_inference(demo_paths):
    progress: list[dict] = []
    config = {
        "epochs": 3,
        "batch_size": 32,
        "lr": 1e-3,
        "val_ratio": 0.2,
        "hidden": (256, 256),
        "seed": 0,
        "weight_decay": 0.0,
    }
    trainer = BCTrainer(demo_paths, config, on_progress=progress.append)
    trainer.start()
    status = trainer.wait(timeout=300)

    assert status["state"] == "done", status["message"]
    assert status["epoch"] == 3
    assert status["epochs"] == 3
    assert len(status["curve"]) == 3
    assert math.isfinite(status["train_loss"])
    assert math.isfinite(status["val_loss"])

    result = trainer.result()
    assert result is not None
    curve = result["curve"]
    assert len(curve) == 3
    assert [item["epoch"] for item in curve] == [1, 2, 3]
    for item in curve:
        assert math.isfinite(item["train_loss"])
        assert math.isfinite(item["val_loss"])
    # 真实训练必须让训练损失下降（第 3 轮 < 第 1 轮）
    assert curve[2]["train_loss"] < curve[0]["train_loss"]
    assert result["train_loss"] == pytest.approx(curve[-1]["train_loss"], rel=1e-6)
    assert result["val_loss"] == pytest.approx(curve[-1]["val_loss"], rel=1e-6)
    assert result["epochs"] == 3
    assert result["n_train"] == 240
    assert result["n_val"] == 60
    assert result["device"] == "cpu"

    # epoch 回调：每轮一次，epoch 递增
    assert len(progress) == 3
    assert [item["epoch"] for item in progress] == [1, 2, 3]
    assert all(item["state"] == "running" for item in progress)

    # 模型文件真实存在，并位于约定的 Data/models 目录
    from app.config import MODEL_DIR

    model_path = Path(result["model_path"])
    assert model_path.exists()
    assert model_path.suffix == ".pt"
    assert model_path.name.startswith("bc_")
    assert model_path.parent.resolve() == Path(MODEL_DIR).resolve()
    assert model_path.stat().st_size > 0

    # 加载后结构与推理
    model, normalizer, meta = load_policy(model_path)
    assert isinstance(model, BCPolicy)
    assert model.obs_dim == 13 and model.act_dim == 7
    assert normalizer.dim == 13
    assert meta["n_train"] == 240
    assert meta["n_val"] == 60
    assert model.training is False

    # 训练确实改变了参数：与训练开始时的 state_dict 快照比较
    initial_state = trainer.initial_state_dict
    assert initial_state is not None
    trained_state = model.state_dict()
    key = "net.0.weight"
    assert key in initial_state and key in trained_state
    assert not torch.equal(initial_state[key], trained_state[key])

    # 推理输出形状与动作量级
    frames, _ = load_episodes(demo_paths)
    first = frames[0]
    snapshot = {
        "joints": [
            {"name": name, "pos": float(q), "vel": float(v)}
            for name, q, v in zip(JOINT_NAMES, first["q"], first["qd"])
        ],
        "tcp": first["tcp"],
        "gripper": {"opening_m": float(first["gripper"])},
    }
    runner = PolicyRunner(str(model_path))
    obs = runner.build_obs(snapshot, JOINT_NAMES)
    assert obs.shape == (13,)
    assert obs.dtype == np.float32
    assert np.allclose(obs[0:6], first["q"], atol=1e-6)
    assert np.allclose(obs[6:9], first["tcp"]["pos"], atol=1e-6)
    assert np.allclose(obs[9:12], first["tcp"]["euler"], atol=1e-6)
    assert np.isclose(obs[12], first["gripper"], atol=1e-6)

    action = runner.act(obs)
    assert action.shape == (7,)
    assert np.isfinite(action).all()

    X, Y, _ = build_arrays(frames)
    predictions = np.stack([runner.act(row) for row in X[:30]])
    assert predictions.shape == (30, 7)
    assert np.isfinite(predictions).all()
    assert float(np.abs(predictions).mean()) < 10.0

    # rollout：闭环回调每步都返回同一 snapshot；返回动作序列
    applied: list[np.ndarray] = []

    def apply_action(action7: np.ndarray):
        applied.append(np.asarray(action7).copy())
        return snapshot

    actions = runner.rollout(apply_action, n_steps=3, hz=20.0, obs0=obs)
    assert len(actions) == 3
    assert len(applied) == 3
    assert all(a.shape == (7,) for a in actions)
    assert np.allclose(actions[0], applied[0])

    # 没有初始观测时必须显式报错
    fresh_runner = PolicyRunner(str(model_path))
    with pytest.raises(ValueError):
        fresh_runner.rollout(lambda action7: None, n_steps=1, hz=10.0)


def test_trainer_stop_request(demo_paths, tmp_path):
    holder: dict[str, BCTrainer] = {}
    stop_requested = False

    def on_progress(snapshot: dict) -> None:
        nonlocal stop_requested
        if snapshot["epoch"] >= 1 and not stop_requested:
            stop_requested = True
            holder["trainer"].stop()

    trainer = BCTrainer(
        demo_paths,
        {
            "epochs": 20,
            "batch_size": 32,
            "hidden": (32, 32),
            "seed": 1,
            "model_dir": str(tmp_path / "models_stop"),
        },
        on_progress=on_progress,
    )
    holder["trainer"] = trainer
    trainer.start()
    status = trainer.wait(timeout=300)

    assert status["state"] == "stopped", status["message"]
    assert status["epoch"] == 1
    result = trainer.result()
    assert result is not None
    assert result["epochs"] == 1
    assert result["model_path"] is not None
    assert Path(result["model_path"]).exists()


def test_trainer_fails_on_missing_demo(tmp_path):
    trainer = BCTrainer(
        [tmp_path / "does_not_exist.jsonl.gz"],
        {"epochs": 1, "model_dir": str(tmp_path / "models_missing")},
    )
    trainer.start()
    status = trainer.wait(timeout=120)
    assert status["state"] == "failed"
    assert "不存在" in status["message"]
    result = trainer.result()
    assert result is not None and result["error"]


def test_trainer_nan_loss_fails_fast(demo_paths, tmp_path, monkeypatch):
    """故障注入：让网络输出 NaN，BCTrainer 必须立即失败并说明原因。"""
    import app.learning.trainer as trainer_module

    class NaNPolicy(torch.nn.Module):
        def __init__(self, obs_dim: int = 13, act_dim: int = 7, hidden=(256, 256)) -> None:
            super().__init__()
            self.obs_dim = obs_dim
            self.act_dim = act_dim
            self.hidden = tuple(hidden)
            self.dummy = torch.nn.Linear(1, 1)  # 给优化器一个参数

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return torch.full(
                (obs.shape[0], self.act_dim), float("nan"), dtype=obs.dtype, device=obs.device
            )

    monkeypatch.setattr(trainer_module, "BCPolicy", NaNPolicy)
    model_dir = tmp_path / "models_nan"
    trainer = BCTrainer(
        demo_paths,
        {"epochs": 1, "batch_size": 32, "hidden": (16,), "model_dir": str(model_dir)},
    )
    trainer.start()
    status = trainer.wait(timeout=120)

    assert status["state"] == "failed"
    assert "NaN" in status["message"]
    assert not model_dir.exists() or not list(model_dir.glob("bc_*.pt"))
