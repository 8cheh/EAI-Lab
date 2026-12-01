"""PPO 强化学习模块的 pytest 测试（真实 MuJoCo 物理 + 真实 PyTorch 训练）。

覆盖契约要求：

* ``RLEnv`` 的 reset / step 形状、观测有限、奖励有限、动作维度校验；
* reach 目标采样在工作空间范围内、经真实 MuJoCo IK 校验可达；
* push 环境观测 25 维、物体落在桌面上；
* ``RLTrainer`` 真实跑 2 个 PPO update（``steps_per_update=128``）：
  损失有限、曲线 ≥2 点、模型文件存在、``load_policy`` 输出 6 维且落在 [-1, 1]；
* reach 训练 smoke：eval 真跑 1 个回合并返回数值。

这些测试不做收敛性断言（2 个 update 远不足以收敛），但所有 loss / reward /
eval 数值都来自真实训练与前向，没有任何预置的假曲线。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch 未安装，跳过 PPO 测试")

from app.learning.rl import (  # noqa: E402
    ACT_DIM,
    OBS_DIM,
    PolicyRunner,
    RLEnv,
    RLTrainer,
    load_policy,
)


# ------------------------------------------------------------------ 工具
def _all_finite(values) -> bool:
    return all(math.isfinite(float(v)) for v in np.asarray(values).reshape(-1))


def _train_short(
    tmp_path: Path,
    *,
    task: str = "reach",
    updates: int = 2,
    steps_per_update: int = 128,
    eval_episodes: int = 1,
) -> tuple[RLTrainer, dict]:
    config = {
        "total_updates": updates,
        "steps_per_update": steps_per_update,
        "minibatch_size": 64,
        "eval_episodes": eval_episodes,
        "model_dir": str(tmp_path / "models"),
        "log_dir": str(tmp_path / "logs"),
    }
    trainer = RLTrainer(task=task, config=config, seed=0)
    trainer.start()
    status = trainer.wait(timeout=300.0)
    return trainer, status


# ------------------------------------------------------------------ 环境
def test_reach_env_reset_step_contract() -> None:
    env = RLEnv("reach", config={"max_episode_steps": 40}, seed=11)
    assert env.obs_dim == OBS_DIM["reach"] == 19
    assert env.act_dim == ACT_DIM == 6

    obs = env.reset()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (19,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()

    first_target = env.target.copy()
    obs = env.reset()
    assert obs.shape == (19,)
    assert not np.allclose(first_target, env.target), "每次 reset 应重新随机目标"

    prev_episode = env.episodes
    for i in range(40):
        action = np.zeros(6) if i < 10 else 0.5 * np.sin(np.arange(6) + i)
        obs, reward, done, info = env.step(action)
        assert obs.shape == (19,)
        assert np.isfinite(obs).all()
        assert math.isfinite(float(reward))
        assert isinstance(done, bool)
        for key in ("distance", "success", "timeout", "episode_step", "episode"):
            assert key in info
        assert math.isfinite(float(info["distance"])) and float(info["distance"]) >= 0.0
        if done:
            break

    # 动作维度/数值校验必须显式报错
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.zeros(5))
    with pytest.raises(ValueError):
        env.step(np.array([np.nan, 0, 0, 0, 0, 0]))


def test_reach_targets_random_and_ik_reachable() -> None:
    env = RLEnv("reach", config={"max_episode_steps": 30}, seed=7)
    low = np.array([0.25, -0.25, 0.10])
    high = np.array([0.55, 0.25, 0.30])
    targets = []
    for _ in range(5):
        env.reset()
        target = env.target.copy()
        targets.append(target)
        assert target.shape == (3,)
        assert np.isfinite(target).all()
        assert np.all(target >= low - 1e-9), f"目标超出采样范围: {target}"
        assert np.all(target <= high + 1e-9), f"目标超出采样范围: {target}"
        assert target[2] >= 0.05, "目标必须位于桌面上方 5 cm 以上"
        # 用真实 MuJoCo IK 复核可达性（不是解析式假校验）
        result = env.kin.ik(target, q_seed=None, pos_tol=3e-3, max_iters=160)
        assert result.ok, f"目标不可达: {target}, {result.message}"

    distinct = {tuple(np.round(t, 4)) for t in targets}
    assert len(distinct) >= 3, "目标应随机变化"
    q = env.sim.joint_positions()
    assert np.isfinite(q).all()


def test_push_env_observation_dim() -> None:
    env = RLEnv("push", config={"max_episode_steps": 20}, seed=3)
    assert env.obs_dim == OBS_DIM["push"] == 25
    obs = env.reset()
    assert obs.shape == (25,)
    assert np.isfinite(obs).all()

    obs, reward, done, _info = env.step(np.zeros(6))
    assert obs.shape == (25,)
    assert np.isfinite(obs).all()
    assert math.isfinite(float(reward))
    assert isinstance(done, bool)
    # 物体真实落在桌面上（z = 半高 0.02 m），没有穿模/悬空
    object_pos = env._object_position()
    assert np.isfinite(object_pos).all()
    assert 0.019 <= object_pos[2] <= 0.040, f"物体高度异常: {object_pos}"


# ------------------------------------------------------------------ 训练
def test_ppo_training_two_updates_and_model(tmp_path: Path) -> None:
    trainer, status = _train_short(tmp_path, updates=2, steps_per_update=128, eval_episodes=1)

    assert status["state"] == "done", status["message"]
    assert status["task"] == "reach"
    assert status["update"] == 2
    assert status["total_updates"] == 2
    assert status["obs_dim"] == 19
    assert status["act_dim"] == 6
    assert status["steps"] == 2 * 128
    assert status["episodes"] >= 1
    assert math.isfinite(status["elapsed_s"]) and status["elapsed_s"] > 0

    curve = status["curve"]
    assert len(curve) >= 2
    for point in curve:
        for key in ("update", "mean_return", "success_rate", "actor_loss", "value_loss"):
            assert key in point
        assert _all_finite([point["mean_return"], point["success_rate"],
                            point["actor_loss"], point["value_loss"]])

    result = trainer.result()
    assert result["task"] == "reach"
    assert len(result["curve"]) == len(curve)
    model_path = Path(result["model_path"])
    assert model_path.is_file() and model_path.stat().st_size > 0

    # 训练日志在每个 update 后真实落盘
    logs = sorted((tmp_path / "logs").glob("rl_train_*.json"))
    assert logs, "缺少训练日志"
    payload = json.loads(logs[-1].read_text(encoding="utf-8"))
    assert payload["task"] == "reach"
    assert payload["status"]["update"] == 2
    assert len(payload["status"]["curve"]) == 2

    # 加载策略并真实推理
    runner = load_policy(str(model_path))
    assert isinstance(runner, PolicyRunner)
    assert runner.task == "reach"
    assert runner.obs_dim == 19
    assert runner.act_dim == 6
    env = RLEnv("reach", config={"max_episode_steps": 10}, seed=5)
    obs = env.reset()
    action = runner.act(obs)
    assert action.shape == (6,)
    assert action.dtype == np.float32
    assert np.isfinite(action).all()
    assert np.all(action >= -1.0) and np.all(action <= 1.0)
    # 确定性策略：同一观测两次输出一致
    np.testing.assert_allclose(action, runner.act(obs), atol=1e-6)


def test_reach_training_eval_smoke(tmp_path: Path) -> None:
    trainer, status = _train_short(tmp_path, updates=2, steps_per_update=128, eval_episodes=1)

    assert status["state"] == "done", status["message"]
    assert len(status["curve"]) == 2
    result = trainer.result()
    evaluation = result["eval"]
    assert isinstance(evaluation, dict)
    assert evaluation["episodes"] == 1
    assert 0.0 <= float(evaluation["success_rate"]) <= 1.0
    assert math.isfinite(float(evaluation["mean_return"]))
    assert math.isfinite(float(evaluation["mean_length"]))
    assert float(evaluation["mean_length"]) >= 1.0
    # 2 个 update 不要求收敛，但 eval 必须来自真实回合
    assert len(evaluation["returns"]) == 1
    assert Path(result["model_path"]).is_file()
