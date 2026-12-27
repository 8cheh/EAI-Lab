"""M4A 可复现 PPO 与 push 环境重构验证测试（真实 MuJoCo 物理 + 纯 PyTorch）。

覆盖：
1. GAE 严格区分 terminated（真实终止）与 truncated（超时截断自举）；
2. RunningMeanStd 观测归一化、v2 检查点往返序列化与 eval_seed 确定性复测；
3. push 闭合指同步重置、v2 25 维相对观测与 snapshot 对齐、ee_delta 3 维雅可比 DLS 映射至真实 6 轴执行器；
4. Laboratory.rl_start / rl_commit / rl_infer(eval_seed) / rl_play(reach & push) 端到端闭环。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch 未安装，跳过 PPO 可复现性测试")

from app.data.db import Database  # noqa: E402
from app.lab import Laboratory  # noqa: E402
from app.learning.rl import (  # noqa: E402
    OBS_DIM,
    PPO,
    POLICY_FORMAT_VERSION,
    RECOMMENDED_CONFIGS,
    RLEnv,
    RLTrainer,
    RunningMeanStd,
    evaluate_policy,
    load_policy,
    observation_from_snapshot,
)
from app.simulation.model_builder import FINGER_CLOSED  # noqa: E402


# --------------------------------------------------------- 1. GAE 截断自举
def test_gae_truncation_bootstrapping_differs_from_termination() -> None:
    rewards = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    values = np.array([10.0, 12.0, 5.0, 6.0], dtype=np.float64)
    dones = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    gamma = 0.99
    lam = 0.95
    last_val = 7.0

    # 真实终止（done=1, truncated=0）：t=1 的下一状态价值归零，不跨回合传递
    adv_term, ret_term = PPO.compute_gae(
        rewards, values, dones, last_val, gamma, lam,
        truncated=np.array([0.0, 0.0, 0.0, 0.0]),
        terminal_values=np.array([0.0, 50.0, 0.0, 0.0]),
    )
    assert math.isclose(adv_term[1], rewards[1] - values[1], rel_tol=1e-9, abs_tol=1e-9)

    # 超时截断（done=1, truncated=1）：t=1 用真实末态价值 50.0 自举，但仍不跨回合泄漏 t=2 优势
    adv_trunc, ret_trunc = PPO.compute_gae(
        rewards, values, dones, last_val, gamma, lam,
        truncated=np.array([0.0, 1.0, 0.0, 0.0]),
        terminal_values=np.array([0.0, 50.0, 0.0, 0.0]),
    )
    expected_adv1 = rewards[1] + gamma * 50.0 - values[1]
    assert math.isclose(adv_trunc[1], expected_adv1, rel_tol=1e-9, abs_tol=1e-9)
    assert adv_trunc[1] > adv_term[1] + 40.0
    # 确认 t=2, 3（下一回合）的优势不受 t=1 截断方式影响
    np.testing.assert_allclose(adv_trunc[2:], adv_term[2:], atol=1e-12)
    # 确认 t=0（同一回合前一步）正确接收截断自举优势
    expected_adv0 = (rewards[0] + gamma * values[1] - values[0]) + gamma * lam * expected_adv1
    assert math.isclose(adv_trunc[0], expected_adv0, rel_tol=1e-9, abs_tol=1e-9)
    np.testing.assert_allclose(ret_trunc, adv_trunc + values, atol=1e-12)

    # 真实环境超时步应标记 truncated=True, terminated=False
    env = RLEnv("reach", config={"max_episode_steps": 3, "reach_success_m": 1e-6}, seed=5)
    env.reset()
    info = {}
    for _ in range(3):
        _, _, done, info = env.step(np.zeros(6))
    assert done is True
    assert info["truncated"] is True
    assert info["terminated"] is False
    assert info["timeout"] is True


# ----------------------------------------- 2. RunningMeanStd & eval_seed 复测
def test_running_mean_std_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    data = rng.normal(loc=3.5, scale=2.0, size=(200, 5))
    rms = RunningMeanStd((5,), clip=5.0)
    rms.update(data[:80])
    rms.update(data[80:])
    np.testing.assert_allclose(rms.mean, data.mean(axis=0), atol=1e-2)
    np.testing.assert_allclose(rms.var, data.var(axis=0), atol=5e-2)

    restored = RunningMeanStd.from_dict(rms.to_dict())
    sample = np.array([3.5, 100.0, -100.0, 1.5, 5.5], dtype=np.float32)
    norm_a = rms.normalize(sample)
    norm_b = restored.normalize(sample)
    np.testing.assert_allclose(norm_a, norm_b, atol=1e-6)
    assert np.all(norm_a <= 5.0) and np.all(norm_a >= -5.0)

    # 真实训练 2 update（启用 normalize_obs + v2 + 固定 eval_seed）并校验检查点与复测一致性
    cfg = {
        "total_updates": 2,
        "steps_per_update": 128,
        "minibatch_size": 64,
        "normalize_obs": True,
        "eval_episodes": 3,
        "eval_seed": 4321,
        "model_dir": str(tmp_path / "models"),
        "log_dir": str(tmp_path / "logs"),
        "env": {"obs_version": "v2", "max_episode_steps": 30},
    }
    trainer = RLTrainer(task="reach", config=cfg, seed=7)
    trainer.start()
    status = trainer.wait(timeout=120.0)
    assert status["state"] == "done", status["message"]

    res = trainer.result()
    runner = load_policy(res["model_path"])
    assert runner.meta["format_version"] == POLICY_FORMAT_VERSION
    assert runner.obs_rms is not None
    assert runner.obs_version == "v2"
    assert runner.action_mode == "joint_delta"

    env_a = RLEnv("reach", config=runner.env_config, seed=99)
    env_b = RLEnv("reach", config=runner.env_config, seed=1)
    ev1 = evaluate_policy(env_a, runner.act, episodes=3, eval_seed=4321)
    ev2 = evaluate_policy(env_b, runner.act, episodes=3, eval_seed=4321)
    assert ev1["eval_seed"] == 4321
    assert ev1["success_rate"] == ev2["success_rate"]
    np.testing.assert_allclose(ev1["returns"], ev2["returns"], atol=1e-6)
    np.testing.assert_allclose(ev1["returns"], res["eval"]["returns"], atol=1e-5)


# ----------------------- 3. push 闭合指同步 / v2 观测对齐 / ee_delta 雅可比 DLS
def test_push_v2_closed_fingers_ee_delta_and_snapshot_alignment() -> None:
    push_env_cfg = dict(RECOMMENDED_CONFIGS["push"]["env"])
    env = RLEnv("push", config=push_env_cfg, seed=13)
    assert env.obs_dim == OBS_DIM["push"] == 25
    assert env.act_dim == 3
    assert env.action_mode == "ee_delta"
    assert env.obs_version == "v2"
    assert env.action_repeat == int(push_env_cfg["action_repeat"])

    obs0 = env.reset()
    assert obs0.shape == (25,)
    assert np.isfinite(obs0).all()

    # 校验闭合指同步 reset：qpos/ctrl 均处于 FINGER_CLOSED 且初始指速为 0
    fl_q = float(env.sim.data.qpos[env._grip_qpos_adr[0]])
    fr_q = float(env.sim.data.qpos[env._grip_qpos_adr[1]])
    fl_v = float(env.sim.data.qvel[env._grip_dof_adr[0]])
    fr_v = float(env.sim.data.qvel[env._grip_dof_adr[1]])
    assert math.isclose(fl_q, FINGER_CLOSED, abs_tol=1e-6)
    assert math.isclose(fr_q, FINGER_CLOSED, abs_tol=1e-6)
    assert abs(fl_v) < 1e-9 and abs(fr_v) < 1e-9
    assert math.isclose(float(env.sim.data.ctrl[6]), FINGER_CLOSED, abs_tol=1e-6)
    assert math.isclose(float(env.sim.data.ctrl[7]), FINGER_CLOSED, abs_tol=1e-6)
    assert obs0[-1] <= 1e-5, "push 初始夹爪归一化开口应为 0"

    # 校验 observation_from_snapshot(obs_version='v2') 与 RLEnv.observation() 逐维等价
    snap0 = env.sim.snapshot()
    obs_snap = observation_from_snapshot(snap0, env.goal, task="push", obs_version="v2")
    np.testing.assert_allclose(obs_snap, obs0, atol=1e-5)

    # 3 维 ee_delta 动作应通过真实雅可比 DLS 驱动 6 轴执行器 data.ctrl[:6]
    ctrl_before = env.sim.data.ctrl[:6].copy()
    tcp_before = env._tcp_position().copy()
    obs1, reward, done, info = env.step(np.array([0.8, -0.6, 0.3], dtype=np.float32))
    assert obs1.shape == (25,)
    assert np.isfinite(obs1).all() and math.isfinite(reward)
    assert "tcp_behind_distance" in info
    assert "terminated" in info and "truncated" in info
    assert float(np.linalg.norm(env.sim.data.ctrl[:6] - ctrl_before)) > 1e-3
    assert float(np.linalg.norm(env._tcp_position() - tcp_before)) > 1e-3
    with pytest.raises(ValueError):
        env.step(np.zeros(6))  # ee_delta 模式只接受 3 维动作

    # 同步校验 reach v2 观测与 snapshot 对齐
    reach_env = RLEnv("reach", config={"obs_version": "v2"}, seed=5)
    r_obs = reach_env.reset()
    r_snap = observation_from_snapshot(reach_env.sim.snapshot(), reach_env.target, task="reach", obs_version="v2")
    np.testing.assert_allclose(r_snap, r_obs, atol=1e-5)


# ---------------------------- 4. Laboratory RL 接口（含 push rl_play & eval_seed）
def test_lab_rl_push_and_reach_eval_seed_and_play(tmp_path: Path) -> None:
    db = Database(tmp_path / "rl_repro.sqlite3")
    lab = Laboratory(scene_name="push_goal", realtime=False, start_engine=False, db=db)
    try:
        # 1) 训练并提交 2-update push（自动继承 RECOMMENDED_CONFIGS['push'] 的 ee_delta + v2 + normalize_obs）
        lab.rl_start(
            task="push",
            config={
                "total_updates": 2,
                "steps_per_update": 64,
                "minibatch_size": 32,
                "eval_episodes": 2,
                "eval_seed": 2025,
                "model_dir": str(tmp_path / "models"),
                "log_dir": str(tmp_path / "logs"),
                "env": {"max_episode_steps": 25},
            },
            seed=3,
        )
        assert lab._rl is not None
        st = lab._rl.wait(timeout=120.0)
        assert st["state"] == "done", st["message"]
        assert st["act_dim"] == 3
        commit = lab.rl_commit()
        push_model_id = int(commit["model_id"])

        # 固定 eval_seed 两次评估结果严格一致
        inf1 = lab.rl_infer(model_id=push_model_id, episodes=2, eval_seed=2025)
        inf2 = lab.rl_infer(model_id=push_model_id, episodes=2, eval_seed=2025)
        assert inf1["task"] == "push"
        assert inf1["action_mode"] == "ee_delta"
        assert inf1["obs_version"] == "v2"
        assert inf1["eval_seed"] == 2025
        np.testing.assert_allclose(inf1["eval"]["returns"], inf2["eval"]["returns"], atol=1e-6)

        # rl_play 支持从非 push_goal 场景（如 peg_insertion）自动切场景并热更新目标区 + 广播 scene_model
        lab.load_preset("peg_insertion")
        notified_revs: list[int] = []
        lab.engine.add_scene_listener(notified_revs.append)
        try:
            rev_before = lab.engine.scene_revision
            play_res = lab.rl_play(
                model_id=push_model_id,
                steps=None,
                record=True,
                seed=12,
                realtime=False,
            )
            assert lab.scene.name == "push_goal"
            assert play_res["task"] == "push"
            assert play_res["action_mode"] == "ee_delta"
            assert 1 <= play_res["steps"] <= 25  # steps=None 自动按 checkpoint max_episode_steps 封顶
            assert math.isfinite(float(play_res["final_distance_m"]))
            assert "object_pos" in play_res and len(play_res["object_pos"]) == 3
            assert play_res["replay"] is not None
            assert lab.engine.scene_revision > rev_before
            assert len(notified_revs) >= 1
            np.testing.assert_allclose(
                lab.scene.zones[0].pos[:2], play_res["target"][:2], atol=1e-6
            )
        finally:
            lab.engine.remove_scene_listener(notified_revs.append)

        # 2) 同时验证 reach rl_play、按 task 过滤模型与连续无种子调用不撞同一目标
        lab.rl_start(
            task="reach",
            config={
                "total_updates": 2,
                "steps_per_update": 64,
                "minibatch_size": 32,
                "eval_episodes": 2,
                "eval_seed": 1025,
                "model_dir": str(tmp_path / "models"),
                "log_dir": str(tmp_path / "logs"),
                "env": {"max_episode_steps": 25},
            },
            seed=4,
        )
        assert lab._rl is not None
        st_r = lab._rl.wait(timeout=120.0)
        assert st_r["state"] == "done", st_r["message"]
        reach_model_id = int(lab.rl_commit()["model_id"])

        # 最新模型是 reach，不传 model_id 但指定 task="push" 必须选中 push 模型而非 reach
        inf_by_task_push = lab.rl_infer(model_id=None, episodes=2, eval_seed=2025, task="push")
        assert inf_by_task_push["model_id"] == push_model_id
        assert inf_by_task_push["task"] == "push"
        inf_by_task_reach = lab.rl_infer(model_id=None, episodes=2, eval_seed=1025, task="reach")
        assert inf_by_task_reach["model_id"] == reach_model_id
        assert inf_by_task_reach["task"] == "reach"

        # 连续两次无 seed 调用 rl_play("reach") 应采出不同目标，且目标距当前 TCP >= 0.08 m
        tcp_before_1 = np.asarray(lab.engine.sim.snapshot()["tcp"]["pos"], dtype=np.float64)
        play_r1 = lab.rl_play(
            model_id=reach_model_id,
            steps=20,
            record=False,
            seed=None,
            realtime=False,
        )
        tcp_before_2 = np.asarray(lab.engine.sim.snapshot()["tcp"]["pos"], dtype=np.float64)
        play_r2 = lab.rl_play(
            model_id=reach_model_id,
            steps=20,
            record=False,
            seed=None,
            realtime=False,
        )
        assert play_r1["task"] == "reach" and play_r2["task"] == "reach"
        assert play_r1["steps"] >= 1 and play_r2["steps"] >= 1
        assert math.isfinite(float(play_r1["final_distance_m"]))
        assert float(np.linalg.norm(np.asarray(play_r1["target"]) - tcp_before_1)) >= 0.08
        assert float(np.linalg.norm(np.asarray(play_r2["target"]) - tcp_before_2)) >= 0.08
        assert not np.allclose(play_r1["target"], play_r2["target"], atol=1e-6)
    finally:
        lab.shutdown()
        db.close()
