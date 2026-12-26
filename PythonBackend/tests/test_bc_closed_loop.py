"""M3 行为克隆 v2 闭环验收测试（真实 MuJoCo 物理 + 真实 PyTorch 训练）。

验证核心闭环链路：
1. 批量专家示教采集（真实 MuJoCo 步进 + TaskEvaluator 严格校验，支持 pick_place / push_goal / obstacle_pick_place）；
2. task_state 32/38 维观测构造与训练/推理一致性、同回合前瞻 delta_q 标签、按 episode 严格切分无泄漏；
3. BC v2（LayerNorm + 动作归一化 + 观测噪声 + 余弦退火 + 验证集最优权重 + 子步平滑插值执行）
   在未见随机种子上的真实 MuJoCo 闭环任务完成率 >= 70%（TaskEvaluator 严格判定落区且释放）；
4. /api/demos/collect_batch 与 /api/models/{id}/eval 接口契约与真执行。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch", reason="PyTorch 未安装，跳过 BC 闭环验收测试")

from app.api.server import create_app  # noqa: E402
from app.data.db import Database  # noqa: E402
from app.lab import Laboratory  # noqa: E402
from app.learning.dataset import (  # noqa: E402
    OBS_DIM_TASK_STATE,
    OBS_DIM_TASK_STATE_VEL,
    build_arrays,
    extract_task_state_obs,
    load_episodes,
    split_train_val_with_info,
)
from app.learning.inference import PolicyRunner  # noqa: E402


def _make_isolated_lab(tmp_path: Path, scene_name: str = "pick_place") -> tuple[Laboratory, Database]:
    db = Database(tmp_path / "bc_test.sqlite3")
    lab = Laboratory(scene_name=scene_name, realtime=False, start_engine=False, db=db)
    lab.recorder.demo_dir = tmp_path / "demos"
    return lab, db


def test_task_state_dataset_alignment_and_episode_split(tmp_path: Path) -> None:
    lab, db = _make_isolated_lab(tmp_path, "pick_place")
    try:
        res = lab.collect_demos(task="pick_place", n_episodes=4, base_seed=0, randomize=True)
        assert res["collected"] == 4, f"专家采集应全部通过: {res}"
        assert res["failed"] == 0
        assert res["total_frames"] > 400

        frames, episodes_meta = load_episodes(res["demo_paths"])
        X, Y, meta = build_arrays(
            frames,
            obs_mode="task_state",
            action_mode="delta_q",
            policy_hz=10.0,
            stride=2,
            filter_idle=True,
            episodes_meta=episodes_meta,
        )
        assert X.shape[1] == OBS_DIM_TASK_STATE == 32
        assert Y.shape[1] == 7
        assert meta["obs_mode"] == "task_state"
        assert meta["action_mode"] == "delta_q"
        assert meta["lookahead_steps"] == 10
        assert meta["n_frames"] < meta["n_raw_frames"]
        assert np.isfinite(X).all() and np.isfinite(Y).all()

        # 含速度分支为 38 维
        X_vel, _, meta_vel = build_arrays(
            frames,
            include_velocity=True,
            obs_mode="task_state",
            action_mode="delta_q",
            policy_hz=10.0,
            episodes_meta=episodes_meta,
        )
        assert X_vel.shape[1] == OBS_DIM_TASK_STATE_VEL == 38
        assert meta_vel["obs_dim"] == 38

        # 按 episode 严格分组切分，无任何跨集泄漏
        X_tr, Y_tr, X_val, Y_val, split_info = split_train_val_with_info(
            X, Y, val_ratio=0.25, seed=0, episodes=meta["episodes"]
        )
        assert split_info["split_mode"] == "episode_grouped"
        assert split_info["warning"] is None
        tr_eps = set(split_info["train_episodes"])
        val_eps = set(split_info["val_episodes"])
        assert tr_eps and val_eps and tr_eps.isdisjoint(val_eps)
        assert len(X_tr) + len(X_val) == len(X)

        # 训练帧与实时 Simulator.snapshot() 通过共用函数提取出的观测完全对齐
        lab.reset_task(seed=0, randomize=True, object_jitter_xy=0.045)
        for _ in range(15):
            lab.engine.sim.step_once(force=True)
        snap = lab.engine.sim.snapshot()
        goal_pos = list(lab.scene.zones[0].pos)
        obs_live = extract_task_state_obs(snap, target_object_name="red_cube", goal_pos=goal_pos)
        obs_demo0 = extract_task_state_obs(frames[0], target_object_name="red_cube", goal_pos=goal_pos)
        assert obs_live.shape == (32,)
        np.testing.assert_allclose(obs_live, obs_demo0, atol=1e-4)
    finally:
        lab.shutdown()
        db.close()


def test_collect_all_supported_expert_tasks(tmp_path: Path) -> None:
    lab, db = _make_isolated_lab(tmp_path, "pick_place")
    try:
        for task in ("pick_place", "push_goal", "obstacle_pick_place"):
            res = lab.collect_demos(task=task, n_episodes=2, base_seed=10, randomize=True)
            assert res["collected"] == 2, f"任务 {task} 采集失败: {res}"
            assert res["failed"] == 0
    finally:
        lab.shutdown()
        db.close()


def test_bc_v2_closed_loop_pick_place_unseen_seeds(tmp_path: Path) -> None:
    """核心验收：在 32 条随机示教上训练 BC v2，并在 10 个未见种子上达 >=70% 真实物理完成率。"""
    lab, db = _make_isolated_lab(tmp_path, "pick_place")
    try:
        col = lab.collect_demos(
            task="pick_place",
            n_episodes=32,
            base_seed=0,
            randomize=True,
            object_jitter_xy=0.045,
        )
        assert col["collected"] >= 30, f"专家采集通过率偏低: {col['collected']}/{col['requested']}"

        lab.training_start(
            col["demo_ids"],
            {
                "epochs": 75,
                "model_dir": str(tmp_path / "models"),
                "seed": 0,
            },
        )
        st = lab._trainer.wait(timeout=300.0)
        assert st["state"] == "done", st["message"]
        commit = lab.training_commit()
        assert commit["saved"] is True
        model_id = int(commit["model_id"])
        model_path = Path(commit["model_path"])
        assert model_path.is_file()

        # 验证保存的 v2 检查点与 PolicyRunner 元数据
        runner = PolicyRunner(str(model_path))
        assert runner.obs_dim == 32
        assert runner.act_dim == 7
        assert runner.obs_mode == "task_state"
        assert runner.action_mode == "delta_q"
        assert runner.action_normalizer is not None
        assert runner.meta.get("format_version") == 2
        assert runner.meta.get("split_info", {}).get("split_mode") == "episode_grouped"

        # 在 10 个未见随机种子（200..209）上跑真实 MuJoCo 闭环评测
        ev = lab.model_eval(
            model_id=model_id,
            episodes=10,
            eval_seed=200,
            randomize=True,
            max_steps=90,
        )
        assert ev["episodes"] == 10
        assert ev["task"] == "pick_place"
        assert ev["success_rate"] >= 0.70, (
            f"BC v2 未见种子闭环成功率未达标：{ev['successes']}/{ev['episodes']} "
            f"({ev['success_rate'] * 100:.0f}%)，逐回合：{ev['per_episode']}"
        )
        for ep in ev["per_episode"]:
            if ep["success"]:
                assert ep["predicates"] and ep["predicates"][0]["passed"] is True

        # 单回合 model_infer（非实时快速模式）也走 TaskEvaluator 严格判定
        lab.reset_task(seed=305, randomize=True, object_jitter_xy=0.045)
        for _ in range(15):
            lab.engine.sim.step_once(force=True)
        inf = lab.model_infer(steps=80, model_id=model_id, record=False, realtime=False)
        assert inf["eval_mode"] == "task_evaluator"
        assert inf["task_eval"]["has_task"] is True
        assert inf["success"] is True, f"单回合 model_infer 未完成任务: {inf['task_eval']}"
    finally:
        lab.shutdown()
        db.close()


def test_bc_v2_rest_endpoints(tmp_path: Path) -> None:
    lab, db = _make_isolated_lab(tmp_path, "pick_place")
    app = create_app(lab)
    try:
        with TestClient(app) as client:
            r_col = client.post(
                "/api/demos/collect_batch",
                json={"task": "pick_place", "n_episodes": 3, "base_seed": 5, "randomize": True},
            )
            assert r_col.status_code == 200
            col = r_col.json()["result"]
            assert col["collected"] == 3
            demo_ids = col["demo_ids"]

            r_tr = client.post(
                "/api/training/start",
                json={
                    "demo_ids": demo_ids,
                    "config": {"epochs": 4, "model_dir": str(tmp_path / "api_models")},
                },
            )
            assert r_tr.status_code == 200
            lab._trainer.wait(timeout=120.0)

            r_cm = client.post("/api/training/commit", json={})
            assert r_cm.status_code == 200
            mid = int(r_cm.json()["result"]["model_id"])

            r_ld = client.post(f"/api/models/{mid}/load", json={})
            assert r_ld.status_code == 200
            ld = r_ld.json()["result"]
            assert ld["obs_dim"] == 32
            assert ld["obs_mode"] == "task_state"
            assert ld["action_mode"] == "delta_q"

            r_ev = client.post(
                f"/api/models/{mid}/eval",
                json={"episodes": 2, "eval_seed": 500, "randomize": True, "max_steps": 15},
            )
            assert r_ev.status_code == 200
            ev = r_ev.json()["result"]
            assert ev["episodes"] == 2
            assert len(ev["per_episode"]) == 2
            assert 0.0 <= float(ev["success_rate"]) <= 1.0

            # 若场景处于“物体已在目标区内（satisfied=True）”状态，直接调 /infer 必须自动重置，不能 5 步 0 位移假成功
            obj0 = lab.scene.objects[0]
            z0 = lab.scene.zones[0]
            lab.engine.sim.set_object_pose(obj0.object_id, (z0.pos[0], z0.pos[1], obj0.half_height()))
            assert lab.evaluate_task()["satisfied"] is True
            r_inf = client.post(
                f"/api/models/{mid}/infer",
                json={"steps": 12, "hz": 20.0, "record": False},
            )
            assert r_inf.status_code == 200, r_inf.text
            inf = r_inf.json()["result"]
            assert inf["auto_reset"] is True
            assert inf["steps"] == 12

            # 显式 reset_before=False 时不自动重置
            lab.engine.sim.set_object_pose(obj0.object_id, (z0.pos[0], z0.pos[1], obj0.half_height()))
            r_no_reset = client.post(
                f"/api/models/{mid}/infer",
                json={"steps": 12, "hz": 20.0, "record": False, "reset_before": False},
            )
            assert r_no_reset.status_code == 200, r_no_reset.text
            assert r_no_reset.json()["result"]["auto_reset"] is False

            # 跨任务场景（如 peg_insertion）调用 task_state BC v2 /infer 必须自动切回绑定场景 pick_place 并重置
            assert client.post("/api/scene/preset", json={"name": "peg_insertion"}).status_code == 200
            r_cross = client.post(
                f"/api/models/{mid}/infer",
                json={"steps": 12, "hz": 20.0, "record": False},
            )
            assert r_cross.status_code == 200, r_cross.text
            assert lab.scene.name == "pick_place"
            assert r_cross.json()["result"]["auto_reset"] is True
    finally:
        db.close()
