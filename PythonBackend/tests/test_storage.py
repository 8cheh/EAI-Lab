"""SQLite 科研数据、勋章与课程测试（全部使用 tmp_path 临时数据库，不污染真实数据）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.data.db import Database  # noqa: E402
from app.data.medals import MEDALS, MedalService  # noqa: E402
from app.lab import Laboratory  # noqa: E402
from app.tasks.curriculum import LESSONS, check_lesson, list_lessons  # noqa: E402


@pytest.fixture()
def db(tmp_path: Path):
    database = Database(tmp_path / "eai_test.sqlite3")
    yield database
    database.close()


# ------------------------------------------------------------------ 实验
def test_experiment_create_list_get(db: Database) -> None:
    scene = {"name": "basic", "objects": [{"object_id": "o1", "kind": "cube"}]}
    exp_id = db.create_experiment("实验 A", scene, {"speed": 1.5}, notes="备注")
    assert exp_id > 0

    items = db.list_experiments()
    assert len(items) == 1
    item = items[0]
    assert item["id"] == exp_id
    assert item["name"] == "实验 A"
    assert item["scene"] == scene
    assert item["params"] == {"speed": 1.5}
    assert item["notes"] == "备注"
    assert item["created_at"] > 0 and item["updated_at"] > 0

    got = db.get_experiment(exp_id)
    assert got is not None and got["scene"] == scene and got["params"] == {"speed": 1.5}
    assert db.get_experiment(999999) is None


# ------------------------------------------------------------------ 示教
def test_demonstration_add_list_delete(db: Database, tmp_path: Path) -> None:
    path = str(tmp_path / "demo1.jsonl")
    demo_id = db.add_demonstration(
        "demo-1", "pick_place", path, n_frames=120, duration_s=4.5,
        scene={"name": "pick_place"}, meta={"source": "manual"}, success=True,
    )
    assert demo_id > 0

    demos = db.list_demonstrations()
    assert len(demos) == 1
    demo = demos[0]
    assert demo["name"] == "demo-1" and demo["task"] == "pick_place"
    assert demo["n_frames"] == 120 and demo["duration_s"] == pytest.approx(4.5)
    assert demo["file_path"] == path
    assert demo["scene"] == {"name": "pick_place"}
    assert demo["meta"] == {"source": "manual"}
    assert demo["success"] == 1

    assert db.get_demonstration(demo_id)["name"] == "demo-1"
    deleted = db.delete_demonstration(demo_id)
    assert deleted is not None and deleted["id"] == demo_id
    assert db.list_demonstrations() == []
    assert db.get_demonstration(demo_id) is None
    assert db.delete_demonstration(demo_id) is None


# ------------------------------------------------------------------ 模型
def test_model_add_and_list(db: Database, tmp_path: Path) -> None:
    model_id = db.add_model(
        "bc_model", str(tmp_path / "m.pt"), kind="bc", meta={"hidden": [256, 256]},
        train_loss=0.123, val_loss=0.456, epochs=30, dataset_id=7,
    )
    assert model_id > 0
    models = db.list_models()
    assert len(models) == 1
    model = models[0]
    assert model["name"] == "bc_model" and model["kind"] == "bc"
    assert model["meta"] == {"hidden": [256, 256]}
    assert model["train_loss"] == pytest.approx(0.123)
    assert model["val_loss"] == pytest.approx(0.456)
    assert model["epochs"] == 30 and model["dataset_id"] == 7
    assert db.get_model(model_id)["path"].endswith("m.pt")
    assert db.get_model(999999) is None


# ------------------------------------------------------------ 训练 run 曲线
def test_training_run_start_finish_and_curve(db: Database) -> None:
    run_id = db.start_training({"epochs": 3, "lr": 1e-3}, model_id=None)
    assert run_id > 0
    running = db.get_training_run(run_id)
    assert running["status"] == "running"
    assert running["config"] == {"epochs": 3, "lr": 1e-3}
    assert running["curve"] == []
    assert running["ended_at"] is None

    curve = [{"epoch": 1, "train_loss": 0.9, "val_loss": 1.0},
             {"epoch": 2, "train_loss": 0.5, "val_loss": 0.6},
             {"epoch": 3, "train_loss": 0.3, "val_loss": 0.4}]
    db.finish_training(run_id, status="done", curve=curve, train_loss=0.3,
                       val_loss=0.4, model_id=11)
    done = db.get_training_run(run_id)
    assert done["status"] == "done"
    assert done["ended_at"] is not None
    assert len(done["curve"]) == 3
    assert done["curve"][1]["train_loss"] == pytest.approx(0.5)
    assert done["final_train_loss"] == pytest.approx(0.3)
    assert done["final_val_loss"] == pytest.approx(0.4)
    assert done["model_id"] == 11
    assert done["error"] is None


# ------------------------------------------------------------ 运行记录 runs
def test_run_start_finish(db: Database) -> None:
    run_id = db.start_run("manual", "手动运行", experiment_id=None)
    run = db.get_run(run_id)
    assert run["kind"] == "manual" and run["label"] == "手动运行"
    assert run["ended_at"] is None and run["success"] is None

    db.finish_run(run_id, success=True, score=0.88, metrics={"steps": 42},
                  logs=["启动", "完成"])
    done = db.get_run(run_id)
    assert done["success"] == 1
    assert done["score"] == pytest.approx(0.88)
    assert done["metrics"] == {"steps": 42}
    assert done["logs"] == ["启动", "完成"]
    assert done["ended_at"] is not None


# ------------------------------------------------------------- Benchmark
def test_benchmark_add_and_success_rate(db: Database) -> None:
    db.add_benchmark("pick_place", True, 10.0, 0.004, {"a": 1})
    db.add_benchmark("pick_place", True, 20.0, 0.008, {"b": 2})
    db.add_benchmark("pick_place", False, 30.0, None, {"reason": "抓取失败"})
    db.add_benchmark("stack3", True, 5.0, None)

    rate = db.benchmark_success_rate("pick_place")
    assert rate["task"] == "pick_place"
    assert rate["attempts"] == 3
    assert rate["successes"] == 2
    assert rate["success_rate"] == pytest.approx(2 / 3)
    assert rate["avg_duration_s"] == pytest.approx(20.0)
    assert rate["best_duration_s"] == pytest.approx(10.0)

    rows = db.list_benchmarks("pick_place")
    assert len(rows) == 3
    assert all(isinstance(r["metrics"], dict) for r in rows)
    assert db.benchmark_success_rate("stack3")["success_rate"] == pytest.approx(1.0)

    empty = db.benchmark_success_rate("no_such_task")
    assert empty["attempts"] == 0 and empty["success_rate"] == 0.0
    assert empty["best_duration_s"] is None


# ---------------------------------------------------------------- 勋章写入
def test_award_medal_only_once(db: Database) -> None:
    assert db.award_medal("first_grasp", "首次成功抓取", "note-1") is True
    assert db.award_medal("first_grasp", "首次成功抓取", "note-2") is False
    medals = db.list_medals()
    assert len(medals) == 1
    assert medals[0]["key"] == "first_grasp"
    assert medals[0]["note"] == "note-1"


# ---------------------------------------------------------------- 节点流程
def test_flow_save_overwrite_get_delete(db: Database) -> None:
    graph1 = {"name": "流程一", "nodes": [{"id": "s", "type": "start"}], "edges": []}
    flow_id = db.save_flow("flow_a", graph1)
    assert flow_id > 0

    saved = db.get_flow("flow_a")
    assert saved is not None and saved["name"] == "flow_a"
    assert saved["json"] == graph1

    graph2 = {"name": "流程一（改）", "nodes": [], "edges": []}
    same_id = db.save_flow("flow_a", graph2)
    assert same_id == flow_id
    assert db.get_flow("flow_a")["json"] == graph2

    db.save_flow("flow_b", graph1)
    assert [f["name"] for f in db.list_flows()] == ["flow_a", "flow_b"]

    assert db.delete_flow("flow_a") is True
    assert db.get_flow("flow_a") is None
    assert db.delete_flow("flow_a") is False
    assert [f["name"] for f in db.list_flows()] == ["flow_b"]


# ---------------------------------------------------------------- 回放
def test_replay_add_and_list(db: Database, tmp_path: Path) -> None:
    path = str(tmp_path / "replay.jsonl")
    replay_id = db.add_replay("回放一", path, 64, {"model": "bc_model"})
    assert replay_id > 0

    replays = db.list_replays()
    assert len(replays) == 1
    replay = replays[0]
    assert replay["name"] == "回放一"
    assert replay["file_path"] == path
    assert replay["n_frames"] == 64
    assert replay["meta"] == {"model": "bc_model"}


# ---------------------------------------------------------------- 日志
def test_log_and_recent_logs(db: Database) -> None:
    db.log("info", "sim", "第一条")
    db.log("warn", "robot", "第二条", {"code": "x"})
    db.log("error", "vision", "第三条")

    logs = db.recent_logs(limit=2)
    assert len(logs) == 2
    assert logs[0]["message"] == "第三条"
    assert logs[1]["message"] == "第二条"
    assert logs[1]["extra_json"] == {"code": "x"}

    all_logs = db.recent_logs(limit=10)
    assert len(all_logs) == 3
    assert {item["level"] for item in all_logs} == {"info", "warn", "error"}
    assert all_logs[0]["ts"] >= all_logs[-1]["ts"]


# ------------------------------------------------------------ MedalService
def test_medal_service_award_list_and_summary(db: Database) -> None:
    service = MedalService(db)

    first = service.award("first_grasp", note="测试授予")
    assert first is not None
    assert first["key"] == "first_grasp"
    assert first["name"] == "首次成功抓取"
    assert first["category"] == "操作技术"
    assert first["note"] == "测试授予"

    assert service.award("first_grasp") is None
    assert service.award("no_such_medal") is None

    items = service.list_all()
    assert len(items) == 18 == len(MEDALS)
    assert {item["key"] for item in items} == {m.key for m in MEDALS}
    for item in items:
        assert {"key", "name", "category", "condition", "description", "icon",
                "color", "earned", "awarded_at", "note"} <= set(item.keys())
        assert isinstance(item["earned"], bool)

    earned = [item for item in items if item["earned"]]
    assert len(earned) == 1
    assert earned[0]["key"] == "first_grasp"
    assert earned[0]["awarded_at"] is not None

    summary = service.summary()
    assert summary["earned"] == 1
    assert summary["total"] == 18
    by_category = summary["by_category"]
    assert set(by_category.keys()) == {m.category for m in MEDALS}
    assert sum(c["total"] for c in by_category.values()) == 18
    assert by_category["操作技术"] == {"earned": 1, "total": 4}
    assert by_category["基础工程"]["total"] == 4
    assert by_category["机器视觉"]["total"] == 3


# ---------------------------------------------------------------- 课程
def test_curriculum_lessons_and_b2_fk(tmp_path: Path) -> None:
    db = Database(tmp_path / "curriculum.sqlite3")
    lab = Laboratory(scene_name="basic", realtime=False, start_engine=False, db=db)
    try:
        lessons = list_lessons(lab)
        assert len(lessons) == len(LESSONS) >= 16
        assert len({lesson["id"] for lesson in lessons}) == len(lessons)
        assert len({lesson["level"] for lesson in lessons}) == 4
        for lesson in lessons:
            assert {"id", "level", "title", "goal", "steps", "passed", "evidence"} <= set(lesson)
            assert isinstance(lesson["passed"], bool)
            assert isinstance(lesson["evidence"], str) and lesson["evidence"]

        # b2_fk 检查真实的 fk_calls 统计：先为 0（未通过），执行真实 FK 后通过
        before = check_lesson(lab, "b2_fk")
        assert before["id"] == "b2_fk"
        assert before["passed"] is False
        assert "fk_calls = 0" in before["evidence"]

        fk_result = lab.fk()
        assert len(fk_result["pos"]) == 3
        assert lab.stats["fk_calls"] == 1

        after = check_lesson(lab, "b2_fk")
        assert after["passed"] is True, after
        assert "fk_calls = 1" in after["evidence"]

        with pytest.raises(KeyError):
            check_lesson(lab, "no_such_lesson")
    finally:
        lab.shutdown()
        db.close()
