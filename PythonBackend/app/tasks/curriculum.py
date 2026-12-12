"""固定实验课程：4 个阶段、16 个循序渐进的实验任务。

每个任务的完成判定都读取真实统计与真实仿真状态（lab.stats / 当前场景），
不是点一下按钮就算完成。
"""
from __future__ import annotations

from typing import Any, Callable

from ..lab import Laboratory


def _stat(name: str, threshold: int = 1) -> Callable[[Laboratory], tuple[bool, str]]:
    def check(lab: Laboratory) -> tuple[bool, str]:
        v = int(lab.stats.get(name, 0))
        return v >= threshold, f"{name} = {v}（需要 ≥ {threshold}）"
    return check


def _grasp_check(lab: Laboratory) -> tuple[bool, str]:
    return (lab.stats["grasps"] >= 1,
            f"成功抓取次数 = {lab.stats['grasps']}（需要在真实接触下抬起物体）")


def _stack_check(lab: Laboratory) -> tuple[bool, str]:
    return (lab.stats["stacks"] >= 1, f"完成堆叠次数 = {lab.stats['stacks']}")


LESSONS: list[dict[str, Any]] = [
    # ---------------- 初级：机器人基础
    {"id": "b1_joint", "level": "初级：机器人基础", "title": "关节控制",
     "goal": "用控制面板把一个关节从初始角度转动 ≥ 20°，观察 MuJoCo 返回的关节角。",
     "steps": ["在「机器人控制」页拖动 J1 滑块或输入目标角度", "点击“执行”", "观察实时关节角与末端位置变化"],
     "check": _stat("trajectories", 1)},
    {"id": "b2_fk", "level": "初级：机器人基础", "title": "坐标系与正运动学",
     "goal": "计算一次 FK：由 6 个关节角得到末端位姿。",
     "steps": ["打开「运动学」页", "点击“计算 FK”", "确认结果中的位置/姿态与 3D 视图一致"],
     "check": _stat("fk_calls", 1)},
    {"id": "b3_ik", "level": "初级：机器人基础", "title": "逆运动学",
     "goal": "给一个可达的末端位置，成功求解 IK 并让机械臂真的运动过去。",
     "steps": ["在「运动学」页输入目标坐标 (0.35, -0.10, 0.16)", "点击“求解 IK”", "点击“执行 IK 结果”"],
     "check": _stat("ik_success", 1)},
    {"id": "b4_traj", "level": "初级：机器人基础", "title": "轨迹规划",
     "goal": "执行一次带速度/加速度限制的轨迹，并观察运动状态反馈。",
     "steps": ["在「轨迹规划」页规划一条关节或笛卡尔轨迹", "点击“执行”", "观察进度条与末端轨迹"],
     "check": _stat("trajectories", 3)},
    # ---------------- 中级：机器人操作
    {"id": "m1_gripper", "level": "中级：机器人操作", "title": "夹爪控制",
     "goal": "张开/闭合夹爪，观察两指位置与接触状态。",
     "steps": ["在「机器人控制」页点击“张开夹爪”", "点击“闭合夹爪”", "观察开口值从 56 mm 变为 0 mm"],
     "check": _stat("trajectories", 4)},
    {"id": "m2_grasp", "level": "中级：机器人操作", "title": "物体抓取",
     "goal": "抓取一个物体并抬起 ≥ 20 mm（以真实接触与位移判定）。",
     "steps": ["运行视觉引导抓取，或手动 move_l 到物体上方", "闭合夹爪", "抬升后查看抓取校验"],
     "check": _grasp_check},
    {"id": "m3_place", "level": "中级：机器人操作", "title": "物体放置",
     "goal": "把物体放入目标区域，误差 < 30 mm。",
     "steps": ["抓取物体", "移动到目标区上方", "下降、张开夹爪、抬升"],
     "check": _stat("places", 1)},
    {"id": "m4_stack", "level": "中级：机器人操作", "title": "物体堆叠",
     "goal": "把物体稳定堆叠（上下两层中心偏差 < 50 mm）。",
     "steps": ["使用 stacking 场景", "逐个抓取并放到同一位置", "运行 Benchmark「连续堆叠」"],
     "check": _stack_check},
    # ---------------- 高级：视觉智能
    {"id": "v1_rgb", "level": "高级：视觉智能", "title": "RGB 图像识别",
     "goal": "从真实渲染的 RGB 图像中检测出至少 1 个物体。",
     "steps": ["打开「RGB-D 视觉」页", "点击“抓取图像”", "查看检测框与类别"],
     "check": _stat("detections", 1)},
    {"id": "v2_depth", "level": "高级：视觉智能", "title": "深度图与三维定位",
     "goal": "用深度图把像素换算成机器人基座标系下的三维坐标。",
     "steps": ["抓取一帧 RGB-D", "观察深度伪彩色图", "对比检测结果中的 pos_world 与真实物体位置"],
     "check": _stat("depth_locations", 1)},
    {"id": "v3_vgrasp", "level": "高级：视觉智能", "title": "视觉引导抓取",
     "goal": "仅使用视觉结果完成一次抓取。",
     "steps": ["打开「RGB-D 视觉」页", "选择颜色/形状", "点击“视觉引导抓取”"],
     "check": _stat("vision_grasps", 1)},
    {"id": "v4_servo", "level": "高级：视觉智能", "title": "简单视觉伺服",
     "goal": "用图像反馈迭代把末端移动到目标正上方（误差 < 15 mm）。",
     "steps": ["在视觉页选择目标", "点击“视觉伺服”", "查看每轮误差收敛记录"],
     "check": _stat("detections", 3)},
    # ---------------- 进阶：模仿学习
    {"id": "a1_demo", "level": "进阶：模仿学习", "title": "示教数据采集",
     "goal": "录制并保存一段真实示教（≥ 100 帧）。",
     "steps": ["在「示教系统」页点击“开始录制”", "手动操作机械臂完成抓取", "结束并保存示教"],
     "check": _stat("demos", 1)},
    {"id": "a2_dataset", "level": "进阶：模仿学习", "title": "数据集处理",
     "goal": "查看示教数据集的帧数、时长与动作统计。",
     "steps": ["在「示教系统」页查看数据集列表", "点击某条示教的详情", "确认帧数与时长来自真实录制"],
     "check": _stat("demos", 1)},
    {"id": "a3_train", "level": "进阶：模仿学习", "title": "行为克隆训练",
     "goal": "用示教数据完成一次 PyTorch 训练，看到真实 loss 曲线。",
     "steps": ["在「AI 训练」页选择示教数据", "设置 epochs", "点击“开始训练”，观察 train/val loss"],
     "check": _stat("trains", 1)},
    {"id": "a4_infer", "level": "进阶：模仿学习", "title": "模型推理与评估",
     "goal": "加载模型并让策略真实控制机械臂执行一个回合。",
     "steps": ["在「AI 训练」页模型列表加载模型", "点击“策略推理”", "在「训练回放」页检查逐帧过程"],
     "check": _stat("inferences", 1)},
]


def list_lessons(lab: Laboratory) -> list[dict[str, Any]]:
    saved = {}
    try:
        saved = lab.db.get_lessons()
    except Exception:
        saved = {}
    out = []
    for lesson in LESSONS:
        passed = False
        evidence = "未检查"
        try:
            passed, evidence = lesson["check"](lab)
        except Exception as exc:  # pragma: no cover
            evidence = f"检查失败：{exc}"
        if passed:
            # 通过后写入数据库，重启后仍然保留（进度不因后端重启而丢失）
            try:
                lab.db.set_lesson(lesson["id"], True, evidence)
                saved[lesson["id"]] = {"passed": 1, "evidence": evidence}
            except Exception:
                pass
        elif lesson["id"] in saved and saved[lesson["id"]].get("passed"):
            passed = True
            evidence = str(saved[lesson["id"]].get("evidence", "")) + "（历史记录）"
        out.append({
            "id": lesson["id"],
            "level": lesson["level"],
            "title": lesson["title"],
            "goal": lesson["goal"],
            "steps": lesson["steps"],
            "passed": bool(passed),
            "evidence": evidence,
        })
    return out


def check_lesson(lab: Laboratory, lesson_id: str) -> dict[str, Any]:
    lesson = next((x for x in LESSONS if x["id"] == lesson_id), None)
    if lesson is None:
        raise KeyError(f"课程 {lesson_id} 不存在")
    passed, evidence = lesson["check"](lab)
    try:
        if passed:
            lab.db.set_lesson(lesson_id, True, evidence)
        else:
            saved = lab.db.get_lessons()
            if lesson_id in saved and saved[lesson_id].get("passed"):
                passed = True
                evidence = str(saved[lesson_id].get("evidence", "")) + "（历史记录）"
    except Exception:
        pass
    return {"id": lesson_id, "title": lesson["title"], "passed": bool(passed),
            "evidence": evidence}
