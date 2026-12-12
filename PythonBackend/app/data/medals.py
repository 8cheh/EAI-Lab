"""科研勋章：定义、授予条件与状态查询。

勋章只由真实实验事件触发（API 在完成对应操作后调用 award），没有任何
预制授予逻辑，也不提供数值加成。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable

from .db import Database, get_db


@dataclass(frozen=True)
class MedalDef:
    key: str
    name: str
    category: str
    condition: str
    description: str
    icon: str          # 前端使用的图标标识（纯文本符号，低依赖）
    color: str         # 未获得时前端画灰色剪影，获得后用这个颜色


MEDALS: tuple[MedalDef, ...] = (
    # 基础工程
    MedalDef("first_robot_control", "初次操纵机械臂", "基础工程",
             "通过控制面板/Python/节点让机械臂产生一次真实运动", "你的第一条机器人运动指令被 MuJoCo 执行。", "arm", "#4a90d9"),
    MedalDef("first_fk", "正运动学入门", "基础工程",
             "完成一次 FK 计算", "根据六个关节角算出了末端位姿。", "fk", "#4a90d9"),
    MedalDef("first_ik", "逆运动学入门", "基础工程",
             "完成一次收敛的 IK 求解", "把目标位姿解算成关节角，且误差在容差内。", "ik", "#4a90d9"),
    MedalDef("first_trajectory", "轨迹规划入门", "基础工程",
             "执行一条关节或笛卡尔轨迹", "速度与加速度受限的平滑轨迹被真实执行。", "traj", "#4a90d9"),
    # 操作技术
    MedalDef("first_grasp", "首次成功抓取", "操作技术",
             "夹爪接触并抬起一个真实物理物体", "物体被夹爪夹住并离开桌面。", "grip", "#2fa36b"),
    MedalDef("first_place", "首次精准放置", "操作技术",
             "把物体放进目标区域（误差 < 30 mm）", "物体被放到指定目标区。", "place", "#2fa36b"),
    MedalDef("first_stack", "首次完成堆叠", "操作技术",
             "把一个物体稳定堆叠到另一个物体上", "两个物体在物理仿真中稳定叠放。", "stack", "#2fa36b"),
    MedalDef("streak_3", "连续三次成功", "操作技术",
             "同一 Benchmark 任务连续成功 3 次", "稳定性是科研的基本功。", "streak", "#2fa36b"),
    # 机器视觉
    MedalDef("first_detect", "首次识别物体", "机器视觉",
             "从真实 RGB 图像中检测到物体", "颜色分割与轮廓分析给出了真实检测结果。", "eye", "#c08a2e"),
    MedalDef("first_depth_locate", "首次深度定位", "机器视觉",
             "用深度图把像素换算成三维坐标", "像素 + 深度 + 相机外参 = 机器人坐标系下的位置。", "depth", "#c08a2e"),
    MedalDef("first_vision_grasp", "首次视觉引导抓取", "机器视觉",
             "仅凭视觉结果完成一次抓取", "机器人看着图像完成了抓取。", "vgrasp", "#c08a2e"),
    # AI 研究
    MedalDef("first_demo", "首次示教采集", "AI 研究",
             "录制并保存一段真实示教数据", "示教数据记录了真实的关节、末端与夹爪状态。", "record", "#8a5cd1"),
    MedalDef("first_bc_train", "首次行为克隆训练", "AI 研究",
             "用示教数据完成一次 PyTorch 训练", "模型真的在 PyTorch 里迭代并产生 loss 曲线。", "train", "#8a5cd1"),
    MedalDef("first_model_load", "首次加载模型", "AI 研究",
             "从磁盘加载一个训练好的模型", "权重文件被真实加载进推理模型。", "load", "#8a5cd1"),
    MedalDef("first_model_inference", "首次模型推理任务", "AI 研究",
             "让模型策略真实控制机械臂完成一个回合", "策略网络输出关节指令，MuJoCo 执行。", "infer", "#8a5cd1"),
    # 科研突破
    MedalDef("benchmark_record", "刷新 Benchmark 记录", "科研突破",
             "在某个标准任务上刷新最短成功耗时", "记录只来自真实运行。", "trophy", "#c0392b"),
    MedalDef("high_precision", "高精度操作", "科研突破",
             "放置误差 < 10 mm", "亚厘米级的操作精度。", "target", "#c0392b"),
    MedalDef("hard_task", "完成高难度实验", "科研突破",
             "完成三物体堆叠 Benchmark", "多物体操作是真正的挑战。", "star", "#c0392b"),
)

MEDAL_MAP: dict[str, MedalDef] = {m.key: m for m in MEDALS}


class MedalService:
    def __init__(self, db: Database | None = None) -> None:
        self.db = db or get_db()
        self._lock = threading.RLock()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    def add_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def award(self, key: str, note: str = "") -> dict[str, Any] | None:
        """授予勋章；返回新授予的勋章信息，已拥有返回 None。"""
        med = MEDAL_MAP.get(key)
        if med is None:
            return None
        with self._lock:
            newly = self.db.award_medal(key, med.name, note)
        if not newly:
            return None
        payload = {"key": key, "name": med.name, "category": med.category,
                   "description": med.description, "icon": med.icon, "color": med.color,
                   "note": note}
        for fn in list(self._listeners):
            try:
                fn(payload)
            except Exception:
                pass
        return payload

    def list_all(self) -> list[dict[str, Any]]:
        awarded = {row["key"]: row for row in self.db.list_medals()}
        out = []
        for med in MEDALS:
            got = awarded.get(med.key)
            out.append({
                "key": med.key,
                "name": med.name,
                "category": med.category,
                "condition": med.condition,
                "description": med.description,
                "icon": med.icon,
                "color": med.color,
                "earned": got is not None,
                "awarded_at": got["awarded_at"] if got else None,
                "note": got["note"] if got else "",
            })
        return out

    def summary(self) -> dict[str, Any]:
        items = self.list_all()
        earned = sum(1 for i in items if i["earned"])
        by_cat: dict[str, dict[str, int]] = {}
        for i in items:
            c = by_cat.setdefault(i["category"], {"earned": 0, "total": 0})
            c["total"] += 1
            c["earned"] += 1 if i["earned"] else 0
        return {"earned": earned, "total": len(items), "by_category": by_cat}
