"""声明式任务规格、可复现初始化与统一任务判定引擎。

本模块将“场景几何”与“实验任务目标”解耦并统一管理：
- InitConditionSpec：可复现的随机种子、物体/区域位置扰动与机械臂初始姿态；
- PredicateSpec / TaskSpec：声明式成功条件（落区、抬升、多区分拣、入槽插入、桌面推动、堆叠、零障碍碰撞）；
- materialize_scene：按固定 seed 确定性生成带边界/障碍净空校验的初始场景；
- EpisodeTracker / TaskEvaluator：挂接真实 MuJoCo 快照，输出结构化完成度与逐条谓词状态。
"""
from __future__ import annotations

import copy
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from ..simulation.math3d import quat_to_mat
from ..simulation.scene import (
    TABLE_CENTER,
    TABLE_HALF,
    FixtureSpec,
    ObjectSpec,
    SceneSpec,
    ZoneSpec,
)

PredicateKind = Literal[
    "object_in_zone",
    "object_lifted",
    "all_sorted",
    "object_inserted",
    "object_pushed",
    "stack_height",
    "no_obstacle_collision",
]

VALID_PREDICATE_KINDS: tuple[str, ...] = (
    "object_in_zone",
    "object_lifted",
    "all_sorted",
    "object_inserted",
    "object_pushed",
    "stack_height",
    "no_obstacle_collision",
)


@dataclass
class InitConditionSpec:
    """可重复的回合初始化条件。"""

    seed: int = 0
    object_jitter_xy: float = 0.0
    zone_jitter_xy: float = 0.0
    robot_home_q: list[float] | None = None
    gripper_open_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "object_jitter_xy": float(self.object_jitter_xy),
            "zone_jitter_xy": float(self.zone_jitter_xy),
            "robot_home_q": [float(v) for v in self.robot_home_q] if self.robot_home_q is not None else None,
            "gripper_open_m": float(self.gripper_open_m) if self.gripper_open_m is not None else None,
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any] | None) -> "InitConditionSpec":
        if not d:
            return InitConditionSpec()
        home_q = d.get("robot_home_q")
        grip = d.get("gripper_open_m")
        return InitConditionSpec(
            seed=int(d.get("seed", 0) or 0),
            object_jitter_xy=max(0.0, float(d.get("object_jitter_xy", 0.0) or 0.0)),
            zone_jitter_xy=max(0.0, float(d.get("zone_jitter_xy", 0.0) or 0.0)),
            robot_home_q=[float(v) for v in home_q] if home_q is not None else None,
            gripper_open_m=float(grip) if grip is not None else None,
        )


@dataclass
class PredicateSpec:
    """单条任务成功谓词或约束谓词。"""

    kind: PredicateKind
    label: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "params": copy.deepcopy(self.params),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "PredicateSpec":
        kind = str(d.get("kind", "")).strip()
        if kind not in VALID_PREDICATE_KINDS:
            raise ValueError(f"未知任务谓词类型: {kind}（可选 {VALID_PREDICATE_KINDS}）")
        params = d.get("params")
        if params is None:
            params = {k: v for k, v in d.items() if k not in ("kind", "label", "params")}
        return PredicateSpec(
            kind=kind,  # type: ignore[arg-type]
            label=str(d.get("label", "")),
            params=copy.deepcopy(dict(params)),
        )


@dataclass
class TaskSpec:
    """绑定到场景的完整任务定义。"""

    task_id: str
    title: str
    description: str = ""
    predicates: list[PredicateSpec] = field(default_factory=list)
    init: InitConditionSpec = field(default_factory=InitConditionSpec)
    target_object: str | None = None
    target_zone: str | None = None
    max_steps: int = 400

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "description": self.description,
            "predicates": [p.to_dict() for p in self.predicates],
            "init": self.init.to_dict(),
            "target_object": self.target_object,
            "target_zone": self.target_zone,
            "max_steps": int(self.max_steps),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "TaskSpec":
        if not isinstance(d, Mapping):
            raise ValueError("TaskSpec 必须是字典对象")
        task_id = str(d.get("task_id") or d.get("id") or "custom").strip() or "custom"
        title = str(d.get("title") or task_id)
        preds_raw = d.get("predicates") or []
        preds = [
            p if isinstance(p, PredicateSpec) else PredicateSpec.from_dict(p)
            for p in preds_raw
        ]
        init_raw = d.get("init")
        init = init_raw if isinstance(init_raw, InitConditionSpec) else InitConditionSpec.from_dict(init_raw)
        return TaskSpec(
            task_id=task_id,
            title=title,
            description=str(d.get("description") or ""),
            predicates=preds,
            init=init,
            target_object=str(d["target_object"]) if d.get("target_object") else None,
            target_zone=str(d["target_zone"]) if d.get("target_zone") else None,
            max_steps=max(1, int(d.get("max_steps", 400) or 400)),
        )


# ------------------------------------------------------------------ 几何工具
def _object_radius_xy(obj: ObjectSpec) -> float:
    if obj.kind in ("cube", "stack_cube"):
        return obj.size * 0.5 * math.sqrt(2.0)
    return obj.size * 0.5


def fixture_world_aabb(fix: FixtureSpec) -> tuple[np.ndarray, np.ndarray]:
    """返回静态工装/障碍物在世界坐标系下的精确三维轴对齐包围盒 (min_xyz, max_xyz)。

    完整计入 ``fix.quat`` 在 X/Y/Z 任意三维旋转后的包络：
    - box：旋转矩阵绝对值映射局部半尺寸 ``|R| @ [hx, hy, hz]``；
    - cylinder：沿世界各轴精确投影 ``r * hypot(R[i,0], R[i,1]) + hl * |R[i,2]|``。
    """
    center = np.array([float(fix.pos[0]), float(fix.pos[1]), float(fix.pos[2])], dtype=np.float64)
    rot = quat_to_mat(fix.quat)
    if fix.kind == "cylinder":
        r = float(fix.size[0])
        hl = float(fix.size[1])
        ext = np.array(
            [
                r * math.hypot(float(rot[i, 0]), float(rot[i, 1])) + hl * abs(float(rot[i, 2]))
                for i in range(3)
            ],
            dtype=np.float64,
        )
    else:
        half = np.array([float(fix.size[0]), float(fix.size[1]), float(fix.size[2])], dtype=np.float64)
        ext = np.abs(rot) @ half
    return center - ext, center + ext


_fixture_aabb = fixture_world_aabb


def _point_clear_of_fixtures(
    x: float,
    y: float,
    z_lo: float,
    z_hi: float,
    radius: float,
    fixtures: Sequence[FixtureSpec],
    margin: float = 0.012,
) -> bool:
    pad = radius + margin
    for fix in fixtures:
        lo, hi = _fixture_aabb(fix)
        # 仅检测竖直投影有重叠的工装（例如高空遮挡棚不阻挡桌面物体）
        if hi[2] < z_lo - 1e-4 or lo[2] > z_hi + 1e-4:
            continue
        if (lo[0] - pad) <= x <= (hi[0] + pad) and (lo[1] - pad) <= y <= (hi[1] + pad):
            return False
    return True


def _in_reachable_table(x: float, y: float, radius: float) -> bool:
    min_x = max(TABLE_CENTER[0] - TABLE_HALF[0] + radius + 0.02, 0.20)
    max_x = min(TABLE_CENTER[0] + TABLE_HALF[0] - radius - 0.02, 0.56)
    min_y = max(TABLE_CENTER[1] - TABLE_HALF[1] + radius + 0.02, -0.25)
    max_y = min(TABLE_CENTER[1] + TABLE_HALF[1] - radius - 0.02, 0.25)
    if not (min_x <= x <= max_x and min_y <= y <= max_y):
        return False
    # 排除机械臂基座碰撞区
    if math.hypot(x, y) < 0.18 + radius:
        return False
    return True


def _same_side_of_barriers(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_lo: float,
    z_hi: float,
    fixtures: Sequence[FixtureSpec],
) -> bool:
    """避免随机扰动把物体直接跳到中间隔板的另一侧，破坏任务拓扑结构。"""
    for fix in fixtures:
        lo, hi = _fixture_aabb(fix)
        if hi[2] < z_lo or lo[2] > z_hi:
            continue
        # 若为薄隔板（长度远大于厚度），保持物体在隔板同一侧
        dx = hi[0] - lo[0]
        dy = hi[1] - lo[1]
        cy = 0.5 * (lo[1] + hi[1])
        cx = 0.5 * (lo[0] + hi[0])
        if dx >= 3.0 * dy and lo[0] <= x0 <= hi[0]:
            if (y0 - cy) * (y1 - cy) < 0.0:
                return False
        elif dy >= 3.0 * dx and lo[1] <= y0 <= hi[1]:
            if (x0 - cx) * (x1 - cx) < 0.0:
                return False
    return True


# ------------------------------------------------------------ 确定性初始化
def materialize_scene(
    base_scene: SceneSpec,
    *,
    seed: int | None = None,
    randomize: bool = False,
    object_jitter_xy: float | None = None,
    zone_jitter_xy: float | None = None,
) -> SceneSpec:
    """按固定 seed 生成确定性初始场景。

    - 同一个 base_scene + seed + randomize 参数 100% 产出比特级一致的坐标；
    - 扰动过程执行桌面边界、基座安全区、障碍物净空、障碍拓扑侧向与物体两两间距拒绝采样。
    """
    scene = SceneSpec.from_dict(base_scene.to_dict())
    task_dict = scene.task if isinstance(scene.task, dict) else None
    task = TaskSpec.from_dict(task_dict) if task_dict else None

    if seed is not None:
        eff_seed = int(seed)
    elif task is not None:
        eff_seed = int(task.init.seed)
    elif scene.seed is not None:
        eff_seed = int(scene.seed)
    else:
        eff_seed = 0

    scene.seed = eff_seed
    if task is not None:
        task.init.seed = eff_seed

    if not randomize:
        if task is not None:
            scene.task = task.to_dict()
        return scene

    if object_jitter_xy is not None:
        obj_jit = max(0.0, float(object_jitter_xy))
    elif task is not None and task.init.object_jitter_xy > 0.0:
        obj_jit = float(task.init.object_jitter_xy)
    else:
        obj_jit = 0.04

    if zone_jitter_xy is not None:
        zone_jit = max(0.0, float(zone_jitter_xy))
    elif task is not None and task.init.zone_jitter_xy > 0.0:
        zone_jit = float(task.init.zone_jitter_xy)
    else:
        zone_jit = 0.0

    rng = np.random.default_rng(eff_seed)

    # 1. 目标区确定性扰动（若配置了 zone_jitter_xy > 0）
    placed_zones: list[tuple[float, float, float]] = []
    for z in scene.zones:
        zx0, zy0, zz0 = float(z.pos[0]), float(z.pos[1]), float(z.pos[2])
        if zone_jit > 0.0:
            chosen = (zx0, zy0)
            for _ in range(200):
                cx = zx0 + float(rng.uniform(-zone_jit, zone_jit))
                cy = zy0 + float(rng.uniform(-zone_jit, zone_jit))
                if not _in_reachable_table(cx, cy, z.radius):
                    continue
                if not _point_clear_of_fixtures(cx, cy, 0.0, 0.05, z.radius, scene.fixtures, margin=0.010):
                    continue
                if not _same_side_of_barriers(zx0, zy0, cx, cy, 0.0, 0.05, scene.fixtures):
                    continue
                if any(math.hypot(cx - px, cy - py) < z.radius + pr + 0.02 for px, py, pr in placed_zones):
                    continue
                chosen = (cx, cy)
                break
            z.pos = (chosen[0], chosen[1], zz0)
        placed_zones.append((float(z.pos[0]), float(z.pos[1]), float(z.radius)))

    # 2. 物体确定性扰动
    placed_objs: list[tuple[float, float, float]] = []
    for obj in scene.objects:
        ox0, oy0, oz0 = float(obj.pos[0]), float(obj.pos[1]), float(obj.pos[2])
        r = _object_radius_xy(obj)
        hh = obj.half_height()
        z_lo, z_hi = max(0.0, oz0 - hh), oz0 + hh
        if obj_jit > 0.0:
            chosen = (ox0, oy0)
            for _ in range(240):
                cx = ox0 + float(rng.uniform(-obj_jit, obj_jit))
                cy = oy0 + float(rng.uniform(-obj_jit, obj_jit))
                if not _in_reachable_table(cx, cy, r):
                    continue
                if not _point_clear_of_fixtures(cx, cy, z_lo, z_hi, r, scene.fixtures, margin=0.012):
                    continue
                if not _same_side_of_barriers(ox0, oy0, cx, cy, z_lo, z_hi, scene.fixtures):
                    continue
                if any(math.hypot(cx - px, cy - py) < r + pr + 0.028 for px, py, pr in placed_objs):
                    continue
                # 不落到目标区里（避免任务开局即完成）
                if any(math.hypot(cx - zx, cy - zy) < zr + r + 0.015 for zx, zy, zr in placed_zones):
                    continue
                chosen = (cx, cy)
                break
            obj.pos = (chosen[0], chosen[1], oz0)
        placed_objs.append((float(obj.pos[0]), float(obj.pos[1]), r))

    if task is not None:
        scene.task = task.to_dict()
    return scene


# ------------------------------------------------------------ 回合状态追踪器
class EpisodeTracker:
    """跟踪单个回合的物理历史统计（物体初始位姿、峰值高度、静止帧数、障碍物碰撞）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.init_pos_by_id: dict[str, np.ndarray] = {}
        self.init_pos_by_name: dict[str, np.ndarray] = {}
        self.max_z_by_id: dict[str, float] = {}
        self.last_pos_by_id: dict[str, np.ndarray] = {}
        self.stable_ticks_by_id: dict[str, int] = {}
        self.obstacle_collisions: int = 0
        self.max_obstacle_force_n: float = 0.0
        self.obstacle_collision_pairs: list[dict[str, Any]] = []
        self._obstacle_peak_forces: list[float] = []
        self.step_count: int = 0

    def reset(self, snapshot: Mapping[str, Any] | None = None) -> None:
        with self._lock:
            self.init_pos_by_id.clear()
            self.init_pos_by_name.clear()
            self.max_z_by_id.clear()
            self.last_pos_by_id.clear()
            self.stable_ticks_by_id.clear()
            self.obstacle_collisions = 0
            self.max_obstacle_force_n = 0.0
            self.obstacle_collision_pairs.clear()
            self._obstacle_peak_forces.clear()
            self.step_count = 0
            if snapshot is not None:
                self._capture_initial_locked(snapshot)

    def _capture_initial_locked(self, snapshot: Mapping[str, Any]) -> None:
        for obj in snapshot.get("objects", []) or []:
            oid = str(obj.get("id", ""))
            name = str(obj.get("name", ""))
            pos = np.asarray(obj.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
            if oid:
                self.init_pos_by_id[oid] = pos.copy()
                self.max_z_by_id[oid] = float(pos[2])
                self.last_pos_by_id[oid] = pos.copy()
                self.stable_ticks_by_id[oid] = 0
            if name and name not in self.init_pos_by_name:
                self.init_pos_by_name[name] = pos.copy()

    def update(
        self,
        snapshot: Mapping[str, Any],
        *,
        extra_obstacle_pairs: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        with self._lock:
            if not self.init_pos_by_id and snapshot.get("objects"):
                self._capture_initial_locked(snapshot)
            self.step_count += 1
            held = set((snapshot.get("grasp") or {}).get("object_ids") or [])
            for obj in snapshot.get("objects", []) or []:
                oid = str(obj.get("id", ""))
                if not oid:
                    continue
                pos = np.asarray(obj.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
                if oid not in self.init_pos_by_id:
                    self.init_pos_by_id[oid] = pos.copy()
                prev = self.last_pos_by_id.get(oid)
                self.max_z_by_id[oid] = max(self.max_z_by_id.get(oid, float(pos[2])), float(pos[2]))
                if oid in held:
                    self.stable_ticks_by_id[oid] = 0
                elif prev is not None and float(np.linalg.norm(pos - prev)) <= 0.0015:
                    self.stable_ticks_by_id[oid] = self.stable_ticks_by_id.get(oid, 0) + 1
                else:
                    self.stable_ticks_by_id[oid] = 0
                self.last_pos_by_id[oid] = pos.copy()

            merged_obs: dict[tuple[str, str], float] = {}
            pairs = (snapshot.get("collision") or {}).get("pairs") or []
            for p in pairs:
                if p.get("kind") != "机械臂-障碍物":
                    continue
                key = (str(p.get("a", "")), str(p.get("b", "")))
                f_val = float(p.get("force", 0.0))
                if key not in merged_obs or f_val > merged_obs[key]:
                    merged_obs[key] = f_val
            if extra_obstacle_pairs:
                for p in extra_obstacle_pairs:
                    if p.get("kind", "机械臂-障碍物") != "机械臂-障碍物":
                        continue
                    key = (str(p.get("a", "")), str(p.get("b", "")))
                    f_val = float(p.get("force", 0.0))
                    if key not in merged_obs or f_val > merged_obs[key]:
                        merged_obs[key] = f_val
            if merged_obs:
                self.obstacle_collisions += 1
                peak = max(merged_obs.values())
                self.max_obstacle_force_n = max(self.max_obstacle_force_n, peak)
                self._obstacle_peak_forces.append(peak)
                if len(self.obstacle_collision_pairs) < 50:
                    self.obstacle_collision_pairs.append({
                        "step": self.step_count,
                        "pairs": [{"a": a, "b": b, "force": f_val}
                                  for (a, b), f_val in merged_obs.items()],
                    })

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "step_count": self.step_count,
                "obstacle_collisions": self.obstacle_collisions,
                "max_obstacle_force_n": round(float(self.max_obstacle_force_n), 4),
                "max_z_by_id": {k: round(float(v), 5) for k, v in self.max_z_by_id.items()},
                "stable_ticks_by_id": dict(self.stable_ticks_by_id),
            }


# ------------------------------------------------------------ 任务判定器
def _find_object(
    objects: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    fallback_name: str | None = None,
) -> Mapping[str, Any] | None:
    oid = str(params["object_id"]).strip() if params.get("object_id") is not None else ""
    raw_name = params.get("object") if params.get("object") is not None else params.get("name")
    name = str(raw_name).strip() if raw_name is not None else ""
    color = str(params["color"]).strip() if params.get("color") is not None else ""
    kind = str(params["kind"]).strip() if params.get("kind") is not None else ""

    if oid or name or color or kind:
        for o in objects:
            if oid and str(o.get("id", "")) != oid:
                continue
            if name and str(o.get("name", "")) != name:
                continue
            if color and str(o.get("color", "")) != color:
                continue
            if kind and str(o.get("kind", "")) != kind:
                continue
            return o
        return None

    fb = str(fallback_name).strip() if fallback_name is not None else ""
    if fb:
        for o in objects:
            if str(o.get("name", "")) == fb:
                return o
        return None

    return objects[0] if objects else None


def _find_zone(
    zones: Sequence[ZoneSpec],
    params: Mapping[str, Any],
    fallback_name: str | None = None,
) -> ZoneSpec | None:
    zname = str(params["zone"]).strip() if params.get("zone") is not None else ""
    if not zname and fallback_name is not None:
        zname = str(fallback_name).strip()
    if zname:
        for z in zones:
            if z.name == zname:
                return z
        return None
    return zones[0] if zones else None


def _upright_tilt_deg(quat: Sequence[float]) -> float:
    """计算物体局部 +Z 轴与世界 +Z 轴的倾角（度）；完全直立为 0°。"""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return 0.0
    w, x, y, z = q / n
    # 旋转矩阵 R 的 (2, 2) 分量即局部 Z 轴在世界 Z 方向投影
    r22 = float(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))
    return float(math.degrees(math.acos(r22)))


class TaskEvaluator:
    """无状态任务谓词评估器：结合当前快照、场景规格与回合追踪器输出严格判定。"""

    @classmethod
    def evaluate(
        cls,
        snapshot: Mapping[str, Any],
        scene: SceneSpec,
        tracker: EpisodeTracker | None = None,
        task_spec: TaskSpec | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_task = task_spec if task_spec is not None else scene.task
        if raw_task is None:
            return {
                "has_task": False,
                "task_id": None,
                "title": "",
                "satisfied": False,
                "progress": 0.0,
                "predicates": [],
                "metrics": {
                    "obstacle_collisions": tracker.obstacle_collisions if tracker is not None else 0,
                },
            }
        task = raw_task if isinstance(raw_task, TaskSpec) else TaskSpec.from_dict(raw_task)
        objects = list(snapshot.get("objects") or [])
        held = set((snapshot.get("grasp") or {}).get("object_ids") or [])
        zones = list(scene.zones)

        results: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {
            "obstacle_collisions": tracker.obstacle_collisions if tracker is not None else 0,
            "max_obstacle_force_n": round(float(tracker.max_obstacle_force_n), 4) if tracker is not None else 0.0,
        }

        for pred in task.predicates:
            res = cls._eval_predicate(pred, task, snapshot, objects, zones, held, tracker, metrics)
            results.append(res)

        if not results:
            satisfied = False
            progress = 0.0
        else:
            satisfied = all(bool(r["passed"]) for r in results)
            progress = float(sum(float(r["progress"]) for r in results) / len(results))

        return {
            "has_task": True,
            "task_id": task.task_id,
            "title": task.title,
            "description": task.description,
            "satisfied": satisfied,
            "progress": round(float(np.clip(progress, 0.0, 1.0)), 4),
            "predicates": results,
            "metrics": metrics,
        }

    @classmethod
    def _eval_predicate(
        cls,
        pred: PredicateSpec,
        task: TaskSpec,
        snapshot: Mapping[str, Any],
        objects: Sequence[Mapping[str, Any]],
        zones: Sequence[ZoneSpec],
        held: set[str],
        tracker: EpisodeTracker | None,
        metrics: dict[str, Any],
    ) -> dict[str, Any]:
        p = pred.params
        kind = pred.kind

        if kind == "object_in_zone":
            obj = _find_object(objects, p, task.target_object)
            zone = _find_zone(zones, p, task.target_zone)
            label = pred.label or f"{(obj or {}).get('name', '目标物体')} 落入 {zone.name if zone else '目标区'}"
            if obj is None or zone is None:
                return {"kind": kind, "label": label, "passed": False, "progress": 0.0, "detail": "缺少目标物体或目标区域"}
            oid = str(obj.get("id", ""))
            pos = np.asarray(obj["pos"], dtype=np.float64)
            zpos = np.asarray(zone.pos, dtype=np.float64)
            err = float(np.linalg.norm(pos[:2] - zpos[:2]))
            tol = float(p.get("tolerance_m", zone.radius))
            min_z = float(p.get("min_z", 0.005))
            max_z = float(p.get("max_z", 0.12))
            require_released = bool(p.get("require_released", True))
            settle_ticks = int(p.get("settle_ticks", 0))
            is_held = oid in held
            on_table = min_z <= float(pos[2]) <= max_z
            settled = True
            if tracker is not None and settle_ticks > 0:
                settled = tracker.stable_ticks_by_id.get(oid, 0) >= settle_ticks
            passed = (err <= tol) and on_table and (not require_released or not is_held) and settled
            init_p = tracker.init_pos_by_id.get(oid) if tracker is not None else None
            init_d = float(np.linalg.norm(init_p[:2] - zpos[:2])) if init_p is not None else max(err, 0.20)
            dist_prog = 1.0 if err <= tol else float(np.clip(1.0 - (err - tol) / max(init_d - tol, 0.05), 0.0, 0.95))
            progress = 1.0 if passed else dist_prog * (0.85 if is_held else 1.0)
            metrics["min_error_m"] = round(err, 5)
            reasons: list[str] = [f"误差 {err * 1000:.1f} mm（阈值 {tol * 1000:.0f} mm）"]
            if is_held and require_released:
                reasons.append("尚未释放")
            if not on_table:
                reasons.append(f"高度异常 z={pos[2] * 1000:.1f} mm")
            if not settled:
                reasons.append("尚未静止")
            return {"kind": kind, "label": label, "passed": bool(passed),
                    "progress": round(float(progress), 4), "detail": "，".join(reasons)}

        if kind == "object_lifted":
            obj = _find_object(objects, p, task.target_object)
            label = pred.label or f"抬升 {(obj or {}).get('name', '目标物体')}"
            if obj is None:
                return {"kind": kind, "label": label, "passed": False, "progress": 0.0, "detail": "缺少目标物体"}
            oid = str(obj.get("id", ""))
            cur_z = float(obj["pos"][2])
            init_z = float(tracker.init_pos_by_id[oid][2]) if (tracker is not None and oid in tracker.init_pos_by_id) else 0.02
            ref_z = float(tracker.max_z_by_id.get(oid, cur_z)) if (bool(p.get("use_peak", False)) and tracker is not None) else cur_z
            min_z = p.get("min_z")
            if min_z is not None:
                thresh = float(min_z)
                passed = ref_z >= thresh
                prog = 1.0 if passed else float(np.clip((ref_z - init_z) / max(thresh - init_z, 0.02), 0.0, 0.99))
                detail = f"高度 {ref_z * 1000:.1f} mm（要求 ≥ {thresh * 1000:.0f} mm）"
            else:
                min_lift = float(p.get("min_lift_m", 0.05))
                lift = ref_z - init_z
                passed = lift >= min_lift
                prog = 1.0 if passed else float(np.clip(lift / max(min_lift, 1e-4), 0.0, 0.99))
                detail = f"抬升 {lift * 1000:.1f} mm（要求 ≥ {min_lift * 1000:.0f} mm）"
            metrics["lift_m"] = round(ref_z - init_z, 5)
            return {"kind": kind, "label": label, "passed": bool(passed), "progress": round(prog, 4), "detail": detail}

        if kind == "all_sorted":
            sort_by = str(p.get("sort_by", "color"))
            mapping = dict(p.get("mapping") or {})
            tol_override = p.get("tolerance_m")
            zone_by_name = {z.name: z for z in zones}
            label = pred.label or f"按{'颜色' if sort_by == 'color' else '形状'}完成全部分拣"
            relevant = [o for o in objects if str(o.get(sort_by, "")) in mapping]
            if not relevant:
                return {"kind": kind, "label": label, "passed": False, "progress": 0.0, "detail": "没有匹配分拣规则的物体"}
            ok_cnt = 0
            details: list[str] = []
            max_err = 0.0
            for o in relevant:
                oid = str(o.get("id", ""))
                key = str(o.get(sort_by, ""))
                zname = mapping[key]
                z = zone_by_name.get(zname)
                if z is None:
                    details.append(f"{o['name']}: 缺少目标区 {zname}")
                    continue
                pos = np.asarray(o["pos"], dtype=np.float64)
                err = float(np.linalg.norm(pos[:2] - np.asarray(z.pos[:2], dtype=np.float64)))
                max_err = max(max_err, err)
                tol = float(tol_override) if tol_override is not None else float(z.radius)
                in_z = (err <= tol) and (0.005 <= float(pos[2]) <= 0.12) and (oid not in held)
                if in_z:
                    ok_cnt += 1
                else:
                    details.append(f"{o['name']}→{zname}({err * 1000:.0f}mm)")
            passed = ok_cnt == len(relevant)
            prog = ok_cnt / max(len(relevant), 1)
            metrics["sorted_count"] = ok_cnt
            metrics["sorted_total"] = len(relevant)
            metrics["max_sort_error_m"] = round(max_err, 5)
            summary = f"已完成 {ok_cnt}/{len(relevant)}" + ("" if passed else f"（待完成：{', '.join(details[:4])}）")
            return {"kind": kind, "label": label, "passed": bool(passed), "progress": round(prog, 4), "detail": summary}

        if kind == "object_inserted":
            obj = _find_object(objects, p, task.target_object)
            zone = _find_zone(zones, p, task.target_zone)
            label = pred.label or f"{(obj or {}).get('name', '插销')} 插入 {zone.name if zone else '插槽'}"
            if obj is None or zone is None:
                return {"kind": kind, "label": label, "passed": False, "progress": 0.0, "detail": "缺少插销或插槽区"}
            oid = str(obj.get("id", ""))
            pos = np.asarray(obj["pos"], dtype=np.float64)
            zpos = np.asarray(zone.pos, dtype=np.float64)
            xy_err = float(np.linalg.norm(pos[:2] - zpos[:2]))
            tilt = _upright_tilt_deg(obj.get("quat", [1.0, 0.0, 0.0, 0.0]))
            xy_tol = float(p.get("xy_tol_m", 0.007))
            min_z = float(p.get("min_z", 0.008))
            max_z = float(p.get("max_z", 0.036))
            max_tilt = float(p.get("max_tilt_deg", 12.0))
            is_held = oid in held
            xy_ok = xy_err <= xy_tol
            z_ok = min_z <= float(pos[2]) <= max_z
            tilt_ok = tilt <= max_tilt
            passed = xy_ok and z_ok and tilt_ok and (not is_held)
            xy_prog = 1.0 if xy_ok else float(np.clip(1.0 - (xy_err - xy_tol) / 0.25, 0.0, 0.9))
            z_prog = 1.0 if z_ok else float(np.clip(1.0 - abs(float(pos[2]) - max_z) / 0.12, 0.0, 0.9))
            tilt_prog = 1.0 if tilt_ok else float(np.clip(1.0 - (tilt - max_tilt) / 45.0, 0.0, 0.9))
            progress = 1.0 if passed else (0.5 * xy_prog + 0.3 * z_prog + 0.2 * tilt_prog) * (0.85 if is_held else 1.0)
            metrics["insert_xy_error_m"] = round(xy_err, 5)
            metrics["insert_z_m"] = round(float(pos[2]), 5)
            metrics["insert_tilt_deg"] = round(tilt, 2)
            detail = (
                f"XY误差 {xy_err * 1000:.1f}mm(≤{xy_tol * 1000:.1f}mm), "
                f"Z={pos[2] * 1000:.1f}mm(≤{max_z * 1000:.0f}mm), "
                f"倾角 {tilt:.1f}°(≤{max_tilt:.0f}°)"
                + ("，尚未释放" if is_held else "")
            )
            return {"kind": kind, "label": label, "passed": bool(passed), "progress": round(progress, 4), "detail": detail}

        if kind == "object_pushed":
            obj = _find_object(objects, p, task.target_object)
            zone = _find_zone(zones, p, task.target_zone)
            label = pred.label or f"桌面推动 {(obj or {}).get('name', '物体')} 到位"
            if obj is None or zone is None:
                return {"kind": kind, "label": label, "passed": False, "progress": 0.0, "detail": "缺少推动目标或区域"}
            oid = str(obj.get("id", ""))
            pos = np.asarray(obj["pos"], dtype=np.float64)
            zpos = np.asarray(zone.pos, dtype=np.float64)
            err = float(np.linalg.norm(pos[:2] - zpos[:2]))
            tol = float(p.get("tolerance_m", 0.03))
            max_lift_z = float(p.get("max_lift_z", 0.045))
            peak_z = float(tracker.max_z_by_id.get(oid, pos[2])) if tracker is not None else float(pos[2])
            on_table = float(pos[2]) >= 0.005
            never_lifted = peak_z <= max_lift_z
            passed = (err <= tol) and on_table and never_lifted
            init_p = tracker.init_pos_by_id.get(oid) if tracker is not None else None
            init_d = float(np.linalg.norm(init_p[:2] - zpos[:2])) if init_p is not None else max(err, 0.20)
            dist_prog = 1.0 if err <= tol else float(np.clip(1.0 - (err - tol) / max(init_d - tol, 0.05), 0.0, 0.95))
            progress = 1.0 if passed else (dist_prog * (0.5 if not never_lifted else 1.0))
            metrics["push_error_m"] = round(err, 5)
            metrics["push_peak_z_m"] = round(peak_z, 5)
            detail = f"误差 {err * 1000:.1f}mm(≤{tol * 1000:.0f}mm), 峰值高度 {peak_z * 1000:.1f}mm(≤{max_lift_z * 1000:.0f}mm)"
            if not never_lifted:
                detail += "（物体被抓离桌面，不满足纯推动约束）"
            elif not on_table:
                detail += "（物体掉落桌面）"
            return {"kind": kind, "label": label, "passed": bool(passed), "progress": round(progress, 4), "detail": detail}

        if kind == "stack_height":
            zone = _find_zone(zones, p, task.target_zone)
            count = max(2, int(p.get("count", 3)))
            radius = float(p.get("radius_m", zone.radius if zone is not None else 0.06))
            min_layer_dz = float(p.get("min_layer_dz", 0.018))
            label = pred.label or f"在目标区稳定堆叠 {count} 层"
            if zone is None:
                return {"kind": kind, "label": label, "passed": False, "progress": 0.0, "detail": "缺少堆叠目标区"}
            zxy = np.asarray(zone.pos[:2], dtype=np.float64)
            in_zone = [
                o for o in objects
                if str(o.get("id", "")) not in held
                and float(o["pos"][2]) > 0.008
                and float(np.linalg.norm(np.asarray(o["pos"][:2], dtype=np.float64) - zxy)) <= radius
            ]
            zs = sorted(float(o["pos"][2]) for o in in_zone)
            layers = 0
            if zs:
                layers = 1
                last_z = zs[0]
                for zv in zs[1:]:
                    if zv - last_z >= min_layer_dz:
                        layers += 1
                        last_z = zv
            passed = layers >= count
            prog = min(1.0, layers / float(count))
            metrics["stack_layers"] = layers
            return {"kind": kind, "label": label, "passed": bool(passed), "progress": round(prog, 4),
                    "detail": f"当前有效堆叠 {layers}/{count} 层"}

        if kind == "no_obstacle_collision":
            max_col = int(p.get("max_collisions", 0))
            max_force = float(p.get("max_force_n", 0.0))
            label = pred.label or "全程无障碍物碰撞"
            if tracker is not None:
                if max_force > 0.0:
                    cnt = sum(1 for f in tracker._obstacle_peak_forces if f >= max_force)
                else:
                    cnt = int(tracker.obstacle_collisions)
            else:
                pairs = (snapshot.get("collision") or {}).get("pairs") or []
                cnt = sum(
                    1 for pair in pairs
                    if pair.get("kind") == "机械臂-障碍物"
                    and (max_force <= 0.0 or float(pair.get("force", 0.0)) >= max_force)
                )
            passed = cnt <= max_col
            metrics["obstacle_collisions"] = cnt
            return {"kind": kind, "label": label, "passed": bool(passed),
                    "progress": 1.0 if passed else 0.0,
                    "detail": f"障碍物碰撞 {cnt} 次（上限 {max_col} 次）"}

        return {"kind": kind, "label": pred.label or kind, "passed": False, "progress": 0.0,
                "detail": f"未支持的谓词 {kind}"}
