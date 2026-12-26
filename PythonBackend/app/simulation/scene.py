"""场景定义（SceneSpec）：实验台、物体、目标区域。

本模块只描述"场景里有什么"，不参与物理计算；物理状态由 MuJoCo 唯一负责。
所有长度单位：米；质量单位：千克。
"""
from __future__ import annotations

import copy
import math
import random
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Literal

ObjectKind = Literal["cube", "sphere", "cylinder", "stack_cube"]
FixtureKind = Literal["box", "cylinder"]
FixtureRole = Literal["obstacle", "fixture"]

# 物体颜色 -> (r, g, b) 0..255，同时用于 MuJoCo 材质与视觉识别标签
COLOR_RGB: dict[str, tuple[int, int, int]] = {
    "red": (200, 42, 42),
    "green": (46, 156, 70),
    "blue": (40, 96, 196),
    "yellow": (222, 178, 40),
    "orange": (224, 124, 38),
    "purple": (128, 70, 190),
    "gray": (140, 144, 150),
}

COLOR_NAMES_ZH: dict[str, str] = {
    "red": "红色",
    "green": "绿色",
    "blue": "蓝色",
    "yellow": "黄色",
    "orange": "橙色",
    "purple": "紫色",
    "gray": "灰色",
}

KIND_NAMES_ZH: dict[str, str] = {
    "cube": "立方体",
    "sphere": "球体",
    "cylinder": "圆柱体",
    "stack_cube": "堆叠块",
}

# 标准尺寸（米）
DEFAULT_SIZE: dict[str, float] = {
    "cube": 0.040,
    "sphere": 0.040,      # 直径
    "cylinder": 0.040,    # 直径
    "stack_cube": 0.030,
}
CYLINDER_HEIGHT = 0.050
STACK_CUBE_HEIGHT = 0.030


@dataclass
class ObjectSpec:
    """一个实验物体。size 对 cube/sphere/cylinder 是直径，对 stack_cube 是边长。"""

    name: str
    kind: ObjectKind
    color: str
    pos: tuple[float, float, float]
    size: float
    object_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    mass_kg: float = 0.06
    height: float | None = None
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    def half_height(self) -> float:
        if self.height is not None:
            return float(self.height) / 2.0
        if self.kind in ("cube", "stack_cube"):
            return self.size / 2.0
        if self.kind == "sphere":
            return self.size / 2.0
        if self.kind == "cylinder":
            return CYLINDER_HEIGHT / 2.0
        raise ValueError(self.kind)

    def size_tuple(self) -> tuple[float, ...]:
        if self.kind in ("cube", "stack_cube"):
            h = self.size / 2.0
            hz = (float(self.height) / 2.0) if self.height is not None else h
            return (h, h, hz)
        if self.kind == "sphere":
            return (self.size / 2.0,)
        if self.kind == "cylinder":
            hh = (float(self.height) / 2.0) if self.height is not None else (CYLINDER_HEIGHT / 2.0)
            return (self.size / 2.0, hh)
        raise ValueError(self.kind)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pos"] = list(self.pos)
        d["quat"] = list(self.quat)
        d["kind_zh"] = KIND_NAMES_ZH.get(self.kind, self.kind)
        d["color_zh"] = COLOR_NAMES_ZH.get(self.color, self.color)
        return d


@dataclass
class FixtureSpec:
    """静态固定工装或障碍物（不带 freejoint，参与刚体碰撞）。"""

    name: str
    kind: FixtureKind
    pos: tuple[float, float, float]
    size: tuple[float, float, float]   # box: (hx, hy, hz); cylinder: (r, hh, 0)
    color: str = "gray"
    rgba: tuple[float, float, float, float] | None = None
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    role: FixtureRole = "obstacle"
    fixture_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "pos": [float(v) for v in self.pos],
            "size": [float(v) for v in self.size],
            "color": self.color,
            "rgba": [float(v) for v in self.rgba] if self.rgba is not None else None,
            "quat": [float(v) for v in self.quat],
            "role": self.role,
            "fixture_id": self.fixture_id,
        }


# 目标区域（放置区/堆叠区/分拣区/插槽区），仅可视化 + 判定用，不参与碰撞
@dataclass
class ZoneSpec:
    name: str
    pos: tuple[float, float, float]
    radius: float = 0.06
    color: str = "green"
    label: str = ""
    accept_colors: list[str] = field(default_factory=list)
    accept_kinds: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pos": list(self.pos),
            "radius": self.radius,
            "color": self.color,
            "label": self.label,
            "accept_colors": list(self.accept_colors),
            "accept_kinds": list(self.accept_kinds),
        }


TABLE_TOP_Z = 0.0
TABLE_CENTER = (0.30, 0.0, -0.02)
TABLE_HALF = (0.32, 0.30, 0.02)


@dataclass
class SceneSpec:
    """完整场景配置。可序列化到 SQLite / JSON，可重复加载。"""

    name: str = "default"
    objects: list[ObjectSpec] = field(default_factory=list)
    zones: list[ZoneSpec] = field(default_factory=list)
    seed: int | None = None
    fixtures: list[FixtureSpec] = field(default_factory=list)
    task: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "table": {"center": list(TABLE_CENTER), "half": list(TABLE_HALF)},
            "objects": [o.to_dict() for o in self.objects],
            "zones": [z.to_dict() for z in self.zones],
            "fixtures": [f.to_dict() for f in self.fixtures],
            "task": copy.deepcopy(self.task) if self.task is not None else None,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "SceneSpec":
        objs: list[ObjectSpec] = []
        for o in d.get("objects", []):
            kind = o["kind"]
            if kind not in DEFAULT_SIZE:
                raise ValueError(f"未知物体类型: {kind}")
            color = o["color"]
            if color not in COLOR_RGB:
                raise ValueError(f"未知物体颜色: {color}")
            raw_pos = list(o["pos"])
            if len(raw_pos) != 3:
                raise ValueError(f"物体坐标必须有 3 个分量: {raw_pos}")
            pos = tuple(float(v) for v in raw_pos)
            if not all(math.isfinite(v) for v in pos):
                raise ValueError(f"物体坐标存在非有限值: {raw_pos}")
            size = float(o.get("size", DEFAULT_SIZE[kind]))
            if not math.isfinite(size) or size <= 0:
                raise ValueError(f"物体尺寸必须为正数: {size}")
            mass_kg = float(o.get("mass_kg", 0.06))
            if not math.isfinite(mass_kg) or mass_kg <= 0:
                raise ValueError(f"物体质量必须为正数: {mass_kg}")
            raw_height = o.get("height")
            height: float | None = None
            if raw_height is not None:
                height = float(raw_height)
                if not math.isfinite(height) or height <= 0:
                    raise ValueError(f"物体高度必须为正数: {height}")
            raw_quat = o.get("quat", (1.0, 0.0, 0.0, 0.0))
            q_list = [float(v) for v in raw_quat]
            if len(q_list) != 4 or not all(math.isfinite(v) for v in q_list):
                raise ValueError(f"物体四元数无效: {raw_quat}")
            objs.append(
                ObjectSpec(
                    name=str(o["name"]),
                    kind=kind,
                    color=color,
                    pos=(pos[0], pos[1], pos[2]),
                    size=size,
                    object_id=o.get("object_id") or uuid.uuid4().hex[:10],
                    mass_kg=mass_kg,
                    height=height,
                    quat=(q_list[0], q_list[1], q_list[2], q_list[3]),
                )
            )
        zones: list[ZoneSpec] = []
        for z in d.get("zones", []):
            raw_pos = list(z["pos"])
            if len(raw_pos) != 3:
                raise ValueError(f"区域坐标必须有 3 个分量: {raw_pos}")
            pos = tuple(float(v) for v in raw_pos)
            if not all(math.isfinite(v) for v in pos):
                raise ValueError(f"区域坐标存在非有限值: {raw_pos}")
            radius = float(z.get("radius", 0.06))
            if not math.isfinite(radius) or radius <= 0:
                raise ValueError(f"区域半径必须为正数: {radius}")
            zcolor = str(z.get("color", "green"))
            if zcolor not in COLOR_RGB:
                zcolor = "green"
            zones.append(
                ZoneSpec(
                    name=str(z["name"]),
                    pos=(pos[0], pos[1], pos[2]),
                    radius=radius,
                    color=zcolor,
                    label=str(z.get("label", "")),
                    accept_colors=[str(c) for c in (z.get("accept_colors") or [])],
                    accept_kinds=[str(k) for k in (z.get("accept_kinds") or [])],
                )
            )
        fixtures: list[FixtureSpec] = []
        for f in d.get("fixtures", []) or []:
            fkind = str(f.get("kind", "box"))
            if fkind not in ("box", "cylinder"):
                raise ValueError(f"未知静态工装类型: {fkind}")
            raw_pos = list(f["pos"])
            if len(raw_pos) != 3:
                raise ValueError(f"工装坐标必须有 3 个分量: {raw_pos}")
            fpos = tuple(float(v) for v in raw_pos)
            if not all(math.isfinite(v) for v in fpos):
                raise ValueError(f"工装坐标存在非有限值: {raw_pos}")
            raw_size = list(f["size"])
            while len(raw_size) < 3:
                raw_size.append(0.0)
            fsize = (float(raw_size[0]), float(raw_size[1]), float(raw_size[2]))
            if not all(math.isfinite(v) for v in fsize) or fsize[0] <= 0 or fsize[1] <= 0 or (fkind == "box" and fsize[2] <= 0):
                raise ValueError(f"工装尺寸无效: {raw_size}")
            raw_rgba = f.get("rgba")
            rgba: tuple[float, float, float, float] | None = None
            if raw_rgba is not None:
                rl = [float(v) for v in raw_rgba]
                if len(rl) != 4 or not all(math.isfinite(v) for v in rl):
                    raise ValueError(f"工装 RGBA 无效: {raw_rgba}")
                rgba = (rl[0], rl[1], rl[2], rl[3])
            raw_quat = f.get("quat", (1.0, 0.0, 0.0, 0.0))
            fq = [float(v) for v in raw_quat]
            if len(fq) != 4 or not all(math.isfinite(v) for v in fq):
                raise ValueError(f"工装四元数无效: {raw_quat}")
            role = str(f.get("role", "obstacle"))
            if role not in ("obstacle", "fixture"):
                role = "obstacle"
            fcolor = str(f.get("color", "gray"))
            if fcolor not in COLOR_RGB:
                fcolor = "gray"
            fixtures.append(
                FixtureSpec(
                    name=str(f.get("name", "fixture")),
                    kind=fkind,  # type: ignore[arg-type]
                    pos=(fpos[0], fpos[1], fpos[2]),
                    size=fsize,
                    color=fcolor,
                    rgba=rgba,
                    quat=(fq[0], fq[1], fq[2], fq[3]),
                    role=role,  # type: ignore[arg-type]
                    fixture_id=f.get("fixture_id") or uuid.uuid4().hex[:10],
                )
            )
        task_raw = d.get("task")
        task = copy.deepcopy(task_raw) if isinstance(task_raw, dict) else None
        return SceneSpec(
            name=str(d.get("name", "custom")),
            objects=objs,
            zones=zones,
            seed=d.get("seed"),
            fixtures=fixtures,
            task=task,
        )


def _mk(
    kind: ObjectKind,
    color: str,
    x: float,
    y: float,
    size: float | None = None,
    *,
    name: str | None = None,
    height: float | None = None,
    mass_kg: float = 0.06,
) -> ObjectSpec:
    size = size if size is not None else DEFAULT_SIZE[kind]
    if height is not None:
        hh = float(height) / 2.0
    else:
        hh = (CYLINDER_HEIGHT / 2.0) if kind == "cylinder" else size / 2.0
    obj_name = name or f"{color}_{kind}"
    return ObjectSpec(
        name=obj_name,
        kind=kind,
        color=color,
        pos=(x, y, TABLE_TOP_Z + hh),
        size=size,
        mass_kg=mass_kg,
        height=height,
    )


def preset_basic() -> SceneSpec:
    """基础场景：三种形状、三种颜色，位于机械臂前方工作区。"""
    return SceneSpec(
        name="basic",
        objects=[
            _mk("cube", "red", 0.42, -0.12),
            _mk("sphere", "green", 0.46, 0.02),
            _mk("cylinder", "blue", 0.38, 0.14),
            _mk("cube", "yellow", 0.30, 0.10),
        ],
        zones=[ZoneSpec(name="place_zone", pos=(0.30, -0.22, TABLE_TOP_Z + 0.001), radius=0.07, label="放置区")],
    )


def preset_pick_place() -> SceneSpec:
    """抓取-放置：一个红色立方体，目标区在左侧。"""
    return SceneSpec(
        name="pick_place",
        objects=[_mk("cube", "red", 0.46, 0.0)],
        zones=[ZoneSpec(name="place_zone", pos=(0.32, -0.20, TABLE_TOP_Z + 0.001), radius=0.06, label="放置区")],
        task={
            "task_id": "pick_place",
            "title": "抓取并放置",
            "description": "将红色立方体抓取并稳定放到目标放置区。",
            "target_object": "red_cube",
            "target_zone": "place_zone",
            "max_steps": 300,
            "init": {"seed": 0, "object_jitter_xy": 0.045, "zone_jitter_xy": 0.0,
                     "robot_home_q": None, "gripper_open_m": None},
            "predicates": [
                {"kind": "object_in_zone", "label": "红方块落入目标区",
                 "params": {"object": "red_cube", "zone": "place_zone", "tolerance_m": 0.045}},
            ],
        },
    )


def preset_stacking() -> SceneSpec:
    """堆叠：三个同色立方体，堆叠区在台面空处（不与任何物体初始位置重叠）。"""
    return SceneSpec(
        name="stacking",
        objects=[
            _mk("cube", "blue", 0.44, -0.16, size=0.032),
            _mk("cube", "blue", 0.44, -0.06, size=0.032),
            _mk("cube", "blue", 0.44, 0.04, size=0.032),
        ],
        zones=[ZoneSpec(name="stack_zone", pos=(0.30, -0.14, TABLE_TOP_Z + 0.001), radius=0.05, label="堆叠区")],
        task={
            "task_id": "stacking",
            "title": "三层稳定堆叠",
            "description": "将三个蓝色立方体依次叠放成稳定的三层塔。",
            "target_zone": "stack_zone",
            "max_steps": 600,
            "init": {"seed": 0, "object_jitter_xy": 0.02, "zone_jitter_xy": 0.0,
                     "robot_home_q": None, "gripper_open_m": None},
            "predicates": [
                {"kind": "stack_height", "label": "目标区堆叠 3 层",
                 "params": {"zone": "stack_zone", "count": 3, "radius_m": 0.06, "min_layer_dz": 0.018}},
            ],
        },
    )


def preset_vision() -> SceneSpec:
    """视觉识别：多种颜色 + 形状，便于 HSV 分割与三维定位。"""
    return SceneSpec(
        name="vision",
        objects=[
            _mk("cube", "red", 0.40, -0.10),
            _mk("cube", "green", 0.48, -0.05),
            _mk("sphere", "blue", 0.44, 0.06),
            _mk("sphere", "yellow", 0.36, 0.02),
            _mk("cylinder", "orange", 0.50, 0.12),
            _mk("cylinder", "purple", 0.34, -0.16),
        ],
        zones=[ZoneSpec(name="place_zone", pos=(0.30, -0.22, TABLE_TOP_Z + 0.001), radius=0.07, label="放置区")],
    )


def preset_clutter_occluded() -> SceneSpec:
    """遮挡与杂乱抓取：顶部悬挑遮挡棚阻断 top_cam 视线，周围分布杂乱干扰物。"""
    canopy_rgba = (0.36, 0.39, 0.44, 1.0)
    pillar_rgba = (0.28, 0.30, 0.34, 1.0)
    return SceneSpec(
        name="clutter_occluded",
        objects=[
            _mk("cube", "red", 0.48, 0.02),
            _mk("cylinder", "blue", 0.48, 0.11),
            _mk("cube", "yellow", 0.40, 0.10),
            _mk("sphere", "green", 0.53, -0.08),
        ],
        fixtures=[
            FixtureSpec(
                name="occluder_canopy",
                kind="box",
                pos=(0.48, 0.0, 0.46),
                size=(0.09, 0.14, 0.010),
                color="gray",
                rgba=canopy_rgba,
                role="obstacle",
                fixture_id="canopy_roof",
            ),
            FixtureSpec(
                name="canopy_pillar_l",
                kind="box",
                pos=(0.56, -0.13, 0.225),
                size=(0.010, 0.010, 0.225),
                color="gray",
                rgba=pillar_rgba,
                role="obstacle",
                fixture_id="canopy_pl",
            ),
            FixtureSpec(
                name="canopy_pillar_r",
                kind="box",
                pos=(0.56, 0.13, 0.225),
                size=(0.010, 0.010, 0.225),
                color="gray",
                rgba=pillar_rgba,
                role="obstacle",
                fixture_id="canopy_pr",
            ),
        ],
        zones=[
            ZoneSpec(name="place_zone", pos=(0.28, -0.18, TABLE_TOP_Z + 0.001),
                     radius=0.06, color="green", label="放置区"),
        ],
        task={
            "task_id": "clutter_occluded",
            "title": "遮挡与杂乱抓取",
            "description": "目标红方块被顶棚遮挡且处于杂乱物体间，需切换侧视/腕部相机定位并无碰撞抓出放入目标区。",
            "target_object": "red_cube",
            "target_zone": "place_zone",
            "max_steps": 450,
            "init": {"seed": 0, "object_jitter_xy": 0.015, "zone_jitter_xy": 0.0,
                     "robot_home_q": None, "gripper_open_m": None},
            "predicates": [
                {"kind": "object_in_zone", "label": "红方块落入放置区",
                 "params": {"object": "red_cube", "zone": "place_zone", "tolerance_m": 0.055}},
                {"kind": "no_obstacle_collision", "label": "全程不碰撞遮挡棚",
                 "params": {"max_collisions": 0}},
            ],
        },
    )


def preset_obstacle_transport() -> SceneSpec:
    """避障搬运：起点与目标区之间存在固定中置隔板，直线搬运必定碰撞。"""
    return SceneSpec(
        name="obstacle_transport",
        objects=[_mk("cube", "red", 0.42, 0.16)],
        fixtures=[
            FixtureSpec(
                name="barrier_wall",
                kind="box",
                pos=(0.44, 0.0, 0.065),
                size=(0.11, 0.012, 0.065),
                color="gray",
                rgba=(0.35, 0.38, 0.44, 1.0),
                role="obstacle",
                fixture_id="barrier",
            ),
        ],
        zones=[
            ZoneSpec(name="place_zone", pos=(0.42, -0.16, TABLE_TOP_Z + 0.001),
                     radius=0.06, color="green", label="目标区"),
        ],
        task={
            "task_id": "obstacle_transport",
            "title": "避障搬运",
            "description": "将红方块越过中间 13 cm 高隔板搬运至另一侧目标区，全程零障碍碰撞。",
            "target_object": "red_cube",
            "target_zone": "place_zone",
            "max_steps": 500,
            "init": {
                "seed": 0,
                "object_jitter_xy": 0.03,
                "zone_jitter_xy": 0.0,
                "robot_home_q": [0.0, 0.45, 1.45, 0.0, 1.05, 0.0],
                "gripper_open_m": None,
            },
            "predicates": [
                {"kind": "object_in_zone", "label": "红方块落入目标区",
                 "params": {"object": "red_cube", "zone": "place_zone", "tolerance_m": 0.04}},
                {"kind": "no_obstacle_collision", "label": "全程不碰中间隔板",
                 "params": {"max_collisions": 0}},
            ],
        },
    )


def preset_sorting() -> SceneSpec:
    """颜色/形状多区域分拣：红蓝两色 × 方块圆柱两形，分流至红区与蓝区。"""
    return SceneSpec(
        name="sorting",
        objects=[
            _mk("cube", "red", 0.40, -0.08),
            _mk("cylinder", "red", 0.50, -0.03),
            _mk("cube", "blue", 0.40, 0.08),
            _mk("cylinder", "blue", 0.50, 0.09),
        ],
        fixtures=[
            FixtureSpec(
                name="zone_divider",
                kind="box",
                pos=(0.25, 0.0, 0.015),
                size=(0.055, 0.008, 0.015),
                color="gray",
                rgba=(0.42, 0.44, 0.48, 1.0),
                role="fixture",
                fixture_id="divider",
            ),
        ],
        zones=[
            ZoneSpec(name="zone_red", pos=(0.28, -0.19, TABLE_TOP_Z + 0.001),
                     radius=0.075, color="red", label="红区", accept_colors=["red"]),
            ZoneSpec(name="zone_blue", pos=(0.28, 0.19, TABLE_TOP_Z + 0.001),
                     radius=0.075, color="blue", label="蓝区", accept_colors=["blue"]),
        ],
        task={
            "task_id": "sorting",
            "title": "多区域颜色分拣",
            "description": "识别桌面 4 个红/蓝物体，分别分拣放入对应的红区与蓝区。",
            "max_steps": 900,
            "init": {"seed": 0, "object_jitter_xy": 0.02, "zone_jitter_xy": 0.0,
                     "robot_home_q": None, "gripper_open_m": None},
            "predicates": [
                {"kind": "all_sorted", "label": "按颜色分拣至红/蓝区",
                 "params": {"sort_by": "color", "mapping": {"red": "zone_red", "blue": "zone_blue"}}},
            ],
        },
    )


def preset_peg_insertion() -> SceneSpec:
    """接触约束插入：34×34×60 mm 插销插入 45×45×30 mm 固定插槽（±5.5 mm 间隙）。"""
    sx, sy = 0.36, -0.14
    c = 0.0225      # 内腔半宽 22.5 mm -> 45 mm 内腔，对 34 mm 插销留 ±5.5 mm 间隙
    wt = 0.006      # 壁半厚 6 mm -> 壁厚 12 mm
    wh = 0.015      # 壁半高 15 mm -> 壁高 30 mm（插销高 60 mm，上部留足手指夹持段）
    wall_rgba = (0.34, 0.37, 0.42, 1.0)
    return SceneSpec(
        name="peg_insertion",
        objects=[
            _mk("cube", "red", 0.44, 0.12, size=0.034, name="red_peg", height=0.060, mass_kg=0.07),
        ],
        fixtures=[
            FixtureSpec(
                name="slot_wall_px", kind="box",
                pos=(sx + c + wt, sy, wh), size=(wt, c + 2 * wt, wh),
                color="gray", rgba=wall_rgba, role="fixture", fixture_id="slot_px",
            ),
            FixtureSpec(
                name="slot_wall_nx", kind="box",
                pos=(sx - c - wt, sy, wh), size=(wt, c + 2 * wt, wh),
                color="gray", rgba=wall_rgba, role="fixture", fixture_id="slot_nx",
            ),
            FixtureSpec(
                name="slot_wall_py", kind="box",
                pos=(sx, sy + c + wt, wh), size=(c, wt, wh),
                color="gray", rgba=wall_rgba, role="fixture", fixture_id="slot_py",
            ),
            FixtureSpec(
                name="slot_wall_ny", kind="box",
                pos=(sx, sy - c - wt, wh), size=(c, wt, wh),
                color="gray", rgba=wall_rgba, role="fixture", fixture_id="slot_ny",
            ),
        ],
        zones=[
            ZoneSpec(name="insert_slot", pos=(sx, sy, TABLE_TOP_Z + 0.001),
                     radius=c, color="yellow", label="插槽区"),
        ],
        task={
            "task_id": "peg_insertion",
            "title": "接触约束插销入槽",
            "description": "抓取 34×34×60 mm 红色插销并竖直插入 45×45 mm 窄间隙插槽，落底且保持直立。",
            "target_object": "red_peg",
            "target_zone": "insert_slot",
            "max_steps": 450,
            "init": {"seed": 0, "object_jitter_xy": 0.025, "zone_jitter_xy": 0.0,
                     "robot_home_q": None, "gripper_open_m": None},
            "predicates": [
                {"kind": "object_inserted", "label": "插销落底且直立入槽",
                 "params": {"object": "red_peg", "zone": "insert_slot",
                            "xy_tol_m": 0.007, "min_z": 0.020, "max_z": 0.036, "max_tilt_deg": 12.0}},
            ],
        },
    )


def preset_push_goal() -> SceneSpec:
    """桌面接触推动：闭合夹爪在桌面上将红方块推入目标区（禁止抓离桌面）。"""
    return SceneSpec(
        name="push_goal",
        objects=[_mk("cube", "red", 0.40, 0.10)],
        zones=[
            ZoneSpec(name="push_zone", pos=(0.40, -0.10, TABLE_TOP_Z + 0.001),
                     radius=0.045, color="green", label="推动目标区"),
        ],
        task={
            "task_id": "push_goal",
            "title": "接触推动到位",
            "description": "保持方块贴桌不离台，用闭合夹爪在桌面推动红方块进入目标区。",
            "target_object": "red_cube",
            "target_zone": "push_zone",
            "max_steps": 350,
            "init": {"seed": 0, "object_jitter_xy": 0.03, "zone_jitter_xy": 0.0,
                     "robot_home_q": None, "gripper_open_m": 0.0},
            "predicates": [
                {"kind": "object_pushed", "label": "红方块推入目标区且未离桌",
                 "params": {"object": "red_cube", "zone": "push_zone",
                            "tolerance_m": 0.03, "max_lift_z": 0.045}},
            ],
        },
    )


def preset_random(n: int = 5, seed: int = 7) -> SceneSpec:
    """随机场景（固定种子可复现），用于 Benchmark。"""
    rng = random.Random(seed)
    kinds: list[ObjectKind] = ["cube", "sphere", "cylinder"]
    palette = list(COLOR_RGB.keys())[:6]
    objs: list[ObjectSpec] = []
    used: list[tuple[float, float]] = []
    for i in range(n):
        for _attempt in range(200):
            x = rng.uniform(0.26, 0.52)
            y = rng.uniform(-0.24, 0.24)
            if all((x - ux) ** 2 + (y - uy) ** 2 > 0.075 ** 2 for ux, uy in used):
                used.append((x, y))
                break
        kind = kinds[i % len(kinds)]
        color = palette[i % len(palette)]
        objs.append(_mk(kind, color, x, y))
    return SceneSpec(name=f"random_{seed}", objects=objs, zones=[], seed=seed)


PRESETS = {
    "basic": preset_basic,
    "pick_place": preset_pick_place,
    "stacking": preset_stacking,
    "vision": preset_vision,
    "clutter_occluded": preset_clutter_occluded,
    "obstacle_transport": preset_obstacle_transport,
    "sorting": preset_sorting,
    "peg_insertion": preset_peg_insertion,
    "push_goal": preset_push_goal,
}


PRESET_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "basic": {"title": "基础工作台", "challenge": "三色三形自由积木基础操作"},
    "pick_place": {"title": "抓取与放置", "challenge": "单物体标准抓放闭环"},
    "stacking": {"title": "三层堆叠", "challenge": "高精度多层稳定叠放"},
    "vision": {"title": "多目标视觉", "challenge": "多色多形 HSV+深度定位"},
    "clutter_occluded": {"title": "遮挡与杂乱抓取", "challenge": "俯视盲区 + 杂乱环境多视角抓取"},
    "obstacle_transport": {"title": "避障搬运", "challenge": "中置隔板阻断直线，需避障/越障规划"},
    "sorting": {"title": "多区域分拣", "challenge": "按颜色/形状路由至多目标区"},
    "peg_insertion": {"title": "接触约束插入", "challenge": "±5.5 mm 窄间隙竖直插销入槽"},
    "push_goal": {"title": "接触推动到位", "challenge": "不离桌持续推动物体入区"},
}


def build_preset(name: str) -> SceneSpec:
    if name in PRESETS:
        return PRESETS[name]()
    if name.startswith("random"):
        parts = name.split("_")
        seed = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 7
        return preset_random(seed=seed)
    raise KeyError(f"未知场景预设: {name}")
