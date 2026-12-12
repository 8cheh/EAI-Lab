"""场景定义（SceneSpec）：实验台、物体、目标区域。

本模块只描述"场景里有什么"，不参与物理计算；物理状态由 MuJoCo 唯一负责。
所有长度单位：米；质量单位：千克。
"""
from __future__ import annotations

import math
import random
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Literal

ObjectKind = Literal["cube", "sphere", "cylinder", "stack_cube"]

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

    def half_height(self) -> float:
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
            return (h, h, h)
        if self.kind == "sphere":
            return (self.size / 2.0,)
        if self.kind == "cylinder":
            return (self.size / 2.0, CYLINDER_HEIGHT / 2.0)
        raise ValueError(self.kind)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pos"] = list(self.pos)
        d["kind_zh"] = KIND_NAMES_ZH.get(self.kind, self.kind)
        d["color_zh"] = COLOR_NAMES_ZH.get(self.color, self.color)
        return d


# 目标区域（放置区/堆叠区），仅可视化 + 判定用，不参与碰撞
@dataclass
class ZoneSpec:
    name: str
    pos: tuple[float, float, float]
    radius: float = 0.06

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "pos": list(self.pos), "radius": self.radius}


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "table": {"center": list(TABLE_CENTER), "half": list(TABLE_HALF)},
            "objects": [o.to_dict() for o in self.objects],
            "zones": [z.to_dict() for z in self.zones],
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
            objs.append(
                ObjectSpec(
                    name=str(o["name"]),
                    kind=kind,
                    color=color,
                    pos=(pos[0], pos[1], pos[2]),
                    size=size,
                    object_id=o.get("object_id") or uuid.uuid4().hex[:10],
                    mass_kg=mass_kg,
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
            zones.append(ZoneSpec(name=str(z["name"]), pos=(pos[0], pos[1], pos[2]), radius=radius))
        return SceneSpec(name=str(d.get("name", "custom")), objects=objs, zones=zones, seed=d.get("seed"))


def _mk(kind: ObjectKind, color: str, x: float, y: float, size: float | None = None) -> ObjectSpec:
    size = size if size is not None else DEFAULT_SIZE[kind]
    hh = (CYLINDER_HEIGHT / 2.0) if kind == "cylinder" else size / 2.0
    name = f"{color}_{kind}"
    return ObjectSpec(name=name, kind=kind, color=color, pos=(x, y, TABLE_TOP_Z + hh), size=size)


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
        zones=[ZoneSpec(name="place_zone", pos=(0.30, -0.22, TABLE_TOP_Z + 0.001), radius=0.07)],
    )


def preset_pick_place() -> SceneSpec:
    """抓取-放置：一个红色立方体，目标区在左侧。"""
    return SceneSpec(
        name="pick_place",
        objects=[_mk("cube", "red", 0.46, 0.0)],
        zones=[ZoneSpec(name="place_zone", pos=(0.32, -0.20, TABLE_TOP_Z + 0.001), radius=0.06)],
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
        zones=[ZoneSpec(name="stack_zone", pos=(0.30, -0.14, TABLE_TOP_Z + 0.001), radius=0.05)],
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
        zones=[ZoneSpec(name="place_zone", pos=(0.30, -0.22, TABLE_TOP_Z + 0.001), radius=0.07)],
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
}


def build_preset(name: str) -> SceneSpec:
    if name in PRESETS:
        return PRESETS[name]()
    if name.startswith("random"):
        parts = name.split("_")
        seed = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 7
        return preset_random(seed=seed)
    raise KeyError(f"未知场景预设: {name}")
