"""multi_grasp 的落点与垂直进出通道，单位为米。"""
from __future__ import annotations

import math

import numpy as np

from ..simulation.scene import TABLE_CENTER, TABLE_HALF


def footprint(obj: dict) -> float:
    """方块用外接圆，球和圆柱用半径，避免依赖物体偏航角。"""
    return obj["size"] / 2 * (math.sqrt(2) if obj["kind"] in ("cube", "stack_cube") else 1)


def clear_column(xy, held: dict, objects: list[dict], opening: float) -> bool:
    # A6 手指厚 12 mm、半深 18 mm，机械间隙 1 mm。
    # 全开撤离的包络也覆盖闭合下降和分段张开的扫掠范围。
    fingers = math.hypot(opening / 2 + 0.013, 0.018)
    load = footprint(held)
    if held["size"] > opening or any(
        abs(xy[k] - TABLE_CENTER[k]) + load + 0.002 > TABLE_HALF[k] for k in (0, 1)
    ):
        return False
    for obj in objects:
        if obj["id"] == held["id"] or obj["pos"][2] < -footprint(obj):
            continue
        # 高于普通单层物体时还需给夹爪掌部留空间。
        envelope = max(load, fingers)
        if obj["pos"][2] + footprint(obj) > 0.060:
            envelope = max(envelope, math.hypot(0.055, 0.020))
        if math.dist(xy, obj["pos"][:2]) < envelope + footprint(obj) + 0.003:
            return False
    return True


def choose_slot(center: np.ndarray, radius: float, held: dict, objects: list[dict],
                opening: float, previous=()):
    """先保留上次布局中仍安全的顶点，再尝试平移三角形和空闲圆周点。"""
    def available(p):
        return (math.dist(p, center) <= radius - 0.005
                and clear_column(p, held, objects, opening))

    for point in previous:
        if available(point):
            return point, previous

    # 正三角形边长约 80 mm。平移可避开紧邻区域的物体。
    r = 0.66 * radius
    vertices = r * np.array([[-0.5, math.sqrt(3) / 2], [-0.5, -math.sqrt(3) / 2], [1., 0.]])
    best = []
    for dx, dy in ((0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)):
        points = vertices + center + 0.2 * r * np.array([dx, dy])
        free = [p for p in points if available(p)]
        if len(free) > len(best):
            best = free
        if len(best) == 3:
            break
    if best:
        return best[0], best
    for angle in range(0, 360, 30):
        a = math.radians(angle)
        point = center + 0.8 * radius * np.array([math.cos(a), math.sin(a)])
        if available(point):
            return point, [point]
    return None, []
