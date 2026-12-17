"""几何测试无需启动物理引擎。"""
import math

import numpy as np

from app.tasks.multi_place import choose_slot, clear_column

CENTER = np.array([0.30, -0.22])
RADIUS = 0.07
OPENING = 0.056


def item(oid, xy, kind="cube", size=0.04):
    return dict(id=oid, pos=[*xy, size/2], kind=kind, size=size)


def test_triangle_with_nearby_cylinder():
    occupied = [item("purple", (0.34, -0.16), "cylinder")]
    layout = []
    drops = []
    for i, kind in enumerate(("cube", "cube", "sphere")):
        obj = item(i, (0.4, 0), kind)
        point, layout = choose_slot(CENTER, RADIUS, obj, occupied, OPENING, layout)
        assert point is not None
        assert math.dist(point, CENTER) < RADIUS
        assert clear_column(point, obj, occupied, OPENING)
        drops.append(point)
        occupied.append(item(i, point + [-0.003, -0.002], kind))
    sides = [math.dist(p, drops[i-1]) for i, p in enumerate(drops)]
    assert min(sides) > 0.077 and max(sides) - min(sides) < 1e-8


def test_replan_uses_observed_occupancy():
    obj = item("a", (0.4, 0))
    first, layout = choose_slot(CENTER, RADIUS, obj, [], OPENING)
    obstacle = item("b", first)
    next_xy, _ = choose_slot(CENTER, RADIUS, obj, [obstacle], OPENING, layout)
    assert math.dist(first, next_xy) > 0.077
    assert choose_slot(CENTER, RADIUS, obj, [item("c", CENTER)], OPENING)[0] is None


def test_clearance_for_retreat_table_and_size():
    obj = item("a", CENTER)
    # 两个方块本身互不重叠，但张开手指后会碰撞。
    assert not clear_column(CENTER, obj, [item("b", CENTER + [0.065, 0])], OPENING)
    assert not clear_column((0.3, -0.28), obj, [], OPENING)
    assert not clear_column(CENTER, obj, [], 0.035)
    assert clear_column(CENTER, obj, [obj], OPENING)

def test_tall_obstacle_requires_palm_clearance():
    obj = item("a", CENTER, "sphere")
    obstacle = item("b", CENTER + [0.075, 0], "cylinder")
    assert clear_column(CENTER, obj, [obstacle], OPENING)
    obstacle["pos"][2] = 0.065
    assert not clear_column(CENTER, obj, [obstacle], OPENING)


def test_shifted_zone_preserves_radius():
    center = np.array([0.40, -0.05])
    obj = item("a", CENTER)
    _, slots = choose_slot(center, 0.06, obj, [], OPENING)
    assert len(slots) == 3
    assert all(math.dist(center, xy) < 0.06 for xy in slots)

def test_retreat_rechecks_column_and_removes_listener(monkeypatch):
    from unittest.mock import Mock

    import pytest

    from app.tasks import benchmark as bench

    lab = Mock()
    sim = lab.engine.sim
    sim.profile.gripper.max_width_m = OPENING
    sim.snapshot.return_value = {"tcp": {"pos": [0.4, 0, 0.14]}}
    held = item("a", (0.4, 0), "sphere")
    target = {"collisions": []}
    # 在下降后、抬升前有障碍物进入通道。
    def observed(_lab):
        if lab.gripper_open.called:
            return [held, item("b", target["planned_xy"])]
        return [held]

    monkeypatch.setattr(bench, "_scene_objects", observed)
    monkeypatch.setattr(bench, "_goto_above", Mock())
    monkeypatch.setattr(bench, "_align_held_object", Mock())
    monkeypatch.setattr(bench, "time", Mock())
    with pytest.raises(bench.LabError) as exc:
        bench._place_at(lab, CENTER, object_id="a", layout=[], target=target, radius=RADIUS)
    assert exc.value.code == "blocked_column"
    lab.move_l.assert_called_once()
    assert lab.move_l.call_args.kwargs["speed"] == 0.02
    openings = [c.args[0] for c in lab.gripper.call_args_list]
    assert len(openings) >= 3 and openings == sorted(openings)
    lab.engine.remove_tick_listener.assert_called_once_with(
        lab.engine.add_tick_listener.call_args.args[0])
