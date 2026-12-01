"""灰色物体视觉抓取回归：新增的灰色物体必须能被 RGB-D 检测并真实抓起。

灰色没有可辨识色相（顶光下接近白色），检测由 detector._detect_uncolored 完成：
真实深度凸起 + 排除已识别彩色物体 + 排除机械臂自身；本测试确认它确实可用。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.lab import Laboratory  # noqa: E402


@pytest.fixture(scope="module")
def lab():
    laboratory = Laboratory(scene_name="basic", realtime=False, start_engine=False)
    laboratory.engine.start()
    yield laboratory
    laboratory.engine.stop()


def test_added_gray_cube_is_detected_by_depth(lab):
    spec = lab.get_scene()
    spec["objects"] = [o for o in spec["objects"] if o.get("color") != "gray"]
    lab.set_scene(spec)
    lab.add_object("cube", "gray", 0.54, 0.10, 0.04)
    dets = lab.detect(color="gray", camera="top_cam")
    assert dets, "灰色方块没有被检测到"
    det = dets[0]
    assert det["color"] == "gray"
    assert det["shape"] == "cube"
    pos = np.asarray(det["pos_world"], dtype=float)
    assert abs(pos[0] - 0.54) < 0.03, pos
    assert abs(pos[1] - 0.10) < 0.03, pos
    assert 0.02 < pos[2] < 0.06, pos


def test_no_false_gray_on_colored_scene(lab):
    lab.load_preset("pick_place")
    dets = lab.detect(color="gray", camera="top_cam")
    assert dets == [], f"彩色场景里不应出现灰色误检: {[d['pos_world'] for d in dets]}"


def test_vision_grasp_added_gray_cube(lab):
    spec = lab.get_scene()
    spec["objects"] = [o for o in spec["objects"] if o.get("color") != "gray"]
    lab.set_scene(spec)
    lab.add_object("cube", "gray", 0.54, 0.10, 0.04)
    result = lab.vision_pick(color="gray", shape="cube", camera="top_cam")
    assert result["grasp_check"]["contact"] is True
    assert result["grasp_check"]["lifted"] is True, result["grasp_check"]
    assert result["grasp_check"]["lift_m"] > 0.02
    assert result["object"]["color"] == "gray"
