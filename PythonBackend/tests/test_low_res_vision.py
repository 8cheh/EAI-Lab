"""真实 RGB-D 低配模式与首次停放的回归测试。"""
import numpy as np
import pytest

from app.lab import Laboratory
from app.tasks import benchmark


@pytest.fixture
def vision_lab():
    lab = Laboratory(scene_name="vision", realtime=True, start_engine=False)
    try:
        yield lab
    finally:
        lab.engine.stop()


def test_low_resolution_detection(vision_lab):
    lab = vision_lab
    sim = lab.engine.sim
    sim.set_paused(True)
    # 固定观察姿态，三种分辨率共享同一物理状态。
    for adr in sim.binding.arm_qpos_adr:
        sim.data.qpos[adr] = 0.0
    lab.engine.start()
    expected = sorted((o.color, o.kind) for o in lab.scene.objects)
    for width in (240, 320, 640):
        frame = lab.capture_rgbd(width=width, height=width * 3 // 4)
        args = [frame[k] for k in ("rgb", "depth", "intrinsics", "cam_pos", "cam_rot")]
        detector = lab._detector()
        detections = detector.detect(*args)
        assert sorted((d.color, d.shape) for d in detections) == expected
        if width == 240:
            assert not detector.detect(*args, min_area_px=80)
            # 俯视相机朝下，桌面 z=0。保留颜色，把所有像素投到桌面。
            assert not detector.detect(args[0], np.full_like(args[1], frame["cam_pos"][2]), *args[2:])


def test_first_park_does_not_displace_objects(vision_lab):
    lab = vision_lab
    sim = lab.engine.sim
    benchmark._settle(lab)
    before = {o["id"]: o["pos"] for o in sim.snapshot()["objects"]}
    lab.engine.start()
    benchmark._park(lab, lift_first=True)
    for obj in sim.snapshot()["objects"]:
        np.testing.assert_allclose(obj["pos"], before[obj["id"]], atol=0.001)
