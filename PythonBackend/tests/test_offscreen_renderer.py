"""Phase 3 单元测试：FBO 复用、锁解耦并发压测、动态相机/原生内参、分割图、点云与流端点。"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.server import create_app  # noqa: E402
from app.data.db import Database  # noqa: E402
from app.lab import Laboratory  # noqa: E402
from app.simulation.engine import SimulationEngine  # noqa: E402
from app.simulation.renderer import (  # noqa: E402
    RGBDRenderer,
    compute_camera_intrinsics,
    depth_to_pointcloud,
)
from app.simulation.scene import build_preset  # noqa: E402
from app.simulation.simulator import Simulator  # noqa: E402
from app.vision.geometry import pixel_depth_to_world  # noqa: E402


# ----------------------------------------------------------- FBO 复用断言
def test_fbo_reused_across_cameras_same_resolution() -> None:
    sim = Simulator(build_preset("basic"), realtime=False)
    renderer = RGBDRenderer(sim.model)
    try:
        cams = renderer.available_cameras()
        assert {"top_cam", "side_cam", "wrist_cam"} <= set(cams)
        for cam in ("top_cam", "side_cam", "wrist_cam"):
            rgb, depth = renderer.render(sim.data, cam, 320, 240)
            assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
            assert depth is not None and depth.shape == (240, 320)
        assert len(renderer._renderers) == 1, f"同分辨率多相机应复用单个 FBO，实际={len(renderer._renderers)}"

        # 不同分辨率再新建第 2 个 FBO
        renderer.render(sim.data, "top_cam", 160, 120, with_depth=False)
        assert len(renderer._renderers) == 2
    finally:
        renderer.close()


# --------------------------------------------- 动态相机发现与原生内参推导
def test_dynamic_camera_discovery_and_native_intrinsics() -> None:
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
    cam = spec.worldbody.add_camera(name="calib_cam", pos=[0.0, 0.0, 1.0])
    cam.sensor_size = [0.006, 0.0045]
    cam.focal_length = [0.004, 0.004]
    cam.principal_length = [0.0003, -0.0002]
    model = spec.compile()

    renderer = RGBDRenderer(model)
    try:
        assert "calib_cam" in renderer.available_cameras()
        intr = renderer.intrinsics_for("calib_cam", 320, 240)
        assert intr["source"] == "intrinsic"
        assert intr["projection"] == "perspective"
        assert intr["fx"] == pytest.approx(0.004 / 0.006 * 320, rel=1e-4)
        assert intr["fy"] == pytest.approx(0.004 / 0.0045 * 240, rel=1e-4)
        assert intr["cx"] == pytest.approx(160.0 - (0.0003 / 0.006) * 320, rel=1e-4)
        assert intr["cy"] == pytest.approx(120.0 + (-0.0002 / 0.0045) * 240, rel=1e-4)

        intr2 = compute_camera_intrinsics(model, 0, 640, 480)
        assert intr2["fx"] == pytest.approx(intr["fx"] * 2.0, rel=1e-4)
    finally:
        renderer.close()


# -------------------------------------------- 锁解耦并发压测 + 平滑重载模型
def test_concurrent_physics_and_render_lock_decoupled() -> None:
    eng = SimulationEngine(build_preset("basic"), realtime=False)
    try:
        # 预热渲染线程与 FBO
        warm = eng.render_rgbd("top_cam", 320, 240)
        assert warm["rgb"].shape == (240, 320, 3)
        render_tid_before = eng._render_thread.ident

        stop = threading.Event()
        rendered = [0]
        cams = ("top_cam", "side_cam", "wrist_cam")

        def worker() -> None:
            idx = 0
            while not stop.is_set() and idx < 18:
                res = eng.render_rgbd(cams[idx % 3], 320, 240)
                assert int(res["rgb"].max()) > 0
                rendered[0] += 1
                idx += 1

        th = threading.Thread(target=worker)
        th.start()
        step_ms: list[float] = []
        for _ in range(120):
            t0 = time.perf_counter()
            eng.sim.step_once()
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.001)
        stop.set()
        th.join(timeout=15.0)

        assert rendered[0] >= 3
        p95 = float(np.percentile(step_ms, 95))
        peak = float(np.max(step_ms))
        # 解耦前峰值高达 ~30 ms；解耦后物理步进不再被 OpenGL 阻塞
        assert p95 < 4.0, f"并发渲染下 p95 物理步耗时异常: {p95:.2f} ms"
        assert peak < 15.0, f"并发渲染下峰值物理步耗时异常: {peak:.2f} ms"

        # 场景重建平滑切换模型，无需杀死渲染线程
        eng.rebuild_scene(build_preset("vision"))
        after = eng.render_rgbd("top_cam", 320, 240)
        assert after["rgb"].shape == (240, 320, 3)
        assert eng._render_thread is not None and eng._render_thread.ident == render_tid_before
    finally:
        eng.stop()


# -------------------------------------------- 分割掩膜与点云坐标一致性
def test_segmentation_and_pointcloud_geometry_consistency() -> None:
    eng = SimulationEngine(build_preset("vision"), realtime=False)
    try:
        seg_res = eng.render_segmentation("top_cam", 160, 120)
        seg = seg_res["segmentation"]
        assert seg.shape == (120, 160, 2)
        assert seg.dtype == np.int32
        assert len(seg_res["labels"]) >= 5
        roles_seen = {v["role"] for v in seg_res["labels"].values()}
        assert "object" in roles_seen and "table" in roles_seen

        frame = eng.render_rgbd("top_cam", 160, 120)
        pc = depth_to_pointcloud(
            frame["depth"],
            frame["rgb"],
            frame["intrinsics"],
            frame["cam_pos"],
            frame["cam_rot"],
            stride=4,
            max_depth=3.0,
        )
        assert pc["count"] > 100
        assert pc["points"].shape == (pc["count"], 3)
        assert pc["colors"].shape == (pc["count"], 3)
        assert np.isfinite(pc["points"]).all()

        # 与 vision.geometry.pixel_depth_to_world 逐点核对中心像素
        u, v = 80, 60  # stride=4 的整除点
        d_val = float(frame["depth"][v, u])
        if 0.02 < d_val < 3.0:
            expected_w = pixel_depth_to_world(
                float(u), float(v), d_val,
                frame["intrinsics"], frame["cam_pos"], frame["cam_rot"],
            )
            dists = np.linalg.norm(pc["points"] - expected_w[None, :], axis=1)
            assert float(np.min(dists)) < 1e-4, f"点云反投影与 pixel_depth_to_world 不一致: {np.min(dists)}"
    finally:
        eng.stop()


# ------------------------------------------------ REST 端点（stream/seg/pc）
def test_vision_stream_segmentation_pointcloud_endpoints(tmp_path: Path) -> None:
    db = Database(tmp_path / "p3.sqlite3")
    lab = Laboratory(scene_name="basic", realtime=False, start_engine=False, db=db)
    app = create_app(lab)
    with TestClient(app) as client:
        # 1. JPEG 单帧低延迟流
        r_jpg = client.get("/api/vision/stream?camera=wrist_cam&width=160&height=120")
        assert r_jpg.status_code == 200
        assert r_jpg.headers["content-type"].startswith("image/jpeg")
        assert r_jpg.content[:2] == b"\xff\xd8" and len(r_jpg.content) > 500

        # 深度伪彩色 JPEG 模式
        r_dep = client.get("/api/vision/stream?camera=top_cam&width=160&height=120&channel=depth")
        assert r_dep.status_code == 200
        assert r_dep.content[:2] == b"\xff\xd8"

        # 2. 分割接口
        r_seg = client.get("/api/vision/segmentation?camera=top_cam&width=160&height=120")
        assert r_seg.status_code == 200, r_seg.text
        seg_body = r_seg.json()["result"]
        assert seg_body["width"] == 160 and seg_body["height"] == 120
        assert len(seg_body["labels"]) >= 4
        assert "seg_png_b64" in seg_body and len(seg_body["seg_png_b64"]) > 100

        # 3. 点云接口
        r_pc = client.get("/api/vision/pointcloud?camera=top_cam&width=160&height=120&stride=8")
        assert r_pc.status_code == 200, r_pc.text
        pc_body = r_pc.json()["result"]
        assert pc_body["count"] > 50
        assert len(pc_body["points"]) == pc_body["count"]
        assert len(pc_body["colors"]) == pc_body["count"]
    db.close()
