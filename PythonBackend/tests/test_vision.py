"""视觉模块测试：真实 MuJoCo RGB-D 渲染 -> 检测 -> 精度评估。

约束说明：
- 检测函数只接收 RGB 图、深度图、相机内参与相机位姿，**不接收任何物体真值**；
  仿真真值只在"评估"环节用来算误差（test_detection_does_not_read_ground_truth
  会篡改真值并证明检测结果完全不变）。
- 相机使用 top_cam 320x240；机械臂摆到"停放位姿"（全部关节回零），
  否则默认 HOME 位姿下小臂正好挡在 top_cam 与黄色球之间，球体被完全遮挡。
- 实测数据（本机 HONOR FMI-XX / Ryzen 7 8845HS + Radeon 780M）：
  4 cm 物体在 320x240 的 top_cam 里只有约 11 像素，形状判定依赖矩形度
  + 深度穹顶起伏，详见 app/vision/detector.py 的说明。
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
import pytest

# 没有 opencv 时整个模块跳过（本机依赖已安装，正常不会触发）
pytest.importorskip("cv2", reason="视觉检测依赖 opencv-python（cv2）")

from app.simulation.model_builder import JOINT_NAMES
from app.simulation.renderer import RGBDRenderer
from app.simulation.scene import build_preset
from app.simulation.simulator import Simulator
from app.vision import Detection, VisionDetector, estimate_object_pose
from app.vision.geometry import (
    base_to_world,
    camera_to_world,
    pixel_depth_to_world,
    pixel_to_camera,
    world_to_base,
    world_to_pixel,
)

# 机械臂停放位姿：六个关节回零 -> 手臂竖直抬起，位于 top_cam 视野的左上角外，
# 实验台上的物体全部可见（默认 HOME_QPOS 会遮挡黄色球）。
PARK_QPOS = np.zeros(6, dtype=np.float64)
# 腕部观察位姿：由运动学 IK 解得（TCP 位于 (0.40, -0.02, 0.30)，工具轴竖直朝下），
# 此时 wrist_cam 在桌面上方约 0.33 m 俯视，能看到 5 个物体。
WRIST_QPOS = np.array([-0.051, 0.36, 1.847, 0.001, 0.934, 3.09], dtype=np.float64)

TOP_WIDTH = 320
TOP_HEIGHT = 240

# 实测指标（供 test_summary_report 打印，便于把真实数值记录到交付报告里）
METRICS: dict[str, Any] = {}


@dataclass
class View:
    """一帧已渲染的视图 + 检测结果。"""

    sim: Simulator
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: dict[str, float]
    cam_pos: np.ndarray
    cam_rot: np.ndarray
    camera: str
    truth: list[dict[str, Any]]                    # 物体真值（仅评估使用）
    detector: VisionDetector
    detections: list[Detection] = field(default_factory=list)


def _set_arm_qpos(sim: Simulator, q: np.ndarray) -> None:
    """直接设置机械臂六个关节角并 mj_forward（只用于把相机摆到观察位姿）。"""
    for i, name in enumerate(JOINT_NAMES):
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        sim.data.qpos[int(sim.model.jnt_qposadr[jid])] = float(q[i])
    mujoco.mj_forward(sim.model, sim.data)


def _render_view(camera: str, qpos: np.ndarray, width: int = TOP_WIDTH,
                 height: int = TOP_HEIGHT) -> View:
    """构建场景 -> 摆位姿 -> 渲染 RGB-D -> 检测。渲染失败时 pytest.skip。"""
    sim = Simulator(build_preset("vision"), realtime=False)
    _set_arm_qpos(sim, qpos)
    renderer = RGBDRenderer(sim.model)
    try:
        rgb, depth = renderer.render(sim.data, camera, width, height)
    except Exception as exc:  # 离屏渲染依赖 OpenGL
        pytest.skip(f"MuJoCo 离屏渲染失败（OpenGL 不可用），跳过视觉测试：{type(exc).__name__}: {exc}")
    if depth is None:
        pytest.skip("渲染器没有返回深度图，跳过视觉测试")
    intrinsics = renderer.intrinsics_for(camera, width, height)
    cam_pos, cam_rot = renderer.camera_pose(sim.data, camera)
    truth = sim.snapshot()["objects"]
    detector = VisionDetector()
    view = View(
        sim=sim, rgb=rgb, depth=depth, intrinsics=intrinsics,
        cam_pos=cam_pos, cam_rot=cam_rot, camera=camera, truth=truth, detector=detector,
    )
    view.detections = detector.detect(rgb, depth, intrinsics, cam_pos, cam_rot)
    return view


@pytest.fixture(scope="module")
def top_view() -> View:
    """top_cam 320x240：停放位姿，六个物体全部可见。"""
    return _render_view("top_cam", PARK_QPOS)


@pytest.fixture(scope="module")
def wrist_view() -> View:
    """wrist_cam 320x240：腕部观察位姿。"""
    return _render_view("wrist_cam", WRIST_QPOS)


def _nearest_detection(detections: list[Detection], truth_pos) -> Detection | None:
    """按三维距离找离真值最近的检测（只用于评估）。"""
    if not detections:
        return None
    target = np.asarray(truth_pos, dtype=np.float64).reshape(3)
    dists = [float(np.linalg.norm(np.asarray(d.pos_world, dtype=np.float64) - target)) for d in detections]
    return detections[int(np.argmin(dists))]


def _xy_errors_mm(view: View, objects: list[dict[str, Any]] | None = None) -> list[float]:
    """每个物体：最近检测与其真值的水平（x, y）误差，单位毫米。"""
    errs: list[float] = []
    for obj in (objects if objects is not None else view.truth):
        det = _nearest_detection(view.detections, obj["pos"])
        if det is None:
            continue
        dx = float(det.pos_world[0]) - float(obj["pos"][0])
        dy = float(det.pos_world[1]) - float(obj["pos"][1])
        errs.append(float(np.hypot(dx, dy)) * 1000.0)
    return errs


def _visible_truth(view: View, depth_tol_m: float = 0.05) -> list[dict[str, Any]]:
    """只保留真正出现在该视图里的物体（投影落在画面内且未被遮挡），仅用于评估。

    depth_tol_m 用来容忍"物体中心"与"物体可见表面"之间的深度差（约 2 cm）。
    """
    height, width = view.depth.shape[:2]
    visible: list[dict[str, Any]] = []
    for obj in view.truth:
        try:
            u, v, depth_center = world_to_pixel(obj["pos"], view.intrinsics, view.cam_pos, view.cam_rot)
        except ValueError:
            continue
        if not (0.0 <= u < width and 0.0 <= v < height):
            continue
        measured = float(view.depth[int(round(v)), int(round(u))])
        if not np.isfinite(measured) or measured <= 0.0:
            continue
        if abs(measured - depth_center) > depth_tol_m:
            continue  # 该像素上看到的是别的东西（被机械臂遮挡）
        visible.append(obj)
    return visible


def _object_qpos_adr(sim: Simulator, object_id: str) -> int:
    """物体自由关节在 qpos 中的起始下标（通过 MuJoCo 公开接口查询）。"""
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{object_id}")
    assert jid >= 0, f"模型里没有物体自由关节 free_{object_id}"
    return int(sim.model.jnt_qposadr[jid])


def sim_vision_detect(view: View) -> list[Detection]:
    """在同一帧图像上重新跑一次检测（不传任何真值）。"""
    return view.detector.detect(
        view.rgb, view.depth, view.intrinsics, view.cam_pos, view.cam_rot
    )


# ============================================================================= 基本检测
def test_detection_count(top_view: View) -> None:
    """检测数量 >= 4（场景里共 6 个物体）。"""
    assert len(top_view.detections) >= 4, (
        f"只检测到 {len(top_view.detections)} 个物体（场景 6 个）："
        f"{[(d.color, d.shape, d.area_px) for d in top_view.detections]}"
    )
    METRICS["top_detection_count"] = len(top_view.detections)


def test_every_present_color_detected(top_view: View) -> None:
    """场景中出现的每种颜色都能被检测到。"""
    present = {obj["color"] for obj in top_view.truth}
    found = {d.color for d in top_view.detections}
    missing = present - found
    assert not missing, f"这些颜色没有检测到：{sorted(missing)}（已检测到 {sorted(found)}）"
    METRICS["top_colors_found"] = sorted(found)


def test_shape_classification_accuracy(top_view: View) -> None:
    """逐物体取最近检测，形状正确率 >= 80%。"""
    correct = 0
    detail: list[str] = []
    for obj in top_view.truth:
        det = _nearest_detection(top_view.detections, obj["pos"])
        ok = det is not None and det.shape == obj["kind"]
        correct += int(ok)
        detail.append(f"{obj['name']}:{obj['kind']}->{det.shape if det else 'None'}({'OK' if ok else 'NG'})")
    accuracy = correct / len(top_view.truth)
    METRICS["top_shape_accuracy"] = accuracy
    METRICS["top_shape_detail"] = detail
    assert accuracy >= 0.80, f"形状正确率 {accuracy:.1%} < 80%：{detail}"


def test_localization_accuracy_mm(top_view: View) -> None:
    """三维定位精度：水平（x, y）误差中位数 < 15 mm。

    实测（top_cam 320x240，6 个物体）：中位 4.47 mm、最大 5.17 mm，逐个
    [4.79, 4.15, 3.31, 2.56, 5.13, 5.17] mm。误差主要来自 11 像素级质心量化
    （0.5 像素 ≈ 1.7 mm）与"可见顶面深度 vs 物体中心深度"的角度差。
    """
    errs = _xy_errors_mm(top_view)
    assert len(errs) == len(top_view.truth), f"有物体没匹配到检测：{len(errs)}/{len(top_view.truth)}"
    median = float(np.median(errs))
    maximum = float(np.max(errs))
    METRICS["top_xy_error_median_mm"] = median
    METRICS["top_xy_error_max_mm"] = maximum
    METRICS["top_xy_error_all_mm"] = [round(e, 2) for e in errs]
    assert median < 15.0, f"定位中位误差 {median:.2f} mm 超过 15 mm（各物体：{[round(e, 2) for e in errs]}）"


def test_estimate_object_pose_by_shape(top_view: View) -> None:
    """按形状聚合检测得到的三维位姿，应与同形状物体的真值中位位置一致。"""
    for shape in ("cube", "sphere", "cylinder"):
        est = estimate_object_pose(top_view.detections, shape)
        assert est is not None and est["count"] >= 1, f"没有 {shape} 的检测"
        truth = np.array([obj["pos"] for obj in top_view.truth if obj["kind"] == shape], dtype=np.float64)
        assert truth.size > 0
        err_mm = float(np.linalg.norm(np.asarray(est["pos_world"])[:2] - np.median(truth, axis=0)[:2])) * 1000.0
        assert err_mm < 40.0, f"{shape} 聚合位姿误差 {err_mm:.1f} mm"


def test_detection_fields_are_consistent(top_view: View) -> None:
    """检测结果字段自洽：包围盒、质心、反投影、置信度。"""
    height, width = top_view.rgb.shape[:2]
    for det in top_view.detections:
        x, y, w, h = det.bbox
        assert w > 0 and h > 0 and x >= 0 and y >= 0 and x + w <= width and y + h <= height, det.bbox
        assert det.pixel[0] >= x - 1 and det.pixel[0] <= x + w + 1, det.pixel
        assert det.pixel[1] >= y - 1 and det.pixel[1] <= y + h + 1, det.pixel
        assert det.depth_m > 0.0
        assert det.area_px >= 80
        assert 0.0 <= det.confidence <= 1.0
        assert det.shape in ("cube", "sphere", "cylinder")
        # pos_world 必须与"像素质心 + 深度"反投影结果一致（同一套几何）
        expect = pixel_depth_to_world(
            det.pixel[0], det.pixel[1], det.depth_m,
            top_view.intrinsics, top_view.cam_pos, top_view.cam_rot,
        )
        assert np.allclose(np.asarray(det.pos_world), expect, atol=1e-6)
        assert np.asarray(det.pos_cam).shape == (3,)
        assert det.to_dict()["color"] == det.color


def test_position_is_on_the_visible_surface(top_view: View) -> None:
    """反投影点应落在物体所在区域上方（深度与相机几何一致）。"""
    for det in top_view.detections:
        # 相机到该点的距离应约等于深度（斜距略大于沿光轴深度）
        dist = float(np.linalg.norm(np.asarray(det.pos_world, dtype=np.float64) - top_view.cam_pos))
        assert dist >= det.depth_m - 1e-9
        assert dist <= det.depth_m * 1.35 + 0.01


# ============================================================================= 不读真值
def test_detection_does_not_read_ground_truth(top_view: View) -> None:
    """篡改物体真值不影响检测结果，证明检测只依赖图像与深度。"""
    before = [det.to_dict() for det in top_view.detections]
    sim = top_view.sim
    truth_positions = np.array([obj["pos"] for obj in top_view.truth], dtype=np.float64)

    # 1) 篡改场景描述里的物体位姿
    for obj in sim.scene.objects:
        obj.pos = (9.0, 9.0, 9.0)
    # 2) 篡改仿真状态里的物体自由关节位置（不重新渲染，图像保持原样）
    far = np.array([5.0, 5.0, 0.5])
    try:
        for obj in sim.scene.objects:
            adr = _object_qpos_adr(sim, obj.object_id)
            sim.data.qpos[adr:adr + 3] = far
        mujoco.mj_forward(sim.model, sim.data)
        after = [det.to_dict() for det in sim_vision_detect(top_view)]
        # 篡改后的真值确实变了（否则本测试没有意义）
        tampered = np.array(sim.snapshot()["objects"][0]["pos"], dtype=np.float64)
        assert np.linalg.norm(tampered - truth_positions[0]) > 1.0
    finally:
        for obj, pos in zip(sim.scene.objects, truth_positions):
            obj.pos = tuple(float(v) for v in pos)
        for obj, pos in zip(sim.scene.objects, truth_positions):
            adr = _object_qpos_adr(sim, obj.object_id)
            sim.data.qpos[adr:adr + 3] = pos
        mujoco.mj_forward(sim.model, sim.data)

    assert after == before, "篡改真值后检测结果发生变化，说明检测结果依赖了真值"
    # 检测结果应该与"篡改后的坐标"相距很远，而与图像中的真实物体一致
    for det in after:
        assert np.linalg.norm(np.asarray(det["pos_world"]) - far) > 1.0
    errs = _xy_errors_mm(top_view)
    assert float(np.median(errs)) < 15.0


def test_detect_signature_has_no_ground_truth() -> None:
    """detect() 的签名里不存在任何真值类参数。"""
    params = set(inspect.signature(VisionDetector.detect).parameters)
    forbidden = {"objects", "truth", "ground_truth", "scene", "sim", "simulator", "targets", "gt"}
    assert not (params & forbidden), f"detect() 出现了真值类参数：{sorted(params & forbidden)}"
    assert {"rgb", "depth", "intrinsics", "cam_pos", "cam_rot"} <= params


# ============================================================================= 腕部相机
def test_detects_in_wrist_cam(wrist_view: View) -> None:
    """wrist_cam 下同样能工作（同一检测器、同一套几何）。"""
    assert len(wrist_view.detections) >= 2, (
        f"wrist_cam 只检测到 {len(wrist_view.detections)} 个物体："
        f"{[(d.color, d.shape, d.area_px) for d in wrist_view.detections]}"
    )
    visible = _visible_truth(wrist_view)
    present = {obj["color"] for obj in wrist_view.truth}
    found = {d.color for d in wrist_view.detections}
    assert found <= present, f"腕部相机检测到场景中不存在的颜色：{sorted(found - present)}"
    # 视野内的物体应该都能被颜色识别到
    visible_colors = {obj["color"] for obj in visible}
    assert visible_colors <= found, f"腕部相机漏检颜色：{sorted(visible_colors - found)}"
    errs = _xy_errors_mm(wrist_view, visible)
    METRICS["wrist_detection_count"] = len(wrist_view.detections)
    METRICS["wrist_visible_objects"] = len(visible)
    METRICS["wrist_xy_error_median_mm"] = float(np.median(errs)) if errs else None
    assert errs, "wrist_cam 没有任何检测能匹配到物体"
    # 腕部相机距离更近（约 0.33 m）、物体约 32 像素，定位精度应优于 top_cam 的 15 mm 门槛
    assert float(np.median(errs)) < 15.0, f"腕部相机定位中位误差 {np.median(errs):.2f} mm 超标"


# ============================================================================= 几何工具
def test_pixel_to_camera_convention() -> None:
    """像素 -> 相机系：相机朝自身 -z 看，x 向右、y 向上，深度为沿光轴的正数。"""
    k = {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 40.0, "width": 100, "height": 80}
    center = pixel_to_camera(50.0, 40.0, 2.0, k)
    assert np.allclose(center, [0.0, 0.0, -2.0])
    right = pixel_to_camera(60.0, 40.0, 2.0, k)
    assert np.allclose(right, [0.2, 0.0, -2.0])
    up = pixel_to_camera(50.0, 30.0, 2.0, k)
    assert np.allclose(up, [0.0, 0.2, -2.0])
    with pytest.raises(ValueError):
        pixel_to_camera(50.0, 40.0, 0.0, k)


def test_projection_roundtrip() -> None:
    """像素+深度 -> 世界 -> 像素 应闭合（任意旋转的相机）。"""
    angle = np.deg2rad(35.0)
    yaw = np.deg2rad(-20.0)
    tilt = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)],
                     [0, np.sin(angle), np.cos(angle)]])
    spin = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    cam_rot = tilt @ spin
    cam_pos = np.array([0.4, -0.1, 0.9])
    k = {"fx": 289.7, "fy": 289.7, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240}
    for u, v, d in ((10.0, 20.0, 0.5), (160.0, 120.0, 1.2), (300.0, 230.0, 2.0)):
        p_world = pixel_depth_to_world(u, v, d, k, cam_pos, cam_rot)
        assert np.allclose(p_world, camera_to_world(pixel_to_camera(u, v, d, k), cam_pos, cam_rot))
        u2, v2, d2 = world_to_pixel(p_world, k, cam_pos, cam_rot)
        assert u2 == pytest.approx(u, abs=1e-9)
        assert v2 == pytest.approx(v, abs=1e-9)
        assert d2 == pytest.approx(d, abs=1e-12)


def test_world_base_frame_is_identity() -> None:
    """本项目世界系 = 机器人基座系：两个方向的转换互为逆且保持距离。"""
    p = np.array([0.31, -0.22, 0.045])
    assert np.allclose(world_to_base(p), p)
    assert np.allclose(base_to_world(world_to_base(p)), p)
    q = np.array([-0.5, 0.9, 0.2])
    assert np.allclose(world_to_base(p) - world_to_base(q), p - q)


def test_blank_image_returns_no_detection(top_view: View) -> None:
    """纯白图像（无彩色物体）不应产生检测。"""
    blank = np.full_like(top_view.rgb, 255)
    depth = np.full_like(top_view.depth, 1.0)
    dets = top_view.detector.detect(blank, depth, top_view.intrinsics, top_view.cam_pos, top_view.cam_rot)
    assert dets == []


# ============================================================================= 指标打印
def test_summary_report(top_view: View, wrist_view: View) -> None:
    """只打印实测指标（配合 pytest -s 查看），可单独运行，用于记录真实数据。"""
    correct = 0
    for obj in top_view.truth:
        det = _nearest_detection(top_view.detections, obj["pos"])
        correct += int(det is not None and det.shape == obj["kind"])
    accuracy = correct / len(top_view.truth)
    errs = _xy_errors_mm(top_view)
    visible_wrist = _visible_truth(wrist_view)
    wrist_errs = _xy_errors_mm(wrist_view, visible_wrist)
    METRICS.update(
        top_detection_count=len(top_view.detections),
        top_shape_accuracy=accuracy,
        top_xy_error_median_mm=float(np.median(errs)),
        top_xy_error_max_mm=float(np.max(errs)),
        wrist_detection_count=len(wrist_view.detections),
        wrist_xy_error_median_mm=float(np.median(wrist_errs)) if wrist_errs else None,
    )
    print("\n================ 视觉实测摘要 ================")
    print(f"top_cam 320x240 检测数: {len(top_view.detections)}"
          f"（颜色: {sorted({d.color for d in top_view.detections})}）")
    print(f"定位误差(水平): 中位 {np.median(errs):.2f} mm，最大 {np.max(errs):.2f} mm"
          f"，逐个 {[round(e, 2) for e in errs]}")
    print(f"形状正确率: {accuracy:.0%}（{correct}/{len(top_view.truth)}）")
    print("检测明细:")
    for det in top_view.detections:
        print(f"  {det.color:6s} {det.shape:8s} bbox={det.bbox} px=({det.pixel[0]:.1f},{det.pixel[1]:.1f}) "
              f"depth={det.depth_m:.4f}m pos={np.round(det.pos_world, 4)} area={det.area_px} conf={det.confidence:.2f}")
    print(f"wrist_cam 检测数: {len(wrist_view.detections)}（视野内真值物体 {len(visible_wrist)} 个），"
          f"定位中位 {np.median(wrist_errs):.2f} mm" if wrist_errs else "wrist_cam 无匹配")
    print("=============================================")
    assert len(top_view.detections) >= 4
