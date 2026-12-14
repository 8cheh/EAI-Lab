"""RGB-D / 分割 / 点云离屏渲染管线（基于 MuJoCo 4.0.1 Renderer）。

核心改进：
1. 按 ``(width, height)`` 复用 ``mujoco.Renderer`` FBO，同分辨率多相机零上下文重建；
2. 动态遍历 ``range(model.ncam)`` 发现全部相机，兼容任意外部机器人自定义相机；
3. 支持 MuJoCo 4.0.1 原生 ``cam_intrinsic`` / ``cam_sensorsize`` / ``cam_projection`` 内参推导；
4. 支持 RGB、米制深度、实例分割掩膜（geom objid/objtype）与向量化世界系彩色点云生成；
5. 支持 ``update_model()`` 平滑热切换模型，无需销毁重建渲染线程。
"""
from __future__ import annotations

import threading
from typing import Any

import mujoco
import numpy as np


def compute_camera_intrinsics(
    model: mujoco.MjModel,
    cam_id: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    """根据 MuJoCo 4.0.1 相机参数推导像素内参（优先原生 cam_intrinsic/cam_sensorsize，回退 fovy）。"""
    fovy_deg = float(model.cam_fovy[cam_id])
    proj_enum = int(model.cam_projection[cam_id]) if hasattr(model, "cam_projection") else 0
    projection = "orthographic" if proj_enum == int(mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC) else "perspective"

    sensorsize = np.asarray(model.cam_sensorsize[cam_id], dtype=np.float64)
    intrinsic = np.asarray(model.cam_intrinsic[cam_id], dtype=np.float64)

    if sensorsize[0] > 1e-9 and sensorsize[1] > 1e-9 and intrinsic[0] > 1e-9 and intrinsic[1] > 1e-9:
        fx = float(intrinsic[0] / sensorsize[0] * width)
        fy = float(intrinsic[1] / sensorsize[1] * height)
        cx = float(width * 0.5 - (intrinsic[2] / sensorsize[0]) * width)
        cy = float(height * 0.5 + (intrinsic[3] / sensorsize[1]) * height)
        source = "intrinsic"
    else:
        fy = float((height * 0.5) / np.tan(np.deg2rad(fovy_deg) * 0.5))
        fx = fy  # 方形像素
        cx = float(width * 0.5)
        cy = float(height * 0.5)
        source = "fovy"

    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": int(width),
        "height": int(height),
        "fovy_deg": fovy_deg,
        "projection": projection,
        "source": source,
    }


def depth_to_pointcloud(
    depth: np.ndarray,
    rgb: np.ndarray | None,
    intrinsics: dict[str, Any],
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    *,
    stride: int = 2,
    min_depth: float = 0.02,
    max_depth: float = 3.0,
) -> dict[str, Any]:
    """将米制深度图与可选 RGB 向量化反投影为世界系彩色点云。

    相机系严格与 MuJoCo 一致：+x 向右、+y 向上、-z 为光轴方向。
    """
    step = max(1, int(stride))
    d_sub = np.asarray(depth, dtype=np.float32)[::step, ::step]
    h_sub, w_sub = d_sub.shape[:2]

    us = (np.arange(w_sub, dtype=np.float64) * step)[None, :]
    vs = (np.arange(h_sub, dtype=np.float64) * step)[:, None]

    valid = np.isfinite(d_sub) & (d_sub > float(min_depth)) & (d_sub < float(max_depth))
    if not np.any(valid):
        return {
            "points": np.zeros((0, 3), dtype=np.float32),
            "colors": np.zeros((0, 3), dtype=np.uint8),
            "count": 0,
            "stride": step,
        }

    z = d_sub[valid].astype(np.float64)
    u_v = np.broadcast_to(us, d_sub.shape)[valid]
    v_v = np.broadcast_to(vs, d_sub.shape)[valid]

    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])

    x_cam = (u_v - cx) * z / fx
    y_cam = -(v_v - cy) * z / fy
    z_cam = -z
    p_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)  # (N, 3)

    pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    rot = np.asarray(cam_rot, dtype=np.float64).reshape(3, 3)
    p_world = (p_cam @ rot.T) + pos[None, :]

    if rgb is not None:
        rgb_sub = np.asarray(rgb, dtype=np.uint8)[::step, ::step]
        colors = rgb_sub[valid].copy()
    else:
        colors = np.full((p_world.shape[0], 3), 200, dtype=np.uint8)

    return {
        "points": p_world.astype(np.float32, copy=False),
        "colors": colors,
        "count": int(p_world.shape[0]),
        "stride": step,
    }


class RGBDRenderer:
    """包装 mujoco.Renderer，按分辨率复用 FBO，输出 RGB / 深度 / 分割 / 点云。"""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        # 缓存键为 (width, height)：相同分辨率跨相机复用同一 OpenGL FBO
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self.lock = threading.RLock()
        self._camera_ids: dict[str, int] = {}
        self.intrinsics: dict[str, dict[str, float]] = {}
        self._discover_cameras()

    def _discover_cameras(self) -> None:
        self._camera_ids.clear()
        self.intrinsics.clear()
        for cid in range(self.model.ncam):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cid) or f"cam{cid}"
            self._camera_ids[name] = int(cid)
            fovy_deg = float(self.model.cam_fovy[cid])
            sensorsize = self.model.cam_sensorsize[cid]
            self.intrinsics[name] = {
                "fovy_deg": fovy_deg,
                "sensor_width_mm": float(sensorsize[0] * 1000.0) if sensorsize[0] > 0 else 36.0,
                "focal_mm": float(self.model.cam_intrinsic[cid][0] * 1000.0) if sensorsize[0] > 0 else 0.0,
            }

    def update_model(self, model: mujoco.MjModel) -> None:
        """在同一 OpenGL 线程内平滑切换 MjModel，释放旧模型 FBO 并刷新相机列表。"""
        with self.lock:
            self.close()
            self.model = model
            self._discover_cameras()

    def intrinsics_for(self, camera: str, width: int, height: int) -> dict[str, Any]:
        if camera not in self._camera_ids:
            raise KeyError(f"未知相机: {camera}，可用: {list(self._camera_ids)}")
        return compute_camera_intrinsics(self.model, self._camera_ids[camera], width, height)

    def _get_renderer(self, width: int, height: int) -> mujoco.Renderer:
        key = (int(width), int(height))
        r = self._renderers.get(key)
        if r is None:
            r = mujoco.Renderer(self.model, height=key[1], width=key[0])
            self._renderers[key] = r
        return r

    def _ensure_camera(self, camera: str) -> None:
        if camera not in self._camera_ids:
            raise KeyError(f"未知相机: {camera}，可用: {list(self._camera_ids)}")

    def render(
        self,
        data: mujoco.MjData,
        camera: str = "top_cam",
        width: int = 320,
        height: int = 240,
        *,
        with_depth: bool = True,
        scene_option: mujoco.MjvOption | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """返回 (rgb HxWx3 uint8, depth HxW float32 米)。兼容既有签名。"""
        self._ensure_camera(camera)
        with self.lock:
            renderer = self._get_renderer(width, height)
            renderer.update_scene(data, camera=camera, scene_option=scene_option)
            rgb = np.array(renderer.render(), dtype=np.uint8)
            depth = None
            if with_depth:
                renderer.enable_depth_rendering()
                try:
                    depth = np.array(renderer.render(), dtype=np.float32)
                finally:
                    renderer.disable_depth_rendering()
        return rgb, depth

    def render_segmentation(
        self,
        data: mujoco.MjData,
        camera: str = "top_cam",
        width: int = 320,
        height: int = 240,
        *,
        scene_option: mujoco.MjvOption | None = None,
    ) -> np.ndarray:
        """返回实例分割掩膜 ``(H, W, 2) int32``：通道 0 为 objid（geom id），通道 1 为 objtype。"""
        self._ensure_camera(camera)
        with self.lock:
            renderer = self._get_renderer(width, height)
            renderer.update_scene(data, camera=camera, scene_option=scene_option)
            renderer.enable_segmentation_rendering()
            try:
                seg = np.array(renderer.render(), dtype=np.int32)
            finally:
                renderer.disable_segmentation_rendering()
        return seg

    def render_bundle(
        self,
        data: mujoco.MjData,
        camera: str = "top_cam",
        width: int = 320,
        height: int = 240,
        *,
        with_rgb: bool = True,
        with_depth: bool = True,
        with_segmentation: bool = False,
        scene_option: mujoco.MjvOption | None = None,
    ) -> dict[str, Any]:
        """单次 update_scene 渲染所需的通道组合（RGB / Depth / Segmentation）。"""
        self._ensure_camera(camera)
        with self.lock:
            renderer = self._get_renderer(width, height)
            renderer.update_scene(data, camera=camera, scene_option=scene_option)
            rgb = np.array(renderer.render(), dtype=np.uint8) if with_rgb else None
            depth = None
            if with_depth:
                renderer.enable_depth_rendering()
                try:
                    depth = np.array(renderer.render(), dtype=np.float32)
                finally:
                    renderer.disable_depth_rendering()
            seg = None
            if with_segmentation:
                renderer.enable_segmentation_rendering()
                try:
                    seg = np.array(renderer.render(), dtype=np.int32)
                finally:
                    renderer.disable_segmentation_rendering()
            cam_pos, cam_rot = self.camera_pose(data, camera)
            intr = self.intrinsics_for(camera, width, height)
        return {
            "rgb": rgb,
            "depth": depth,
            "segmentation": seg,
            "intrinsics": intr,
            "cam_pos": cam_pos,
            "cam_rot": cam_rot,
            "camera": camera,
            "width": int(width),
            "height": int(height),
        }

    def camera_pose(self, data: mujoco.MjData, camera: str) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_camera(camera)
        cid = self._camera_ids[camera]
        pos = np.array(data.cam_xpos[cid], dtype=np.float64)
        mat = np.array(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
        return pos, mat

    def available_cameras(self) -> list[str]:
        return list(self._camera_ids)

    def close(self) -> None:
        """释放持有的 OpenGL 离屏渲染器上下文。"""
        with self.lock:
            for r in self._renderers.values():
                try:
                    r.close()
                except Exception:
                    pass
            self._renderers.clear()
