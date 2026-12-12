"""RGB-D 渲染：用 MuJoCo 自身的离屏渲染器产生彩色图与深度图。

图像与物理状态严格来自同一 MjData，因此图像中的物体位置和仿真真值一致。
Unity/Godot 前端只负责显示，不参与这里的成像。
"""
from __future__ import annotations

import threading
from typing import Any

import mujoco
import numpy as np


class RGBDRenderer:
    """包装 mujoco.Renderer，支持指定相机与分辨率，输出 RGB + 深度（米）。"""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._renderers: dict[tuple[str, int, int], mujoco.Renderer] = {}
        self.lock = threading.RLock()
        self._camera_ids: dict[str, int] = {}
        for name in ("wrist_cam", "top_cam", "side_cam"):
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid >= 0:
                self._camera_ids[name] = int(cid)
        # 相机内参：(fx, fy, cx, cy)，由 fovy 与宽高比推广
        self.intrinsics: dict[str, dict[str, float]] = {}
        for name, cid in self._camera_ids.items():
            self.intrinsics[name] = self._compute_intrinsics(cid)

    def _compute_intrinsics(self, cam_id: int) -> dict[str, float]:
        # MuJoCo 无显式内参概念，按 fovy（垂直视场角）与图像宽高推导
        fovy_deg = float(self.model.cam_fovy[cam_id])
        return {"fovy_deg": fovy_deg, "sensor_width_mm": 36.0, "focal_mm": 0.0}

    def intrinsics_for(self, camera: str, width: int, height: int) -> dict[str, float]:
        fovy_deg = float(self.model.cam_fovy[self._camera_ids[camera]])
        fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
        fx = fy  # 方形像素
        return {"fx": float(fx), "fy": float(fy), "cx": width / 2.0, "cy": height / 2.0,
                "width": width, "height": height, "fovy_deg": fovy_deg}

    def _get_renderer(self, camera: str, width: int, height: int) -> mujoco.Renderer:
        key = (camera, width, height)
        r = self._renderers.get(key)
        if r is None:
            r = mujoco.Renderer(self.model, height=height, width=width)
            self._renderers[key] = r
        return r

    def render(self, data: mujoco.MjData, camera: str = "top_cam", width: int = 320,
               height: int = 240, *, with_depth: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """返回 (rgb HxWx3 uint8, depth HxW float32 米)。camera 不存在则抛错。"""
        if camera not in self._camera_ids:
            raise KeyError(f"未知相机: {camera}，可用: {list(self._camera_ids)}")
        with self.lock:
            renderer = self._get_renderer(camera, width, height)
            renderer.update_scene(data, camera=camera)
            rgb = np.array(renderer.render(), dtype=np.uint8)
            depth = None
            if with_depth:
                renderer.enable_depth_rendering()
                try:
                    depth = np.array(renderer.render(), dtype=np.float32)
                finally:
                    renderer.disable_depth_rendering()
        return rgb, depth

    def camera_pose(self, data: mujoco.MjData, camera: str) -> tuple[np.ndarray, np.ndarray]:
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
