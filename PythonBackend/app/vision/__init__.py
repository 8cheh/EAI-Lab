"""视觉模块：由真实 RGB-D 图计算物体的颜色、形状与三维位置。

对外主要接口：
- VisionDetector.detect(rgb, depth, intrinsics, cam_pos, cam_rot) -> list[Detection]
- Detection：颜色 / 形状 / 包围盒 / 像素质心 / 深度 / 相机系与世界系位置 / 置信度
- app.vision.geometry：像素+深度 -> 相机系 -> 世界系（= 机器人基座系）的几何工具
"""
from __future__ import annotations

from .detector import (
    Detection,
    VisionDetector,
    build_color_profiles,
    estimate_object_pose,
)
from .geometry import (
    BASE_FRAME_OFFSET_M,
    BASE_FRAME_ROT,
    base_to_world,
    camera_to_world,
    pixel_depth_to_world,
    pixel_to_camera,
    world_to_base,
    world_to_camera,
    world_to_pixel,
)

__all__ = [
    "Detection",
    "VisionDetector",
    "build_color_profiles",
    "estimate_object_pose",
    "BASE_FRAME_OFFSET_M",
    "BASE_FRAME_ROT",
    "base_to_world",
    "camera_to_world",
    "pixel_depth_to_world",
    "pixel_to_camera",
    "world_to_base",
    "world_to_camera",
    "world_to_pixel",
]
