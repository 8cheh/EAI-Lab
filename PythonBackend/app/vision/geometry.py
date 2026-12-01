"""相机几何工具：像素 + 深度 -> 相机系 -> 世界系（= 机器人基座系）。

坐标约定（与 MuJoCo 一致，实现时务必遵守，否则 x/y 会翻转）：
- 相机系：原点在相机光心，+x 向右，+y 向上，-z 为视线方向（相机朝自身 -z 看）。
- 像素系：u 向右增长、v 向下增长；因此 v 方向相对相机 y 轴要取负号。
- 深度：沿光轴（相机 -z）的垂直距离，单位米。MuJoCo 的深度渲染输出就是这个值
  （实测远平面 z=1.79 m，恰好等于相机到地面的 1.05+0.74 m，而不是斜距），
  所以不能把深度当作欧氏距离使用。
- 世界系：本项目的世界坐标系与机器人基座坐标系重合（原点在基座中心、z 轴向上），
  因此 world_to_base / base_to_world 目前是恒等变换。保留这两个接口是为了
  以后基座被装配到别处时，只改 BASE_FRAME_* 常量即可，上层代码不用动。

所有函数只做纯几何运算，不依赖 MuJoCo、不读取任何物体真值。
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

# 基座系相对世界系的变换：p_world = BASE_FRAME_ROT @ p_base + BASE_FRAME_OFFSET_M。
# 本项目中二者重合，故为单位变换；改动这两个常量即可支持基座偏置安装。
BASE_FRAME_ROT: np.ndarray = np.eye(3, dtype=np.float64)
BASE_FRAME_OFFSET_M: np.ndarray = np.zeros(3, dtype=np.float64)


def pixel_to_camera(
    u: float,
    v: float,
    depth: float,
    intrinsics: Mapping[str, float],
) -> np.ndarray:
    """像素坐标 + 光轴深度 -> 相机系三维点（单位米）。

    MuJoCo 相机朝自身 -z 看，像素 v 向下增长，故：
        p_cam = [(u-cx)*z/fx, -(v-cy)*z/fy, -z]，其中 z = depth（正数）。
    """
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    z = float(depth)
    if not np.isfinite(z) or z <= 0.0:
        raise ValueError(f"深度必须是有限正数，收到 {depth!r}")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"内参 fx/fy 必须为正数，收到 fx={fx}, fy={fy}")
    return np.array(
        [(float(u) - cx) * z / fx, -(float(v) - cy) * z / fy, -z],
        dtype=np.float64,
    )


def camera_to_world(p_cam, cam_pos, cam_rot) -> np.ndarray:
    """相机系三维点 -> 世界系：p_world = cam_pos + R_cam @ p_cam。"""
    p = np.asarray(p_cam, dtype=np.float64).reshape(3)
    pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    rot = np.asarray(cam_rot, dtype=np.float64).reshape(3, 3)
    return pos + rot @ p


def world_to_camera(p_world, cam_pos, cam_rot) -> np.ndarray:
    """世界系三维点 -> 相机系：p_cam = R_cam^T @ (p_world - cam_pos)。"""
    p = np.asarray(p_world, dtype=np.float64).reshape(3)
    pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    rot = np.asarray(cam_rot, dtype=np.float64).reshape(3, 3)
    return rot.T @ (p - pos)


def pixel_depth_to_world(
    u: float,
    v: float,
    depth: float,
    intrinsics: Mapping[str, float],
    cam_pos,
    cam_rot,
) -> np.ndarray:
    """像素 + 深度 -> 世界系三维点（= pixel_to_camera 再 camera_to_world）。"""
    p_cam = pixel_to_camera(u, v, depth, intrinsics)
    return camera_to_world(p_cam, cam_pos, cam_rot)


def world_to_pixel(p_world, intrinsics: Mapping[str, float], cam_pos, cam_rot) -> tuple[float, float, float]:
    """世界系三维点 -> (u, v, depth) 投影，用于可视化与自检（与 pixel_to_camera 互逆）。"""
    p_cam = world_to_camera(p_world, cam_pos, cam_rot)
    depth = float(-p_cam[2])
    if depth <= 1e-9:
        raise ValueError(f"点位于相机后方（depth={depth:.6f} m），无法投影")
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    u = cx + p_cam[0] * fx / depth
    v = cy - p_cam[1] * fy / depth
    return float(u), float(v), depth


def world_to_base(p_world) -> np.ndarray:
    """世界系 -> 机器人基座系。

    本项目世界系 = 基座系（见模块说明），因此当前为恒等变换；
    以后若基座被偏移安装，只需修改 BASE_FRAME_ROT / BASE_FRAME_OFFSET_M。
    """
    p = np.asarray(p_world, dtype=np.float64).reshape(3)
    return BASE_FRAME_ROT.T @ (p - BASE_FRAME_OFFSET_M)


def base_to_world(p_base) -> np.ndarray:
    """机器人基座系 -> 世界系（world_to_base 的逆变换）。"""
    p = np.asarray(p_base, dtype=np.float64).reshape(3)
    return BASE_FRAME_ROT @ p + BASE_FRAME_OFFSET_M


def world_to_base_pose(pos, rot=None) -> tuple[np.ndarray, np.ndarray | None]:
    """把世界系的位姿（位置 + 可选旋转矩阵）整体转到基座系，方便做抓取规划。"""
    pos_b = world_to_base(pos)
    if rot is None:
        return pos_b, None
    rot_b = BASE_FRAME_ROT.T @ np.asarray(rot, dtype=np.float64).reshape(3, 3)
    return pos_b, rot_b


def probe_point(base_point, intrinsics: Mapping[str, float], cam_pos, cam_rot) -> np.ndarray:
    """基座系点 -> 世界系（恒等）-> 像素 (u, v, depth)，抓取前用来核对目标点在图像中的位置。"""
    return world_to_pixel(base_to_world(base_point), intrinsics, cam_pos, cam_rot)
