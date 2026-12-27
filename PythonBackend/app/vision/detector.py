"""视觉检测：真实 RGB-D 图 -> 颜色 / 形状 / 三维位置。

设计要点
--------
1. 只使用 RGB 图、深度图、相机内参与相机位姿，函数签名里没有任何真值参数，
   因此检测结果不可能来自仿真真值（tests/test_vision.py 有专门测试证明这一点）。
2. 颜色阈值不是硬编码的死区间：由 scene.COLOR_RGB 的标称颜色在 HSV 空间生成。
   生成方式是"标称颜色 × 一组亮度增益(截断到 255)"当作光照变体，再统计这些变体的
   色相中心 / 色相跨度 / 饱和度、亮度范围。这样能覆盖实验室顶光 + 相机头灯造成的
   高光（实测顶面亮度约为标称值的 1.7~2.0 倍，且亮通道会饱和，导致橙色、紫色的
   色相分别偏移 +19°、+14°）。纯白/灰背景（桌面、机械臂、地面）饱和度接近 0，
   被饱和度下限与亮度下限直接排除；COLOR_RGB 里的 gray 与桌面/机械臂同色，
   也作为背景色排除（见 EXCLUDED_COLORS）。
3. 像素颜色归属：先按各颜色"光照变体原型集"的最近距离打标签，再叠加该颜色的
   HSV 阈值掩膜。最近原型的做法能正确区分橙色与黄色——它们的色相区间在 HSV 里
   本来就重叠（标称只差 17.8°），单靠色相阈值无法分开。
4. 形状判定：320x240 下 4 cm 物体只有约 11 像素，圆度受离散化影响很钝，
   球体与圆柱的俯视轮廓都是圆盘。因此以"矩形度 / 凸包顶点数"判立方体，
   用"深度在掩膜内是否呈穹顶（深度四分位距）"区分球体与平顶的圆柱，
   圆度只作为辅助权重。三者都来自真实图像的测量，不读真值。
   注意：普通开运算会把 12x12 的立方体顶面咬掉约 17% 的面积（矩形度从 0.99 掉到 0.83），
   也会让 90 像素左右的球体掉到 min_area 以下，所以去噪用"开运算 + 形态学重建"：
   开运算只用来找噪点种子，重建时保留整块原始掩膜，边界不被腐蚀。
5. 平台标记（目标区域圆盘）颜色是半透明绿色、与桌面齐平，可能落进绿色阈值里，
   因此增加"凸出于局部表面"校验：物体顶面深度必须比周围背景浅 MIN_PROTRUSION_M。
6. 所有阈值集中在模块顶部常量，便于调参。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from ..simulation.scene import COLOR_RGB
from .geometry import world_to_base, camera_to_world, pixel_to_camera

# --------------------------------------------------------------------------- 颜色阈值
# 光照变体的亮度增益：覆盖阴影(0.45)到强高光(2.2)
PROTOTYPE_GAINS: tuple[float, ...] = (0.45, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2)
HUE_MARGIN_DEG: float = 10.0     # 色相中心两侧的额外余量（度）
SAT_MARGIN: float = 0.25         # 饱和度范围余量（0..1）
VAL_MARGIN: float = 0.20         # 亮度范围余量（0..1）
SAT_MIN: float = 0.28            # 全局饱和度下限：排除白桌面、灰机械臂、地面
VAL_MIN: float = 0.12            # 全局亮度下限：排除阴影与黑色区域
MAX_COLOR_DIST: float = 60.0     # 像素到原型集的 RGB 欧氏距离上限（0..255 标度）
# 灰色不参与 HSV 颜色通道检测：它没有色相、且与桌面/机械臂同属低饱和背景，
# 由下面单独的 _detect_gray（灰色原型距离 + 深度凸出 + 高度带）负责。
EXCLUDED_COLORS: tuple[str, ...] = ("gray",)

# --------------------------------------------------------------------------- 灰色物体
# 灰色没有可辨识色相（顶光下实测 RGB≈232,239,247，与桌面/白墙同色），
# 因此单独用"深度凸起 + 排除已识别彩色物体 + 排除机械臂自身"来检测。
GRAY_MIN_Z: float = 0.025            # 桌面以上 2.5 cm 起（物体顶面高度带）
GRAY_MAX_Z: float = 0.068            # 桌面以上 6.8 cm 止（排除机械臂连杆）
GRAY_MAX_SAT: float = 0.35           # 平均饱和度上限：高于它的像素属于彩色物体
GRAY_BBOX_MARGIN_PX: int = 4         # 挖掉已识别彩色物体时向外扩的像素
GRAY_ROI_X: tuple[float, float] = (0.03, 0.615)   # 实验台工作区（米）
GRAY_ROI_Y: tuple[float, float] = (-0.285, 0.285)
GRAY_IGNORE_RADIUS_M: float = 0.095  # 距当前 TCP 这么近的灰色块视为夹爪/机械臂自身
# 机械臂底座固定在台面原点附近（半径约 9.5 cm），它本身也是灰色凸起物，必须排除。
GRAY_ROBOT_BASE_XY: tuple[float, float] = (0.0, 0.0)
GRAY_ROBOT_BASE_RADIUS_M: float = 0.115

# --------------------------------------------------------------------------- 形态学去噪
MORPH_OPEN_KSIZE: int = 3        # 开运算核：只用来产生"非噪点"种子，不直接腐蚀掩膜
MORPH_CLOSE_KSIZE: int = 3       # 闭运算核：补小孔（如高光过曝的小洞）
MORPH_ITER: int = 1

# --------------------------------------------------------------------------- 轮廓筛选
MIN_AREA_PX: int = 80
MAX_AREA_PX: int = 20000         # 超过 2 万像素的连通域视为桌面/背景大色块
MIN_DEPTH_SAMPLES: int = 5       # 掩膜内有效深度点数下限
RING_PAD_PX: int = 6             # 局部背景环的扩张像素
RING_MIN_SAMPLES: int = 20       # 背景环有效点数下限
RING_PERCENTILE: float = 80.0    # 背景深度百分位（取"更远"的一侧）
MIN_PROTRUSION_M: float = 0.008  # 物体顶面至少要比周围表面高出 8 mm 才算物体
MIN_OBJECT_SURFACE_Z_M: float = 0.009  # 过滤斜视相机下贴桌目标区圆盘（z≈1.5~4 mm）

# --------------------------------------------------------------------------- 形状判定
CUBE_FILL_RATIO: float = 0.88        # 矩形度（面积/外接矩形）>= 此值判立方体
CUBE_HULL_FILL_RATIO: float = 0.85   # 凸包顶点数≈4 时的辅助矩形度门槛
CUBE_HULL_VERTICES: int = 4
SPHERE_DEPTH_IQR_MM: float = 4.0     # 掩膜内深度四分位距 >= 此值判为穹顶（球冠）
CYLINDER_FILL_MIN: float = 0.72      # 圆柱置信度归一化用
APPROX_EPS_RATIO: float = 0.04       # 凸包多边形近似的 epsilon（相对周长）

# --------------------------------------------------------------------------- 输出
CONTOUR_MAX_POINTS: int = 24     # contour_points 降采样后的最大点数


# ============================================================================ 数据结构
@dataclass
class Detection:
    """单个物体的检测结果（全部由图像与深度计算得到）。"""

    color: str                                  # scene.COLOR_RGB 中的颜色名
    shape: str                                  # "cube" | "sphere" | "cylinder"
    bbox: tuple[int, int, int, int]             # x, y, w, h（像素）
    pixel: tuple[float, float]                  # 掩膜质心 (u, v)（像素，浮点）
    depth_m: float                              # 掩膜内有效深度中位数（米，沿光轴）
    pos_cam: np.ndarray                         # 相机系位置（米）
    pos_world: np.ndarray                       # 世界系位置（米）＝基座系
    area_px: int                                # 轮廓填充区域像素数（像素²）
    confidence: float                           # 0..1，颜色命中率 × 形状置信度
    contour_points: list[tuple[float, float]] | None = None  # 降采样轮廓点（像素）

    # 注意：pos_* 是"可见表面点"的三维反投影（顶面/球冠），不是物体几何中心。
    # 球/柱顶面比物体中心高约 2 cm，因此在离轴较远、相机较近（如 wrist_cam）时，
    # 该点与物体中心的水平偏差约 5~7 mm（实测 wrist_cam 中位 6.45 mm，
    # top_cam 因物体贴近光轴只有 ~4.5 mm）。抓取规划若需要几何中心，
    # 应按目标高度沿视线方向做补偿。

    @property
    def pos_base(self) -> np.ndarray:
        """基座系位置（本项目世界系=基座系，保留接口以便基座偏置安装）。"""
        return world_to_base(self.pos_world)

    def to_dict(self) -> dict[str, Any]:
        """转成可直接 JSON 序列化的字典（Web API 用）。"""
        return {
            "color": self.color,
            "shape": self.shape,
            "bbox": [int(v) for v in self.bbox],
            "pixel": [round(float(self.pixel[0]), 3), round(float(self.pixel[1]), 3)],
            "depth_m": round(float(self.depth_m), 6),
            "pos_cam": [round(float(v), 6) for v in self.pos_cam],
            "pos_world": [round(float(v), 6) for v in self.pos_world],
            "pos_base": [round(float(v), 6) for v in self.pos_base],
            "area_px": int(self.area_px),
            "confidence": round(float(self.confidence), 4),
            "contour_points": self.contour_points,
        }


@dataclass(frozen=True)
class _ColorProfile:
    """一种颜色的 HSV 阈值区间 + 光照变体原型集。"""

    name: str
    hue_center_deg: float
    hue_half_deg: float
    s_lo: float
    s_hi: float
    v_lo: float
    v_hi: float
    prototypes: np.ndarray  # (N, 3) float32，0..255


# ============================================================================ 颜色阈值生成
def _rgb_to_hsv_deg(rgb: Sequence[float]) -> tuple[float, float, float]:
    """单个 RGB(0..255) -> (色相度, 饱和度0..1, 亮度0..1)。"""
    r, g, b = (float(c) / 255.0 for c in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    delta = mx - mn
    if delta <= 1e-12:
        hue = 0.0
    elif mx == r:
        hue = (60.0 * ((g - b) / delta)) % 360.0
    elif mx == g:
        hue = 60.0 * ((b - r) / delta + 2.0)
    else:
        hue = 60.0 * ((r - g) / delta + 4.0)
    sat = 0.0 if mx <= 1e-12 else delta / mx
    return float(hue), float(sat), float(mx)


def _circular_hue_stats(hues: Sequence[float]) -> tuple[float, float]:
    """色相是圆周量：用单位向量平均求中心，并返回到中心的最大圆周偏差（度）。"""
    arr = np.asarray(hues, dtype=np.float64)
    rad = np.deg2rad(arr)
    center = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)
    dev = np.abs((arr - center + 180.0) % 360.0 - 180.0)
    return center, float(dev.max())


def build_color_profiles(color_names: Sequence[str] | None = None) -> list[_ColorProfile]:
    """按 scene.COLOR_RGB 的标称颜色生成每种颜色的 HSV 阈值与原型集。

    阈值由"标称颜色 × 亮度增益"的光照变体统计而来，不是手写死区间：
    - 色相：变体色相的圆周中心 ± (最大圆周偏差 + HUE_MARGIN_DEG)；
    - 饱和度：变体饱和度范围 ± SAT_MARGIN，并夹到全局 SAT_MIN 之上；
    - 亮度：变体亮度范围 ± VAL_MARGIN，并夹到全局 VAL_MIN 之上。
    """
    names = list(color_names) if color_names is not None else [
        c for c in COLOR_RGB if c not in EXCLUDED_COLORS
    ]
    profiles: list[_ColorProfile] = []
    for name in names:
        if name not in COLOR_RGB:
            raise KeyError(f"未知颜色名: {name}，可用: {list(COLOR_RGB)}")
        base = np.asarray(COLOR_RGB[name], dtype=np.float32)
        protos = np.clip(np.stack([base * g for g in PROTOTYPE_GAINS]), 0.0, 255.0)
        hsvs = [_rgb_to_hsv_deg(p) for p in protos]
        hue_center, hue_dev = _circular_hue_stats([h for h, _, _ in hsvs])
        sats = [s for _, s, _ in hsvs]
        vals = [v for _, _, v in hsvs]
        profiles.append(
            _ColorProfile(
                name=name,
                hue_center_deg=hue_center,
                hue_half_deg=hue_dev + HUE_MARGIN_DEG,
                s_lo=max(SAT_MIN, min(sats) - SAT_MARGIN),
                s_hi=min(1.0, max(sats) + SAT_MARGIN),
                v_lo=max(VAL_MIN, min(vals) - VAL_MARGIN),
                v_hi=1.0,
                prototypes=protos.astype(np.float32),
            )
        )
    return profiles


def _hue_segments(center_deg: float, half_deg: float) -> list[tuple[float, float]]:
    """色相区间（度），跨越 0° 时拆成两段。"""
    lo = (center_deg - half_deg) % 360.0
    hi = (center_deg + half_deg) % 360.0
    if half_deg >= 180.0:
        return [(0.0, 360.0)]
    if lo <= hi:
        return [(lo, hi)]
    return [(lo, 360.0), (0.0, hi)]


def _deg_to_h_full(deg: float) -> int:
    """度 -> OpenCV HSV_FULL 的 0..255 色相刻度。"""
    return int(round(max(0.0, min(255.0, deg * 255.0 / 360.0))))


# ============================================================================ 检测器
class VisionDetector:
    """基于 HSV 分割 + 轮廓分析 + 深度反投影的物体检测器。"""

    def __init__(self, colors: Sequence[str] | None = None) -> None:
        self.profiles = build_color_profiles(colors)
        self.color_names = [p.name for p in self.profiles]
        if not self.profiles:
            raise ValueError("颜色列表为空，无法构建颜色阈值")

    # ------------------------------------------------------------------ 公开接口
    def detect(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: Mapping[str, float],
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        *,
        min_area_px: int | None = None,
        ignore_world_points: Sequence[Sequence[float]] | None = None,
    ) -> list[Detection]:
        """在单帧 RGB-D 中检测物体。

        参数
        ----
        rgb        : (H, W, 3) uint8，RGB 顺序（不是 BGR）
        depth      : (H, W) 浮点，米，沿相机光轴的深度；无效值为 0/NaN/inf
        intrinsics : {fx, fy, cx, cy}（可含 width/height/fovy_deg）
        cam_pos    : 相机光心在世界系的位置 (3,)
        cam_rot    : 相机在世界系的旋转矩阵 (3,3)，列向量即相机自身的 x/y/z 轴
        min_area_px: 轮廓面积下限（像素²）。省略时按低分辨率缩放，显式值不变。
        ignore_world_points: 世界坐标点列表（通常传当前 TCP），用于过滤"机械臂自身"
                              被当成灰色物体的候选；不包含任何物体真值坐标

        返回按面积从大到小排序的 Detection 列表。
        """
        rgb_u8, depth_f = self._validate_inputs(rgb, depth, intrinsics)
        cam_pos_a = np.asarray(cam_pos, dtype=np.float64).reshape(3)
        cam_rot_a = np.asarray(cam_rot, dtype=np.float64).reshape(3, 3)
        h, w = rgb_u8.shape[:2]

        if min_area_px is None:
            # 80 px 以 320×240 为基准。低配 240×180 时为 45 px，
            # 高分辨率保持原阈值，避免漏掉原本可检测的小目标。
            scale = min(1.0, (w * h) / (320 * 240))
            min_area_px = max(MIN_DEPTH_SAMPLES, round(MIN_AREA_PX * scale))

        hsv_full = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV_FULL)
        hue, sat, val = hsv_full[:, :, 0], hsv_full[:, :, 1], hsv_full[:, :, 2]

        labels, best_dist = self._color_distance_maps(rgb_u8)
        colored = (
            (best_dist <= MAX_COLOR_DIST)
            & (sat.astype(np.float32) >= SAT_MIN * 255.0)
            & (val.astype(np.float32) >= VAL_MIN * 255.0)
        )

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_OPEN_KSIZE, MORPH_OPEN_KSIZE))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_CLOSE_KSIZE, MORPH_CLOSE_KSIZE))

        def _denoise_mask(raw_mask: np.ndarray) -> np.ndarray:
            """开运算找种子 + 形态学重建保留原边界，再用闭运算补小孔。"""
            seed = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_open, iterations=MORPH_ITER)
            if not np.any(seed):
                return np.zeros_like(raw_mask)
            # 重建：只保留与种子有交集的连通域，掩膜边界保持原样（不被腐蚀）
            count, labels_cc = cv2.connectedComponents(raw_mask, connectivity=8)
            keep = np.zeros_like(raw_mask)
            for comp in range(1, count):
                blob = labels_cc == comp
                if np.any(seed[blob] > 0):
                    keep[blob] = 255
            return cv2.morphologyEx(keep, cv2.MORPH_CLOSE, kernel_close, iterations=MORPH_ITER)

        detections: list[Detection] = []
        for ci, profile in enumerate(self.profiles):
            gate = self._hsv_gate(hue, sat, val, profile)
            raw = np.where(colored & (labels == ci) & gate, 255, 0).astype(np.uint8)
            mask = _denoise_mask(raw)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                det = self._contour_to_detection(
                    contour=contour,
                    mask=mask,
                    labels=labels,
                    best_dist=best_dist,
                    depth=depth_f,
                    intrinsics=intrinsics,
                    cam_pos=cam_pos_a,
                    cam_rot=cam_rot_a,
                    profile=profile,
                    color_index=ci,
                    min_area_px=min_area_px,
                )
                if det is not None:
                    detections.append(det)

        # 灰色/白色物体单独检测：没有色相可用，改用"深度凸起 + 排除已识别彩色物体"，
        # ignore_world_points 只用于排除机械臂自身。
        detections.extend(self._detect_uncolored(
            rgb_u8=rgb_u8,
            depth=depth_f,
            sat=sat,
            intrinsics=intrinsics,
            cam_pos=cam_pos_a,
            cam_rot=cam_rot_a,
            min_area_px=min_area_px,
            ignore_world_points=ignore_world_points,
            exclude_detections=detections,
            denoise=_denoise_mask,
        ))

        detections.sort(key=lambda d: d.area_px, reverse=True)
        return detections

    # ---------------------------------------------------- 无彩色 / 灰色物体
    def _detect_uncolored(
        self,
        *,
        rgb_u8: np.ndarray,
        depth: np.ndarray,
        sat: np.ndarray,
        intrinsics: Mapping[str, float],
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        min_area_px: int,
        ignore_world_points: Sequence[Sequence[float]] | None,
        exclude_detections: Sequence[Detection],
        denoise,
    ) -> list[Detection]:
        """检测没有可辨识色相的物体（灰色/白色）：深度凸起 + 排除已识别彩色物体。

        灰色方块在顶光下实测 RGB 约 (232,239,247)，与桌面/白墙无法用颜色区分，
        所以这里完全改用真实深度：把"桌面上方 2.5~6.8 cm、位于工作区内"的像素
        当作物体候选，再挖掉颜色检测已识别的物体和机械臂自身（ignore_world_points），
        剩下的连通域按形状分类为 cube/sphere/cylinder，颜色记为 gray。

        依赖：真实深度图、相机内参/位姿、颜色检测结果；不使用任何物体真值坐标。
        """
        h, w = depth.shape[:2]
        fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
        cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])
        z = depth.astype(np.float64)
        valid = np.isfinite(z) & (z > 0.0)
        u = np.arange(w, dtype=np.float64)[None, :].repeat(h, 0)
        v = np.arange(h, dtype=np.float64)[:, None].repeat(w, 1)
        p_cam_x = (u - cx) / fx * z
        p_cam_y = -(v - cy) / fy * z
        p_cam_z = -z
        cam = np.asarray(cam_rot, dtype=np.float64).reshape(3, 3)
        pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
        wx = pos[0] + cam[0, 0] * p_cam_x + cam[0, 1] * p_cam_y + cam[0, 2] * p_cam_z
        wy = pos[1] + cam[1, 0] * p_cam_x + cam[1, 1] * p_cam_y + cam[1, 2] * p_cam_z
        wz = pos[2] + cam[2, 0] * p_cam_x + cam[2, 1] * p_cam_y + cam[2, 2] * p_cam_z

        mask = np.zeros((h, w), dtype=np.uint8)
        in_roi = ((wx >= GRAY_ROI_X[0]) & (wx <= GRAY_ROI_X[1])
                  & (wy >= GRAY_ROI_Y[0]) & (wy <= GRAY_ROI_Y[1]))
        cand = valid & in_roi & (wz >= GRAY_MIN_Z) & (wz <= GRAY_MAX_Z)
        mask[cand] = 255

        # 挖掉已经被颜色检测识别出的物体（向外留 4 px，避免把物体边缘算两次）
        for det in exclude_detections:
            x, y, bw, bh = det.bbox
            x0 = max(0, x - GRAY_BBOX_MARGIN_PX)
            y0 = max(0, y - GRAY_BBOX_MARGIN_PX)
            x1 = min(w, x + bw + GRAY_BBOX_MARGIN_PX)
            y1 = min(h, y + bh + GRAY_BBOX_MARGIN_PX)
            mask[y0:y1, x0:x1] = 0

        mask = denoise(mask)
        if not np.any(mask):
            return []
        ignore = [np.asarray(p, dtype=np.float64).reshape(-1)[:3]
                  for p in (ignore_world_points or [])]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[Detection] = []
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            filled = np.zeros(mask.shape, dtype=np.uint8)
            cv2.drawContours(filled, [contour], -1, 255, -1)
            inside = filled > 0
            area_px = int(inside.sum())
            if area_px < min_area_px or area_px > MAX_AREA_PX:
                continue
            ys, xs = np.nonzero(inside)
            # 颜色检查：饱和像素属于彩色物体（即使颜色检测漏了也不重复报成 gray）
            if float(np.mean(sat[ys, xs])) > GRAY_MAX_SAT * 255.0:
                continue
            depths = depth[ys, xs]
            ok = np.isfinite(depths) & (depths > 0.0)
            if int(ok.sum()) < MIN_DEPTH_SAMPLES:
                continue
            dvals = depths[ok].astype(np.float64)
            depth_m = float(np.median(dvals))
            depth_iqr_mm = float((np.percentile(dvals, 75) - np.percentile(dvals, 25)) * 1000.0)
            moments = cv2.moments(contour)
            if moments["m00"] > 1e-9:
                uu = float(moments["m10"] / moments["m00"])
                vv = float(moments["m01"] / moments["m00"])
            else:
                uu, vv = float(xs.mean()), float(ys.mean())
            p_cam = pixel_to_camera(uu, vv, depth_m, intrinsics)
            p_world = camera_to_world(p_cam, pos, cam)
            wwx, wwy, wwz = float(p_world[0]), float(p_world[1]), float(p_world[2])
            if not (GRAY_ROI_X[0] <= wwx <= GRAY_ROI_X[1]
                    and GRAY_ROI_Y[0] <= wwy <= GRAY_ROI_Y[1]
                    and GRAY_MIN_Z <= wwz <= GRAY_MAX_Z):
                continue
            if any(float(np.linalg.norm(p_world[:2] - ign[:2])) < GRAY_IGNORE_RADIUS_M
                   for ign in ignore):
                continue
            # 机械臂底座（固定在原点）也是灰色凸起，排除
            if float(np.linalg.norm(p_world[:2] - np.asarray(GRAY_ROBOT_BASE_XY))) < GRAY_ROBOT_BASE_RADIUS_M:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            circularity = float(4.0 * np.pi * area_px / (perimeter ** 2)) if perimeter > 1e-9 else 0.0
            fill_ratio = float(area_px / float(max(bw * bh, 1)))
            hull = cv2.convexHull(contour)
            hull_vertices = int(len(cv2.approxPolyDP(
                hull, APPROX_EPS_RATIO * max(perimeter, 1.0), True)))
            rect = cv2.minAreaRect(contour)
            rw, rh = float(rect[1][0]) + 1.0, float(rect[1][1]) + 1.0
            rect_ratio = float(area_px / (rw * rh)) if rw * rh > 1e-9 else 0.0
            shape, shape_conf = self._classify_shape(
                fill_ratio=fill_ratio, circularity=circularity,
                depth_iqr_mm=depth_iqr_mm, hull_vertices=hull_vertices, rect_ratio=rect_ratio)
            # 置信度：凸起高度（相对 2.5 cm 基准）与形状置信度的组合
            height_score = float(np.clip((wwz - GRAY_MIN_Z) / 0.03, 0.0, 1.0))
            out.append(Detection(
                color="gray", shape=shape, bbox=(int(x), int(y), int(bw), int(bh)),
                pixel=(uu, vv), depth_m=depth_m, pos_cam=p_cam, pos_world=p_world,
                area_px=area_px,
                confidence=float(np.clip(0.55 * shape_conf + 0.45 * height_score, 0.0, 1.0)),
                contour_points=_downsample_contour(contour),
            ))
        return out

    # ------------------------------------------------------------------ 内部实现
    @staticmethod
    def _validate_inputs(
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: Mapping[str, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """检查并规范化输入，出错时抛出中文异常。"""
        rgb_arr = np.asarray(rgb)
        if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
            raise ValueError(f"RGB 图像必须是 (H, W, 3) 三通道图，收到形状 {rgb_arr.shape}")
        if rgb_arr.dtype != np.uint8:
            rgb_arr = np.clip(rgb_arr, 0, 255).astype(np.uint8)
        depth_arr = np.asarray(depth, dtype=np.float32)
        if depth_arr.ndim == 3 and depth_arr.shape[2] == 1:
            depth_arr = depth_arr[:, :, 0]
        if depth_arr.shape[:2] != rgb_arr.shape[:2]:
            raise ValueError(
                f"深度图尺寸 {depth_arr.shape[:2]} 与 RGB 尺寸 {rgb_arr.shape[:2]} 不一致"
            )
        for key in ("fx", "fy", "cx", "cy"):
            if key not in intrinsics:
                raise ValueError(f"内参缺少字段 {key}，需要 fx/fy/cx/cy")
        return rgb_arr, depth_arr

    def _color_distance_maps(self, rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """每个像素到各颜色原型集的最近距离，以及最近颜色下标。

        返回 (labels (H,W) int32, best_dist (H,W) float32)。
        """
        flat = rgb_u8.reshape(-1, 3).astype(np.float32)
        sq = np.einsum("ij,ij->i", flat, flat)  # (N,)
        dists = np.empty((flat.shape[0], len(self.profiles)), dtype=np.float32)
        for ci, profile in enumerate(self.profiles):
            protos = profile.prototypes  # (M, 3)
            dot = flat @ protos.T                     # (N, M)
            sq_p = np.einsum("ij,ij->i", protos, protos)  # (M,)
            d2 = sq[:, None] - 2.0 * dot + sq_p[None, :]
            dists[:, ci] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
        labels = dists.argmin(axis=1)
        best = dists.min(axis=1)
        h, w = rgb_u8.shape[:2]
        return labels.reshape(h, w), best.reshape(h, w)

    def _hsv_gate(
        self,
        hue: np.ndarray,
        sat: np.ndarray,
        val: np.ndarray,
        profile: _ColorProfile,
    ) -> np.ndarray:
        """按颜色 profile 生成 HSV 阈值掩膜（布尔数组，True=命中）。"""
        s_lo = int(round(profile.s_lo * 255.0))
        s_hi = int(round(profile.s_hi * 255.0))
        v_lo = int(round(profile.v_lo * 255.0))
        v_hi = int(round(profile.v_hi * 255.0))
        gate = np.zeros(hue.shape, dtype=bool)
        for lo_deg, hi_deg in _hue_segments(profile.hue_center_deg, profile.hue_half_deg):
            lo = _deg_to_h_full(lo_deg)
            hi = _deg_to_h_full(hi_deg)
            if lo > hi:
                lo, hi = hi, lo
            gate |= (
                (hue >= lo) & (hue <= hi) & (sat >= s_lo) & (sat <= s_hi)
                & (val >= v_lo) & (val <= v_hi)
            )
        return gate

    def _contour_to_detection(
        self,
        *,
        contour: np.ndarray,
        mask: np.ndarray,
        labels: np.ndarray,
        best_dist: np.ndarray,
        depth: np.ndarray,
        intrinsics: Mapping[str, float],
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        profile: _ColorProfile,
        color_index: int,
        min_area_px: int,
    ) -> Detection | None:
        """把一个轮廓变成 Detection；不满足条件时返回 None。"""
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            return None

        # 轮廓填充区域的像素数：用它做面积/矩形度，比 cv2.contourArea 更贴近视觉面积
        # （contourArea 是按像素质心连成的多边形面积，12x12 的实心方块只有 11x11=121）
        filled = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(filled, [contour], -1, 255, -1)
        inside = filled > 0
        area_px = int(inside.sum())
        if area_px < min_area_px or area_px > MAX_AREA_PX:
            return None

        # 掩膜内像素（轮廓外接矩形内的该颜色像素），用于统计深度与颜色纯度
        sel = (mask > 0) & inside
        depths = depth[sel]
        valid = np.isfinite(depths) & (depths > 0.0)
        if int(valid.sum()) < MIN_DEPTH_SAMPLES:
            return None
        dvals = depths[valid].astype(np.float64)
        depth_m = float(np.median(dvals))
        depth_iqr_mm = float((np.percentile(dvals, 75) - np.percentile(dvals, 25)) * 1000.0)

        # 平台标记等"贴在桌面上"的色块：物体顶面必须凸出于局部背景
        if not self._protrudes(depth, filled, (x, y, w, h), depth_m):
            return None

        # 质心（轮廓矩；轮廓退化时退化为掩膜像素质心）
        moments = cv2.moments(contour)
        if moments["m00"] > 1e-9:
            u = float(moments["m10"] / moments["m00"])
            v = float(moments["m01"] / moments["m00"])
        else:
            ys, xs = np.nonzero(sel)
            u, v = float(xs.mean()), float(ys.mean())

        # 形状特征
        perimeter = float(cv2.arcLength(contour, True))
        circularity = float(4.0 * np.pi * area_px / (perimeter ** 2)) if perimeter > 1e-9 else 0.0
        fill_ratio = float(area_px / float(w * h))
        hull = cv2.convexHull(contour)
        approx_eps = APPROX_EPS_RATIO * max(perimeter, 1.0)
        hull_vertices = int(len(cv2.approxPolyDP(hull, approx_eps, True)))
        rect = cv2.minAreaRect(contour)
        rw, rh = float(rect[1][0]) + 1.0, float(rect[1][1]) + 1.0  # 外接框按像素计数计
        rect_ratio = float(area_px / (rw * rh)) if rw * rh > 1e-9 else 0.0

        shape, shape_conf = self._classify_shape(
            fill_ratio=fill_ratio,
            circularity=circularity,
            depth_iqr_mm=depth_iqr_mm,
            hull_vertices=hull_vertices,
            rect_ratio=rect_ratio,
        )

        # 置信度：颜色命中率（距原型集的距离质量 × 轮廓内颜色纯度）× 形状置信度
        color_quality = float(np.clip(1.0 - float(np.median(best_dist[sel])) / MAX_COLOR_DIST, 0.0, 1.0))
        any_color = inside & (best_dist <= MAX_COLOR_DIST)
        denom = int(any_color.sum())
        purity = (int(((labels == color_index) & any_color).sum()) / denom) if denom > 0 else 0.0
        confidence = float(np.clip(color_quality * purity * shape_conf, 0.0, 1.0))

        # 反投影：像素 + 深度 -> 相机系 -> 世界系
        p_cam = pixel_to_camera(u, v, depth_m, intrinsics)
        p_world = camera_to_world(p_cam, cam_pos, cam_rot)
        # 斜视角（如 side_cam）下桌面平面目标区圆盘因透视深度梯度易通过局部凸出检测，
        # 这里用真实反投影世界高度排除贴桌平面标记（实际实验物体表面高度均 ≥ 15 mm）
        if float(p_world[2]) < MIN_OBJECT_SURFACE_Z_M:
            return None

        return Detection(
            color=profile.name,
            shape=shape,
            bbox=(int(x), int(y), int(w), int(h)),
            pixel=(u, v),
            depth_m=depth_m,
            pos_cam=p_cam,
            pos_world=p_world,
            area_px=area_px,
            confidence=confidence,
            contour_points=_downsample_contour(contour),
        )

    def _protrudes(
        self,
        depth: np.ndarray,
        filled: np.ndarray,
        bbox: tuple[int, int, int, int],
        depth_m: float,
    ) -> bool:
        """物体顶面是否凸出于周围局部表面（用于排除桌面上的平面标记）。"""
        x, y, w, h = bbox
        ih, iw = depth.shape[:2]
        x0, y0 = max(0, x - RING_PAD_PX), max(0, y - RING_PAD_PX)
        x1, y1 = min(iw, x + w + RING_PAD_PX), min(ih, y + h + RING_PAD_PX)
        if x1 <= x0 or y1 <= y0:
            return True
        region = depth[y0:y1, x0:x1]
        inner = filled[y0:y1, x0:x1] > 0
        ring = region[(~inner) & np.isfinite(region) & (region > 0.0)]
        if ring.size < RING_MIN_SAMPLES:
            return True  # 背景不足时不做强判定，交给面积/颜色阈值
        background = float(np.percentile(ring, RING_PERCENTILE))
        return (background - depth_m) >= MIN_PROTRUSION_M

    @staticmethod
    def _classify_shape(
        *,
        fill_ratio: float,
        circularity: float,
        depth_iqr_mm: float,
        hull_vertices: int,
        rect_ratio: float,
    ) -> tuple[str, float]:
        """按几何特征判定形状，返回 (形状, 形状置信度 0..1)。

        320x240 下物体只有约 11 像素：球体与圆柱俯视轮廓都是圆盘，圆度不可靠；
        立方体顶面近似填满外接矩形（矩形度≈1.0），球体因球冠深度起伏大而判为穹顶。
        """
        domed = depth_iqr_mm >= SPHERE_DEPTH_IQR_MM
        square = fill_ratio >= CUBE_FILL_RATIO
        is_quad = hull_vertices == CUBE_HULL_VERTICES and fill_ratio >= CUBE_HULL_FILL_RATIO

        if square:
            # 填满外接矩形：立方体。球体投影不可能填满矩形
            margin = np.clip((fill_ratio - CUBE_FILL_RATIO) / max(1e-6, 1.0 - CUBE_FILL_RATIO), 0.0, 1.0)
            return "cube", float(0.6 + 0.4 * margin)
        if domed:
            margin = np.clip(
                (depth_iqr_mm - SPHERE_DEPTH_IQR_MM) / (2.0 * SPHERE_DEPTH_IQR_MM), 0.0, 1.0
            )
            return "sphere", float(0.6 + 0.4 * margin)
        if is_quad:
            return "cube", 0.6
        # 平顶 + 圆盘轮廓：圆柱（圆度高的平顶）
        margin = np.clip(
            (CUBE_FILL_RATIO - fill_ratio) / max(1e-6, CUBE_FILL_RATIO - CYLINDER_FILL_MIN), 0.0, 1.0
        )
        return "cylinder", float(0.55 + 0.25 * margin + 0.2 * np.clip(circularity, 0.0, 1.0))


# ============================================================================ 辅助工具
def _downsample_contour(contour: np.ndarray, max_points: int = CONTOUR_MAX_POINTS) -> list[tuple[float, float]]:
    """把 OpenCV 轮廓点降采样成 (u, v) 列表，便于前端画多边形。"""
    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return []
    step = max(1, int(np.ceil(pts.shape[0] / float(max_points))))
    return [(float(px), float(py)) for px, py in pts[::step]]


def estimate_object_pose(
    detections: Sequence[Detection],
    shape: str,
) -> dict[str, Any] | None:
    """把同一形状的多个检测聚合成一个三维位姿估计（取中位数，抗单个误检）。

    仅使用 Detection 里由图像算出的三维位置，不读取任何物体真值。
    """
    selected = [d for d in detections if d.shape == shape]
    if not selected:
        return None
    pos = np.median(np.stack([d.pos_world for d in selected], axis=0), axis=0)
    return {
        "shape": shape,
        "pos_world": pos,
        "pos_base": world_to_base(pos),
        "count": len(selected),
        "confidence": float(np.mean([d.confidence for d in selected])),
        "colors": [d.color for d in selected],
    }
