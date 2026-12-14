"""统一 SE(3)/SO(3) 3D 数学库（单一数学权威）。

全局约定：
- 四元数格式为 ``(w, x, y, z)``，与 MuJoCo 保持一致；
- 欧拉角为 ``(roll, pitch, yaw)``（单位弧度），采用内旋 XYZ 约定；
- 旋转矩阵为 3x3 正交矩阵（列向量右乘）。
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def quat_normalize(q: Sequence[float] | np.ndarray, *, canonical: bool = False) -> np.ndarray:
    """归一化四元数 ``(w, x, y, z)``；接近零范数时返回单位四元数。"""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    arr = arr / n
    if canonical and arr[0] < 0.0:
        arr = -arr
    return arr


def quat_conj(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """四元数共轭 ``(w, -x, -y, -z)``。"""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([arr[0], -arr[1], -arr[2], -arr[3]], dtype=np.float64)


def quat_mul(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> np.ndarray:
    """四元数 Hamilton 乘法 ``a * b``。"""
    aw, ax, ay, az = (float(v) for v in np.asarray(a, dtype=np.float64).reshape(4))
    bw, bx, by, bz = (float(v) for v in np.asarray(b, dtype=np.float64).reshape(4))
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def quat_to_mat(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """单位四元数 ``(w, x, y, z)`` -> 3x3 旋转矩阵。"""
    w, x, y, z = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵 -> 单位四元数 ``(w, x, y, z)``（Shepperd 数值稳定算法）。"""
    R = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = math.sqrt(max(1e-18, 1.0 + float(R[0, 0] - R[1, 1] - R[2, 2]))) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] >= R[2, 2]:
        s = math.sqrt(max(1e-18, 1.0 + float(R[1, 1] - R[0, 0] - R[2, 2]))) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(1e-18, 1.0 + float(R[2, 2] - R[0, 0] - R[1, 1]))) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64), canonical=True)


def quat_to_euler_xyz(q: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """四元数 ``(w, x, y, z)`` -> 欧拉角 ``(roll, pitch, yaw)``（XYZ 约定）。"""
    w, x, y, z = (float(v) for v in quat_normalize(q))
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def euler_xyz_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """欧拉角 ``(roll, pitch, yaw)`` -> 单位四元数 ``(w, x, y, z)``，与 ``quat_to_euler_xyz`` 互逆。"""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


def mat_to_euler_xyz(mat: np.ndarray) -> tuple[float, float, float]:
    """3x3 旋转矩阵 -> 欧拉角 ``(roll, pitch, yaw)``。"""
    return quat_to_euler_xyz(mat_to_quat(mat))


def euler_xyz_to_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """欧拉角 ``(roll, pitch, yaw)`` -> 3x3 旋转矩阵。"""
    return quat_to_mat(euler_xyz_to_quat(roll, pitch, yaw))


def quat_to_rotvec(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """四元数 -> 旋转向量（轴 * 最小转角，范数 <= pi）。"""
    qn = quat_normalize(q, canonical=True)
    v = qn[1:]
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(v_norm, float(qn[0]))
    return (v / v_norm) * angle


def rotvec_to_quat(rv: Sequence[float] | np.ndarray) -> np.ndarray:
    """旋转向量 -> 单位四元数 ``(w, x, y, z)``。"""
    v = np.asarray(rv, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]], dtype=np.float64)
    half = 0.5 * angle
    s = math.sin(half) / angle
    return np.array([math.cos(half), v[0] * s, v[1] * s, v[2] * s], dtype=np.float64)


def quat_error_rotvec(target_q: Sequence[float] | np.ndarray, current_q: Sequence[float] | np.ndarray) -> np.ndarray:
    """世界系姿态误差旋转向量：使 current_q 旋转到 target_q 的最小旋转向量。"""
    return quat_to_rotvec(quat_mul(target_q, quat_conj(current_q)))


def quat_slerp(
    q0: Sequence[float] | np.ndarray,
    q1: Sequence[float] | np.ndarray,
    alpha: float,
) -> np.ndarray:
    """最短弧球面线性插值（SLERP），alpha ∈ [0, 1]。"""
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    t = max(0.0, min(1.0, float(alpha)))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - t) * a + t * b)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * t
    w0 = math.sin(theta_0 - theta) / sin_0
    w1 = math.sin(theta) / sin_0
    return quat_normalize(w0 * a + w1 * b)


def quat_rotate_vec(q: Sequence[float] | np.ndarray, v: Sequence[float] | np.ndarray) -> np.ndarray:
    """用单位四元数旋转三维向量。"""
    return quat_to_mat(q) @ np.asarray(v, dtype=np.float64).reshape(3)
