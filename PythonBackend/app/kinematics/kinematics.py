"""正运动学（FK）与逆运动学（IK）。

FK 直接读取 MuJoCo 的刚体运动学结果（site 位姿），IK 使用阻尼最小二乘
（Damped Least Squares）迭代，并在独立的 MjData 副本上计算，不干扰实时仿真。

不变量：
- 不修改仿真 data，只改私有 scratch data；
- 返回的关节角始终满足模型关节限制；
- 不可达 / 奇异 / 失败都通过结构化错误返回，绝不静默返回假解。
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from ..simulation.model_builder import JOINT_LIMITS_RAD, JOINT_NAMES, JOINT_VEL_LIMIT
from ..simulation.simulator import euler_xyz_to_quat, quat_to_euler_xyz


@dataclass
class IKResult:
    ok: bool
    q: np.ndarray
    pos_error_m: float
    rot_error_rad: float
    iterations: int
    singular: bool = False
    message: str = ""
    reachable: bool = True
    used_seed: str = "current"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "q": [float(v) for v in self.q],
            "pos_error_m": self.pos_error_m,
            "rot_error_rad": self.rot_error_rad,
            "iterations": self.iterations,
            "singular": self.singular,
            "message": self.message,
            "reachable": self.reachable,
            "seed": self.used_seed,
        }


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """四元数 -> 旋转向量（轴 * 角）。"""
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    w = min(1.0, max(-1.0, float(q[0])))
    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w * w))
    if s < 1e-9:
        return np.zeros(3)
    return q[1:] / s * angle


class Kinematics:
    """基于 MuJoCo 模型数据的运动学求解器。"""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self._lock = threading.RLock()
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        if self.site_id < 0:
            raise RuntimeError("模型缺少 TCP site")
        self.qpos_adr: dict[str, int] = {}
        self.dof_adr: dict[str, int] = {}
        for name in JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.qpos_adr[name] = int(model.jnt_qposadr[jid])
            self.dof_adr[name] = int(model.jnt_dofadr[jid])
        self.lower = np.array([JOINT_LIMITS_RAD[n][0] for n in JOINT_NAMES])
        self.upper = np.array([JOINT_LIMITS_RAD[n][1] for n in JOINT_NAMES])
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        # 预置种子：常见的几个工作姿态，提升 IK 收敛率
        self.seeds = [
            np.array([0.0, 0.90, 2.00, 0.0, 0.24, 0.0]),
            np.array([0.0, 0.70, 1.70, 0.0, 0.60, 0.0]),
            np.array([0.0, 1.10, 2.20, 0.0, 0.10, 0.0]),
            np.array([0.5, 0.85, 1.90, 0.0, 0.40, 0.4]),
            np.array([-0.5, 0.85, 1.90, 0.0, 0.40, -0.4]),
            np.array([0.0, 0.30, 1.10, 0.0, 1.20, 0.0]),
        ]

    # ------------------------------------------------------------ 基础计算
    def _set_q(self, q: np.ndarray) -> None:
        for i, name in enumerate(JOINT_NAMES):
            self.data.qpos[self.qpos_adr[name]] = q[i]
        self.data.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """正运动学：返回 TCP 世界位置 (3,) 与旋转矩阵 (3,3)。"""
        with self._lock:
            q = np.asarray(q, dtype=np.float64).reshape(6)
            self._set_q(q)
            pos = np.array(self.data.site_xpos[self.site_id], dtype=np.float64)
            mat = np.array(self.data.site_xmat[self.site_id], dtype=np.float64).reshape(3, 3)
            return pos, mat

    def fk_full(self, q: np.ndarray) -> dict[str, Any]:
        with self._lock:
            pos, mat = self.fk(q)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, mat.flatten())
            roll, pitch, yaw = quat_to_euler_xyz(quat)
            jac_pos, _jac_rot = self.jacobian(q)
            jj = jac_pos @ jac_pos.T
            det = float(np.linalg.det(jj))
            manip = math.sqrt(max(0.0, det))
            raw_cond = float(np.linalg.cond(jac_pos)) if det > 1e-14 else 1e6
            cond = min(raw_cond, 1e6) if math.isfinite(raw_cond) else 1e6
            return {
                "q": [float(v) for v in q],
                "pos": [float(v) for v in pos],
                "quat": [float(v) for v in quat],
                "euler": [roll, pitch, yaw],
                "manipulability": manip,
                "condition": cond,
            }

    def jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            self._set_q(np.asarray(q, dtype=np.float64).reshape(6))
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            cols = [self.dof_adr[n] for n in JOINT_NAMES]
            return self._jacp[:, cols].copy(), self._jacr[:, cols].copy()

    # ------------------------------------------------------------------ IK
    def ik(
        self,
        target_pos,
        target_euler=None,
        target_quat=None,
        *,
        q_seed=None,
        max_iters: int = 220,
        pos_tol: float = 1e-3,
        rot_tol: float = 0.02,
        damping: float = 0.06,
        orientation_weight: float = 0.35,
        use_seeds: bool = True,
    ) -> IKResult:
        """阻尼最小二乘 IK。

        target_euler 为 (roll,pitch,yaw) 弧度；也可直接给 target_quat (w,x,y,z)。
        完全不提供姿态约束时只求解位置。
        """
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        target_q: np.ndarray | None = None
        if target_quat is not None:
            target_q = np.asarray(target_quat, dtype=np.float64).reshape(4)
            target_q = target_q / np.linalg.norm(target_q)
        elif target_euler is not None:
            te = np.asarray(target_euler, dtype=np.float64).reshape(3)
            target_q = euler_xyz_to_quat(float(te[0]), float(te[1]), float(te[2]))

        seeds: list[tuple[str, np.ndarray]] = []
        if q_seed is not None:
            seeds.append(("current", np.clip(np.asarray(q_seed, dtype=np.float64).reshape(6),
                                             self.lower, self.upper)))
        if use_seeds:
            for i, s in enumerate(self.seeds):
                seeds.append((f"seed{i}", np.clip(s, self.lower, self.upper)))
        if not seeds:
            seeds.append(("home", np.clip(self.seeds[0], self.lower, self.upper)))

        best: IKResult | None = None
        with self._lock:
            for seed_name, q0 in seeds:
                res = self._dls(
                    target_pos, target_q, q0,
                    max_iters=max_iters, pos_tol=pos_tol, rot_tol=rot_tol,
                    damping=damping, orientation_weight=orientation_weight,
                    seed_name=seed_name,
                )
                if best is None or (res.pos_error_m + res.rot_error_rad) < (best.pos_error_m + best.rot_error_rad):
                    best = res
                if res.ok:
                    return res
            assert best is not None
            if best.message == "":
                dist = float(np.linalg.norm(target_pos - self.fk(np.clip(best.q, self.lower, self.upper))[0]))
                best.message = (f"IK 未收敛：末端距离目标还有 {dist * 1000:.1f} mm")
            return best

    def _dls(
        self,
        target_pos: np.ndarray,
        target_q: np.ndarray | None,
        q0: np.ndarray,
        *,
        max_iters: int,
        pos_tol: float,
        rot_tol: float,
        damping: float,
        orientation_weight: float,
        seed_name: str,
    ) -> IKResult:
        q = q0.copy()
        singular = False
        iterations = 0
        rot_err_norm = 0.0
        damping_cur = damping
        stall = 0
        prev_comb = math.inf

        def eval_q(qq: np.ndarray) -> tuple[float, float, float]:
            """返回 (位置误差范数, 姿态误差范数, 综合误差范数)。"""
            self._set_q(qq)
            cp = np.array(self.data.site_xpos[self.site_id], dtype=np.float64)
            cm = np.array(self.data.site_xmat[self.site_id], dtype=np.float64).reshape(3, 3)
            pe = float(np.linalg.norm(target_pos - cp))
            if target_q is None:
                return pe, 0.0, pe
            cq = np.zeros(4)
            mujoco.mju_mat2Quat(cq, cm.flatten())
            rvec = quat_to_rotvec(quat_mul(target_q, quat_conj(cq)))
            re = float(np.linalg.norm(rvec))
            return pe, re, float(np.linalg.norm(np.concatenate([target_pos - cp,
                                                               orientation_weight * rvec])))

        for it in range(max_iters):
            iterations = it + 1
            self._set_q(q)
            cur_pos = np.array(self.data.site_xpos[self.site_id], dtype=np.float64)
            cur_mat = np.array(self.data.site_xmat[self.site_id], dtype=np.float64).reshape(3, 3)
            pos_err = target_pos - cur_pos
            pos_err_norm = float(np.linalg.norm(pos_err))
            if target_q is not None:
                cur_q = np.zeros(4)
                mujoco.mju_mat2Quat(cur_q, cur_mat.flatten())
                rot_err_vec = quat_to_rotvec(quat_mul(target_q, quat_conj(cur_q)))
                rot_err_norm = float(np.linalg.norm(rot_err_vec))
            else:
                rot_err_vec = np.zeros(3)
                rot_err_norm = 0.0

            if pos_err_norm < pos_tol and (target_q is None or rot_err_norm < rot_tol):
                return IKResult(True, q, pos_err_norm, rot_err_norm, iterations, singular,
                                "IK 收敛", True, seed_name)

            comb_cur = float(np.linalg.norm(np.concatenate(
                [pos_err, orientation_weight * rot_err_vec])) if target_q is not None
                else pos_err_norm)
            if prev_comb - comb_cur < 1e-6:
                stall += 1
                if it >= 12 and stall > 8:
                    break
            else:
                stall = 0
            prev_comb = comb_cur

            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            cols = [self.dof_adr[n] for n in JOINT_NAMES]
            Jp = self._jacp[:, cols]
            Jr = self._jacr[:, cols]
            if target_q is None:
                J = Jp
                err = pos_err
            else:
                J = np.vstack([Jp, orientation_weight * Jr])
                err = np.concatenate([pos_err, orientation_weight * rot_err_vec])

            sv = np.linalg.svd(Jp, compute_uv=False)
            if float(sv[-1]) < 1e-3 and it == 0:
                singular = True

            JJt = J @ J.T + (damping_cur ** 2) * np.eye(J.shape[0])
            try:
                dq_vec = J.T @ np.linalg.solve(JJt, err)
            except np.linalg.LinAlgError:  # pragma: no cover
                dq_vec = J.T @ np.linalg.pinv(JJt) @ err

            step_norm = float(np.linalg.norm(dq_vec))
            max_step = 0.30
            if step_norm > max_step:
                dq_vec *= max_step / step_norm

            base_err = float(np.linalg.norm(np.concatenate(
                [pos_err, orientation_weight * rot_err_vec])) if target_q is not None
                else np.linalg.norm(pos_err))
            # 回溯线搜索：步长从 1.0 开始对半缩，直到误差下降
            alpha = 1.0
            improved = False
            for _ in range(6):
                q_try = np.clip(q + alpha * dq_vec, self.lower, self.upper)
                _pe, _re, comb = eval_q(q_try)
                if comb < base_err * 0.999:
                    q = q_try
                    improved = True
                    damping_cur = max(damping * 0.5, damping_cur * 0.8)
                    break
                alpha *= 0.5
            if not improved:
                # 增大阻尼再试（靠近奇异/限位时的标准做法）
                damping_cur = min(damping_cur * 2.5, 1.0)
                if damping_cur >= 1.0:
                    break

        max_reach = 0.13 + 0.145 + 0.36 + 0.28 + 0.06 + 0.055 + 0.055
        reachable = float(np.linalg.norm(target_pos)) <= max_reach * 1.02
        self._set_q(q)
        cur_pos = np.array(self.data.site_xpos[self.site_id], dtype=np.float64)
        pos_err_norm = float(np.linalg.norm(target_pos - cur_pos))
        if not reachable:
            msg = (f"目标超出机械臂工作空间：距基座 {np.linalg.norm(target_pos) * 1000:.0f} mm "
                   f"> 最大臂展 {max_reach * 1000:.0f} mm")
        elif singular:
            msg = f"IK 接近奇异位形（雅可比最小奇异值过小），末端误差 {pos_err_norm * 1000:.1f} mm"
        else:
            msg = f"IK 未收敛：末端误差 {pos_err_norm * 1000:.1f} mm（可能受关节限制约束）"
        return IKResult(False, q, pos_err_norm, rot_err_norm, iterations, singular, msg, reachable, seed_name)

    def ik_closest(
        self,
        target_pos,
        *,
        target_quat=None,
        target_euler=None,
        q_prev=None,
        pos_tol: float = 3e-3,
        rot_tol: float = 0.06,
        max_iters: int = 260,
        damping: float = 0.06,
        orientation_weight: float = 0.35,
    ) -> IKResult:
        """在同一目标上尝试多个种子，返回"离 q_prev 最近"的收敛解。

        笛卡尔轨迹逐点求解时用它保持关节连续性，避免 IK 分支跳变。
        """
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        tq: np.ndarray | None = None
        if target_quat is not None:
            tq = np.asarray(target_quat, dtype=np.float64).reshape(4)
            tq = tq / np.linalg.norm(tq)
        elif target_euler is not None:
            te = np.asarray(target_euler, dtype=np.float64).reshape(3)
            tq = euler_xyz_to_quat(float(te[0]), float(te[1]), float(te[2]))
        if q_prev is None:
            q_prev = self.seeds[0]
        q_prev = np.clip(np.asarray(q_prev, dtype=np.float64).reshape(6), self.lower, self.upper)

        cand: list[tuple[str, np.ndarray]] = [("warm", q_prev)]
        for i, s in enumerate(self.seeds):
            cand.append((f"seed{i}", np.clip(s, self.lower, self.upper)))
        best_ok: IKResult | None = None
        best_cost = math.inf
        last: IKResult | None = None
        with self._lock:
            for name, q0 in cand:
                res = self._dls(target_pos, tq, q0, max_iters=max_iters, pos_tol=pos_tol,
                                rot_tol=rot_tol, damping=damping,
                                orientation_weight=orientation_weight, seed_name=name)
                last = res
                if not res.ok:
                    continue
                # 关节距离按限位行程归一化，避免大行程关节主导
                span = np.maximum(self.upper - self.lower, 1e-3)
                cost = float(np.linalg.norm((res.q - q_prev) / span))
                if cost < best_cost:
                    best_cost = cost
                    best_ok = res
            if best_ok is not None:
                return best_ok
            return last if last is not None else IKResult(False, q_prev, math.inf, math.inf, 0,
                                                          False, "IK 无可用种子", False, "none")

    # -------------------------------------------------------------- 工具
    def joint_limits_ok(self, q: np.ndarray) -> bool:
        q = np.asarray(q, dtype=np.float64)
        return bool(np.all(q >= self.lower - 1e-6) and np.all(q <= self.upper + 1e-6))

    def clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64), self.lower, self.upper)

    def max_travel_time(self, q_from, q_to, acc_scale: float = 1.0) -> float:
        """按关节速度限制估算运动时间（供轨迹规划与超时判断）。"""
        dq = np.abs(np.asarray(q_to, dtype=np.float64) - np.asarray(q_from, dtype=np.float64))
        fastest = 0.0
        for i, name in enumerate(JOINT_NAMES):
            vmax = JOINT_VEL_LIMIT[name] * acc_scale
            if dq[i] < 1e-9:
                continue
            t = dq[i] / vmax * 1.8 + 0.15
            fastest = max(fastest, t)
        return float(max(fastest, 0.4))
