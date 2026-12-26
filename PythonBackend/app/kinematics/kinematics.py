"""通用 N-DOF 正运动学（FK）与逆运动学（IK）。

FK 直接读取 MuJoCo 的刚体运动学结果（site 位姿），IK 使用阻尼最小二乘
（Damped Least Squares）迭代，并在独立的 MjData 副本上计算，不干扰实时仿真。
对冗余机械臂（dof > 6）自动启用零空间次级任务投影以避关节限位并保持自然肘姿。

不变量：
- 不修改仿真 data，只改私有 scratch data；
- 返回的关节角始终满足模型关节限制；
- 不可达 / 奇异 / 失败都通过结构化错误返回，绝不静默返回假解。
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Sequence

import mujoco
import numpy as np

from ..simulation.math3d import (
    euler_xyz_to_quat,
    mat_to_quat,
    quat_conj,
    quat_error_rotvec,
    quat_mul,
    quat_normalize,
    quat_to_euler_xyz,
    quat_to_rotvec,
)
from ..simulation.robot_profile import (
    RobotBinding,
    RobotProfile,
    builtin_eai_a6_profile,
)

__all__ = ["IKResult", "Kinematics", "quat_mul", "quat_conj", "quat_to_rotvec"]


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


def _infer_fallback_profile(model: mujoco.MjModel) -> RobotProfile:
    """当调用方只传 MjModel 且不含 EAI-A6 关节时，自动从 MjModel 构造轻量 RobotProfile。"""
    default_prof = builtin_eai_a6_profile()
    if all(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) >= 0
        for jn in default_prof.arm_joints
    ):
        return default_prof

    hinges: list[str] = []
    limits: dict[str, tuple[float, float]] = {}
    for jid in range(model.njnt):
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE):
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if jn:
                hinges.append(jn)
                if bool(model.jnt_limited[jid]):
                    limits[jn] = (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
    if not hinges:
        raise RuntimeError("模型中没有可用的旋转关节（hinge）")
    tcp = "tcp"
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp) < 0 and model.nsite > 0:
        tcp = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, 0) or "tcp"
    return RobotProfile(
        profile_id="inferred",
        name="Inferred Robot",
        arm_joints=tuple(hinges),
        arm_actuators=(),
        tcp_site=tcp,
        home_qpos=tuple(0.0 for _ in hinges),
        joint_limits=limits,
    )


class Kinematics:
    """基于 MuJoCo 模型的通用 N-DOF 运动学求解器。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        profile: RobotProfile | None = None,
        *,
        binding: RobotBinding | None = None,
    ) -> None:
        self.model = model
        self.profile = profile or _infer_fallback_profile(model)
        self.binding = binding
        self.data = mujoco.MjData(model)
        self._lock = threading.RLock()

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, self.profile.tcp_site)
        if self.site_id < 0:
            raise RuntimeError(f"模型缺少 TCP site: {self.profile.tcp_site}")

        self.joint_names: list[str] = list(self.profile.arm_joints)
        self.dof: int = len(self.joint_names)
        self.qpos_adr: dict[str, int] = {}
        self.dof_adr: dict[str, int] = {}
        lower_list: list[float] = []
        upper_list: list[float] = []
        vel_list: list[float] = []
        acc_list: list[float] = []

        for name in self.joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise RuntimeError(f"模型缺少关节 {name}")
            self.qpos_adr[name] = int(model.jnt_qposadr[jid])
            self.dof_adr[name] = int(model.jnt_dofadr[jid])
            if name in self.profile.joint_limits:
                lo, hi = self.profile.joint_limits[name]
            elif bool(model.jnt_limited[jid]):
                lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            else:
                lo, hi = -math.pi, math.pi
            lower_list.append(float(lo))
            upper_list.append(float(hi))
            vel_list.append(float(self.profile.vel_limits.get(name, 2.0)))
            acc_list.append(float(self.profile.acc_limits.get(name, 6.0)))

        self._qpos_idx = [self.qpos_adr[n] for n in self.joint_names]
        self._dof_cols = [self.dof_adr[n] for n in self.joint_names]
        self.lower = np.asarray(lower_list, dtype=np.float64)
        self.upper = np.asarray(upper_list, dtype=np.float64)
        self.vel_limits = np.asarray(vel_list, dtype=np.float64)
        self.acc_limits = np.asarray(acc_list, dtype=np.float64)
        self.home_qpos = np.clip(self.profile.default_home_qpos(), self.lower, self.upper)

        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self.max_reach = self._estimate_max_reach()
        self.seeds = self._build_seeds()

    def _estimate_max_reach(self) -> float:
        explicit = self.profile.geometry_meta.get("max_reach_m")
        if explicit is not None and float(explicit) > 0:
            return float(explicit)
        return self.profile._estimate_max_reach(self.model)

    def _build_seeds(self) -> list[np.ndarray]:
        if self.profile.ik_seeds:
            return [
                np.clip(np.asarray(s, dtype=np.float64).reshape(self.dof), self.lower, self.upper)
                for s in self.profile.ik_seeds
                if len(s) == self.dof
            ]
        mid = 0.5 * (self.lower + self.upper)
        span = self.upper - self.lower
        seeds = [
            self.home_qpos.copy(),
            mid.copy(),
            np.clip(self.home_qpos + 0.15 * span, self.lower, self.upper),
            np.clip(self.home_qpos - 0.15 * span, self.lower, self.upper),
        ]
        # 针对基座回转偏置提供左右两组启发种子
        if self.dof >= 3:
            s_left = self.home_qpos.copy()
            s_left[0] = float(np.clip(s_left[0] + 0.5, self.lower[0], self.upper[0]))
            s_right = self.home_qpos.copy()
            s_right[0] = float(np.clip(s_right[0] - 0.5, self.lower[0], self.upper[0]))
            seeds.extend([s_left, s_right])
        return seeds

    # ------------------------------------------------------------ 基础计算
    def _set_q(self, q: np.ndarray) -> None:
        for i, qadr in enumerate(self._qpos_idx):
            self.data.qpos[qadr] = float(q[i])
        self.data.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """正运动学：返回 TCP 世界位置 (3,) 与旋转矩阵 (3,3)。"""
        with self._lock:
            q_arr = np.asarray(q, dtype=np.float64).reshape(self.dof)
            self._set_q(q_arr)
            pos = np.array(self.data.site_xpos[self.site_id], dtype=np.float64)
            mat = np.array(self.data.site_xmat[self.site_id], dtype=np.float64).reshape(3, 3)
            return pos, mat

    def fk_full(self, q: np.ndarray) -> dict[str, Any]:
        with self._lock:
            q_arr = np.asarray(q, dtype=np.float64).reshape(self.dof)
            pos, mat = self.fk(q_arr)
            quat = mat_to_quat(mat)
            roll, pitch, yaw = quat_to_euler_xyz(quat)
            jac_pos, _jac_rot = self.jacobian(q_arr)
            jj = jac_pos @ jac_pos.T
            det = float(np.linalg.det(jj))
            manip = math.sqrt(max(0.0, det))
            raw_cond = float(np.linalg.cond(jac_pos)) if det > 1e-14 else 1e6
            cond = min(raw_cond, 1e6) if math.isfinite(raw_cond) else 1e6
            return {
                "q": [float(v) for v in q_arr],
                "pos": [float(v) for v in pos],
                "quat": [float(v) for v in quat],
                "euler": [roll, pitch, yaw],
                "manipulability": manip,
                "condition": cond,
            }

    def jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            self._set_q(np.asarray(q, dtype=np.float64).reshape(self.dof))
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            return self._jacp[:, self._dof_cols].copy(), self._jacr[:, self._dof_cols].copy()

    # ------------------------------------------------------------ 碰撞检查
    def sync_free_qpos(self, qpos: Sequence[float] | np.ndarray) -> None:
        """同步仿真器当前的完整 qpos（含物体自由关节与夹爪位置）到私有碰撞计算副本。"""
        arr = np.asarray(qpos, dtype=np.float64)
        with self._lock:
            if arr.size == self.model.nq:
                self.data.qpos[:] = arr

    def is_state_colliding(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        penetration_tol: float = -1e-4,
        include_obstacles: bool = True,
        include_table: bool = True,
        include_objects: bool = False,
        ignore_object_ids: Sequence[str] = (),
    ) -> bool:
        """在私有 MjData 上评估关节配置 q 是否发生机械臂-环境/障碍物/自碰撞（零干扰主仿真）。"""
        q_arr = np.asarray(q, dtype=np.float64).reshape(self.dof)
        ignore_set = set(ignore_object_ids)
        env_roles_list: list[str] = []
        if include_table:
            env_roles_list.extend(("table", "floor"))
        if include_obstacles:
            env_roles_list.append("obstacle")
        env_roles = tuple(env_roles_list)
        with self._lock:
            for i, qadr in enumerate(self._qpos_idx):
                self.data.qpos[qadr] = float(q_arr[i])
            self.data.qvel[:] = 0.0
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_collision(self.model, self.data)
            if self.data.ncon == 0:
                return False

            roles = self.binding.geom_roles if self.binding is not None else None
            geom_obj = self.binding.geom_object_id if self.binding is not None else {}
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                if float(c.dist) > penetration_tol:
                    continue
                if roles is None:
                    return True
                gid1, gid2 = int(c.geom1), int(c.geom2)
                r1 = roles.get(gid1, "decor")
                r2 = roles.get(gid2, "decor")
                arm1 = r1 in ("robot_arm", "robot_base")
                arm2 = r2 in ("robot_arm", "robot_base")
                grip1 = r1 == "robot_gripper"
                grip2 = r2 == "robot_gripper"
                env1 = r1 in env_roles
                env2 = r2 in env_roles
                if (arm1 and arm2) or ((arm1 or grip1) and env2) or ((arm2 or grip2) and env1):
                    return True
                if include_objects:
                    if (arm1 or grip1) and r2 == "object":
                        if geom_obj.get(gid2, "") not in ignore_set:
                            return True
                    if (arm2 or grip2) and r1 == "object":
                        if geom_obj.get(gid1, "") not in ignore_set:
                            return True
            return False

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
        nullspace_gain: float = 0.12,
    ) -> IKResult:
        """通用 N-DOF 阻尼最小二乘 IK（冗余臂自动带零空间次级任务投影）。"""
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        target_q: np.ndarray | None = None
        if target_quat is not None:
            target_q = quat_normalize(target_quat)
        elif target_euler is not None:
            te = np.asarray(target_euler, dtype=np.float64).reshape(3)
            target_q = euler_xyz_to_quat(float(te[0]), float(te[1]), float(te[2]))

        seeds: list[tuple[str, np.ndarray]] = []
        if q_seed is not None:
            seeds.append((
                "current",
                np.clip(np.asarray(q_seed, dtype=np.float64).reshape(self.dof), self.lower, self.upper),
            ))
        if use_seeds:
            for i, s in enumerate(self.seeds):
                seeds.append((f"seed{i}", np.clip(s, self.lower, self.upper)))
        if not seeds:
            seeds.append(("home", self.home_qpos.copy()))

        best: IKResult | None = None
        with self._lock:
            for seed_name, q0 in seeds:
                res = self._dls(
                    target_pos,
                    target_q,
                    q0,
                    max_iters=max_iters,
                    pos_tol=pos_tol,
                    rot_tol=rot_tol,
                    damping=damping,
                    orientation_weight=orientation_weight,
                    seed_name=seed_name,
                    nullspace_gain=nullspace_gain,
                )
                if best is None or (res.pos_error_m + res.rot_error_rad) < (
                    best.pos_error_m + best.rot_error_rad
                ):
                    best = res
                if res.ok:
                    return res
            assert best is not None
            if best.message == "":
                dist = float(np.linalg.norm(target_pos - self.fk(np.clip(best.q, self.lower, self.upper))[0]))
                best.message = f"IK 未收敛：末端距离目标还有 {dist * 1000:.1f} mm"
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
        nullspace_gain: float = 0.12,
    ) -> IKResult:
        q = q0.copy()
        singular = False
        iterations = 0
        rot_err_norm = 0.0
        damping_cur = damping
        stall = 0
        prev_comb = math.inf
        eye_n = np.eye(self.dof, dtype=np.float64)
        span = np.maximum(self.upper - self.lower, 1e-3)
        mid = 0.5 * (self.lower + self.upper)
        use_nullspace = (self.dof > 6) and (nullspace_gain > 0.0)

        def eval_q(qq: np.ndarray) -> tuple[float, float, float]:
            self._set_q(qq)
            cp = np.array(self.data.site_xpos[self.site_id], dtype=np.float64)
            cm = np.array(self.data.site_xmat[self.site_id], dtype=np.float64).reshape(3, 3)
            pe = float(np.linalg.norm(target_pos - cp))
            if target_q is None:
                return pe, 0.0, pe
            cq = mat_to_quat(cm)
            rvec = quat_error_rotvec(target_q, cq)
            re = float(np.linalg.norm(rvec))
            return pe, re, float(np.linalg.norm(np.concatenate([target_pos - cp, orientation_weight * rvec])))

        for it in range(max_iters):
            iterations = it + 1
            self._set_q(q)
            cur_pos = np.array(self.data.site_xpos[self.site_id], dtype=np.float64)
            cur_mat = np.array(self.data.site_xmat[self.site_id], dtype=np.float64).reshape(3, 3)
            pos_err = target_pos - cur_pos
            pos_err_norm = float(np.linalg.norm(pos_err))
            if target_q is not None:
                cur_q = mat_to_quat(cur_mat)
                rot_err_vec = quat_error_rotvec(target_q, cur_q)
                rot_err_norm = float(np.linalg.norm(rot_err_vec))
            else:
                rot_err_vec = np.zeros(3, dtype=np.float64)
                rot_err_norm = 0.0

            if pos_err_norm < pos_tol and (target_q is None or rot_err_norm < rot_tol):
                return IKResult(
                    True, q, pos_err_norm, rot_err_norm, iterations, singular,
                    "IK 收敛", True, seed_name,
                )

            comb_cur = float(
                np.linalg.norm(np.concatenate([pos_err, orientation_weight * rot_err_vec]))
                if target_q is not None
                else pos_err_norm
            )
            if prev_comb - comb_cur < 1e-6:
                stall += 1
                if it >= 12 and stall > 8:
                    break
            else:
                stall = 0
            prev_comb = comb_cur

            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            Jp = self._jacp[:, self._dof_cols]
            Jr = self._jacr[:, self._dof_cols]
            if target_q is None:
                J = Jp
                err = pos_err
            else:
                J = np.vstack([Jp, orientation_weight * Jr])
                err = np.concatenate([pos_err, orientation_weight * rot_err_vec])

            sv = np.linalg.svd(Jp, compute_uv=False)
            if float(sv[-1]) < 1e-3 and it == 0:
                singular = True

            JJt = J @ J.T + (damping_cur ** 2) * np.eye(J.shape[0], dtype=np.float64)
            try:
                J_pinv = J.T @ np.linalg.solve(JJt, np.eye(J.shape[0], dtype=np.float64))
            except np.linalg.LinAlgError:  # pragma: no cover
                J_pinv = J.T @ np.linalg.pinv(JJt)
            dq_vec = J_pinv @ err

            # 冗余机械臂零空间投影：Δq = J# e + (I - J# J) * k0 * (q_pref - q)
            if use_nullspace and self.dof > J.shape[0]:
                q_pref = 0.7 * self.home_qpos + 0.3 * mid
                grad = nullspace_gain * ((q_pref - q) / span)
                dq_null = (eye_n - J_pinv @ J) @ grad
                null_norm = float(np.linalg.norm(dq_null))
                if null_norm > 0.08:
                    dq_null *= 0.08 / null_norm
                dq_vec = dq_vec + dq_null

            step_norm = float(np.linalg.norm(dq_vec))
            max_step = 0.30
            if step_norm > max_step:
                dq_vec *= max_step / step_norm

            base_err = comb_cur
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
                damping_cur = min(damping_cur * 2.5, 1.0)
                if damping_cur >= 1.0:
                    break

        reachable = float(np.linalg.norm(target_pos)) <= self.max_reach * 1.02
        self._set_q(q)
        cur_pos = np.array(self.data.site_xpos[self.site_id], dtype=np.float64)
        pos_err_norm = float(np.linalg.norm(target_pos - cur_pos))
        if not reachable:
            msg = (
                f"目标超出机械臂工作空间：距基座 {np.linalg.norm(target_pos) * 1000:.0f} mm "
                f"> 最大臂展 {self.max_reach * 1000:.0f} mm"
            )
        elif singular:
            msg = f"IK 接近奇异位形（雅可比最小奇异值过小），末端误差 {pos_err_norm * 1000:.1f} mm"
        else:
            msg = f"IK 未收敛：末端误差 {pos_err_norm * 1000:.1f} mm（可能受关节限制约束）"
        return IKResult(
            False, q, pos_err_norm, rot_err_norm, iterations, singular, msg, reachable, seed_name
        )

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
        """在同一目标上尝试多个种子，返回“离 q_prev 最近”的收敛解。"""
        target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        tq: np.ndarray | None = None
        if target_quat is not None:
            tq = quat_normalize(target_quat)
        elif target_euler is not None:
            te = np.asarray(target_euler, dtype=np.float64).reshape(3)
            tq = euler_xyz_to_quat(float(te[0]), float(te[1]), float(te[2]))
        if q_prev is None:
            q_prev = self.seeds[0]
        q_prev = np.clip(np.asarray(q_prev, dtype=np.float64).reshape(self.dof), self.lower, self.upper)

        cand: list[tuple[str, np.ndarray]] = [("warm", q_prev)]
        for i, s in enumerate(self.seeds):
            cand.append((f"seed{i}", np.clip(s, self.lower, self.upper)))
        best_ok: IKResult | None = None
        best_cost = math.inf
        last: IKResult | None = None
        span = np.maximum(self.upper - self.lower, 1e-3)
        with self._lock:
            for name, q0 in cand:
                res = self._dls(
                    target_pos,
                    tq,
                    q0,
                    max_iters=max_iters,
                    pos_tol=pos_tol,
                    rot_tol=rot_tol,
                    damping=damping,
                    orientation_weight=orientation_weight,
                    seed_name=name,
                )
                last = res
                if not res.ok:
                    continue
                cost = float(np.linalg.norm((res.q - q_prev) / span))
                if cost < best_cost:
                    best_cost = cost
                    best_ok = res
            if best_ok is not None:
                return best_ok
            return (
                last
                if last is not None
                else IKResult(False, q_prev, math.inf, math.inf, 0, False, "IK 无可用种子", False, "none")
            )

    # -------------------------------------------------------------- 工具
    def joint_limits_ok(self, q: np.ndarray) -> bool:
        q_arr = np.asarray(q, dtype=np.float64).reshape(self.dof)
        return bool(np.all(q_arr >= self.lower - 1e-6) and np.all(q_arr <= self.upper + 1e-6))

    def clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64).reshape(self.dof), self.lower, self.upper)

    def max_travel_time(self, q_from, q_to, acc_scale: float = 1.0) -> float:
        """按关节速度限制估算运动时间（供轨迹规划与超时判断）。"""
        dq = np.abs(
            np.asarray(q_to, dtype=np.float64).reshape(self.dof)
            - np.asarray(q_from, dtype=np.float64).reshape(self.dof)
        )
        fastest = 0.0
        for i in range(self.dof):
            vmax = float(self.vel_limits[i]) * acc_scale
            if dq[i] < 1e-9:
                continue
            t = dq[i] / max(vmax, 1e-6) * 1.8 + 0.15
            fastest = max(fastest, t)
        return float(max(fastest, 0.4))
