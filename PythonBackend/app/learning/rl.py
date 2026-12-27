"""真实可训练的 PPO 强化学习模块（MuJoCo 真实物理 + 纯 PyTorch，CPU）。

本模块提供完整的强化学习闭环，供具身智能实验室使用：

1. :class:`RLEnv` —— 在真实 MuJoCo 物理上运行的任务环境（``reach`` / ``push``），
   直接自建 ``Simulator(..., realtime=False)`` 并按控制周期写执行器目标，
   **不使用任何解析式假物理**，也不依赖实时线程（比 :class:`SimulationEngine` 快得多）。
2. :class:`ActorCritic` / :class:`PPO` —— 纯 PyTorch 的 Actor-Critic 与标准 PPO 更新
   （GAE、clip、entropy、value loss、梯度裁剪）。
3. :class:`RLTrainer` —— 后台线程训练器，支持 ``start()`` / ``status()`` / ``stop()`` /
   ``result()``，每个 update 落盘日志，训练结束用训练后的策略真跑 ``eval_episodes`` 回合评估。
4. :class:`PolicyRunner` / :func:`load_policy` —— 加载 ``.pt`` 模型做确定性推理
   （输出 6 维关节目标增量，范围 [-1, 1]）。

环境设计
--------
动作：6 维连续动作 ``a``，映射为关节目标增量::

    q_target = prev_target + clip((q + clip(a,-1,1) * 0.08) - prev_target, -slew, +slew)

然后直接写 ``data.ctrl[:6] = q_target``（执行器顺序 aJ1..aJ6），每个控制周期推进
5 个物理步（``physics_dt=0.002`` → 0.01 s / 步，即 ``control_hz=100``）。

- ``reach``：每回合随机采样工作空间前方目标（x∈[0.25,0.55], y∈[-0.25,0.25],
  z∈[0.10,0.30]，用真实 MuJoCo 阻尼最小二乘 IK 校验可达、且高于桌面 5 cm 以上）。
  obs = ``q(6) + qd(6) + tcp_pos(3) + target(3) + gripper(1)`` = 19 维。
  reward = ``100 * (上一距离 - 当前距离)`` + 成功终止奖励；成功阈值 1.5 cm，
  每回合最多 200 步，超时算失败。
- ``push``：把台上的立方体推到目标区。obs = 上述 19 维（target 取目标区中心）
  再追加 ``物体位置(3) + 目标区中心(3)`` = 25 维；reward 用物体到目标区的
  平面距离缩短量，成功阈值 3 cm。每回合重采样物体与目标区（重建 MJCF 场景，
  保证不穿模）。

单位：米 / 弧度 / 秒。所有数值都来自 MuJoCo 的 ``data``，没有手工伪造的状态。
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np
import torch
from torch import nn

from ..config import SETTINGS, LOG_DIR, MODEL_DIR
from ..kinematics.kinematics import Kinematics
from ..simulation.math3d import euler_xyz_to_quat, mat_to_quat, quat_error_rotvec
from ..simulation.model_builder import FINGER_CLOSED, JOINT_LIMITS_RAD, JOINT_NAMES
from ..simulation.scene import ObjectSpec, SceneSpec, ZoneSpec
from ..simulation.simulator import HOME_QPOS, MAX_CTRL_STEP, Simulator

logger = logging.getLogger(__name__)

__all__ = [
    "RLEnv",
    "RunningMeanStd",
    "ActorCritic",
    "PPO",
    "RLTrainer",
    "PolicyRunner",
    "load_policy",
    "observation_from_snapshot",
    "evaluate_policy",
    "ee_delta_joint_target",
    "OBS_DIM",
    "ACT_DIM",
    "ACTION_MODES",
    "OBS_VERSIONS",
    "RECOMMENDED_CONFIG",
    "RECOMMENDED_CONFIGS",
]

# ---------------------------------------------------------------- 物理/任务常量
ACTION_SCALE_RAD = 0.08     # 每控制周期关节目标增量上限（rad）
CONTROL_HZ = 100.0          # 与现有仿真一致的 100 Hz 控制
PHYSICS_DT = 0.002          # MuJoCo 物理步长（秒）
DECIMATION = 5              # 每个控制周期 5 个物理步 = 0.01 s
MAX_EPISODE_STEPS = 200     # 每回合最多 200 个控制步 = 2 s 仿真时间
REACH_SUCCESS_M = 0.015     # reach 成功阈值 1.5 cm
PUSH_SUCCESS_M = 0.03       # push 成功阈值 3 cm
REWARD_SCALE = 100.0        # 距离差奖励倍率（契约值）
SUCCESS_BONUS = 10.0        # 成功终止奖励

GRIPPER_OPEN_M = FINGER_CLOSED * 2.0  # 两指总开口 0.056 m

OBS_DIM: dict[str, int] = {"reach": 19, "push": 25}
ACT_DIM = 6
ACTION_MODES: tuple[str, ...] = ("joint_delta", "ee_delta")
OBS_VERSIONS: tuple[str, ...] = ("v1", "v2")
PUSH_SHAPING_MODES: tuple[str, ...] = ("v1", "behind_3d")

_DOWN_QUAT = euler_xyz_to_quat(math.pi, 0.0, math.pi)
EE_WORKSPACE_LOW = (0.18, -0.28, 0.046)
EE_WORKSPACE_HIGH = (0.56, 0.28, 0.105)
DEFAULT_PUSH_BEHIND_OFFSET = 0.032
DEFAULT_PUSH_HEIGHT_M = 0.052

JOINT_LOW = np.array([JOINT_LIMITS_RAD[n][0] for n in JOINT_NAMES], dtype=np.float64)
JOINT_HIGH = np.array([JOINT_LIMITS_RAD[n][1] for n in JOINT_NAMES], dtype=np.float64)

REACH_TARGET_LOW = np.array([0.25, -0.25, 0.10], dtype=np.float64)
REACH_TARGET_HIGH = np.array([0.55, 0.25, 0.30], dtype=np.float64)

# push 的物体/目标区采样范围（均位于实验台上方）
PUSH_OBJECT_LOW = np.array([0.30, -0.18], dtype=np.float64)
PUSH_OBJECT_HIGH = np.array([0.48, 0.18], dtype=np.float64)
PUSH_GOAL_LOW = np.array([0.24, -0.24], dtype=np.float64)
PUSH_GOAL_HIGH = np.array([0.52, 0.24], dtype=np.float64)
PUSH_MIN_OBJECT_GOAL_DIST = 0.10
PUSH_GOAL_RADIUS = 0.05

# 环境配置默认值（均可通过 RLEnv(config=...) / RLTrainer(config={"env": ...}) 覆盖）
DEFAULT_ENV_CONFIG: dict[str, Any] = {
    "max_episode_steps": MAX_EPISODE_STEPS,
    "action_mode": "joint_delta",   # "joint_delta"(6维关节增量) | "ee_delta"(3维TCP增量→雅可比DLS映射到6轴)
    "obs_version": "v1",            # "v1"(经典绝对观测) | "v2"(相对向量观测，保持 19/25 维)
    "action_repeat": 1,             # 每策略步对应的 100 Hz 控制子步数（1=100 Hz, 4=25 Hz）
    "action_scale": ACTION_SCALE_RAD,
    "ee_action_scale": 0.025,       # ee_delta 模式每策略步 TCP 位移上限（米）
    "ee_damping": 0.04,             # ee_delta 阻尼最小二乘阻尼系数
    "ee_rot_weight": 0.4,           # ee_delta 姿态保持权重
    "ee_rot_gain": 0.6,             # ee_delta 姿态纠偏增益
    "ee_workspace_low": EE_WORKSPACE_LOW,
    "ee_workspace_high": EE_WORKSPACE_HIGH,
    "slew_limit": float(MAX_CTRL_STEP),
    "reward_scale": REWARD_SCALE,
    "success_bonus": SUCCESS_BONUS,
    "step_penalty": 0.0,
    "reach_success_m": REACH_SUCCESS_M,
    "push_success_m": PUSH_SUCCESS_M,
    "reach_target_low": tuple(REACH_TARGET_LOW.tolist()),
    "reach_target_high": tuple(REACH_TARGET_HIGH.tolist()),
    "min_initial_distance": 0.05,
    "start_joint_noise": 0.0,
    "push_object_low": tuple(PUSH_OBJECT_LOW.tolist()),
    "push_object_high": tuple(PUSH_OBJECT_HIGH.tolist()),
    "push_goal_low": tuple(PUSH_GOAL_LOW.tolist()),
    "push_goal_high": tuple(PUSH_GOAL_HIGH.tolist()),
    "push_min_object_goal_dist": PUSH_MIN_OBJECT_GOAL_DIST,
    "push_goal_radius": PUSH_GOAL_RADIUS,
    "push_shaping_mode": "v1",      # "v1"(旧2D) | "behind_3d"(3D 背后推点势能塑形)
    "push_behind_offset": DEFAULT_PUSH_BEHIND_OFFSET,  # 背后推点距物体中心距离（米，紧贴背面无势垒）
    "push_height_m": DEFAULT_PUSH_HEIGHT_M,            # 推物 TCP 高度（米，指尖离桌面约 15 mm）
    "push_approach_weight": 0.45,   # 3D 接近背后推点的势能塑形权重
    "push_dist_penalty": 0.6,       # 防悬停每步距离惩罚系数（按物体到目标区距离计）
}

# PPO / 训练器配置默认值（契约：n_steps=1024、gamma=0.99、gae_lambda=0.95、clip=0.2、
# epochs=4、minibatch=256、lr=3e-4、entropy_coef=0.01、value_coef=0.5、梯度裁剪 0.5）
DEFAULT_CONFIG: dict[str, Any] = {
    "total_updates": 40,
    "steps_per_update": 1024,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_coef": 0.2,
    "epochs": 4,
    "minibatch_size": 256,
    "lr": 3e-4,
    "lr_final_scale": 1.0,  # 学习率线性退火到 lr*lr_final_scale（1.0 表示不退火）
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "hidden": (128, 64),
    "log_std_init": -0.5,
    "normalize_obs": False,
    "obs_clip": 10.0,
    "device": "cpu",
    "eval_episodes": 10,
    "eval_seed": None,
    "model_dir": None,
    "log_dir": None,
    "env": None,
}

POLICY_FORMAT = "eai_ppo_policy"
POLICY_FORMAT_VERSION = 2
SUPPORTED_POLICY_VERSIONS = (1, 2)

#: 分任务推荐训练配置（均在真实 MuJoCo + CPU 上经固定双种子实测验证）。
#: 默认 DEFAULT_CONFIG 保持契约默认值，由调用方或 Laboratory.rl_start 按任务选用。
RECOMMENDED_CONFIGS: dict[str, dict[str, Any]] = {
    "reach": {
        "total_updates": 300,
        "steps_per_update": 1024,
        "lr": 5e-4,
        "lr_final_scale": 0.1,
        "entropy_coef": 0.005,
        "hidden": (128, 64),
        "normalize_obs": True,
        "eval_episodes": 20,
        "eval_seed": 1000,
        "env": {
            "action_mode": "joint_delta",
            "obs_version": "v2",
            "action_repeat": 1,
            "max_episode_steps": 300,
            "reach_success_m": 0.02,
            "success_bonus": 20.0,
            "min_initial_distance": 0.03,
        },
    },
    "push": {
        "total_updates": 250,
        "steps_per_update": 1024,
        "epochs": 8,
        "minibatch_size": 128,
        "lr": 4e-4,
        "lr_final_scale": 0.05,
        "entropy_coef": 0.003,
        "hidden": (128, 128),
        "normalize_obs": True,
        "eval_episodes": 20,
        "eval_seed": 2000,
        "env": {
            "action_mode": "ee_delta",
            "obs_version": "v2",
            "push_shaping_mode": "behind_3d",
            "action_repeat": 3,
            "max_episode_steps": 120,
            "ee_action_scale": 0.022,
            "ee_workspace_low": EE_WORKSPACE_LOW,
            "ee_workspace_high": EE_WORKSPACE_HIGH,
            "push_success_m": 0.03,
            "success_bonus": 40.0,
            "reward_scale": 100.0,
            "push_approach_weight": 0.45,
            "push_behind_offset": DEFAULT_PUSH_BEHIND_OFFSET,
            "push_height_m": DEFAULT_PUSH_HEIGHT_M,
            "push_dist_penalty": 0.6,
            "step_penalty": 0.02,
        },
    },
}

#: 向后兼容别名（指向 reach 推荐配置）
RECOMMENDED_CONFIG: dict[str, Any] = RECOMMENDED_CONFIGS["reach"]


# --------------------------------------------------------------------- 工具
def _to_builtin(value: Any) -> Any:
    """把 numpy / tuple / Path / torch 标量等转换为可 JSON / torch.save 的安全类型。"""
    if value is None or isinstance(value, (bool, str)):
        return value if not isinstance(value, str) else str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, np.generic):
        return _to_builtin(value.item())
    if isinstance(value, np.ndarray):
        return [_to_builtin(v) for v in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return _to_builtin(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_builtin(v) for v in value]
    raise TypeError(f"无法序列化的类型: {type(value).__name__}")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须是整数，实际为 {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} 必须为正整数，实际为 {value}")
    return int(value)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是数值，实际为 {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值，实际为 {value!r}")
    return number


# ============================================================ 在线观测归一化
class RunningMeanStd:
    """Welford/Chan 在线均值方差统计与观测归一化器（可 JSON/torch 序列化）。"""

    def __init__(
        self,
        shape: Sequence[int],
        *,
        clip: float = 10.0,
        epsilon: float = 1e-8,
    ) -> None:
        shp = tuple(int(v) for v in shape)
        if not shp or any(v <= 0 for v in shp):
            raise ValueError(f"shape 必须是正整数元组，实际为 {shape!r}")
        self.shape = shp
        self.mean = np.zeros(shp, dtype=np.float64)
        self.var = np.ones(shp, dtype=np.float64)
        self.count = 1e-4
        self.clip = float(clip)
        self.epsilon = float(epsilon)

    def update(self, x: Any) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.shape):
            arr = arr.reshape((1,) + self.shape)
        elif arr.shape[1:] != self.shape:
            raise ValueError(f"输入形状 {arr.shape} 与统计形状 {self.shape} 不匹配")
        if arr.shape[0] == 0:
            return
        if not np.isfinite(arr).all():
            raise ValueError("RunningMeanStd.update 收到 NaN/Inf")
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = float(arr.shape[0])
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: float
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-12)
        self.count = tot_count

    def normalize(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        std = np.sqrt(self.var + self.epsilon)
        norm = (arr - self.mean) / std
        if self.clip > 0.0:
            norm = np.clip(norm, -self.clip, self.clip)
        return norm.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": [int(v) for v in self.shape],
            "mean": [float(v) for v in self.mean.reshape(-1)],
            "var": [float(v) for v in self.var.reshape(-1)],
            "count": float(self.count),
            "clip": float(self.clip),
            "epsilon": float(self.epsilon),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RunningMeanStd":
        if not isinstance(payload, dict):
            raise ValueError("obs_rms 必须是字典")
        shape = tuple(int(v) for v in payload["shape"])
        inst = cls(
            shape,
            clip=float(payload.get("clip", 10.0)),
            epsilon=float(payload.get("epsilon", 1e-8)),
        )
        inst.mean = np.asarray(payload["mean"], dtype=np.float64).reshape(shape)
        inst.var = np.maximum(np.asarray(payload["var"], dtype=np.float64).reshape(shape), 1e-12)
        inst.count = max(float(payload.get("count", 1.0)), 1e-4)
        return inst


def _push_v2_geometry(
    tcp: np.ndarray,
    obj: np.ndarray,
    goal: np.ndarray,
    behind_offset: float = DEFAULT_PUSH_BEHIND_OFFSET,
    push_height_m: float = DEFAULT_PUSH_HEIGHT_M,
) -> tuple[np.ndarray, np.ndarray, float]:
    """计算 push v2 观测与塑形共用的几何特征：(behind_point_3d, push_dir_xy, signed_along)。"""
    vec = goal[:2] - obj[:2]
    dist = float(np.linalg.norm(vec))
    u = (vec / dist) if dist > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
    p_behind = np.array(
        [obj[0] - u[0] * behind_offset, obj[1] - u[1] * behind_offset, push_height_m],
        dtype=np.float64,
    )
    along = float(np.dot(tcp[:2] - obj[:2], u))
    return p_behind, u, along


def ee_delta_joint_target(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tcp_site_id: int,
    qpos_adr: np.ndarray,
    dof_adr: np.ndarray,
    target_tcp: np.ndarray,
    *,
    slew_limit: float = float(MAX_CTRL_STEP),
    damping: float = 0.04,
    rot_weight: float = 0.4,
    rot_gain: float = 0.6,
    target_quat: np.ndarray = _DOWN_QUAT,
    jacp: np.ndarray | None = None,
    jacr: np.ndarray | None = None,
) -> np.ndarray:
    """用真实 MuJoCo 雅可比阻尼最小二乘（6D DLS）把 TCP 目标位置映射到 6 轴执行器目标。

    同时约束末端位置与垂直向下姿态，并保留有界重力补偿偏置，防止静悬下沉与接触积分饱和。
    """
    jp_buf = jacp if jacp is not None else np.zeros((3, model.nv), dtype=np.float64)
    jr_buf = jacr if jacr is not None else np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jp_buf, jr_buf, tcp_site_id)
    Jp = jp_buf[:, dof_adr]
    Jr = jr_buf[:, dof_adr]

    cur_tcp = np.asarray(data.site_xpos[tcp_site_id], dtype=np.float64)
    cur_mat = np.asarray(data.site_xmat[tcp_site_id], dtype=np.float64).reshape(3, 3)
    dp = np.asarray(target_tcp, dtype=np.float64).reshape(3) - cur_tcp
    rot_err = quat_error_rotvec(target_quat, mat_to_quat(cur_mat))
    rot_norm = float(np.linalg.norm(rot_err))
    if rot_norm > 0.35:
        rot_err = rot_err * (0.35 / rot_norm)

    J = np.vstack([Jp, rot_weight * Jr])
    err = np.concatenate([dp, (rot_weight * rot_gain) * rot_err])
    A = J @ J.T + (damping * damping) * np.eye(6, dtype=np.float64)
    dq = J.T @ np.linalg.solve(A, err)

    q = np.asarray(data.qpos[qpos_adr], dtype=np.float64)
    prev_target = np.asarray(data.ctrl[:ACT_DIM], dtype=np.float64)
    # 保留有界重力补偿偏移（±0.06 rad），避免零动作下沉同时防止接触时目标积分发散
    q_ref = q + np.clip(prev_target - q, -0.06, 0.06)
    desired = q_ref + dq
    q_target = prev_target + np.clip(desired - prev_target, -slew_limit, slew_limit)
    return np.clip(q_target, JOINT_LOW, JOINT_HIGH)


# ===================================================================== 环境
class RLEnv:
    """真实 MuJoCo 物理上的任务环境（gym 风格：``reset() -> obs``、``step(a) -> (obs, r, done, info)``）。

    参数
    ----
    task: ``"reach"`` 或 ``"push"``。
    config: 环境参数覆盖（见 :data:`DEFAULT_ENV_CONFIG`）。
    seed: 随机数种子（目标/物体采样与初始关节噪声都只来自这个 RNG）。
    """

    def __init__(self, task: str = "reach", config: dict[str, Any] | None = None, seed: int = 0) -> None:
        if task not in OBS_DIM:
            raise ValueError(f"未知任务 {task!r}，只支持 {sorted(OBS_DIM)}")
        if config is not None and not isinstance(config, dict):
            raise TypeError(f"config 必须是 dict 或 None，实际为 {type(config).__name__}")

        self.task = str(task)
        self.config = self._validate_config(config)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.action_mode = str(self.config["action_mode"])
        self.obs_version = str(self.config["obs_version"])
        self.push_shaping_mode = str(self.config["push_shaping_mode"])
        self.action_repeat = int(self.config["action_repeat"])
        self.obs_dim = int(OBS_DIM[self.task])
        self.act_dim = 3 if self.action_mode == "ee_delta" else int(ACT_DIM)
        self.max_episode_steps = int(self.config["max_episode_steps"])
        self.action_scale = float(self.config["action_scale"])
        self.ee_action_scale = float(self.config["ee_action_scale"])
        self.ee_damping = float(self.config["ee_damping"])
        self.ee_rot_weight = float(self.config["ee_rot_weight"])
        self.ee_rot_gain = float(self.config["ee_rot_gain"])
        self.ee_workspace_low = np.asarray(self.config["ee_workspace_low"], dtype=np.float64)
        self.ee_workspace_high = np.asarray(self.config["ee_workspace_high"], dtype=np.float64)
        self.slew_limit = float(self.config["slew_limit"])
        self.reward_scale = float(self.config["reward_scale"])
        self.success_bonus = float(self.config["success_bonus"])
        self.step_penalty = float(self.config["step_penalty"])

        self.sim: Simulator
        self.kin: Kinematics
        self._qpos_adr: np.ndarray = np.zeros(0, dtype=np.int64)
        self._dof_adr: np.ndarray = np.zeros(0, dtype=np.int64)
        self._grip_qpos_adr: tuple[int, int] = (0, 0)
        self._grip_dof_adr: tuple[int, int] = (0, 0)
        self._tcp_site: int = 0
        self._obj_qpos_adr: int = -1
        self._object_id: str | None = None
        self._jacp: np.ndarray = np.zeros((3, 0), dtype=np.float64)
        self._jacr: np.ndarray = np.zeros((3, 0), dtype=np.float64)

        self.target = np.zeros(3, dtype=np.float64)   # reach: TCP 目标；push: 目标区中心
        self.goal = np.zeros(3, dtype=np.float64)     # push: 目标区中心（绝对坐标）
        self.episode_steps = 0
        self.total_steps = 0
        self.episodes = 0
        self._prev_dist = 0.0
        self._prev_tcp_obj = 0.0
        self._prev_tcp_behind = 0.0
        self.last_info: dict[str, Any] = {}

        self._build_sim()

    # -------------------------------------------------------------- 构造
    @staticmethod
    def _validate_config(config: dict[str, Any] | None) -> dict[str, Any]:
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise TypeError(f"config 必须是 dict 或 None，实际为 {type(config).__name__}")
        cfg = dict(DEFAULT_ENV_CONFIG)
        cfg.update(config)
        cfg["max_episode_steps"] = _positive_int(cfg["max_episode_steps"], "max_episode_steps")
        cfg["action_repeat"] = _positive_int(cfg["action_repeat"], "action_repeat")
        action_mode = str(cfg["action_mode"])
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode 必须是 {ACTION_MODES} 之一，实际为 {action_mode!r}")
        cfg["action_mode"] = action_mode
        obs_version = str(cfg["obs_version"])
        if obs_version not in OBS_VERSIONS:
            raise ValueError(f"obs_version 必须是 {OBS_VERSIONS} 之一，实际为 {obs_version!r}")
        cfg["obs_version"] = obs_version
        shaping = str(cfg["push_shaping_mode"])
        if shaping not in PUSH_SHAPING_MODES:
            raise ValueError(f"push_shaping_mode 必须是 {PUSH_SHAPING_MODES} 之一，实际为 {shaping!r}")
        cfg["push_shaping_mode"] = shaping
        for key in ("action_scale", "ee_action_scale", "ee_damping", "ee_rot_weight", "ee_rot_gain",
                    "slew_limit", "reward_scale", "success_bonus", "step_penalty",
                    "reach_success_m", "push_success_m", "min_initial_distance",
                    "start_joint_noise", "push_min_object_goal_dist", "push_goal_radius",
                    "push_behind_offset", "push_height_m", "push_approach_weight",
                    "push_dist_penalty"):
            cfg[key] = _finite_float(cfg[key], key)
            if cfg[key] < 0:
                raise ValueError(f"{key} 不能为负数，实际为 {cfg[key]}")
        if cfg["action_scale"] <= 0:
            raise ValueError("action_scale 必须为正数")
        if cfg["ee_action_scale"] <= 0:
            raise ValueError("ee_action_scale 必须为正数")
        if cfg["ee_damping"] <= 0:
            raise ValueError("ee_damping 必须为正数")
        if cfg["reward_scale"] <= 0:
            raise ValueError("reward_scale 必须为正数")
        for lo_key, hi_key in (
            ("reach_target_low", "reach_target_high"),
            ("ee_workspace_low", "ee_workspace_high"),
            ("push_object_low", "push_object_high"),
            ("push_goal_low", "push_goal_high"),
        ):
            lo = np.asarray(cfg[lo_key], dtype=np.float64).reshape(-1)
            hi = np.asarray(cfg[hi_key], dtype=np.float64).reshape(-1)
            if lo.shape != hi.shape or lo.size not in (2, 3) or np.any(lo > hi):
                raise ValueError(f"{lo_key}/{hi_key} 非法：{cfg[lo_key]!r} / {cfg[hi_key]!r}")
            cfg[lo_key] = tuple(float(v) for v in lo)
            cfg[hi_key] = tuple(float(v) for v in hi)
        return cfg

    def _make_scene(self) -> SceneSpec:
        if self.task != "push":
            return SceneSpec(name="rl_reach")
        obj_xy, goal_xy = self._sample_push_setup()
        self.target = np.array([goal_xy[0], goal_xy[1], 0.0], dtype=np.float64)
        self.goal = self.target.copy()
        obj = ObjectSpec(
            name="push_cube", kind="cube", color="red",
            pos=(float(obj_xy[0]), float(obj_xy[1]), 0.020), size=0.040, mass_kg=0.06,
        )
        zone = ZoneSpec(name="push_goal", pos=(float(goal_xy[0]), float(goal_xy[1]), 0.0015),
                        radius=self.config["push_goal_radius"])
        return SceneSpec(name="rl_push", objects=[obj], zones=[zone])

    def _sample_push_setup(self) -> tuple[np.ndarray, np.ndarray]:
        lo_o = np.asarray(self.config["push_object_low"])
        hi_o = np.asarray(self.config["push_object_high"])
        lo_g = np.asarray(self.config["push_goal_low"])
        hi_g = np.asarray(self.config["push_goal_high"])
        min_dist = float(self.config["push_min_object_goal_dist"])
        last: tuple[np.ndarray, np.ndarray] | None = None
        for _ in range(200):
            obj = self.rng.uniform(lo_o, hi_o)
            goal = self.rng.uniform(lo_g, hi_g)
            # 避开机械臂 HOME 姿态下夹爪投影区（约 x=0.36, y=0.0），避免初始生成穿模
            if abs(float(obj[0]) - 0.364) < 0.075 and abs(float(obj[1])) < 0.075:
                continue
            last = (obj, goal)
            if float(np.linalg.norm(goal - obj)) >= min_dist:
                return obj, goal
        assert last is not None
        return last

    def _build_sim(self) -> None:
        scene = self._make_scene()
        self.sim = Simulator(
            scene,
            control_hz=CONTROL_HZ,
            physics_dt=PHYSICS_DT,
            realtime=False,
        )
        self.kin = Kinematics(self.sim.model)
        self._refresh_index(scene)

    def _refresh_index(self, scene: SceneSpec | None = None) -> None:
        """缓存关节/执行器/site 的索引。push 重建场景后必须刷新。"""
        model = self.sim.model
        qpos_adr = []
        dof_adr = []
        for name in JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise RuntimeError(f"模型缺少关节 {name}")
            qpos_adr.append(int(model.jnt_qposadr[jid]))
            dof_adr.append(int(model.jnt_dofadr[jid]))
        self._qpos_adr = np.asarray(qpos_adr, dtype=np.int64)
        self._dof_adr = np.asarray(dof_adr, dtype=np.int64)
        fl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_left")
        fr_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_right")
        self._grip_qpos_adr = (int(model.jnt_qposadr[fl_id]), int(model.jnt_qposadr[fr_id]))
        self._grip_dof_adr = (int(model.jnt_dofadr[fl_id]), int(model.jnt_dofadr[fr_id]))
        self._tcp_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp"))
        if self._tcp_site < 0:
            raise RuntimeError("模型缺少 TCP site")
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        scene = scene if scene is not None else self.sim.scene
        self._obj_qpos_adr = -1
        self._object_id = None
        if scene.objects:
            obj = scene.objects[0]
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"free_{obj.object_id}")
            if jid < 0:
                raise RuntimeError(f"物体 {obj.name} 缺少 free joint")
            self._obj_qpos_adr = int(model.jnt_qposadr[jid])
            self._object_id = obj.object_id

    # -------------------------------------------------------------- 观测
    def _tcp_position(self) -> np.ndarray:
        return np.array(self.sim.data.site_xpos[self._tcp_site], dtype=np.float64)

    def _object_position(self) -> np.ndarray:
        if self._obj_qpos_adr < 0:
            raise RuntimeError("当前场景没有可追踪的物体")
        adr = self._obj_qpos_adr
        return np.array(self.sim.data.qpos[adr:adr + 3], dtype=np.float64)

    def _distance(self) -> float:
        tcp = self._tcp_position()
        if self.task == "reach":
            return float(np.linalg.norm(tcp - self.target))
        obj = self._object_position()
        return float(np.linalg.norm(obj[:2] - self.goal[:2]))

    def _push_behind_point(self, obj_pos: np.ndarray | None = None) -> np.ndarray:
        """计算位于物体背向目标一侧的 3D 推点，用于 behind_3d 势能塑形。"""
        obj = obj_pos if obj_pos is not None else self._object_position()
        vec = self.goal[:2] - obj[:2]
        dist = float(np.linalg.norm(vec))
        if dist > 1e-6:
            u = vec / dist
        else:
            u = np.array([1.0, 0.0], dtype=np.float64)
        offset = float(self.config["push_behind_offset"])
        push_z = float(self.config["push_height_m"])
        return np.array(
            [obj[0] - u[0] * offset, obj[1] - u[1] * offset, push_z],
            dtype=np.float64,
        )

    def _set_fingers_synced(self, opening_m: float) -> None:
        """同步夹爪 qpos / qvel / ctrl 并刷新正运动学，消除 reset 初期夹爪猛合冲击。"""
        data = self.sim.data
        finger_pos = float(np.clip(FINGER_CLOSED - 0.5 * float(opening_m), 0.0, FINGER_CLOSED))
        data.qpos[self._grip_qpos_adr[0]] = finger_pos
        data.qpos[self._grip_qpos_adr[1]] = finger_pos
        data.qvel[self._grip_dof_adr[0]] = 0.0
        data.qvel[self._grip_dof_adr[1]] = 0.0
        data.ctrl[ACT_DIM] = finger_pos
        data.ctrl[ACT_DIM + 1] = finger_pos
        mujoco.mj_forward(self.sim.model, data)

    def observation(self) -> np.ndarray:
        """按契约顺序拼出当前观测（float32，v1 绝对观测 / v2 相对向量观测均保持 19/25 维）。"""
        data = self.sim.data
        q = np.asarray(data.qpos[self._qpos_adr], dtype=np.float64)
        qd = np.asarray(data.qvel[self._dof_adr], dtype=np.float64)
        tcp = self._tcp_position()
        left = float(data.qpos[self._grip_qpos_adr[0]])
        right = float(data.qpos[self._grip_qpos_adr[1]])
        opening = (FINGER_CLOSED - 0.5 * (left + right)) * 2.0
        grip = float(np.clip(opening / GRIPPER_OPEN_M, 0.0, 1.0))
        grip_arr = np.array([grip], dtype=np.float64)

        if self.obs_version == "v2":
            if self.task == "push":
                obj = self._object_position()
                p_behind, u_xy, along = _push_v2_geometry(
                    tcp,
                    obj,
                    self.goal,
                    behind_offset=float(self.config["push_behind_offset"]),
                    push_height_m=float(self.config["push_height_m"]),
                )
                parts = [
                    q,
                    tcp,
                    obj,
                    obj - tcp,
                    self.goal - obj,
                    p_behind - tcp,
                    u_xy,
                    np.array([along], dtype=np.float64),
                    grip_arr,
                ]
            else:
                parts = [q, qd, tcp, self.target - tcp, grip_arr]
        else:
            parts = [q, qd, tcp, self.target, grip_arr]
            if self.task == "push":
                parts.append(self._object_position())
                parts.append(self.goal)

        obs = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts])
        if obs.shape != (self.obs_dim,):
            raise RuntimeError(f"观测维度 {obs.shape} 与任务 {self.task} 的 {self.obs_dim} 不一致")
        if not np.isfinite(obs).all():
            raise RuntimeError("观测出现 NaN/Inf（MuJoCo 状态异常）")
        return obs.astype(np.float32, copy=False)

    def _sync_ctrl_to_state(self) -> None:
        """把执行器目标对齐到当前关节位置，避免 reset 后的位置阶跃。"""
        data = self.sim.data
        for i in range(ACT_DIM):
            data.ctrl[i] = float(data.qpos[self._qpos_adr[i]])
        data.ctrl[ACT_DIM] = float(data.qpos[self._grip_qpos_adr[0]])
        data.ctrl[ACT_DIM + 1] = float(data.qpos[self._grip_qpos_adr[1]])

    # -------------------------------------------------------------- 回合
    def _sample_reachable_target(self) -> np.ndarray:
        """随机采样工作空间前方目标，并用真实 MuJoCo IK 校验可达性。"""
        tcp_home = self.kin.fk(HOME_QPOS)[0]
        lo = np.asarray(self.config["reach_target_low"])
        hi = np.asarray(self.config["reach_target_high"])
        min_dist = float(self.config["min_initial_distance"])
        for _ in range(300):
            p = self.rng.uniform(lo, hi)
            if p[2] < 0.05:  # 桌面上方至少 5 cm
                continue
            if float(np.linalg.norm(p - tcp_home)) < min_dist:
                continue
            result = self.kin.ik(p, q_seed=HOME_QPOS, pos_tol=3e-3, max_iters=160)
            if result.ok:
                return p
        logger.warning("目标采样连续失败，退回固定可达点 (0.40, 0.00, 0.18)")
        return np.array([0.40, 0.00, 0.18], dtype=np.float64)

    def reset(self, seed: int | None = None) -> np.ndarray:
        """开始新回合：重置物理状态、重采样目标，返回初始观测。"""
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed)

        if self.task == "push":
            # 零重编译热重置：直接更新物体 freejoint 位姿与目标区位置，避免每回合重编译 MJCF
            obj_xy, goal_xy = self._sample_push_setup()
            self.target = np.array([goal_xy[0], goal_xy[1], 0.0], dtype=np.float64)
            self.goal = self.target.copy()
            self.sim.reset(keep_objects=True)
            assert self._object_id is not None
            self.sim.set_object_pose(
                self._object_id,
                (float(obj_xy[0]), float(obj_xy[1]), 0.020),
            )
            self.sim.update_zone(
                0,
                (float(goal_xy[0]), float(goal_xy[1]), 0.0015),
                radius=self.config["push_goal_radius"],
            )
            # push 时同步闭合两指（qpos + qvel=0 + ctrl + mj_forward），作为刚性推杆无猛合冲击
            self._set_fingers_synced(0.0)
        else:
            self.sim.reset(keep_objects=True)
            self.target = self._sample_reachable_target()
            self._set_fingers_synced(GRIPPER_OPEN_M)

        noise = float(self.config["start_joint_noise"])
        if noise > 0.0:
            data = self.sim.data
            q = np.clip(HOME_QPOS + self.rng.uniform(-noise, noise, size=ACT_DIM), JOINT_LOW, JOINT_HIGH)
            for i in range(ACT_DIM):
                data.qpos[self._qpos_adr[i]] = q[i]
            mujoco.mj_forward(self.sim.model, data)
            self._sync_ctrl_to_state()

        self.episode_steps = 0
        self.episodes += 1
        self._prev_dist = self._distance()
        if self.task == "push":
            tcp = self._tcp_position()
            obj = self._object_position()
            self._prev_tcp_obj = float(np.linalg.norm(tcp[:2] - obj[:2]))
            self._prev_tcp_behind = float(np.linalg.norm(tcp - self._push_behind_point(obj)))
        self.last_info = {
            "episode": int(self.episodes),
            "target": self.target.copy(),
            "initial_distance": self._prev_dist,
        }
        return self.observation()

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """推进一个策略步（``action_repeat`` 个 100 Hz 控制周期，每周期 5 个 MuJoCo 物理步）。"""
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (self.act_dim,):
            raise ValueError(f"动作维度必须是 {self.act_dim}，实际为 {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError("动作包含 NaN/Inf")
        a = np.clip(a, -1.0, 1.0)

        data = self.sim.data
        if self.action_mode == "ee_delta":
            target_tcp = np.clip(
                self._tcp_position() + a * self.ee_action_scale,
                self.ee_workspace_low,
                self.ee_workspace_high,
            )
            for _sub in range(self.action_repeat):
                q_target = ee_delta_joint_target(
                    self.sim.model,
                    data,
                    self._tcp_site,
                    self._qpos_adr,
                    self._dof_adr,
                    target_tcp,
                    slew_limit=self.slew_limit,
                    damping=self.ee_damping,
                    rot_weight=self.ee_rot_weight,
                    rot_gain=self.ee_rot_gain,
                    jacp=self._jacp,
                    jacr=self._jacr,
                )
                data.ctrl[:ACT_DIM] = q_target
                for _ in range(DECIMATION):
                    mujoco.mj_step(self.sim.model, data)
                self.sim.step_count += 1
        else:
            for _sub in range(self.action_repeat):
                q = np.asarray(data.qpos[self._qpos_adr], dtype=np.float64)
                prev_target = np.asarray(data.ctrl[:ACT_DIM], dtype=np.float64).copy()
                desired = q + a * self.action_scale
                q_target = prev_target + np.clip(desired - prev_target, -self.slew_limit, self.slew_limit)
                q_target = np.clip(q_target, JOINT_LOW, JOINT_HIGH)
                data.ctrl[:ACT_DIM] = q_target
                for _ in range(DECIMATION):
                    mujoco.mj_step(self.sim.model, data)
                self.sim.step_count += 1

        dist = self._distance()
        reward = self.reward_scale * (self._prev_dist - dist) - self.step_penalty
        dropped = False
        tcp_behind_dist = 0.0

        if self.task == "push":
            tcp = self._tcp_position()
            obj = self._object_position()
            if self.push_shaping_mode == "behind_3d":
                p_behind = self._push_behind_point(obj)
                tcp_behind_dist = float(np.linalg.norm(tcp - p_behind))
                approach_w = float(self.config["push_approach_weight"])
                dist_pen = float(self.config["push_dist_penalty"])
                reward += approach_w * self.reward_scale * (self._prev_tcp_behind - tcp_behind_dist)
                reward -= dist_pen * dist
                self._prev_tcp_behind = tcp_behind_dist
                dropped = bool(
                    obj[2] < 0.005 or abs(obj[0] - 0.35) > 0.45 or abs(obj[1]) > 0.45
                )
            else:
                tcp_obj = float(np.linalg.norm(tcp[:2] - obj[:2]))
                prev_tcp_obj = float(getattr(self, "_prev_tcp_obj", tcp_obj))
                reward += 0.35 * self.reward_scale * (prev_tcp_obj - tcp_obj)
                self._prev_tcp_obj = tcp_obj
        self._prev_dist = dist

        self.episode_steps += 1
        self.total_steps += 1
        threshold = float(self.config["reach_success_m"] if self.task == "reach"
                          else self.config["push_success_m"])
        success = bool(not dropped and dist <= threshold)
        terminated = bool(success or dropped)
        timeout = bool(self.episode_steps >= self.max_episode_steps)
        truncated = bool(timeout and not terminated)
        done = bool(terminated or truncated)
        if success:
            reward += self.success_bonus
        elif dropped:
            reward -= 10.0

        info: dict[str, Any] = {
            "distance": float(dist),
            "success": success,
            "timeout": bool(truncated),
            "terminated": terminated,
            "truncated": truncated,
            "dropped": dropped,
            "episode_step": int(self.episode_steps),
            "episode": int(self.episodes),
        }
        if self.task == "push" and self.push_shaping_mode == "behind_3d":
            info["tcp_behind_distance"] = float(tcp_behind_dist)
        self.last_info = info
        return self.observation(), float(reward), bool(done), info


# ===================================================================== 策略网络
class ActorCritic(nn.Module):
    """Actor-Critic MLP：obs → 128 → 64 → (动作均值, 状态价值)，log_std 可学习。

    Actor 输出经过 tanh 压缩到 [-1, 1]；采样分布为 tanh 变换后的高斯，
    log_prob 带 tanh 的雅可比修正，保证 PPO 重要性比计算正确。
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: Sequence[int] = (128, 64),
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        self.obs_dim = _positive_int(obs_dim, "obs_dim")
        self.act_dim = _positive_int(act_dim, "act_dim")
        hidden = tuple(_positive_int(int(h), "hidden") for h in hidden)
        self.hidden = hidden
        self.log_std_init = float(log_std_init)

        self.actor_body = self._make_body(self.obs_dim, hidden)
        self.actor_mean = nn.Linear(hidden[-1], self.act_dim)
        self.critic_body = self._make_body(self.obs_dim, hidden)
        self.critic = nn.Linear(hidden[-1], 1)
        self.log_std = nn.Parameter(torch.full((self.act_dim,), self.log_std_init))
        self._init_weights()

    @staticmethod
    def _make_body(obs_dim: int, hidden: Sequence[int]) -> nn.Sequential:
        layers: list[nn.Module] = []
        prev = obs_dim
        for width in hidden:
            layers.append(nn.Linear(prev, width))
            layers.append(nn.Tanh())
            prev = width
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                gain = 0.01 if module is self.actor_mean else math.sqrt(2.0)
                nn.init.orthogonal_(module.weight, gain=gain)
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    # ------------------------------------------------------------ 前向
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean_pre = self.actor_mean(self.actor_body(obs))
        value = self.critic(self.critic_body(obs)).squeeze(-1)
        return mean_pre, value

    def _std(self, mean_pre: torch.Tensor) -> torch.Tensor:
        return self.log_std.exp().expand_as(mean_pre)

    @staticmethod
    def _squashed_log_prob(
        mean_pre: torch.Tensor, std: torch.Tensor, pre_tanh: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """tanh 高斯在 [−1, 1] 上的 log_prob（手写以避开 Normal 对象的开销）。"""
        normal = (-0.5 * ((pre_tanh - mean_pre) / std).pow(2) - torch.log(std)
                  - 0.9189385332046727)  # -0.5*ln(2π)
        return normal.sum(-1) - torch.log(1.0 - action.pow(2) + 1e-6).sum(-1)

    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        with_value: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """采样动作（或取确定性 tanh(mean)），返回 (action, log_prob, value)。

        ``with_value=False`` 时只跑 Actor 分支并返回零价值（rollout 采集用；
        Critic 随后可以对整批 obs 一次性前向，明显更快）。
        """
        mean_pre = self.actor_mean(self.actor_body(obs))
        std = self._std(mean_pre)
        if deterministic:
            action = torch.tanh(mean_pre)
            log_prob = torch.zeros(action.shape[:-1], dtype=action.dtype, device=action.device)
        else:
            pre_tanh = mean_pre + std * torch.randn_like(mean_pre)
            action = torch.tanh(pre_tanh)
            log_prob = self._squashed_log_prob(mean_pre, std, pre_tanh, action)
        if with_value:
            value = self.critic(self.critic_body(obs)).squeeze(-1)
        else:
            value = torch.zeros(obs.shape[0], dtype=obs.dtype, device=obs.device)
        return action, log_prob, value

    def critic_value(self, obs: torch.Tensor) -> torch.Tensor:
        """只跑 Critic 分支。"""
        return self.critic(self.critic_body(obs)).squeeze(-1)

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """PPO 更新用：给定 obs/action 重算 log_prob、entropy 与 value。"""
        mean_pre, value = self.forward(obs)
        std = self._std(mean_pre)
        a = actions.clamp(-0.999999, 0.999999)
        pre_tanh = 0.5 * (torch.log1p(a) - torch.log1p(-a))
        log_prob = self._squashed_log_prob(mean_pre, std, pre_tanh, a)
        entropy = (0.5 * 1.8378770664093453 + torch.log(std)).sum(-1)  # 0.5*ln(2πe) + ln σ
        return log_prob, entropy, value


# ===================================================================== PPO
class PPO:
    """标准 PPO（clipped surrogate + GAE + entropy + value loss + 梯度裁剪）。"""

    def __init__(self, obs_dim: int, act_dim: int, config: dict[str, Any]) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(config or {})
        self.gamma = float(cfg["gamma"])
        self.gae_lambda = float(cfg["gae_lambda"])
        self.clip_coef = float(cfg["clip_coef"])
        self.epochs = int(cfg["epochs"])
        self.minibatch_size = int(cfg["minibatch_size"])
        self.lr = float(cfg["lr"])
        self.lr_final_scale = float(cfg.get("lr_final_scale", 1.0))
        self.entropy_coef = float(cfg["entropy_coef"])
        self.value_coef = float(cfg["value_coef"])
        self.max_grad_norm = float(cfg["max_grad_norm"])
        self.hidden = tuple(int(h) for h in cfg["hidden"])
        self.log_std_init = float(cfg["log_std_init"])
        self.device = torch.device(str(cfg["device"]))

        self.model = ActorCritic(
            self.obs_dim, self.act_dim, hidden=self.hidden, log_std_init=self.log_std_init
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, eps=1e-5)

    # ------------------------------------------------------------ 采样
    @torch.no_grad()
    def act(self, obs: np.ndarray) -> tuple[np.ndarray, float, float]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, log_prob, value = self.model.act(obs_t, deterministic=False)
        return (
            action.squeeze(0).cpu().numpy().astype(np.float32),
            float(log_prob.item()),
            float(value.item()),
        )

    @torch.no_grad()
    def act_rollout(self, obs: np.ndarray) -> tuple[np.ndarray, float]:
        """rollout 采样：只跑 Actor 分支（Critic 随后对整批 obs 一次性前向）。"""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, log_prob, _value = self.model.act(obs_t, deterministic=False, with_value=False)
        return action.squeeze(0).cpu().numpy().astype(np.float32), float(log_prob.item())

    @torch.no_grad()
    def act_deterministic(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _log_prob, _value = self.model.act(obs_t, deterministic=True, with_value=False)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> float:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.model.critic_value(obs_t).item())

    @torch.no_grad()
    def values_batch(self, obs: np.ndarray) -> np.ndarray:
        """对整批观测一次性计算状态价值（rollout 结束后补算，比逐步算快得多）。"""
        array = np.asarray(obs, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != self.obs_dim:
            raise ValueError(f"obs 形状必须是 (N, {self.obs_dim})，实际为 {array.shape}")
        obs_t = torch.as_tensor(array, dtype=torch.float32, device=self.device)
        chunks = [self.model.critic_value(obs_t[i:i + 2048]).cpu().numpy()
                  for i in range(0, obs_t.shape[0], 2048)]
        values = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return values.astype(np.float32)

    def set_learning_rate(self, lr: float) -> None:
        """设置优化器学习率（供线性退火使用）。"""
        value = float(lr)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"学习率必须为正的有限数值，实际为 {lr!r}")
        for group in self.optimizer.param_groups:
            group["lr"] = value
        self.lr = value

    # ------------------------------------------------------------ 更新
    @staticmethod
    def compute_gae(
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_value: float,
        gamma: float,
        gae_lambda: float,
        *,
        truncated: np.ndarray | None = None,
        terminal_values: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """计算 GAE 优势与回报目标，严格区分真实终止（terminated）与超时截断（truncated）。

        - 真实终止（done=1, truncated=0）：下一状态价值归零，不跨回合传递优势；
        - 超时截断（done=1, truncated=1）：用截断前真实末态的价值 ``terminal_values[t]``
          做自举（bootstrap），但同样截断跨回合的 GAE 递推。
        """
        rew_arr = np.asarray(rewards, dtype=np.float64)
        val_arr = np.asarray(values, dtype=np.float64)
        done_arr = np.asarray(dones, dtype=np.float64)
        n_steps = int(rew_arr.shape[0])
        trunc_arr = (
            np.asarray(truncated, dtype=np.float64)
            if truncated is not None
            else None
        )
        term_arr = (
            np.asarray(terminal_values, dtype=np.float64)
            if terminal_values is not None
            else None
        )
        adv = np.zeros(n_steps, dtype=np.float64)
        last_gae = 0.0
        for t in range(n_steps - 1, -1, -1):
            is_trunc = bool(trunc_arr is not None and trunc_arr[t] > 0.5)
            if is_trunc:
                next_value = float(term_arr[t]) if term_arr is not None else 0.0
                delta = rew_arr[t] + gamma * next_value - float(val_arr[t])
                last_gae = delta
            else:
                mask = 1.0 - done_arr[t]
                next_value = float(val_arr[t + 1]) if t + 1 < n_steps else float(last_value)
                delta = rew_arr[t] + gamma * next_value * mask - float(val_arr[t])
                last_gae = delta + gamma * gae_lambda * mask * last_gae
            adv[t] = last_gae
        returns = adv + val_arr
        return adv, returns

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        last_value: float,
        *,
        truncated: np.ndarray | None = None,
        terminal_values: np.ndarray | None = None,
    ) -> dict[str, float]:
        """在一个 rollout 上做 ``epochs`` 轮 minibatch PPO 更新，返回平均损失。"""
        obs_arr = np.asarray(obs, dtype=np.float32)
        act_arr = np.asarray(actions, dtype=np.float32)
        logp_arr = np.asarray(log_probs, dtype=np.float32)
        val_arr = np.asarray(values, dtype=np.float32)
        rew_arr = np.asarray(rewards, dtype=np.float64)
        done_arr = np.asarray(dones, dtype=np.float64)
        n_steps = int(obs_arr.shape[0])
        if n_steps == 0:
            raise ValueError("rollout 为空，无法更新")
        if act_arr.shape != (n_steps, self.act_dim):
            raise ValueError(f"动作数组形状 {act_arr.shape} 与 n_steps/act_dim 不一致")

        # ---------------------------------------------------- GAE
        adv, returns = self.compute_gae(
            rew_arr,
            val_arr,
            done_arr,
            last_value,
            self.gamma,
            self.gae_lambda,
            truncated=truncated,
            terminal_values=terminal_values,
        )

        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_arr, dtype=torch.float32, device=self.device)
        old_logp_t = torch.as_tensor(logp_arr, dtype=torch.float32, device=self.device)

        policy_sum = 0.0
        value_sum = 0.0
        entropy_sum = 0.0
        batch_count = 0

        for _epoch in range(self.epochs):
            permutation = torch.randperm(n_steps, device=self.device)
            for start in range(0, n_steps, self.minibatch_size):
                idx = permutation[start:start + self.minibatch_size]
                new_logp, entropy, value = self.model.evaluate_actions(obs_t[idx], act_t[idx])
                log_ratio = new_logp - old_logp_t[idx]
                ratio = log_ratio.exp()

                surrogate_1 = ratio * adv_t[idx]
                surrogate_2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * adv_t[idx]
                policy_loss = -torch.min(surrogate_1, surrogate_2).mean()
                value_loss = (value - ret_t[idx]).pow(2).mean()
                entropy_mean = entropy.mean()

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_mean
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                for name, param in self.model.named_parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        raise FloatingPointError(f"参数 {name} 的梯度出现 NaN/Inf")
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                values_finite = (torch.isfinite(policy_loss) and torch.isfinite(value_loss)
                                 and torch.isfinite(entropy_mean))
                if not bool(values_finite):
                    raise FloatingPointError(
                        f"PPO 损失出现 NaN/Inf（policy={policy_loss.item()}, "
                        f"value={value_loss.item()}, entropy={entropy_mean.item()}）"
                    )
                policy_sum += float(policy_loss.item())
                value_sum += float(value_loss.item())
                entropy_sum += float(entropy_mean.item())
                batch_count += 1
                if batch_count > 4096:  # 防御：异常配置下避免无限循环
                    break
            if batch_count > 4096:
                break

        return {
            "actor_loss": policy_sum / max(1, batch_count),
            "value_loss": value_sum / max(1, batch_count),
            "entropy": entropy_sum / max(1, batch_count),
        }


# ===================================================================== 评估
def evaluate_policy(
    env: RLEnv,
    act_fn,
    episodes: int = 10,
    eval_seed: int | None = None,
) -> dict[str, Any]:
    """用给定动作函数（确定性）真跑 ``episodes`` 个回合并统计成功率/平均回报。

    传入 ``eval_seed`` 时，每回合按 ``eval_seed + ep`` 确定性重置环境，保证跨训练种子可复现对比。
    """
    episodes = max(1, int(episodes))
    returns: list[float] = []
    lengths: list[int] = []
    final_distances: list[float] = []
    successes = 0
    for ep in range(episodes):
        obs = env.reset(seed=(int(eval_seed) + ep) if eval_seed is not None else None)
        episode_return = 0.0
        steps = 0
        info: dict[str, Any] = {}
        for _t in range(env.max_episode_steps):
            obs, reward, done, info = env.step(act_fn(obs))
            episode_return += float(reward)
            steps += 1
            if done:
                break
        returns.append(episode_return)
        lengths.append(steps)
        if "distance" in info:
            final_distances.append(float(info["distance"]))
        successes += 1 if info.get("success") else 0
    out: dict[str, Any] = {
        "success_rate": successes / episodes,
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "episodes": episodes,
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "mean_final_distance_m": float(np.mean(final_distances)) if final_distances else 0.0,
        "returns": [float(v) for v in returns],
    }
    if eval_seed is not None:
        out["eval_seed"] = int(eval_seed)
    return out


# ===================================================================== 推理
def _load_checkpoint(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"模型文件不存在: {source}")
    if source.is_dir():
        raise IsADirectoryError(f"模型路径是目录而不是文件: {source}")
    try:
        try:
            checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 2.0
            checkpoint = torch.load(source, map_location="cpu")
    except Exception as exc:
        raise ValueError(f"模型文件无法读取或已损坏（{source}）: {exc}") from exc
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != POLICY_FORMAT:
        raise ValueError(f"模型文件格式不正确（期望 format={POLICY_FORMAT!r}）: {source}")
    if checkpoint.get("format_version") not in SUPPORTED_POLICY_VERSIONS:
        raise ValueError(f"模型文件版本不受支持: {checkpoint.get('format_version')!r}")
    for key in ("obs_dim", "act_dim", "hidden", "state_dict"):
        if key not in checkpoint:
            raise ValueError(f"模型文件缺少字段 {key!r}: {source}")
    return checkpoint


class PolicyRunner:
    """加载 PPO 策略做确定性推理：``act(obs) -> np.ndarray(act_dim)``，取值 [-1, 1]。

    自动恢复检查点内的 ``obs_rms``、``obs_version`` 与 ``action_mode``，
    既兼容 v1 6 维关节增量模型，也支持 v2 观测归一化与 3 维 ``ee_delta`` 模型。
    """

    def __init__(self, model_path: str | Path, *, device: str = "cpu") -> None:
        checkpoint = _load_checkpoint(model_path)
        self.model_path = str(Path(model_path).expanduser())
        self.meta: dict[str, Any] = dict(checkpoint)
        self.task = str(checkpoint.get("task", "reach"))
        self.obs_dim = _positive_int(checkpoint["obs_dim"], "obs_dim")
        self.act_dim = _positive_int(checkpoint["act_dim"], "act_dim")
        self.hidden = tuple(int(h) for h in checkpoint["hidden"])
        self.obs_version = str(checkpoint.get("obs_version", "v1"))
        self.action_mode = str(checkpoint.get("action_mode", "ee_delta" if self.act_dim == 3 else "joint_delta"))
        self.action_repeat = int(checkpoint.get("action_repeat", 1) or 1)
        env_cfg = checkpoint.get("env_config")
        if not isinstance(env_cfg, dict):
            raw_cfg = checkpoint.get("config")
            env_cfg = raw_cfg.get("env") if isinstance(raw_cfg, dict) and isinstance(raw_cfg.get("env"), dict) else {}
        self.env_config: dict[str, Any] = dict(env_cfg or {})
        raw_rms = checkpoint.get("obs_rms")
        self.obs_rms: RunningMeanStd | None = (
            RunningMeanStd.from_dict(raw_rms) if isinstance(raw_rms, dict) else None
        )
        self.device = torch.device(device)
        model = ActorCritic(self.obs_dim, self.act_dim, hidden=self.hidden,
                            log_std_init=float(checkpoint.get("log_std_init", -0.5)))
        try:
            model.load_state_dict(checkpoint["state_dict"], strict=True)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"模型权重与网络结构不匹配: {exc}") from exc
        model.to(self.device).eval()
        self.model = model

    def _prepare_obs(self, vector: np.ndarray) -> np.ndarray:
        if self.obs_rms is not None:
            return self.obs_rms.normalize(vector)
        return vector.astype(np.float32, copy=False)

    @torch.no_grad()
    def act(self, obs: Any) -> np.ndarray:
        vector = np.asarray(obs, dtype=np.float32).reshape(-1)
        if vector.shape != (self.obs_dim,):
            raise ValueError(f"观测维度必须是 {self.obs_dim}，实际为 {vector.shape[0]}")
        if not np.isfinite(vector).all():
            raise ValueError("观测包含 NaN/Inf")
        norm_vec = self._prepare_obs(vector)
        obs_t = torch.as_tensor(norm_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _log_prob, _value = self.model.act(obs_t, deterministic=True)
        result = action.squeeze(0).cpu().numpy().astype(np.float32)
        if result.shape != (self.act_dim,) or not np.isfinite(result).all():
            raise RuntimeError("策略输出了非法动作")
        return np.clip(result, -1.0, 1.0)

    @torch.no_grad()
    def act_batch(self, obs_batch: Any) -> np.ndarray:
        array = np.asarray(obs_batch, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != self.obs_dim:
            raise ValueError(f"obs_batch 形状必须是 (N, {self.obs_dim})，实际为 {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError("obs_batch 包含 NaN/Inf")
        norm_arr = self._prepare_obs(array)
        obs_t = torch.as_tensor(norm_arr, dtype=torch.float32, device=self.device)
        action, _log_prob, _value = self.model.act(obs_t, deterministic=True)
        return np.clip(action.cpu().numpy().astype(np.float32), -1.0, 1.0)

    def act_snapshot(self, snapshot: dict[str, Any], target: Any) -> np.ndarray:
        """便捷方法：从 ``Simulator.snapshot()`` 构造观测并输出动作。"""
        return self.act(
            observation_from_snapshot(
                snapshot, target, task=self.task, obs_version=self.obs_version
            )
        )


def load_policy(path: str | Path, *, device: str = "cpu") -> PolicyRunner:
    """加载 ``.pt`` 策略文件，返回 :class:`PolicyRunner`。"""
    return PolicyRunner(path, device=device)


def observation_from_snapshot(
    snapshot: dict[str, Any],
    target: Any,
    task: str = "reach",
    obs_version: str = "v1",
) -> np.ndarray:
    """把 ``Simulator.snapshot()`` 字典按训练时的观测顺序拼成观测向量。

    - ``obs_version == "v1"``：
      - reach: ``q(6) + qd(6) + tcp.pos(3) + target(3) + gripper(1)`` = 19；
      - push: 再追加 ``物体位置(3) + 目标区中心(3)`` = 25。
    - ``obs_version == "v2"``：
      - reach: ``q(6) + qd(6) + tcp.pos(3) + (target - tcp)(3) + gripper(1)`` = 19；
      - push: ``q(6) + qd(6) + tcp.pos(3) + obj(3) + (obj - tcp)(3) + (goal - obj)(3) + gripper(1)`` = 25。
    """
    if task not in OBS_DIM:
        raise ValueError(f"未知任务 {task!r}，只支持 {sorted(OBS_DIM)}")
    if obs_version not in OBS_VERSIONS:
        raise ValueError(f"未知 obs_version {obs_version!r}，只支持 {OBS_VERSIONS}")
    if not isinstance(snapshot, dict):
        raise TypeError(f"snapshot 必须是 dict，实际为 {type(snapshot).__name__}")
    tgt = np.asarray(target, dtype=np.float64).reshape(-1)
    if tgt.shape != (3,) or not np.isfinite(tgt).all():
        raise ValueError(f"target 必须是 3 维有限数值，实际为 {target!r}")

    joints = snapshot.get("joints")
    if not isinstance(joints, list):
        raise ValueError("snapshot['joints'] 必须是数组")
    by_name = {item.get("name"): item for item in joints if isinstance(item, dict) and "name" in item}
    missing = [name for name in JOINT_NAMES if name not in by_name]
    if missing:
        raise ValueError(f"snapshot 缺少关节 {missing}")
    q = np.array([float(by_name[name]["pos"]) for name in JOINT_NAMES], dtype=np.float64)
    qd = np.array([float(by_name[name]["vel"]) for name in JOINT_NAMES], dtype=np.float64)

    tcp = snapshot.get("tcp")
    if not isinstance(tcp, dict) or "pos" not in tcp:
        raise ValueError("snapshot['tcp']['pos'] 缺失")
    tcp_pos = np.asarray(tcp["pos"], dtype=np.float64).reshape(-1)
    if tcp_pos.shape != (3,):
        raise ValueError("snapshot['tcp']['pos'] 必须是 3 维")

    gripper = snapshot.get("gripper")
    if not isinstance(gripper, dict) or "opening_m" not in gripper:
        raise ValueError("snapshot['gripper']['opening_m'] 缺失")
    opening = float(gripper["opening_m"])
    grip = float(np.clip(opening / GRIPPER_OPEN_M, 0.0, 1.0))
    grip_arr = np.array([grip], dtype=np.float64)

    if obs_version == "v2":
        if task == "push":
            objects = snapshot.get("objects")
            if not isinstance(objects, list) or not objects or "pos" not in objects[0]:
                raise ValueError("push 任务需要 snapshot['objects'][0]['pos']")
            obj_pos = np.asarray(objects[0]["pos"], dtype=np.float64).reshape(-1)
            p_behind, u_xy, along = _push_v2_geometry(tcp_pos, obj_pos, tgt)
            parts = [
                q,
                tcp_pos,
                obj_pos,
                obj_pos - tcp_pos,
                tgt - obj_pos,
                p_behind - tcp_pos,
                u_xy,
                np.array([along], dtype=np.float64),
                grip_arr,
            ]
        else:
            parts = [q, qd, tcp_pos, tgt - tcp_pos, grip_arr]
    else:
        parts = [q, qd, tcp_pos, tgt, grip_arr]
        if task == "push":
            objects = snapshot.get("objects")
            if not isinstance(objects, list) or not objects or "pos" not in objects[0]:
                raise ValueError("push 任务需要 snapshot['objects'][0]['pos']")
            obj_pos = np.asarray(objects[0]["pos"], dtype=np.float64).reshape(-1)
            parts.append(obj_pos)
            parts.append(tgt)  # 契约：push v1 观测额外包含目标区中心

    obs = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts])
    if obs.shape != (OBS_DIM[task],):
        raise ValueError(f"构造出的观测形状 {obs.shape} 与任务 {task} 的 {OBS_DIM[task]} 不一致")
    if not np.isfinite(obs).all():
        raise ValueError("构造出的观测包含 NaN/Inf")
    return obs.astype(np.float32, copy=False)


# ===================================================================== 训练器
def _validate_config(config: dict[str, Any] | None, task: str) -> dict[str, Any]:
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise TypeError(f"config 必须是 dict 或 None，实际为 {type(config).__name__}")
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)

    cfg["total_updates"] = _positive_int(cfg["total_updates"], "total_updates")
    cfg["steps_per_update"] = _positive_int(cfg["steps_per_update"], "steps_per_update")
    cfg["epochs"] = _positive_int(cfg["epochs"], "epochs")
    cfg["minibatch_size"] = _positive_int(cfg["minibatch_size"], "minibatch_size")

    for key in ("gamma", "gae_lambda", "clip_coef", "lr", "entropy_coef",
                "value_coef", "max_grad_norm", "log_std_init", "lr_final_scale", "obs_clip"):
        cfg[key] = _finite_float(cfg[key], key)
    if not (0.0 <= cfg["gamma"] <= 1.0):
        raise ValueError("gamma 必须在 [0, 1]")
    if not (0.0 <= cfg["gae_lambda"] <= 1.0):
        raise ValueError("gae_lambda 必须在 [0, 1]")
    if not (0.0 < cfg["clip_coef"] < 1.0):
        raise ValueError("clip_coef 必须在 (0, 1)")
    if cfg["lr"] <= 0:
        raise ValueError("lr 必须为正")
    if not (0.0 < cfg["lr_final_scale"] <= 1.0):
        raise ValueError("lr_final_scale 必须在 (0, 1]")
    if cfg["max_grad_norm"] <= 0:
        raise ValueError("max_grad_norm 必须为正")
    if cfg["obs_clip"] < 0:
        raise ValueError("obs_clip 不能为负")
    cfg["normalize_obs"] = bool(cfg["normalize_obs"])

    eval_seed = cfg.get("eval_seed")
    if eval_seed is not None:
        if isinstance(eval_seed, bool) or not isinstance(eval_seed, int):
            raise TypeError(f"eval_seed 必须是整数或 None，实际为 {type(eval_seed).__name__}")
        cfg["eval_seed"] = int(eval_seed)

    hidden = cfg["hidden"]
    if not isinstance(hidden, (list, tuple)) or len(hidden) == 0:
        raise ValueError(f"hidden 必须是非空整数序列，实际为 {hidden!r}")
    cfg["hidden"] = tuple(_positive_int(int(w), "hidden") for w in hidden)

    cfg["eval_episodes"] = _positive_int(cfg["eval_episodes"], "eval_episodes")
    device = str(cfg["device"])
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("配置要求 CUDA，但当前 PyTorch 不支持 CUDA（本机为 CPU 训练）")
    cfg["device"] = device

    for key in ("model_dir", "log_dir"):
        value = cfg[key]
        if value is not None and not isinstance(value, (str, Path)):
            raise TypeError(f"{key} 必须是 str / Path / None，实际为 {type(value).__name__}")
        cfg[key] = str(value) if value is not None else None

    env_cfg = cfg["env"]
    if env_cfg is not None and not isinstance(env_cfg, dict):
        raise TypeError("config['env'] 必须是 dict 或 None")
    cfg["env"] = dict(env_cfg) if env_cfg else None
    # 顺便校验环境配置，尽早暴露错误
    RLEnv._validate_config(cfg["env"])
    if task not in OBS_DIM:
        raise ValueError(f"未知任务 {task!r}")
    return cfg


class RLTrainer:
    """后台线程里的真实 PPO 训练器。

    典型用法::

        trainer = RLTrainer(task="reach", config={"total_updates": 300}, seed=0)
        trainer.start()
        while trainer.status()["state"] == "running":
            time.sleep(1.0)
        result = trainer.result()   # model_path / task / curve / eval

    ``status()['state']`` 取值 ``idle | running | done | stopped | failed``；
    每个 update 结束后把完整状态写入 ``Data/logs/rl_train_<timestamp>.json``（防丢），
    训练结束自动保存 ``Data/models/rl_<timestamp>.pt``，并用训练后的策略真跑
    ``eval_episodes`` 个回合计算 ``eval``。
    """

    def __init__(self, task: str = "reach", config: dict[str, Any] | None = None, seed: int = 0) -> None:
        if task not in OBS_DIM:
            raise ValueError(f"未知任务 {task!r}，只支持 {sorted(OBS_DIM)}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed 必须是整数，实际为 {type(seed).__name__}")
        self.task = str(task)
        self.config = _validate_config(config, self.task)
        self.seed = int(seed)

        # 低配置机器：全程固定 2 个 CPU 线程
        try:
            torch.set_num_threads(max(1, int(SETTINGS.training_threads)))
        except (RuntimeError, ValueError):  # pragma: no cover
            logger.warning("torch.set_num_threads(%s) 失败，继续使用默认线程数", SETTINGS.training_threads)
        self._device = torch.device(self.config["device"])

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at: float | None = None
        self._final_elapsed = 0.0
        self._state = "idle"
        self._message = "尚未开始训练"
        self._update = 0
        self._total_updates = int(self.config["total_updates"])
        self._curve: list[dict[str, float]] = []
        self._episodes = 0
        self._steps = 0
        self._result: dict[str, Any] | None = None
        self._model_path: str | None = None
        self._log_path: str | None = None
        self._obs_dim = int(OBS_DIM[self.task])
        env_preview = self.config.get("env") or {}
        self._act_dim = 3 if str(env_preview.get("action_mode", "joint_delta")) == "ee_delta" else int(ACT_DIM)
        self._env: RLEnv | None = None
        self._ppo: PPO | None = None
        self._obs_rms: RunningMeanStd | None = None
        self._eval: dict[str, Any] | None = None

    # ------------------------------------------------------------ 公共 API
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def start(self) -> dict[str, Any]:
        """在后台线程启动训练并立即返回状态快照。"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("训练线程已在运行，不能重复 start()")
            self._stop_event.clear()
            self._state = "running"
            self._message = "正在启动 PPO 训练线程"
            self._update = 0
            self._curve = []
            self._episodes = 0
            self._steps = 0
            self._result = None
            self._model_path = None
            self._eval = None
            self._final_elapsed = 0.0
            self._started_at = time.monotonic()
            self._log_path = str(self._next_log_path())
            self._thread = threading.Thread(target=self._run_safe, name="ppo-trainer", daemon=True)
            self._thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        """请求停止训练（在当前 rollout 的下一步边界退出，约 ≤1 个 update）。"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self._stop_event.set()
                if self._state == "running":
                    self._message = "已请求停止：等待当前 rollout 结束"
            elif self._state == "idle":
                self._message = "当前没有正在运行的训练"
        return self.status()

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        """等待训练线程结束（``timeout`` 秒），返回最终状态快照。"""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.status()

    def status(self) -> dict[str, Any]:
        """线程安全的训练状态快照（JSON 可序列化，契约字段齐全）。"""
        with self._lock:
            if self._state == "running" and self._started_at is not None:
                elapsed = time.monotonic() - self._started_at
            elif self._state == "idle":
                elapsed = 0.0
            else:
                elapsed = self._final_elapsed
            return {
                "state": self._state,
                "task": self.task,
                "update": int(self._update),
                "total_updates": int(self._total_updates),
                "curve": [dict(item) for item in self._curve],
                "episodes": int(self._episodes),
                "steps": int(self._steps),
                "elapsed_s": round(float(elapsed), 3),
                "message": self._message,
                "obs_dim": int(self._obs_dim),
                "act_dim": int(self._act_dim),
                "device": str(self._device),
                "model_path": self._model_path,
                "log_path": self._log_path,
                "eval": dict(self._eval) if self._eval is not None else None,
            }

    def result(self) -> dict[str, Any]:
        """训练结果：``model_path / task / curve / eval``（未结束时 eval 为 None）。"""
        with self._lock:
            if self._result is not None:
                return {
                    "model_path": self._result.get("model_path"),
                    "task": self._result.get("task", self.task),
                    "curve": [dict(item) for item in self._result.get("curve", [])],
                    "eval": dict(self._result["eval"]) if self._result.get("eval") is not None else None,
                    "state": self._state,
                    "config": _to_builtin(self._result.get("config", self.config)),
                    "elapsed_s": float(self._result.get("elapsed_s", self._final_elapsed)),
                }
            return {
                "model_path": self._model_path,
                "task": self.task,
                "curve": [dict(item) for item in self._curve],
                "eval": None,
                "state": self._state,
            }

    # ------------------------------------------------------------ 后台流程
    def _run_safe(self) -> None:
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 - 后台线程必须把失败暴露到 status
            logger.exception("PPO 训练失败")
            with self._lock:
                elapsed = (time.monotonic() - self._started_at) if self._started_at is not None else 0.0
                self._final_elapsed = elapsed
                self._state = "failed"
                self._message = f"训练失败：{exc}"
                self._result = {
                    "model_path": None,
                    "task": self.task,
                    "curve": [dict(item) for item in self._curve],
                    "eval": None,
                    "config": dict(self.config),
                    "elapsed_s": round(float(elapsed), 3),
                    "error": str(exc),
                }
            try:
                self._write_log("failed")
            except Exception:  # pragma: no cover - 日志失败不掩盖原始错误
                logger.exception("写入训练日志失败")

    def _run(self) -> None:
        cfg = self.config
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._set_message("正在创建 MuJoCo 环境并初始化 PPO")

        env = RLEnv(self.task, config=cfg["env"], seed=self.seed)
        ppo = PPO(env.obs_dim, env.act_dim, cfg)
        obs_rms = (
            RunningMeanStd((env.obs_dim,), clip=float(cfg["obs_clip"]))
            if bool(cfg["normalize_obs"])
            else None
        )
        with self._lock:
            self._env = env
            self._ppo = ppo
            self._obs_rms = obs_rms
            self._obs_dim = int(env.obs_dim)
            self._act_dim = int(env.act_dim)

        def _norm_obs(raw_obs: np.ndarray, *, update_stats: bool = False) -> np.ndarray:
            if obs_rms is None:
                return raw_obs
            if update_stats:
                obs_rms.update(raw_obs)
            return obs_rms.normalize(raw_obs)

        total_updates = int(cfg["total_updates"])
        steps_per_update = int(cfg["steps_per_update"])
        stopped = False
        obs = env.reset()
        episode_return = 0.0

        self._write_log("starting")

        for update in range(1, total_updates + 1):
            if self._stop_event.is_set():
                stopped = True
                break
            self._set_message(f"第 {update}/{total_updates} 次更新：采集中")
            obs_arr: list[np.ndarray] = []
            act_arr: list[np.ndarray] = []
            logp_arr: list[float] = []
            rew_arr: list[float] = []
            done_arr: list[bool] = []
            trunc_arr: list[bool] = []
            trunc_indices: list[int] = []
            trunc_next_obs: list[np.ndarray] = []
            update_episodes: list[tuple[float, bool]] = []

            for _step in range(steps_per_update):
                if self._stop_event.is_set():
                    stopped = True
                    break
                obs_n = _norm_obs(obs, update_stats=True)
                action, logp = ppo.act_rollout(obs_n)
                next_obs, reward, done, info = env.step(action)
                if not (math.isfinite(float(reward)) and np.isfinite(next_obs).all()):
                    raise FloatingPointError("环境返回了非有限奖励/观测")
                is_trunc = bool(info.get("truncated", False))
                obs_arr.append(obs_n)
                act_arr.append(action)
                logp_arr.append(logp)
                rew_arr.append(float(reward))
                done_arr.append(bool(done))
                trunc_arr.append(is_trunc)
                if is_trunc:
                    trunc_indices.append(len(obs_arr) - 1)
                    trunc_next_obs.append(_norm_obs(next_obs, update_stats=False))
                episode_return += float(reward)
                obs = next_obs
                if done:
                    update_episodes.append((episode_return, bool(info.get("success"))))
                    episode_return = 0.0
                    obs = env.reset()

            if stopped and len(obs_arr) == 0:
                break

            self._set_message(f"第 {update}/{total_updates} 次更新：PPO 更新")
            obs_matrix = np.asarray(obs_arr, dtype=np.float32)
            last_value = ppo.value(_norm_obs(obs, update_stats=False))
            values = ppo.values_batch(obs_matrix)
            term_values = np.zeros(len(obs_arr), dtype=np.float64)
            if trunc_indices:
                t_vals = ppo.values_batch(np.asarray(trunc_next_obs, dtype=np.float32))
                for idx_pos, tv in zip(trunc_indices, t_vals):
                    term_values[idx_pos] = float(tv)

            losses = ppo.update(
                obs_matrix,
                np.asarray(act_arr, dtype=np.float32),
                np.asarray(logp_arr, dtype=np.float32),
                values,
                np.asarray(rew_arr, dtype=np.float64),
                np.asarray(done_arr, dtype=np.float64),
                last_value,
                truncated=np.asarray(trunc_arr, dtype=np.float64),
                terminal_values=term_values,
            )

            if update_episodes:
                mean_return = float(np.mean([r for r, _s in update_episodes]))
                success_rate = float(np.mean([1.0 if s else 0.0 for _r, s in update_episodes]))
            else:  # 本 update 内没有完整回合（steps_per_update 很小时的边界情况）
                mean_return = 0.0
                success_rate = 0.0

            if self.config["lr_final_scale"] < 1.0 and total_updates > 1:
                # 线性退火：早期保持高学习率快速探索，后期降低学习率做精细收敛
                progress = update / float(total_updates)
                scheduled_lr = float(self.config["lr"]) * (
                    1.0 - (1.0 - float(self.config["lr_final_scale"])) * progress
                )
                ppo.set_learning_rate(scheduled_lr)

            with self._lock:
                self._update = update
                self._steps += len(obs_arr)
                self._episodes += len(update_episodes)
                self._curve.append({
                    "update": int(update),
                    "mean_return": float(mean_return),
                    "success_rate": float(success_rate),
                    "actor_loss": float(losses["actor_loss"]),
                    "value_loss": float(losses["value_loss"]),
                })
                self._message = (
                    f"第 {update}/{total_updates} 次更新完成："
                    f"mean_return={mean_return:.3f}, success_rate={success_rate:.2f}, "
                    f"actor_loss={losses['actor_loss']:.4f}, value_loss={losses['value_loss']:.4f}"
                )
            self._write_log("running")
            if stopped:
                break

        if stopped and self._update == 0:
            with self._lock:
                self._final_elapsed = (time.monotonic() - self._started_at) if self._started_at else 0.0
                self._state = "stopped"
                self._message = "训练在完成第一次更新前被停止"
                self._result = {
                    "model_path": None,
                    "task": self.task,
                    "curve": [],
                    "eval": None,
                    "config": dict(self.config),
                    "elapsed_s": round(float(self._final_elapsed), 3),
                }
            self._write_log("stopped")
            return

        # ------------------------------------------------------ 评估 + 保存
        self._set_message("训练结束：正在用训练后的策略真跑评估回合")
        eff_eval_seed = (
            int(cfg["eval_seed"])
            if cfg.get("eval_seed") is not None
            else (self.seed + 10000)
        )
        eval_act = lambda raw_obs: ppo.act_deterministic(_norm_obs(raw_obs, update_stats=False))
        eval_result = evaluate_policy(
            env,
            eval_act,
            episodes=int(cfg["eval_episodes"]),
            eval_seed=eff_eval_seed,
        )
        self._set_message("正在保存模型")
        model_path = self._save_model(ppo, env, obs_rms, eval_result, eff_eval_seed)

        with self._lock:
            self._eval = eval_result
            self._model_path = model_path
            self._final_elapsed = (time.monotonic() - self._started_at) if self._started_at else 0.0
            self._state = "stopped" if stopped else "done"
            self._result = {
                "model_path": model_path,
                "task": self.task,
                "curve": [dict(item) for item in self._curve],
                "eval": eval_result,
                "config": dict(self.config),
                "seed": self.seed,
                "elapsed_s": round(float(self._final_elapsed), 3),
                "stopped": bool(stopped),
            }
            done_word = "已停止" if stopped else "完成"
            self._message = (
                f"训练{done_word}：{self._update}/{total_updates} 次更新，"
                f"评估成功率 {eval_result['success_rate'] * 100:.0f}%"
                f"（{eval_result['episodes']} 回合），模型已保存到 {model_path}"
            )
        self._write_log(self._state)

    # ------------------------------------------------------------ 辅助
    def _set_message(self, message: str) -> None:
        with self._lock:
            if self._state == "running":
                self._message = str(message)

    def _next_model_path(self) -> Path:
        directory = Path(self.config["model_dir"]) if self.config["model_dir"] else Path(MODEL_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        candidate = directory / f"rl_{stamp}.pt"
        suffix = 1
        while candidate.exists():
            candidate = directory / f"rl_{stamp}_{suffix}.pt"
            suffix += 1
        return candidate

    def _next_log_path(self) -> Path:
        directory = Path(self.config["log_dir"]) if self.config["log_dir"] else Path(LOG_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        candidate = directory / f"rl_train_{stamp}.json"
        suffix = 1
        while candidate.exists():
            candidate = directory / f"rl_train_{stamp}_{suffix}.json"
            suffix += 1
        return candidate

    def _save_model(
        self,
        ppo: PPO,
        env: RLEnv,
        obs_rms: RunningMeanStd | None,
        eval_result: dict[str, Any],
        eval_seed: int,
    ) -> str:
        target = self._next_model_path()
        model = ppo.model
        checkpoint = {
            "format": POLICY_FORMAT,
            "format_version": POLICY_FORMAT_VERSION,
            "created_at": time.time(),
            "torch_version": str(torch.__version__),
            "task": self.task,
            "obs_dim": int(ppo.obs_dim),
            "act_dim": int(ppo.act_dim),
            "obs_version": str(env.obs_version),
            "action_mode": str(env.action_mode),
            "action_repeat": int(env.action_repeat),
            "env_config": _to_builtin(env.config),
            "obs_rms": _to_builtin(obs_rms.to_dict()) if obs_rms is not None else None,
            "hidden": list(ppo.hidden),
            "log_std_init": float(ppo.log_std_init),
            "state_dict": {k: v.detach().to("cpu") for k, v in model.state_dict().items()},
            "config": _to_builtin(self.config),
            "curve": _to_builtin(self._curve),
            "eval": _to_builtin(eval_result),
            "seed": int(self.seed),
            "eval_seed": int(eval_seed),
            "elapsed_s": float(self._final_elapsed),
        }
        try:
            torch.save(checkpoint, target)
        except OSError as exc:
            raise OSError(f"模型保存失败（{target}）: {exc}") from exc
        return str(target)

    def _write_log(self, state: str) -> None:
        """把当前完整状态写入日志（每个 update 一次，原子替换防止半截文件）。"""
        path = self._log_path
        if path is None:
            return
        payload = {
            "state": state,
            "task": self.task,
            "seed": self.seed,
            "config": _to_builtin(self.config),
            "created_at": time.time(),
            "status": self.status(),
            "result": _to_builtin(self._result) if self._result is not None else None,
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(tmp, target)
        except OSError:  # pragma: no cover - 日志失败不应中断训练
            logger.exception("写入训练日志失败: %s", target)
