"""训练后策略的推理封装：观测构造、单步动作、简化 rollout。

本模块不导入仿真引擎，也不接触 MuJoCo；它只负责：

* 从 ``.pt`` 文件加载策略与归一化参数；
* 把 ``Simulator.snapshot()`` 的字典按训练时的顺序拼成 13 维观测；
* 输出 7 维动作（联合角度 + 夹爪开口）；
* 通过一个 ``apply_action(action7)`` 回调执行动作，形成闭环 rollout。

观测顺序必须与 :func:`app.learning.dataset.build_arrays` 完全一致：
``q(6) + tcp.pos(3) + tcp.euler(3) + gripper(1)``；若模型训练时启用了
``include_velocity``，再追加 ``qd(6)``。
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .dataset import (
    OBS_DIM_BASE,
    OBS_DIM_TASK_STATE,
    OBS_DIM_TASK_STATE_VEL,
    OBS_DIM_VELOCITY,
    Normalizer,
    extract_task_state_obs,
)
from .model import load_policy

DEFAULT_JOINT_NAMES = ["J1", "J2", "J3", "J4", "J5", "J6"]


def _finite_vector(value: Any, length: int, field: str) -> list[float]:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != length:
        raise ValueError(f"{field} 必须是长度为 {length} 的数组，实际为 {value!r}")
    out: list[float] = []
    for i, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise ValueError(f"{field}[{i}] 必须是数值，实际为 {item!r}")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{field}[{i}] 不是有限数: {number!r}")
        out.append(number)
    return out


def _finite_scalar(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field} 必须是数值，实际为 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} 不是有限数: {number!r}")
    return number


class PolicyRunner:
    """加载行为克隆策略并执行推理。

    参数
    ----
    model_path:
        :func:`app.learning.model.save_policy` 写出的 ``.pt`` 文件。
    device:
        torch 设备，默认 ``"cpu"``。
    joint_names:
        训练时使用的六个关节名，默认 ``["J1", ..., "J6"]``；必须与
        ``snapshot["joints"]`` 中的 name 字段对应。
    """

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cpu",
        joint_names: Sequence[str] | None = None,
    ) -> None:
        self.model, self.normalizer, self.meta = load_policy(model_path)
        self.obs_dim = int(self.meta.get("obs_dim", self.normalizer.dim))
        if self.obs_dim != self.normalizer.dim:
            raise ValueError(
                f"归一化维度 {self.normalizer.dim} 与模型观测维度 {self.obs_dim} 不一致"
            )
        supported_dims = (OBS_DIM_BASE, OBS_DIM_VELOCITY, OBS_DIM_TASK_STATE, OBS_DIM_TASK_STATE_VEL)
        if self.obs_dim not in supported_dims:
            raise ValueError(
                f"不支持的观测维度 {self.obs_dim}（只支持 {supported_dims} 维）"
            )
        self.obs_mode = str(
            self.meta.get(
                "obs_mode",
                "task_state" if self.obs_dim in (OBS_DIM_TASK_STATE, OBS_DIM_TASK_STATE_VEL) else "proprio",
            )
        )
        self.action_mode = str(self.meta.get("action_mode", "raw"))
        self.policy_hz = float(self.meta.get("policy_hz", 10.0) or 10.0)
        self.task_binding: dict[str, Any] = dict(self.meta.get("task_binding") or {})
        self.include_velocity = self.obs_dim in (OBS_DIM_VELOCITY, OBS_DIM_TASK_STATE_VEL)
        self.act_dim = int(self.model.act_dim)

        act_norm_dict = self.meta.get("action_normalizer")
        self.action_normalizer: Normalizer | None = (
            Normalizer.from_dict(act_norm_dict)
            if isinstance(act_norm_dict, dict)
            else None
        )

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("请求了 CUDA 设备，但当前 PyTorch 不支持 CUDA")
        self.model.to(self.device).eval()

        names = list(joint_names) if joint_names is not None else list(DEFAULT_JOINT_NAMES)
        if len(names) != 6:
            raise ValueError(f"joint_names 必须包含 6 个关节名，实际为 {names!r}")
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError(f"joint_names 必须是非空字符串，实际为 {names!r}")
        if len(set(names)) != len(names):
            raise ValueError(f"joint_names 中存在重复项: {names!r}")
        self.joint_names = names

        self._last_obs: np.ndarray | None = None

    # ------------------------------------------------------------ 观测构造
    def build_obs(
        self,
        snapshot: dict[str, Any],
        joint_names: Sequence[str] | None = None,
        *,
        goal_pos: Sequence[float] | np.ndarray | None = None,
        target_object_name: str | None = None,
    ) -> np.ndarray:
        """从 ``Simulator.snapshot()`` 字典构造观测向量（float32）。

        - v1 ``proprio``：13/19 维（``q + tcp.pos + tcp.euler + gripper [+ qd]``）；
        - v2 ``task_state``：32/38 维（共用 ``dataset.extract_task_state_obs``）。
        """
        if not isinstance(snapshot, dict):
            raise TypeError(f"snapshot 必须是 dict，实际为 {type(snapshot).__name__}")
        names = list(joint_names) if joint_names is not None else list(self.joint_names)
        if len(names) != 6:
            raise ValueError(f"joint_names 必须包含 6 个关节名，实际为 {names!r}")

        if self.obs_mode == "task_state":
            eff_goal = goal_pos if goal_pos is not None else self.task_binding.get("goal_pos")
            if eff_goal is None:
                raise ValueError("task_state 推理缺少 goal_pos（请从场景目标区传入或绑定在模型中）")
            eff_obj = target_object_name or self.task_binding.get("target_object")
            vector = extract_task_state_obs(
                snapshot,
                target_object_name=eff_obj,
                goal_pos=eff_goal,
                include_velocity=self.include_velocity,
                joint_names=names,
            )
            if vector.shape != (self.obs_dim,):
                raise ValueError(f"构造出的观测形状 {vector.shape} 与模型要求 {(self.obs_dim,)} 不一致")
            return vector

        joints = snapshot.get("joints")
        if not isinstance(joints, list):
            raise ValueError("snapshot['joints'] 必须是数组")
        by_name: dict[str, dict[str, Any]] = {}
        for item in joints:
            if not isinstance(item, dict) or "name" not in item:
                raise ValueError("snapshot['joints'] 的每一项必须是带 name 的字典")
            name = item["name"]
            if name in by_name:
                raise ValueError(f"snapshot['joints'] 中存在重复关节 {name!r}")
            by_name[name] = item
        missing = [name for name in names if name not in by_name]
        if missing:
            raise ValueError(f"snapshot 缺少关节 {missing}（现有：{sorted(by_name)}）")

        q: list[float] = []
        qd: list[float] = []
        for name in names:
            joint = by_name[name]
            if "pos" not in joint:
                raise ValueError(f"关节 {name} 缺少 pos 字段")
            q.append(_finite_scalar(joint["pos"], f"关节 {name} 的 pos"))
            if self.include_velocity:
                if "vel" not in joint:
                    raise ValueError(f"模型需要速度观测，但关节 {name} 缺少 vel 字段")
                qd.append(_finite_scalar(joint["vel"], f"关节 {name} 的 vel"))

        tcp = snapshot.get("tcp")
        if not isinstance(tcp, dict):
            raise ValueError("snapshot['tcp'] 必须是字典")
        pos = _finite_vector(tcp.get("pos"), 3, "snapshot['tcp']['pos']")
        euler = _finite_vector(tcp.get("euler"), 3, "snapshot['tcp']['euler']")

        gripper = snapshot.get("gripper")
        if not isinstance(gripper, dict):
            raise ValueError("snapshot['gripper'] 必须是字典")
        if "opening_m" not in gripper:
            raise ValueError("snapshot['gripper'] 缺少 opening_m 字段")
        opening = _finite_scalar(gripper["opening_m"], "snapshot['gripper']['opening_m']")

        obs = q + pos + euler + [opening] + (qd if self.include_velocity else [])
        vector = np.asarray(obs, dtype=np.float32)
        if vector.shape != (self.obs_dim,):
            raise ValueError(f"构造出的观测形状 {vector.shape} 与模型要求 {(self.obs_dim,)} 不一致")
        if not np.isfinite(vector).all():
            raise ValueError("构造出的观测包含 NaN/Inf")
        return vector

    def reset(self, observation: Any) -> None:
        """设置 rollout 的初始观测；可传 13 维数组或 snapshot 字典。"""
        self._last_obs = self._coerce_observation(observation)

    # ---------------------------------------------------------------- 推理
    def act(self, obs: Any) -> np.ndarray:
        """输入一帧观测，返回 7 维反归一化后的动作（``numpy.float32``，形状 ``(7,)``）。"""
        vector = self._coerce_observation(obs)
        transformed = self.normalizer.transform(vector.reshape(1, -1))
        with torch.no_grad():
            x = torch.from_numpy(transformed).to(self.device)
            output = self.model(x).detach().to("cpu").numpy().reshape(-1)
        if self.action_normalizer is not None:
            output = self.action_normalizer.inverse_transform(output.reshape(1, -1)).reshape(-1)
        action = np.asarray(output, dtype=np.float32)
        if action.shape != (self.act_dim,):
            raise RuntimeError(
                f"模型输出形状 {action.shape} 与动作维度 {(self.act_dim,)} 不一致"
            )
        if not np.isfinite(action).all():
            raise RuntimeError("策略输出了 NaN/Inf 动作，拒绝下发")
        return action

    def decode_action(
        self,
        action: Sequence[float] | np.ndarray,
        q_now: Sequence[float] | np.ndarray,
        *,
        max_gripper_m: float = 0.056,
    ) -> tuple[np.ndarray, float]:
        """将模型输出的 7 维动作解码为实际下发给执行器的 ``(q_target, gripper_opening_m)``。"""
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size < 7:
            raise ValueError(f"策略动作维度不足：{a.shape}")
        q_cur = np.asarray(q_now, dtype=np.float64).reshape(6)
        if self.action_mode == "delta_q":
            q_target = q_cur + np.clip(a[:6], -0.45, 0.45)
        else:
            q_target = a[:6].copy()
        grip = float(np.clip(a[6], 0.0, float(max_gripper_m)))
        return q_target, grip

    def act_snapshot(
        self,
        snapshot: dict[str, Any],
        *,
        goal_pos: Sequence[float] | np.ndarray | None = None,
        target_object_name: str | None = None,
    ) -> np.ndarray:
        """便捷方法：snapshot -> 动作。"""
        return self.act(
            self.build_obs(
                snapshot,
                self.joint_names,
                goal_pos=goal_pos,
                target_object_name=target_object_name,
            )
        )

    # ---------------------------------------------------------------- rollout
    def rollout(
        self,
        apply_action: Callable[[np.ndarray], Any],
        n_steps: int,
        hz: float = 10.0,
        obs0: Any = None,
        *,
        obs_provider: Callable[[], Any] | None = None,
        realtime: bool = True,
    ) -> list[np.ndarray]:
        """执行闭环 rollout，返回每一步下发的 7 维动作列表。

        参数
        ----
        apply_action:
            执行一个动作并返回“执行后的新观测”的回调。返回值可以是
            ``Simulator.snapshot()`` 字典或 13/19 维数组；若返回 None，则必须
            同时提供 ``obs_provider``（每步结束后由它读取新观测）。
        n_steps:
            步数。
        hz:
            控制频率；默认按 ``realtime=True`` 以 ``1/hz`` 秒为节拍等待，使真实
            回合的耗时符合控制频率。
        obs0 / obs_provider:
            初始观测与可选的新观测来源。若都未提供，则使用最近一次
            :meth:`reset` 设置的观测；仍然没有则抛 ValueError，绝不静默使用
            全零观测。
        realtime:
            是否按 ``hz`` 等待，默认 True（真实回合）；离线/测试可设为 False
            尽快生成动作而不 sleep。

        返回
        ----
        list[numpy.ndarray]
            每项形状 ``(7,)``，顺序与执行顺序一致。
        """
        if not callable(apply_action):
            raise TypeError("apply_action 必须是可调用对象")
        if obs_provider is not None and not callable(obs_provider):
            raise TypeError("obs_provider 必须是可调用对象或 None")
        if isinstance(n_steps, bool) or not isinstance(n_steps, int):
            raise TypeError(f"n_steps 必须是整数，实际为 {n_steps!r}")
        if n_steps < 0:
            raise ValueError(f"n_steps 不能为负数，实际为 {n_steps}")
        if isinstance(hz, bool) or not isinstance(hz, (int, float)) or not math.isfinite(float(hz)) or float(hz) <= 0:
            raise ValueError(f"hz 必须是正的有限数值，实际为 {hz!r}")
        if not isinstance(realtime, bool):
            raise TypeError("realtime 必须是布尔值")

        if obs0 is not None:
            observation = self._coerce_observation(obs0)
        elif obs_provider is not None:
            observation = self._coerce_observation(obs_provider())
        elif self._last_obs is not None:
            observation = self._last_obs.copy()
        else:
            raise ValueError(
                "rollout 缺少初始观测：请传入 obs0 / obs_provider，"
                "或先调用 reset(snapshot)"
            )

        period = 1.0 / float(hz)
        deadline = time.monotonic()
        actions: list[np.ndarray] = []
        for _ in range(n_steps):
            action = self.act(observation)
            actions.append(action.copy())
            next_observation = apply_action(action)
            if next_observation is not None:
                observation = self._coerce_observation(next_observation)
            elif obs_provider is not None:
                observation = self._coerce_observation(obs_provider())
            else:
                raise ValueError(
                    "apply_action 未返回新观测，且未提供 obs_provider，"
                    "无法继续闭环 rollout（请在回调中返回最新 snapshot）"
                )
            self._last_obs = observation
            if realtime:
                deadline += period
                delay = deadline - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
        return actions

    # -------------------------------------------------------------- 内部
    def _coerce_observation(self, observation: Any) -> np.ndarray:
        if observation is None:
            raise TypeError("观测不能为 None")
        if isinstance(observation, dict):
            return self.build_obs(observation, self.joint_names)
        if isinstance(observation, (str, bytes)):
            raise TypeError("观测不能是字符串")
        try:
            vector = np.asarray(observation, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError("观测必须是一维数值数组或 snapshot 字典") from exc
        if vector.shape != (self.obs_dim,):
            raise ValueError(f"观测维度必须是 {self.obs_dim}，实际为 {vector.shape[0]}")
        if not np.isfinite(vector).all():
            raise ValueError("观测包含 NaN/Inf")
        return vector


__all__ = ["PolicyRunner", "DEFAULT_JOINT_NAMES"]
