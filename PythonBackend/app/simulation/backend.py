"""物理仿真后端抽象接口（PhysicsBackend）。

为 MuJoCoSimulator 提供统一契约，并预留 MJX / 多臂仿真后端扩展能力。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import mujoco
    from .robot_profile import RobotBinding, RobotProfile
    from .scene import SceneSpec


class PhysicsBackend(ABC):
    """物理引擎抽象基类：物理状态唯一权威。"""

    model: "mujoco.MjModel"
    data: "mujoco.MjData"
    scene: "SceneSpec"
    profile: "RobotProfile"
    binding: "RobotBinding"

    @abstractmethod
    def rebuild_scene(self, scene: "SceneSpec", *, profile: "RobotProfile | None" = None) -> None:
        """重建仿真场景与/或切换机器人配置。"""

    @abstractmethod
    def step_once(self, force: bool = False) -> None:
        """推进一个控制周期。"""

    @abstractmethod
    def reset(self, keep_objects: bool = True) -> None:
        """重置仿真至初始位姿。"""

    @abstractmethod
    def set_joint_targets(self, q: np.ndarray) -> None:
        """设置机械臂关节位置目标（弧度）。"""

    @abstractmethod
    def set_gripper_opening(self, opening_m: float) -> None:
        """设置夹爪开口目标（米）。"""

    @abstractmethod
    def set_object_pose(
        self,
        object_id: str,
        pos: tuple[float, float, float] | np.ndarray,
        quat: tuple[float, float, float, float] | np.ndarray | None = None,
    ) -> bool:
        """热更新自由物体位姿（零重编译）。"""

    @abstractmethod
    def update_zone(
        self,
        index: int,
        pos: tuple[float, float, float] | np.ndarray,
        radius: float | None = None,
    ) -> bool:
        """热更新目标区域位姿与半径（零重编译）。"""

    @abstractmethod
    def joint_positions(self) -> np.ndarray:
        """读取机械臂当前关节位置（弧度）。"""

    @abstractmethod
    def joint_velocities(self) -> np.ndarray:
        """读取机械臂当前关节速度（rad/s）。"""

    @abstractmethod
    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 TCP 世界位置与旋转矩阵。"""

    @abstractmethod
    def snapshot(
        self,
        *,
        include_debug: bool = False,
        dynamic_bodies_only: bool = False,
    ) -> dict[str, Any]:
        """导出结构化物理状态快照。"""

    @abstractmethod
    def display_model(self, *, scene_revision: int = 0) -> dict[str, Any]:
        """导出 3D 显示模型描述。"""
