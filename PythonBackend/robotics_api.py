"""用户脚本入口模块：在 IDE 中写 `from robotics_api import robot` 即可。

真实的实现位于 app/userapi/robotics_api.py，本文件只做路径转发。
"""
from app.userapi.robotics_api import Gripper, RobotAPI, RobotError, robot

__all__ = ["robot", "RobotAPI", "RobotError", "Gripper"]
