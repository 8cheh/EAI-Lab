"""生成 MuJoCo MJCF 场景模型（自建六轴工业机械臂 + 平行两指夹爪 + 实验台）。

机械臂几何、质量、惯量、关节限制全部由本文件生成，模型许可为本项目自有
（不包含任何第三方商业机器人模型）。生成的 XML 字符串交给 MuJoCo 编译，
MuJoCo 是唯一的物理状态来源。
"""
from __future__ import annotations

import math
from typing import Any

from .scene import (
    COLOR_RGB,
    CYLINDER_HEIGHT,
    TABLE_CENTER,
    TABLE_HALF,
    ObjectSpec,
    SceneSpec,
)

# ---------------------------------------------------------------- 机器人常量
# 关节顺序固定为 J1..J6，随后是两根手指（滑轨）。
JOINT_NAMES = ["J1", "J2", "J3", "J4", "J5", "J6"]
GRIPPER_JOINTS = ["finger_left", "finger_right"]

# 关节限制（弧度）——同时写进 MJCF 与元数据，保证仿真与界面一致
JOINT_LIMITS_RAD: dict[str, tuple[float, float]] = {
    "J1": (math.radians(-170.0), math.radians(170.0)),
    "J2": (math.radians(-160.0), math.radians(85.0)),
    "J3": (math.radians(-150.0), math.radians(150.0)),
    "J4": (math.radians(-180.0), math.radians(180.0)),
    "J5": (math.radians(-120.0), math.radians(120.0)),
    "J6": (math.radians(-180.0), math.radians(180.0)),
}

# 关节最大速度（rad/s）与加速度，用于轨迹规划
JOINT_VEL_LIMIT = {
    "J1": 2.0, "J2": 2.0, "J3": 2.2, "J4": 3.0, "J5": 3.0, "J6": 3.2,
}
JOINT_ACC_LIMIT = {
    "J1": 6.0, "J2": 6.0, "J3": 6.0, "J4": 9.0, "J5": 9.0, "J6": 9.0,
}

# 几何尺寸（米）——连杆骨架
SHOULDER_Z = 0.145          # J2 相对 J1 的高度
UPPER_ARM_LEN = 0.360       # J2 -> J3
FOREARM_LEN = 0.280         # J3 -> J4
WRIST_ROLL_LEN = 0.060      # J4 -> J5
WRIST_PITCH_LEN = 0.055     # J5 -> J6
TCP_OFFSET = 0.055          # J6 -> TCP
BASE_HEIGHT = 0.130         # 底座顶面 -> J1 关节

FINGER_OPEN = 0.0           # 滑轨 0 = 张开
FINGER_CLOSED = 0.028       # 滑轨最大 = 闭合（单指行程）
GRASP_MAX_WIDTH = 0.056     # 最大可抓宽度（米）

CAMERA_NAMES = ["wrist_cam", "top_cam", "side_cam"]


def _hex(rgb: tuple[int, int, int]) -> tuple[float, float, float, float]:
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)


def _mat(name: str, rgba: tuple[float, float, float, float]) -> str:
    return f'    <material name="{name}" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.2f}"/>'


def _obj_geoms(obj: ObjectSpec) -> str:
    st = obj.size_tuple()
    size = " ".join(f"{v:.5f}" for v in st)
    if obj.kind in ("cube", "stack_cube"):
        gtype = "box"
    elif obj.kind == "sphere":
        gtype = "sphere"
    elif obj.kind == "cylinder":
        gtype = "cylinder"
    else:  # pragma: no cover - 已在 scene 校验
        raise ValueError(f"未知物体类型: {obj.kind}")
    mat = f"mat_{obj.color}"
    return (
        f'      <body name="obj_{obj.object_id}" pos="{obj.pos[0]:.4f} {obj.pos[1]:.4f} {obj.pos[2]:.4f}">\n'
        f'        <freejoint name="free_{obj.object_id}"/>\n'
        f'        <geom name="obj_{obj.object_id}" type="{gtype}" size="{size}" material="{mat}"'
        f' mass="{obj.mass_kg:.4f}" contype="8" conaffinity="13"'
        f' friction="1.6 0.02 0.001" solref="0.004 1" solimp="0.95 0.99 0.001"/>\n'
        f'      </body>\n'
    )


def _zones(zone_list) -> str:
    out = []
    for i, z in enumerate(zone_list):
        out.append(
            f'    <body name="zone_{i}" pos="{z.pos[0]:.4f} {z.pos[1]:.4f} 0.0015">\n'
            f'      <geom type="cylinder" size="{z.radius:.4f} 0.0015" contype="0" conaffinity="0"'
            f' rgba="0.15 0.75 0.35 0.35" mass="0"/>\n'
            f'    </body>\n'
        )
    return "".join(out)


def build_mjcf(scene: SceneSpec, *, with_objects: bool = True) -> str:
    """把 SceneSpec 编译为 MJCF XML 字符串。"""
    materials = [_mat("mat_arm", (0.82, 0.84, 0.86, 1.0))]
    materials.append(_mat("mat_arm_dark", (0.28, 0.30, 0.33, 1.0)))
    materials.append(_mat("mat_table", (0.80, 0.80, 0.82, 1.0)))
    materials.append(_mat("mat_floor", (0.62, 0.63, 0.65, 1.0)))
    materials.append(_mat("mat_finger", (0.20, 0.22, 0.25, 1.0)))
    for color, rgb in COLOR_RGB.items():
        materials.append(_mat(f"mat_{color}", _hex(rgb) + (1.0,)))

    fx, fy, fz = TABLE_CENTER
    thx, thy, thz = TABLE_HALF
    legs = []
    leg_len = 0.70  # 桌面下沿 -0.04 到地面 -0.74
    for sx in (-1, 1):
        for sy in (-1, 1):
            legs.append(
                f'    <body name="leg_{sx}_{sy}" pos="{fx + sx * (thx - 0.04):.4f} {fy + sy * (thy - 0.04):.4f} {-2 * thz:.4f}">\n'
                f'      <geom name="leggeo_{sx}_{sy}" type="cylinder" size="0.018 {leg_len / 2:.4f}"'
                f' pos="0 0 {-leg_len / 2:.4f}" contype="0" conaffinity="0" material="mat_arm_dark"/>\n'
                f'    </body>\n'
            )

    objects_xml = "".join(_obj_geoms(o) for o in scene.objects) if with_objects else ""
    zones_xml = _zones(scene.zones)

    return f"""<mujoco model="eai_lab">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="12" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480" fovy="45"/>
    <quality shadowsize="1024" offsamples="2"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.55 0.55 0.55" specular="0.08 0.08 0.08"/>
    <map znear="0.01" zfar="4.0"/>
  </visual>
  <default>
    <default class="arm">
      <joint type="hinge" armature="0.05" damping="1.6" frictionloss="0.04"/>
      <geom type="capsule" material="mat_arm" contype="1" conaffinity="13" density="1150" rgba="0.82 0.84 0.86 1"/>
      <position kp="2200" kv="120" forcerange="-240 240"/>
    </default>
    <default class="wrist">
      <joint type="hinge" armature="0.06" damping="1.2" frictionloss="0.03"/>
      <geom type="capsule" material="mat_arm" contype="1" conaffinity="13" density="1150" rgba="0.82 0.84 0.86 1"/>
      <position kp="900" kv="45" forcerange="-90 90"/>
    </default>
    <default class="grip">
      <joint type="slide" armature="0.001" damping="2.0" frictionloss="0.02"/>
      <geom type="box" material="mat_finger" contype="1" conaffinity="13" density="1100"
            friction="2.0 0.05 0.001"/>
      <position kp="1200" kv="30" forcerange="-32 32"/>
    </default>
  </default>
  <asset>
{chr(10).join(materials)}
  </asset>
  <worldbody>
    <light name="room_light" pos="0.6 0.2 2.0" dir="-0.25 -0.1 -1" directional="true"
           diffuse="0.55 0.55 0.55" ambient="0.16 0.16 0.16" specular="0.05 0.05 0.05"/>
    <!-- 地面 -->
    <geom name="floor" type="plane" size="4 4 0.05" pos="0 0 -0.74" material="mat_floor"
          contype="4" conaffinity="13"/>
    <!-- 实验台 -->
    <body name="table" pos="{fx:.4f} {fy:.4f} {fz:.4f}">
      <geom name="table_top" type="box" size="{thx:.4f} {thy:.4f} {thz:.4f}" material="mat_table"
            contype="4" conaffinity="13"/>
    </body>
{chr(10).join(legs)}
    <!-- 机械臂底座（固定） -->
    <body name="base" pos="0 0 0">
      <geom name="base_plate" type="cylinder" size="0.095 0.02" pos="0 0 0.02" material="mat_arm_dark"
            contype="1" conaffinity="13"/>
      <geom name="base_body" type="cylinder" size="0.072 0.045" pos="0 0 0.085" material="mat_arm"
            contype="1" conaffinity="13"/>
      <!-- J1 回转 -->
      <body name="link1" pos="0 0 {BASE_HEIGHT:.4f}">
        <joint name="J1" axis="0 0 1" pos="0 0 0" range="{JOINT_LIMITS_RAD['J1'][0]:.5f} {JOINT_LIMITS_RAD['J1'][1]:.5f}"/>
        <geom name="l1_turret" type="cylinder" size="0.070 0.035" pos="0 0 0.035" material="mat_arm"/>
        <geom name="l1_bracket" type="box" size="0.045 0.052 0.048" pos="0 0 0.108" material="mat_arm"/>
        <!-- J2 肩部俯仰 -->
        <body name="link2" pos="0 0 {SHOULDER_Z:.4f}">
          <joint name="J2" axis="0 1 0" pos="0 0 0" range="{JOINT_LIMITS_RAD['J2'][0]:.5f} {JOINT_LIMITS_RAD['J2'][1]:.5f}"/>
          <geom name="l2_upper" type="capsule" size="0.045 {UPPER_ARM_LEN / 2 - 0.05:.4f}" pos="0 0 {UPPER_ARM_LEN / 2:.4f}"/>
          <geom name="l2_elbow" type="sphere" size="0.042" pos="0 0 {UPPER_ARM_LEN:.4f}" material="mat_arm_dark"/>
          <!-- J3 肘部俯仰 -->
          <body name="link3" pos="0 0 {UPPER_ARM_LEN:.4f}">
            <joint name="J3" axis="0 1 0" pos="0 0 0" range="{JOINT_LIMITS_RAD['J3'][0]:.5f} {JOINT_LIMITS_RAD['J3'][1]:.5f}"/>
            <geom name="l3_forearm" type="capsule" size="0.036 {FOREARM_LEN / 2 - 0.04:.4f}" pos="0 0 {FOREARM_LEN / 2:.4f}"/>
            <geom name="l3_wristroll" type="cylinder" size="0.027 0.030" pos="0 0 {FOREARM_LEN:.4f}" material="mat_arm_dark"/>
            <!-- J4 腕部回转 -->
            <body name="link4" pos="0 0 {FOREARM_LEN:.4f}">
              <joint name="J4" class="wrist" axis="0 0 1" pos="0 0 0" range="{JOINT_LIMITS_RAD['J4'][0]:.5f} {JOINT_LIMITS_RAD['J4'][1]:.5f}"/>
              <geom name="l4_roll" type="cylinder" size="0.028 0.030" pos="0 0 {WRIST_ROLL_LEN:.4f}"/>
              <!-- J5 腕部俯仰 -->
              <body name="link5" pos="0 0 {WRIST_ROLL_LEN:.4f}">
                <joint name="J5" class="wrist" axis="0 1 0" pos="0 0 0" range="{JOINT_LIMITS_RAD['J5'][0]:.5f} {JOINT_LIMITS_RAD['J5'][1]:.5f}"/>
                <geom name="l5_wrist" type="sphere" size="0.030" pos="0 0 0"/>
                <geom name="l5_neck" type="cylinder" size="0.024 0.030" pos="0 0 {WRIST_PITCH_LEN / 2:.4f}" material="mat_arm_dark"/>
                <!-- J6 末端回转 + 夹爪 -->
                <body name="link6" pos="0 0 {WRIST_PITCH_LEN:.4f}">
                  <joint name="J6" class="wrist" axis="0 0 1" pos="0 0 0" range="{JOINT_LIMITS_RAD['J6'][0]:.5f} {JOINT_LIMITS_RAD['J6'][1]:.5f}"/>
                  <geom name="l6_flange" type="cylinder" size="0.030 0.012" pos="0 0 0.008" material="mat_arm_dark"/>
                  <geom name="grip_palm" type="box" size="0.055 0.020 0.012" pos="0 0 0.020" contype="1" conaffinity="13"/>
                  <site name="tcp" pos="0 0 {TCP_OFFSET:.4f}" size="0.007" rgba="0.1 0.9 0.3 0.9"/>
                  <camera name="wrist_cam" pos="0 -0.062 0.030" euler="3.14159 0 0" fovy="52"/>
                  <body name="finger_left" pos="-0.035 0 0.032">
                    <joint name="finger_left" class="grip" axis="1 0 0" pos="0 0 0" range="0 {FINGER_CLOSED:.4f}"/>
                    <geom name="fl_geo" type="box" size="0.006 0.018 0.030" pos="0 0 0.030" contype="1" conaffinity="13" mass="0.028"/>
                  </body>
                  <body name="finger_right" pos="0.035 0 0.032">
                    <joint name="finger_right" class="grip" axis="-1 0 0" pos="0 0 0" range="0 {FINGER_CLOSED:.4f}"/>
                    <geom name="fr_geo" type="box" size="0.006 0.018 0.030" pos="0 0 0.030" contype="1" conaffinity="13" mass="0.028"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <!-- RGB-D 俯视相机（固定安装于实验台正上方） -->
    <camera name="top_cam" pos="0.34 0.0 1.05" quat="1 0 0 0" fovy="45"/>
    <!-- RGB-D 侧视相机（约 57° 俯角，用于俯视被机械臂遮挡时的视觉闭环） -->
    <camera name="side_cam" pos="0.34 -0.85 0.55" euler="0.999 0 0" fovy="45"/>
    <!-- 实验物体 -->
{objects_xml}    <!-- 目标区域 -->
{zones_xml}  </worldbody>
  <contact>
    <!-- 相邻腕部连杆的几何在极限姿态下会相切：这不是真实碰撞，排除以免误报 -->
    <exclude body1="link3" body2="link5"/>
  </contact>
  <actuator>
    <position name="aJ1" class="arm" joint="J1" ctrlrange="{JOINT_LIMITS_RAD['J1'][0]:.5f} {JOINT_LIMITS_RAD['J1'][1]:.5f}"/>
    <position name="aJ2" class="arm" joint="J2" ctrlrange="{JOINT_LIMITS_RAD['J2'][0]:.5f} {JOINT_LIMITS_RAD['J2'][1]:.5f}"/>
    <position name="aJ3" class="arm" joint="J3" ctrlrange="{JOINT_LIMITS_RAD['J3'][0]:.5f} {JOINT_LIMITS_RAD['J3'][1]:.5f}"/>
    <position name="aJ4" class="wrist" joint="J4" ctrlrange="{JOINT_LIMITS_RAD['J4'][0]:.5f} {JOINT_LIMITS_RAD['J4'][1]:.5f}"/>
    <position name="aJ5" class="wrist" joint="J5" ctrlrange="{JOINT_LIMITS_RAD['J5'][0]:.5f} {JOINT_LIMITS_RAD['J5'][1]:.5f}"/>
    <position name="aJ6" class="wrist" joint="J6" ctrlrange="{JOINT_LIMITS_RAD['J6'][0]:.5f} {JOINT_LIMITS_RAD['J6'][1]:.5f}"/>
    <position name="aGripL" class="grip" joint="finger_left" ctrlrange="0 {FINGER_CLOSED:.4f}"/>
    <position name="aGripR" class="grip" joint="finger_right" ctrlrange="0 {FINGER_CLOSED:.4f}"/>
  </actuator>
</mujoco>
"""


def robot_metadata() -> dict[str, Any]:
    """给前端使用的机械臂几何/限制元数据（用于 3D 显示与参数面板）。"""
    return {
        "name": "EAI-A6（自建六轴工业机械臂）",
        "dof": 6,
        "joints": [
            {
                "name": n,
                "min_rad": round(JOINT_LIMITS_RAD[n][0], 6),
                "max_rad": round(JOINT_LIMITS_RAD[n][1], 6),
                "max_vel": JOINT_VEL_LIMIT[n],
            }
            for n in JOINT_NAMES
        ],
        "gripper": {
            "joints": GRIPPER_JOINTS,
            "travel_m": FINGER_CLOSED,
            "max_width_m": GRASP_MAX_WIDTH,
            "type": "两指平行夹爪",
        },
        "geometry": {
            "base_height_m": BASE_HEIGHT,
            "shoulder_offset_m": SHOULDER_Z,
            "upper_arm_m": UPPER_ARM_LEN,
            "forearm_m": FOREARM_LEN,
            "wrist_roll_m": WRIST_ROLL_LEN,
            "wrist_pitch_m": WRIST_PITCH_LEN,
            "tcp_offset_m": TCP_OFFSET,
            "max_reach_m": round(BASE_HEIGHT + SHOULDER_Z + UPPER_ARM_LEN + FOREARM_LEN
                                 + WRIST_ROLL_LEN + WRIST_PITCH_LEN + TCP_OFFSET, 4),
        },
        "cameras": CAMERA_NAMES,
        "table": {"center": list(TABLE_CENTER), "half": list(TABLE_HALF)},
    }
