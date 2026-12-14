"""全局配置与路径（全部为本机路径，不依赖云端）。

项目根目录 = PythonBackend 的上一级；所有科研数据落在 <root>/Data 下。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "PythonBackend").is_dir() and (parent / "Data").is_dir():
            return parent
    return here.parents[2]


ROOT = Path(os.environ.get("EAI_LAB_ROOT", _project_root())).resolve()
DATA_DIR = Path(os.environ.get("EAI_LAB_DATA", ROOT / "Data")).resolve()
DB_DIR = DATA_DIR / "database"
DEMO_DIR = DATA_DIR / "demonstrations"
MODEL_DIR = DATA_DIR / "models"
LOG_DIR = DATA_DIR / "logs"
EXPORT_DIR = DATA_DIR / "exports"
FLOW_DIR = DATA_DIR / "flows"
EXPERIMENT_DIR = DATA_DIR / "experiments"
RUN_DIR = DATA_DIR / "runs"
SCRIPT_DIR = DATA_DIR / "scripts"
DB_PATH = DB_DIR / "eai_lab.sqlite3"

for _p in (DATA_DIR, DB_DIR, DEMO_DIR, MODEL_DIR, LOG_DIR, EXPORT_DIR, FLOW_DIR,
           EXPERIMENT_DIR, RUN_DIR, SCRIPT_DIR):
    _p.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8765
    protocol_version: str = "1.0"
    sim_control_hz: float = 100.0
    sim_physics_dt: float = 0.002
    state_hz: float = 30.0
    default_scene: str = "basic"
    # 低配置模式：默认开启（降低渲染分辨率、限制训练线程、限制回放数据量）
    low_end_mode: bool = True
    default_vision_width: int = 320
    default_vision_height: int = 240
    vision_max_width: int = 640
    training_threads: int = 2
    script_timeout_s: float = 120.0
    script_max_memory_mb: int = 2048
    max_demos_listed: int = 200
    server_version: str = "0.1.0"
    # 仅允许本机浏览器页面跨源访问；Godot 原生客户端不发送 Origin，不受影响。
    cors_origins: list[str] = field(
        default_factory=lambda: ["http://localhost", "http://127.0.0.1"])

    def __post_init__(self) -> None:
        # 低配模式必须和真实参数联动，避免 health/settings 报低配、实际仍按高配运行。
        self.apply_low_end_mode(self.low_end_mode)

    def apply_low_end_mode(self, low: bool) -> None:
        """统一切换低配模式的实际参数（状态频率 + 默认视觉分辨率 + 训练线程）。"""
        self.low_end_mode = bool(low)
        self.state_hz = 15.0 if low else 30.0
        self.default_vision_width = 240 if low else 320
        self.default_vision_height = 180 if low else 240
        # 低配固定 2 线程；高配用声明值（仍可被环境覆盖）
        if low:
            self.training_threads = 2


SETTINGS = Settings()

# 从环境变量覆盖（启动脚本/测试用）
if os.environ.get("EAI_PORT"):
    SETTINGS.port = int(os.environ["EAI_PORT"])
if os.environ.get("EAI_LOW_END") in ("0", "false", "False"):
    SETTINGS.apply_low_end_mode(False)
elif os.environ.get("EAI_LOW_END") in ("1", "true", "True"):
    SETTINGS.apply_low_end_mode(True)
