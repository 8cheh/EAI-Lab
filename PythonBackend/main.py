"""具身智能实验室 · 后端启动入口。

用法：
    python main.py                 # 默认 127.0.0.1:8765
    python main.py --port 8766     # 自定义端口
    python main.py --no-realtime   # 无节拍（测试/基准用，仿真尽可能快）
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.server import create_app  # noqa: E402
from app.config import DATA_DIR, SETTINGS  # noqa: E402
from app.lab import Laboratory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="具身智能实验室后端")
    parser.add_argument("--host", default=SETTINGS.host)
    parser.add_argument("--port", type=int, default=SETTINGS.port)
    parser.add_argument("--scene", default=SETTINGS.default_scene)
    parser.add_argument("--no-realtime", action="store_true",
                        help="不使用实时节拍（仿真尽可能快地推进）")
    parser.add_argument("--log-level", default="info")
    parser.add_argument(
        "--allow-remote", action="store_true",
        help="允许绑定非回环地址（本服务无鉴权，仅用于受控局域网；默认拒绝）")
    args = parser.parse_args()

    loopback = {"127.0.0.1", "localhost", "::1"}
    if args.host not in loopback and not args.allow_remote:
        print(
            f"拒绝绑定非本机地址 {args.host!r}：后端无鉴权。"
            "若确需对外监听，请显式加上 --allow-remote。",
            file=sys.stderr,
        )
        return 2

    SETTINGS.host = args.host
    SETTINGS.port = args.port

    lab = Laboratory(scene_name=args.scene, realtime=not args.no_realtime)
    app = create_app(lab)

    print("=" * 68)
    print(" 具身智能实验室 · Embodied AI Laboratory")
    print(f" 后端服务: http://{args.host}:{args.port}")
    print(f" 协议版本: {SETTINGS.protocol_version}   物理: MuJoCo {(mujoco_version())}")
    print(f" 控制频率: {SETTINGS.sim_control_hz:.0f} Hz   状态推送: {SETTINGS.state_hz:.0f} Hz")
    print(f" 数据目录: {DATA_DIR}")
    print(" 按 Ctrl+C 退出")
    print("=" * 68)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level,
                    ws_ping_interval=20, ws_ping_timeout=20)
    except KeyboardInterrupt:
        pass
    finally:
        lab.shutdown()
    return 0


def mujoco_version() -> str:
    try:
        import mujoco
        return mujoco.__version__
    except Exception:
        return "未安装"


if __name__ == "__main__":
    raise SystemExit(main())
