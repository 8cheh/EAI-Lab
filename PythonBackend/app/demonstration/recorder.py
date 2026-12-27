"""示教录制：把真实仿真过程逐帧写成示教数据（jsonl.gz）。

数据格式见 Docs/API.md 与 app/learning/dataset.py。每一帧都来自 MuJoCo 的
真实状态，不包含任何回放过的动画或人工编造数值。
"""
from __future__ import annotations

import gzip
import json
import threading
import time
from pathlib import Path
from typing import Any

from ..config import DEMO_DIR
from ..simulation.engine import SimulationEngine


class DemonstrationRecorder:
    def __init__(self, engine: SimulationEngine, *, demo_dir: Path | None = None) -> None:
        self.engine = engine
        self.demo_dir: Path | None = Path(demo_dir) if demo_dir is not None else None
        self.lock = threading.RLock()
        self._recording = False
        self._paused = False
        self._frames: list[dict[str, Any]] = []
        self._task = "free"
        self._meta: dict[str, Any] = {}
        self._scene: dict[str, Any] = {}
        self._started_at = 0.0
        self._t_start = 0.0
        self._last_path: Path | None = None
        self._tick_hook = self._on_tick

    # -------------------------------------------------------------- 控制
    def start(
        self,
        task: str = "free",
        meta: dict[str, Any] | None = None,
        *,
        attach_tick_listener: bool = True,
    ) -> dict[str, Any]:
        with self.lock:
            if self._recording:
                raise RuntimeError("已经在录制示教，请先结束当前录制")
            self._recording = True
            self._paused = False
            self._frames = []
            self._task = task
            self._meta = dict(meta or {})
            self._scene = self.engine.sim.scene.to_dict()
            self._started_at = time.time()
            self._t_start = float(self.engine.sim.data.time)
            self._attached_tick = bool(attach_tick_listener)
            if self._attached_tick:
                self.engine.add_tick_listener(self._tick_hook)
        self.engine.log("info", "demo", f"开始录制示教（任务：{task}）")
        return self.status()

    def pause(self) -> dict[str, Any]:
        with self.lock:
            if not self._recording:
                raise RuntimeError("当前没有正在录制的示教")
            self._paused = True
        self.engine.log("info", "demo", "示教录制已暂停")
        return self.status()

    def resume(self) -> dict[str, Any]:
        with self.lock:
            if not self._recording:
                raise RuntimeError("当前没有正在录制的示教")
            self._paused = False
        self.engine.log("info", "demo", "示教录制已继续")
        return self.status()

    def _build_frame(
        self,
        snap: dict[str, Any],
        *,
        action_q: list[float] | None = None,
        action_gripper: float | None = None,
        include_bodies: bool = True,
    ) -> dict[str, Any]:
        sim = self.engine.sim
        ctrl_q = (
            [float(v) for v in action_q]
            if action_q is not None
            else [float(v) for v in sim.current_targets()]
        )
        ctrl_grip = (
            float(action_gripper)
            if action_gripper is not None
            else float(sim.current_gripper_command())
        )
        frame: dict[str, Any] = {
            "type": "frame",
            "t": round(float(snap["sim_time"]) - self._t_start, 5),
            "q": [j["pos"] for j in snap["joints"]],
            "qd": [j["vel"] for j in snap["joints"]],
            "tcp": {
                "pos": snap["tcp"]["pos"],
                "quat": snap["tcp"]["quat"],
                "euler": snap["tcp"]["euler"],
            },
            "gripper": snap["gripper"]["opening_m"],
            "grasp_contact": bool((snap.get("grasp") or {}).get("contact", False)),
            "action_q": ctrl_q,
            "action_gripper": ctrl_grip,
            "objects": [
                {
                    "id": o["id"],
                    "name": o.get("name", ""),
                    "kind": o.get("kind", ""),
                    "color": o.get("color", ""),
                    "pos": o["pos"],
                    "quat": o["quat"],
                }
                for o in snap["objects"]
            ],
        }
        if include_bodies:
            frame["bodies"] = snap.get("bodies", [])
        return frame

    def record_frame(
        self,
        snap: dict[str, Any] | None = None,
        *,
        action_q: list[float] | None = None,
        action_gripper: float | None = None,
        include_bodies: bool = False,
    ) -> None:
        """显式追加一帧真实 MuJoCo 状态（用于离线确定性批量示教采集）。"""
        with self.lock:
            if not self._recording or self._paused:
                return
            s = snap if snap is not None else self.engine.sim.snapshot()
            self._frames.append(
                self._build_frame(
                    s,
                    action_q=action_q,
                    action_gripper=action_gripper,
                    include_bodies=include_bodies,
                )
            )

    def _on_tick(self, _step: int) -> None:
        with self.lock:
            if not self._recording or self._paused:
                return
            snap = self.engine.sim.snapshot()
            self._frames.append(self._build_frame(snap, include_bodies=True))

    # -------------------------------------------------------------- 结束
    def stop(self, *, success: bool = False) -> dict[str, Any]:
        with self.lock:
            if not self._recording:
                raise RuntimeError("当前没有正在录制的示教")
            self._recording = False
            self._paused = False
            frames = self._frames
            self._frames = []
            task = self._task
            scene = self._scene
            meta = self._meta
            started = self._started_at
        try:
            self.engine.remove_tick_listener(self._tick_hook)
        except Exception:
            pass
        if not frames:
            raise RuntimeError("录制期间没有采集到任何帧（仿真可能处于暂停状态）")

        now = time.time()
        stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime(now))
        name = f"demo_{stamp}"
        out_dir = Path(self.demo_dir) if self.demo_dir is not None else DEMO_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}.jsonl.gz"
        idx = 0
        while path.exists():
            idx += 1
            name = f"demo_{stamp}_{idx}"
            path = out_dir / f"{name}.jsonl.gz"
        duration = float(frames[-1]["t"]) - float(frames[0]["t"])
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(json.dumps({
                "type": "header",
                "name": name,
                "task": task,
                "created_at": now,
                "control_hz": float(self.engine.control_hz),
                "seed": scene.get("seed"),
                "task_spec": scene.get("task"),
                "scene": scene,
                "robot": {"joints": list(self.engine.sim.profile.arm_joints)},
                "meta": meta,
                "n_hint": len(frames),
            }, ensure_ascii=False) + "\n")
            for fr in frames:
                f.write(json.dumps(fr, ensure_ascii=False) + "\n")
            f.write(json.dumps({"type": "footer", "success": bool(success),
                                "n": len(frames), "duration_s": duration},
                               ensure_ascii=False) + "\n")
        with self.lock:
            self._last_path = path
        self.engine.log("info", "demo", f"示教录制完成：{len(frames)} 帧，{duration:.2f} s")
        return {
            "name": name,
            "task": task,
            "path": str(path),
            "n_frames": len(frames),
            "duration_s": duration,
            "success": bool(success),
            "started_at": started,
            "scene": scene,
            "meta": meta,
        }

    def cancel(self) -> None:
        with self.lock:
            self._recording = False
            self._paused = False
            self._frames = []
        try:
            self.engine.remove_tick_listener(self._tick_hook)
        except Exception:
            pass
        self.engine.log("warn", "demo", "示教录制已取消")

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "recording": self._recording,
                "paused": self._paused,
                "task": self._task,
                "frames": len(self._frames),
                "duration_s": (float(self._frames[-1]["t"]) if self._frames else 0.0),
                "last_path": str(self._last_path) if self._last_path else None,
            }


def _relabel_near_identity_actions(frames: list[dict], eps: float = 1e-3) -> None:
    """当 action_q≈q（近恒等标签）时，改用下一帧关节位姿作为动作，改善 BC 闭环。

    不改变动作维度；最后一帧保持原标签。仅在整段示教都接近恒等时启用，
    避免干扰本来就有明确控制指令的录制。
    """
    if len(frames) < 2:
        return
    diffs = []
    for fr in frames:
        q = fr.get("q") or []
        aq = fr.get("action_q") or []
        if len(q) != 6 or len(aq) != 6:
            return
        diffs.append(max(abs(float(a) - float(b)) for a, b in zip(aq, q)))
    if sum(1 for d in diffs if d < eps) < 0.8 * len(diffs):
        return
    for i in range(len(frames) - 1):
        frames[i]["action_q"] = [float(v) for v in frames[i + 1]["q"]]
        frames[i]["action_gripper"] = float(frames[i + 1]["gripper"])
