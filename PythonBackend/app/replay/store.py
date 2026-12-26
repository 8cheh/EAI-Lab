"""回放存储：把真实运行（示教/策略推理/Benchmark）的逐帧数据落盘并分页读取。

格式与示教数据一致（jsonl.gz），便于统一处理；回放数据全部来自 MuJoCo
真实状态记录，不是渲染动画。
"""
from __future__ import annotations

import gzip
import json
import threading
import time
from pathlib import Path
from typing import Any

from ..config import RUN_DIR
from ..data.db import Database, get_db


class ReplayStore:
    def __init__(self, db: Database | None = None, base_dir: Path = RUN_DIR) -> None:
        self.db = db or get_db()
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def save(self, name: str, frames: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> dict[str, Any]:
        if not frames:
            raise ValueError("回放数据为空：没有可保存的帧")
        with self._lock:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            path = self.base_dir / f"replay_{stamp}_{len(frames)}f.jsonl.gz"
            idx = 0
            while path.exists():
                idx += 1
                path = self.base_dir / f"replay_{stamp}_{len(frames)}f_{idx}.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write(json.dumps({"type": "header", "name": name,
                                    "created_at": time.time(),
                                    "meta": meta or {}, "n_hint": len(frames)},
                                   ensure_ascii=False) + "\n")
                for fr in frames:
                    f.write(json.dumps(fr, ensure_ascii=False) + "\n")
                f.write(json.dumps({"type": "footer", "n": len(frames)},
                                   ensure_ascii=False) + "\n")
            rid = self.db.add_replay(name, str(path), len(frames), meta or {})
        return {"id": rid, "path": str(path), "n_frames": len(frames)}

    def read_frames(self, path: str | Path, start: int = 0, count: int = 300) -> dict[str, Any]:
        start = max(0, int(start))
        count = max(1, min(int(count), 5000))
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"回放文件不存在: {p}")
        header: dict[str, Any] = {}
        frames: list[dict[str, Any]] = []
        idx = 0
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "header":
                    header = obj
                    continue
                if obj.get("type") == "footer":
                    header["footer"] = obj
                    continue
                if idx >= start and len(frames) < count:
                    frames.append(obj)
                idx += 1
        return {"header": header, "frames": frames, "total": idx, "start": start, "count": len(frames)}

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.db.list_replays(limit=limit)

    def frame_count(self, path: str | Path) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        n = 0
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") not in ("header", "footer"):
                    n += 1
        return n
