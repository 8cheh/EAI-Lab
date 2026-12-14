"""SQLite 科研数据存储：实验、运行记录、示教、模型、训练、勋章、Benchmark。

单进程内共享一个连接（加锁串行化），WAL 模式保证读写不互相阻塞。
所有 JSON 字段以 TEXT 存储，读出时反序列化。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from ..config import DB_PATH

SCHEMA_VERSION = 1  # 递增时在 Database.__init__ 里加迁移

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    scene_json TEXT NOT NULL DEFAULT '{}',
    params_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER,
    kind TEXT NOT NULL DEFAULT 'manual',
    label TEXT NOT NULL DEFAULT '',
    started_at REAL NOT NULL,
    ended_at REAL,
    success INTEGER,
    score REAL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    log_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS demonstrations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    task TEXT NOT NULL DEFAULT 'free',
    created_at REAL NOT NULL,
    n_frames INTEGER NOT NULL DEFAULT 0,
    duration_s REAL NOT NULL DEFAULT 0,
    file_path TEXT NOT NULL,
    scene_json TEXT NOT NULL DEFAULT '{}',
    meta_json TEXT NOT NULL DEFAULT '{}',
    success INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at REAL NOT NULL,
    path TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'bc',
    meta_json TEXT NOT NULL DEFAULT '{}',
    train_loss REAL,
    val_loss REAL,
    epochs INTEGER,
    dataset_id INTEGER
);
CREATE TABLE IF NOT EXISTS training_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER,
    started_at REAL NOT NULL,
    ended_at REAL,
    status TEXT NOT NULL DEFAULT 'running',
    config_json TEXT NOT NULL DEFAULT '{}',
    curve_json TEXT NOT NULL DEFAULT '[]',
    final_train_loss REAL,
    final_val_loss REAL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS medals (
    key TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    awarded_at REAL NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task TEXT NOT NULL,
    created_at REAL NOT NULL,
    success INTEGER NOT NULL,
    duration_s REAL NOT NULL,
    error_m REAL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    run_id INTEGER
);
CREATE TABLE IF NOT EXISTS flows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    updated_at REAL NOT NULL,
    json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    level TEXT NOT NULL,
    source TEXT NOT NULL,
    message TEXT NOT NULL,
    extra_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS replays (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at REAL NOT NULL,
    file_path TEXT NOT NULL,
    n_frames INTEGER NOT NULL DEFAULT 0,
    meta_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS lessons (
    id TEXT PRIMARY KEY,
    passed INTEGER NOT NULL DEFAULT 0,
    evidence TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at);
CREATE INDEX IF NOT EXISTS idx_demos_created ON demonstrations(created_at);
"""


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=_json_default)


def _json_default(o: Any):
    try:
        import numpy as np
        if isinstance(o, (np.floating, np.integer)):
            return float(o) if isinstance(o, np.floating) else int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _loads(s: str | None, default: Any = None) -> Any:
    if not s:
        return default if default is not None else {}
    try:
        return json.loads(s)
    except Exception:
        return default if default is not None else {}


class Database:
    def __init__(self, path: Path | str = DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            self._migrate_schema()
            self._conn.commit()

    def _migrate_schema(self) -> None:
        row = self._conn.execute("PRAGMA user_version").fetchone()
        current = int(row[0]) if row else 0
        if current > SCHEMA_VERSION:
            raise RuntimeError(
                f"数据库 schema 版本 {current} 高于程序支持的 {SCHEMA_VERSION}，请升级软件")
        # 预留：current < SCHEMA_VERSION 时在此按序执行 ALTER/数据迁移
        if current < SCHEMA_VERSION:
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------------------------------------------------------------- 日志
    def log(self, level: str, source: str, message: str, extra: dict | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO logs(ts, level, source, message, extra_json) VALUES(?,?,?,?,?)",
                (time.time(), level, source, message, _dumps(extra or {})),
            )
            self._conn.commit()

    def recent_logs(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) | {"extra_json": _loads(r["extra_json"])} for r in rows]

    # ------------------------------------------------------------ 实验配置
    def create_experiment(self, name: str, scene: dict, params: dict | None = None,
                          notes: str = "") -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO experiments(name, scene_json, params_json, notes, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?)",
                (name, _dumps(scene), _dumps(params or {}), notes, now, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_experiments(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM experiments ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._experiment_row(r) for r in rows]

    def get_experiment(self, exp_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM experiments WHERE id=?", (exp_id,)).fetchone()
        return self._experiment_row(row) if row else None

    def _experiment_row(self, r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["scene"] = _loads(d.pop("scene_json"))
        d["params"] = _loads(d.pop("params_json"))
        return d

    # ------------------------------------------------------------ 运行记录
    def start_run(self, kind: str, label: str, experiment_id: int | None = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO runs(experiment_id, kind, label, started_at) VALUES(?,?,?,?)",
                (experiment_id, kind, label, time.time()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def finish_run(self, run_id: int, *, success: bool | None = None, score: float | None = None,
                   metrics: dict | None = None, error: str | None = None,
                   logs: Iterable[str] | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET ended_at=?, success=?, score=?, metrics_json=?, error=?, log_json=?"
                " WHERE id=?",
                (time.time(), None if success is None else int(success), score,
                 _dumps(metrics or {}), error, _dumps(list(logs or [])), run_id),
            )
            self._conn.commit()

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metrics"] = _loads(d.pop("metrics_json"))
            d["logs"] = _loads(d.pop("log_json"), [])
            out.append(d)
        return out

    def get_replay(self, replay_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM replays WHERE id=?", (replay_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = _loads(d.pop("meta_json"))
        return d

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["metrics"] = _loads(d.pop("metrics_json"))
        d["logs"] = _loads(d.pop("log_json"), [])
        return d

    # -------------------------------------------------------------- 示教
    def add_demonstration(self, name: str, task: str, file_path: str, n_frames: int,
                          duration_s: float, scene: dict, meta: dict | None = None,
                          success: bool = False) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO demonstrations(name, task, created_at, n_frames, duration_s,"
                " file_path, scene_json, meta_json, success) VALUES(?,?,?,?,?,?,?,?,?)",
                (name, task, time.time(), n_frames, duration_s, str(file_path),
                 _dumps(scene), _dumps(meta or {}), int(success)),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_demonstrations(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM demonstrations ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["scene"] = _loads(d.pop("scene_json"))
            d["meta"] = _loads(d.pop("meta_json"))
            out.append(d)
        return out

    def get_replay(self, replay_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM replays WHERE id=?", (replay_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = _loads(d.pop("meta_json"))
        return d

    def get_demonstration(self, demo_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM demonstrations WHERE id=?", (demo_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["scene"] = _loads(d.pop("scene_json"))
        d["meta"] = _loads(d.pop("meta_json"))
        return d

    def delete_demonstration(self, demo_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM demonstrations WHERE id=?", (demo_id,)).fetchone()
            if not row:
                return None
            self._conn.execute("DELETE FROM demonstrations WHERE id=?", (demo_id,))
            self._conn.commit()
        d = dict(row)
        d["scene"] = _loads(d.pop("scene_json"))
        d["meta"] = _loads(d.pop("meta_json"))
        return d

    # -------------------------------------------------------------- 模型
    def add_model(self, name: str, path: str, *, kind: str = "bc", meta: dict | None = None,
                  train_loss: float | None = None, val_loss: float | None = None,
                  epochs: int | None = None, dataset_id: int | None = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO models(name, created_at, path, kind, meta_json, train_loss, val_loss,"
                " epochs, dataset_id) VALUES(?,?,?,?,?,?,?,?,?)",
                (name, time.time(), str(path), kind, _dumps(meta or {}), train_loss, val_loss,
                 epochs, dataset_id),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_models(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM models ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = _loads(d.pop("meta_json"))
            out.append(d)
        return out

    def get_replay(self, replay_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM replays WHERE id=?", (replay_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = _loads(d.pop("meta_json"))
        return d

    def get_model(self, model_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = _loads(d.pop("meta_json"))
        return d

    # ------------------------------------------------------------ 训练过程
    def start_training(self, config: dict, model_id: int | None = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO training_runs(model_id, started_at, status, config_json)"
                " VALUES(?,?,?,?)",
                (model_id, time.time(), "running", _dumps(config)),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def finish_training(self, run_id: int, *, status: str, curve: list[dict], train_loss: float | None,
                        val_loss: float | None, model_id: int | None = None,
                        error: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE training_runs SET ended_at=?, status=?, curve_json=?, final_train_loss=?,"
                " final_val_loss=?, model_id=?, error=? WHERE id=?",
                (time.time(), status, _dumps(curve), train_loss, val_loss, model_id, error, run_id),
            )
            self._conn.commit()

    def list_training_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM training_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["curve"] = _loads(d.pop("curve_json"), [])
            d["config"] = _loads(d.pop("config_json"))
            out.append(d)
        return out

    def get_replay(self, replay_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM replays WHERE id=?", (replay_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = _loads(d.pop("meta_json"))
        return d

    def get_training_run(self, run_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM training_runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["curve"] = _loads(d.pop("curve_json"), [])
        d["config"] = _loads(d.pop("config_json"))
        return d

    # -------------------------------------------------------------- 勋章
    def award_medal(self, key: str, name: str, note: str = "") -> bool:
        """授予勋章；已获得返回 False（不重复授予）。"""
        with self._lock:
            exists = self._conn.execute("SELECT 1 FROM medals WHERE key=?", (key,)).fetchone()
            if exists:
                return False
            self._conn.execute(
                "INSERT INTO medals(key, name, awarded_at, note) VALUES(?,?,?,?)",
                (key, name, time.time(), note),
            )
            self._conn.commit()
            return True

    def list_medals(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM medals ORDER BY awarded_at").fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------- Benchmark
    def add_benchmark(self, task: str, success: bool, duration_s: float, error_m: float | None,
                      metrics: dict | None = None, run_id: int | None = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO benchmarks(task, created_at, success, duration_s, error_m,"
                " metrics_json, run_id) VALUES(?,?,?,?,?,?,?)",
                (task, time.time(), int(success), duration_s, error_m, _dumps(metrics or {}), run_id),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_benchmarks(self, task: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            if task:
                rows = self._conn.execute(
                    "SELECT * FROM benchmarks WHERE task=? ORDER BY id DESC LIMIT ?", (task, limit)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM benchmarks ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metrics"] = _loads(d.pop("metrics_json"))
            out.append(d)
        return out

    def get_replay(self, replay_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM replays WHERE id=?", (replay_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = _loads(d.pop("meta_json"))
        return d

    def benchmark_success_rate(self, task: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, SUM(success) AS ok, AVG(duration_s) AS dur,"
                " MIN(CASE WHEN success=1 THEN duration_s END) AS best"
                " FROM benchmarks WHERE task=?", (task,)
            ).fetchone()
        n = int(row["n"] or 0)
        ok = int(row["ok"] or 0)
        return {"task": task, "attempts": n, "successes": ok,
                "success_rate": (ok / n) if n else 0.0,
                "avg_duration_s": float(row["dur"] or 0.0),
                "best_duration_s": float(row["best"]) if row["best"] is not None else None}

    # ---------------------------------------------------------- 节点流程
    def save_flow(self, name: str, data: dict) -> int:
        with self._lock:
            self._conn.execute(
                "INSERT INTO flows(name, updated_at, json) VALUES(?,?,?)"
                " ON CONFLICT(name) DO UPDATE SET updated_at=excluded.updated_at, json=excluded.json",
                (name, time.time(), _dumps(data)),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT id FROM flows WHERE name=?", (name,)).fetchone()
            return int(row["id"])

    def list_flows(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT id, name, updated_at FROM flows ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    def get_flow(self, name: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM flows WHERE name=?", (name,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["json"] = _loads(d["json"])
        return d

    def delete_flow(self, name: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM flows WHERE name=?", (name,))
            self._conn.commit()
            return cur.rowcount > 0

    # -------------------------------------------------------------- 回放
    def add_replay(self, name: str, file_path: str, n_frames: int,
                   meta: dict | None = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO replays(name, created_at, file_path, n_frames, meta_json)"
                " VALUES(?,?,?,?,?)",
                (name, time.time(), str(file_path), n_frames, _dumps(meta or {})),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_replays(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM replays ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = _loads(d.pop("meta_json"))
            out.append(d)
        return out

    def get_replay(self, replay_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM replays WHERE id=?", (replay_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = _loads(d.pop("meta_json"))
        return d


    # ------------------------------------------------------------ 课程进度
    def set_lesson(self, lesson_id: str, passed: bool, evidence: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO lessons(id, passed, evidence, updated_at) VALUES(?,?,?,?)"
                " ON CONFLICT(id) DO UPDATE SET passed=excluded.passed,"
                " evidence=excluded.evidence, updated_at=excluded.updated_at",
                (lesson_id, int(bool(passed)), evidence, time.time()),
            )
            self._conn.commit()

    def get_lessons(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM lessons").fetchall()
        return {r["id"]: dict(r) for r in rows}


_db: Database | None = None
_db_lock = threading.Lock()


def get_db() -> Database:
    global _db
    with _db_lock:
        if _db is None:
            _db = Database()
        return _db
