"""pytest 公共配置。

- `test_*.py` 是自动回归测试，`pytest tests` 只收集它们；
- `it_*.py` / `smoke_sim.py` 是需要真实后端或人工观察的集成脚本，用 `python tests/it_xxx.py` 手动运行，不会被 pytest 收集。
"""
from __future__ import annotations

import pytest

from app.data import db as db_module
import app.config as cfg


@pytest.fixture(scope="session", autouse=True)
def _isolated_data_and_db(tmp_path_factory):
    """把 get_db() 与可写数据目录都指到临时路径，避免污染真实 Data/。"""
    root = tmp_path_factory.mktemp("eai_data")
    mapping = {
        "DATA_DIR": root,
        "DB_DIR": root / "database",
        "DEMO_DIR": root / "demonstrations",
        "MODEL_DIR": root / "models",
        "LOG_DIR": root / "logs",
        "EXPORT_DIR": root / "exports",
        "FLOW_DIR": root / "flows",
        "EXPERIMENT_DIR": root / "experiments",
        "RUN_DIR": root / "runs",
        "SCRIPT_DIR": root / "scripts",
        "DB_PATH": root / "database" / "eai_test_default.sqlite3",
    }
    previous_paths = {key: getattr(cfg, key) for key in mapping}
    for key, path in mapping.items():
        setattr(cfg, key, path)
        if key != "DB_PATH":
            path.mkdir(parents=True, exist_ok=True)

    # script_runner / learning 等从 config 模块属性读取目录
    previous_db = db_module._db
    database = db_module.Database(mapping["DB_PATH"])
    db_module._db = database
    try:
        yield {"root": root, "db": database, **mapping}
    finally:
        db_module._db = previous_db
        database.close()
        for key, path in previous_paths.items():
            setattr(cfg, key, path)
