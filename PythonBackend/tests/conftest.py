"""pytest 公共配置。

- `test_*.py` 是自动回归测试，`pytest tests` 只收集它们；
- `it_*.py` / `smoke_sim.py` 是需要真实后端或人工观察的集成脚本，用 `python tests/it_xxx.py` 手动运行，不会被 pytest 收集。
"""
from __future__ import annotations

import pytest

from app.data import db as db_module


@pytest.fixture(scope="session", autouse=True)
def _isolated_default_db(tmp_path_factory):
    """让进程内单例 `get_db()` 指向临时目录，避免测试写入真实 `Data/` 数据库。"""
    previous = db_module._db
    database = db_module.Database(tmp_path_factory.mktemp("eai_db") / "eai_test_default.sqlite3")
    db_module._db = database
    try:
        yield database
    finally:
        db_module._db = previous
        database.close()
