"""把独立训练器产出的 RL 模型登记进模型库（真实 eval/曲线来自训练日志，不伪造）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "PythonBackend"))

from app.data.db import Database  # noqa: E402

log_path = ROOT / "Data" / "logs" / "rl_train_20261120_124114.json"
log = json.loads(log_path.read_text(encoding="utf-8"))
st = log["status"]
res = log.get("result") or {}
model_path = st.get("model_path") or res.get("model_path")
ev = st.get("eval") or res.get("eval") or {}
curve = st.get("curve") or res.get("curve") or []

db = Database(ROOT / "Data" / "database" / "eai_lab.sqlite3")
mid = db.add_model(
    name=Path(model_path).stem, path=str(model_path), kind="rl",
    meta={"task": "reach", "obs_dim": 19, "act_dim": 6,
          "curve_points": len(curve), "eval": ev, "config": log.get("config"),
          "note": "standalone trainer evidence (600 updates)"},
    epochs=600,
)
ok = float(ev.get("success_rate", 0.0)) > 0.5
db.add_benchmark(
    "rl_reach", ok, float(st.get("elapsed_s") or 0.0), None,
    {"eval": ev, "model_id": mid, "curve_tail": curve[-3:],
     "total_updates": 600, "source": "standalone"},
)
db.log("info", "rl", f"导入独立训练器 RL 模型：{model_path}（eval 成功率 {ev.get('success_rate')}）")
print("registered model_id", mid, "success", ok, "eval", ev.get("success_rate"))
