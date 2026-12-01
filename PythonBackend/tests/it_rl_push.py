"""训练 push 任务的 PPO（真实 MuJoCo），把结果写入 Data/logs/rl_push_evidence.json。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "PythonBackend"))

from app.learning.rl import RLTrainer  # noqa: E402

config = {
    "total_updates": 600,
    "steps_per_update": 1024,
    "lr": 5e-4,
    "lr_final_scale": 0.1,
    "entropy_coef": 0.005,
    "env": {
        "max_episode_steps": 400,
        "push_success_m": 0.03,
        "success_bonus": 20.0,
        "min_initial_distance": 0.03,
    },
}

trainer = RLTrainer(task="push", config=config, seed=0)
trainer.start()
last_update = -1
while trainer.state == "running":
    st = trainer.status()
    if st["update"] != last_update and st["update"] % 50 == 0:
        last_update = st["update"]
        curve = st["curve"][-1] if st["curve"] else {}
        print(f"[push] update {st['update']}/{st['total_updates']} "
              f"return={curve.get('mean_return', 0):.2f} success={curve.get('success_rate', 0):.2f}", flush=True)
    time.sleep(2.0)

st = trainer.status()
res = trainer.result()
out = {
    "task": "push",
    "state": trainer.state,
    "elapsed_s": st.get("elapsed_s"),
    "config": config,
    "curve": st.get("curve", []),
    "eval": st.get("eval"),
    "model_path": res.get("model_path"),
}
path = ROOT / "Data" / "logs" / "rl_push_evidence.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("state:", trainer.state)
print("eval:", json.dumps(st.get("eval"), ensure_ascii=False))
print("model:", res.get("model_path"))
print("evidence:", path)
