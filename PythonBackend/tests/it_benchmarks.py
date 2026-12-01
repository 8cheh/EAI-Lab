"""集成脚本：在真实仿真里跑标准 Benchmark，输出实测结果（非 pytest，运行较慢）。"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.lab import Laboratory
from app.tasks.benchmark import run_benchmark


def main(tasks: list[str]) -> int:
    lab = Laboratory(scene_name="pick_place", realtime=True, start_engine=True)
    time.sleep(1.0)
    results = []
    for task in tasks:
        print(f"=== 运行 {task} ===", flush=True)
        r = run_benchmark(lab, task)
        results.append(r)
        print(json.dumps({k: r[k] for k in ("task", "success", "duration_s", "error_m")},
                         ensure_ascii=False), flush=True)
        print("metrics:", json.dumps(r["metrics"], ensure_ascii=False), flush=True)
    lab.engine.stop()
    out = Path(__file__).resolve().parents[1] / ".." / "Data" / "logs" / "benchmark_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out)
    print("stats:", json.dumps(lab.db.list_benchmarks(limit=20), ensure_ascii=False)[:800])
    return 0


if __name__ == "__main__":
    args = sys.argv[1:] or ["single_grasp", "pick_place"]
    raise SystemExit(main(args))
