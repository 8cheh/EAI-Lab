"""用户 Python 脚本执行器（IDE 后端）。

实现要点（如实说明，不夸大）：
- 使用独立 subprocess 执行，工作目录与 PYTHONPATH 受控，超时后强制结束；
- stdout/stderr 逐行读取并推送给前端，便于实时查看；
- 这**不是**安全沙箱：脚本以当前用户身份运行，可访问本机文件与网络。
  如需更强隔离，应改用容器/受限用户，本项目未实现。
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ..config import SCRIPT_DIR, SETTINGS


class ScriptRunner:
    def __init__(self, on_output: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.on_output = on_output
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._started_at = 0.0
        self._ended_at: float | None = None
        self._state = "idle"
        self._exit_code: int | None = None
        self._last_error: str | None = None
        self._script_path: Path | None = None
        self._stop_requested = False
        self._done_emitted = False
        self._seq = 0

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.on_output is not None:
            try:
                self.on_output(payload)
            except Exception:
                pass

    @property
    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def status(self) -> dict[str, Any]:
        with self._lock:
            end_t = self._ended_at if self._ended_at is not None else time.time()
            return {
                "state": self._state,
                "running": self.running,
                "exit_code": self._exit_code,
                "elapsed_s": max(0.0, end_t - self._started_at) if self._started_at else 0.0,
                "script_path": str(self._script_path) if self._script_path else None,
                "last_error": self._last_error,
            }

    def _emit_done_once(self, payload: dict[str, Any]) -> None:
        with self._lock:
            if self._done_emitted:
                return
            self._done_emitted = True
        self._emit(payload)

    def run(self, code: str, *, server_url: str, timeout_s: float | None = None) -> dict[str, Any]:
        with self._lock:
            if self.running:
                raise RuntimeError("已有脚本在运行，请先停止")
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self._seq += 1
            path = SCRIPT_DIR / f"script_{stamp}_{self._seq}.py"
            while path.exists():
                self._seq += 1
                path = SCRIPT_DIR / f"script_{stamp}_{self._seq}.py"
            path.write_text(code, encoding="utf-8")
            self._script_path = path
            self._started_at = time.time()
            self._ended_at = None
            self._state = "running"
            self._exit_code = None
            self._last_error = None
            self._stop_requested = False
            self._done_emitted = False

            env = dict(os.environ)
            backend_root = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = backend_root + os.pathsep + env.get("PYTHONPATH", "")
            env["EAI_SERVER"] = server_url
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            creationflags = 0
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            proc = subprocess.Popen(
                [sys.executable, "-u", str(path)],
                cwd=str(backend_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            self._proc = proc
            self._thread = threading.Thread(target=self._pump, args=(proc, timeout_s), daemon=True)
            self._thread.start()
        return self.status()

    def _pump(self, proc: subprocess.Popen, timeout_s: float | None) -> None:
        effective_timeout = float(timeout_s) if timeout_s is not None else SETTINGS.script_timeout_s
        deadline = time.time() + effective_timeout

        def read_stream(stream, name: str) -> None:
            if stream is None:
                return
            for line in stream:
                self._emit({"stream": name, "line": line.rstrip("\n")})

        t_out = threading.Thread(target=read_stream, args=(proc.stdout, "stdout"), daemon=True)
        t_err = threading.Thread(target=read_stream, args=(proc.stderr, "stderr"), daemon=True)
        t_out.start()
        t_err.start()
        timed_out = False
        oom = False
        mem_limit = max(64, int(SETTINGS.script_max_memory_mb)) * 1024 * 1024
        while proc.poll() is None:
            if time.time() > deadline:
                timed_out = True
                self._terminate(proc)
                break
            try:
                import psutil
                rss = psutil.Process(proc.pid).memory_info().rss
                if rss > mem_limit:
                    oom = True
                    self._emit({"stream": "system",
                                "line": f"脚本内存超限（>{SETTINGS.script_max_memory_mb} MB），已终止"})
                    self._terminate(proc)
                    break
            except Exception:
                pass
            time.sleep(0.05)
        code = proc.wait()
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        with self._lock:
            user_stopped = self._stop_requested
            self._exit_code = code
            if self._ended_at is None:
                self._ended_at = time.time()
            if user_stopped:
                # 用户主动停止：保持 stopped，不把"被终止"说成脚本失败
                self._state = "stopped"
                self._last_error = "用户手动停止"
            else:
                if timed_out:
                    self._state = "timeout"
                    self._last_error = f"脚本超时（>{effective_timeout:.1f} s）已被强制结束"
                elif oom:
                    self._state = "failed"
                    self._last_error = f"脚本内存超限（>{SETTINGS.script_max_memory_mb} MB）"
                else:
                    self._state = "done" if code == 0 else "failed"
                    if code != 0:
                        self._last_error = f"脚本退出码 {code}"
        if user_stopped:
            self._emit_done_once({"stream": "system", "line": "脚本已被用户停止", "done": True,
                                  "exit_code": code, "state": "stopped"})
        else:
            line = ("脚本超时，已强制结束" if timed_out
                    else ("脚本内存超限，已终止" if oom else f"脚本结束，退出码 {code}"))
            self._emit_done_once({
                "stream": "system",
                "line": line,
                "done": True,
                "exit_code": code,
                "state": self._state,
            })

    @staticmethod
    def _terminate(proc: subprocess.Popen) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return self.status()
            self._stop_requested = True
        self._terminate(proc)
        # 等泵线程收尾，避免返回的状态马上被后台线程覆盖
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            self._state = "stopped"
            self._last_error = "用户手动停止"
            if self._ended_at is None:
                self._ended_at = time.time()
        self._emit_done_once({"stream": "system", "line": "脚本已被用户停止", "done": True,
                              "exit_code": proc.returncode, "state": "stopped"})
        return self.status()
