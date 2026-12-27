"""行为克隆训练器：后台线程里的真实 PyTorch 训练。

设计要点：

* 数据来自 :func:`app.learning.dataset.load_episodes` 解析的真实示教文件；
  每个 epoch 都执行真实前向、反向、优化器更新与验证集前向。
* 全程 CPU，``torch.set_num_threads(max(1, int(SETTINGS.training_threads)))``，对低配置机器友好。
* ``start()`` 立即返回，训练在 daemon 线程中进行；``stop()`` 只是“请求停止”，
  线程会在当前 mini-batch 结束后安全退出。
* 所有共享状态由 ``threading.RLock`` 保护；``status()`` 返回可 JSON 序列化的
  快照，便于 API / 前端轮询。
* 一旦损失或梯度出现 NaN/Inf，立即抛错并把状态置为 ``failed``，不会把坏模型
  保存成正常结果。
"""
from __future__ import annotations

import logging
import math
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn

from .dataset import (
    VALID_ACTION_MODES,
    VALID_OBS_MODES,
    Normalizer,
    build_arrays,
    load_episodes,
    split_train_val_with_info,
)
from .model import BCPolicy, save_policy
from ..config import SETTINGS

logger = logging.getLogger(__name__)

#: 训练配置默认值（保持与旧版底层测试 100% 兼容）
DEFAULT_CONFIG: dict[str, Any] = {
    "epochs": 30,
    "batch_size": 64,
    "lr": 1e-3,
    "val_ratio": 0.2,
    "hidden": (256, 256),
    "seed": 0,
    "weight_decay": 0.0,
    # 可选扩展（默认关闭/保持旧契约）
    "model_dir": None,                 # None -> <项目根>/Data/models
    "include_velocity": False,         # True 时追加 qd(6)
    "early_stopping_patience": None,   # 整数则开启早停；默认 None 关闭
    "obs_mode": "proprio",             # "proprio" | "task_state"
    "action_mode": "raw",              # "raw" | "delta_q" | "next_q"
    "policy_hz": 10.0,                 # 目标推理频率（用于 delta_q/next_q 前瞻对齐）
    "stride": 1,                       # 抽稀步长
    "filter_idle": False,              # 是否过滤准静止冗余帧
    "normalize_actions": False,        # 是否对 7 维动作独立 z-score 归一化
    "use_layernorm": False,            # 是否在隐藏层启用 LayerNorm
    "obs_noise_std": 0.0,              # 训练期观测噪声（归一化空间），抗闭环协变量偏移
    "lr_cosine": False,                # 是否使用余弦学习率衰减
    "save_best_val": False,            # 是否保存验证集最优权重
}

#: 面向真实闭环完成任务的 BC v2 推荐配方（由 Laboratory.training_start 默认采用）
RECOMMENDED_BC_CONFIG: dict[str, Any] = {
    "epochs": 80,
    "batch_size": 64,
    "lr": 1e-3,
    "val_ratio": 0.2,
    "hidden": (256, 256, 128),
    "seed": 0,
    "weight_decay": 1e-4,
    "obs_mode": "task_state",
    "action_mode": "delta_q",
    "policy_hz": 10.0,
    "stride": 2,
    "filter_idle": True,
    "normalize_actions": True,
    "use_layernorm": True,
    "obs_noise_std": 0.015,
    "lr_cosine": True,
    "save_best_val": True,
}

VALID_STATES = ("idle", "running", "done", "stopped", "failed")


def _validate_config(config: dict[str, Any] | None) -> dict[str, Any]:
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise TypeError(f"config 必须是 dict 或 None，实际为 {type(config).__name__}")
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)

    epochs = cfg["epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError(f"epochs 必须是正整数，实际为 {epochs!r}")
    cfg["epochs"] = int(epochs)

    batch_size = cfg["batch_size"]
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size 必须是正整数，实际为 {batch_size!r}")
    cfg["batch_size"] = int(batch_size)

    lr = cfg["lr"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(float(lr)) or float(lr) <= 0:
        raise ValueError(f"lr 必须是正的有限数值，实际为 {lr!r}")
    cfg["lr"] = float(lr)

    val_ratio = cfg["val_ratio"]
    if isinstance(val_ratio, bool) or not isinstance(val_ratio, (int, float)):
        raise ValueError(f"val_ratio 必须是 (0, 1) 内的数值，实际为 {val_ratio!r}")
    val_ratio = float(val_ratio)
    if not math.isfinite(val_ratio) or not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio 必须在 (0, 1) 区间内，实际为 {val_ratio!r}")
    cfg["val_ratio"] = val_ratio

    hidden = cfg["hidden"]
    if not isinstance(hidden, (list, tuple)) or len(hidden) == 0:
        raise ValueError(f"hidden 必须是非空的整数序列，实际为 {hidden!r}")
    hidden_tuple: list[int] = []
    for i, width in enumerate(hidden):
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(f"hidden[{i}] 必须是正整数，实际为 {width!r}")
        hidden_tuple.append(int(width))
    cfg["hidden"] = tuple(hidden_tuple)

    seed = cfg["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed 必须是整数，实际为 {seed!r}")
    cfg["seed"] = int(seed)

    weight_decay = cfg["weight_decay"]
    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not math.isfinite(float(weight_decay))
        or float(weight_decay) < 0
    ):
        raise ValueError(f"weight_decay 必须是非负有限数值，实际为 {weight_decay!r}")
    cfg["weight_decay"] = float(weight_decay)

    model_dir = cfg["model_dir"]
    if model_dir is not None and not isinstance(model_dir, (str, Path)):
        raise TypeError(f"model_dir 必须是 str / Path / None，实际为 {type(model_dir).__name__}")

    if not isinstance(cfg["include_velocity"], bool):
        raise TypeError("include_velocity 必须是布尔值")

    patience = cfg["early_stopping_patience"]
    if patience is not None:
        if isinstance(patience, bool) or not isinstance(patience, int) or patience <= 0:
            raise ValueError(f"early_stopping_patience 必须是正整数或 None，实际为 {patience!r}")
        cfg["early_stopping_patience"] = int(patience)

    obs_mode = str(cfg.get("obs_mode", "proprio"))
    if obs_mode not in VALID_OBS_MODES:
        raise ValueError(f"obs_mode 必须是 {VALID_OBS_MODES} 之一，实际为 {obs_mode!r}")
    cfg["obs_mode"] = obs_mode

    action_mode = str(cfg.get("action_mode", "raw"))
    if action_mode not in VALID_ACTION_MODES:
        raise ValueError(f"action_mode 必须是 {VALID_ACTION_MODES} 之一，实际为 {action_mode!r}")
    cfg["action_mode"] = action_mode

    policy_hz = cfg.get("policy_hz", 10.0)
    if isinstance(policy_hz, bool) or not isinstance(policy_hz, (int, float)) or not math.isfinite(float(policy_hz)) or float(policy_hz) <= 0:
        raise ValueError(f"policy_hz 必须是正的有限数值，实际为 {policy_hz!r}")
    cfg["policy_hz"] = float(policy_hz)

    stride = cfg.get("stride", 1)
    if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
        raise ValueError(f"stride 必须是正整数，实际为 {stride!r}")
    cfg["stride"] = int(stride)

    obs_noise_std = cfg.get("obs_noise_std", 0.0)
    if isinstance(obs_noise_std, bool) or not isinstance(obs_noise_std, (int, float)) or not math.isfinite(float(obs_noise_std)) or float(obs_noise_std) < 0:
        raise ValueError(f"obs_noise_std 必须是非负有限数值，实际为 {obs_noise_std!r}")
    cfg["obs_noise_std"] = float(obs_noise_std)

    for bkey in ("filter_idle", "normalize_actions", "use_layernorm", "lr_cosine", "save_best_val"):
        cfg[bkey] = bool(cfg.get(bkey, False))

    return cfg


class BCTrainer:
    """行为克隆训练器。

    典型用法::

        trainer = BCTrainer(demo_paths, {"epochs": 30}, on_progress=print)
        trainer.start()
        status = trainer.wait(timeout=600)     # 可选：阻塞到结束
        result = trainer.result()              # model_path / losses / curve ...

    ``status()`` 返回的 ``state`` 取值为 ``running | done | stopped | failed``；
    尚未调用 ``start()`` 时为 ``idle``。额外返回 ``model_path`` 与 ``device``
    两个便利字段，其余键与契约一致。
    """

    def __init__(
        self,
        demo_paths: Sequence[str | Path],
        config: dict[str, Any] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if demo_paths is None:
            raise TypeError("demo_paths 不能为 None，应传入示教文件路径列表")
        if isinstance(demo_paths, (str, Path)):
            demo_paths = [demo_paths]
        try:
            path_list = list(demo_paths)
        except TypeError as exc:
            raise TypeError("demo_paths 必须是路径列表") from exc
        if not path_list:
            raise ValueError("demo_paths 不能为空，至少需要一个示教文件")
        for item in path_list:
            if not isinstance(item, (str, Path)):
                raise TypeError(f"示教路径必须是 str 或 Path，实际为 {type(item).__name__}")
        if on_progress is not None and not callable(on_progress):
            raise TypeError("on_progress 必须是可调用对象或 None")

        self.demo_paths: list[Path] = [Path(p).expanduser() for p in path_list]
        self.config = _validate_config(config)
        self._on_progress = on_progress

        # CPU 低配置友好：固定 2 个线程
        try:
            torch.set_num_threads(max(1, int(SETTINGS.training_threads)))
        except (RuntimeError, ValueError):  # pragma: no cover - 某些受限运行时
            logger.warning("torch.set_num_threads(%s) 失败，继续使用默认线程数", SETTINGS.training_threads)
        self._device = torch.device("cpu")

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at: float | None = None
        self._final_elapsed: float = 0.0
        self._state: str = "idle"
        self._message: str = "尚未开始训练"
        self._epoch: int = 0
        self._epochs: int = int(self.config["epochs"])
        self._train_loss: float | None = None
        self._val_loss: float | None = None
        self._curve: list[dict[str, float]] = []
        self._result: dict[str, Any] | None = None
        self._model_path: str | None = None
        self._model: BCPolicy | None = None
        self._normalizer: Normalizer | None = None
        self._initial_state: dict[str, torch.Tensor] | None = None
        self._callback_errors: list[str] = []

    # ------------------------------------------------------------ 公共属性
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def model(self) -> BCPolicy | None:
        """训练结束后已训练好的内存模型（未训练时为 None）。"""
        with self._lock:
            return self._model

    @property
    def initial_state_dict(self) -> dict[str, torch.Tensor] | None:
        """训练开始时的参数快照（深拷贝），用于审计/测试“参数确实被更新”。"""
        with self._lock:
            if self._initial_state is None:
                return None
            return {k: v.detach().clone() for k, v in self._initial_state.items()}

    # ---------------------------------------------------------------- 控制
    def start(self) -> dict[str, Any]:
        """在后台线程启动训练并立即返回当前状态快照。"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("训练线程已在运行，不能重复 start()；请等待结束或先 stop()")
            self._stop_event.clear()
            self._state = "running"
            self._message = "正在启动训练线程"
            self._epoch = 0
            self._train_loss = None
            self._val_loss = None
            self._curve = []
            self._result = None
            self._model_path = None
            self._model = None
            self._normalizer = None
            self._initial_state = None
            self._callback_errors = []
            self._final_elapsed = 0.0
            self._started_at = time.monotonic()
            self._thread = threading.Thread(target=self._run_safe, name="bc-trainer", daemon=True)
            self._thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        """请求停止训练；不会阻塞等待线程退出。"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self._stop_event.set()
                if self._state == "running":
                    self._message = "已请求停止：等待当前 mini-batch 结束"
            else:
                if self._state == "idle":
                    self._message = "当前没有正在运行的训练"
        return self.status()

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        """等待训练线程结束（``timeout`` 秒），返回最终状态快照。"""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.status()

    def result(self) -> dict[str, Any] | None:
        """训练结束后的结果字典；未结束或尚未产生结果时返回 None。"""
        with self._lock:
            if self._result is None:
                return None
            result = dict(self._result)
            result["curve"] = [dict(item) for item in self._result.get("curve", [])]
            return result

    def status(self) -> dict[str, Any]:
        """线程安全的训练状态快照（JSON 可序列化）。"""
        with self._lock:
            if self._state == "running" and self._started_at is not None:
                elapsed = time.monotonic() - self._started_at
            elif self._state == "idle":
                elapsed = 0.0
            else:
                elapsed = self._final_elapsed
            return {
                "state": self._state,
                "epoch": int(self._epoch),
                "epochs": int(self._epochs),
                "train_loss": self._train_loss,
                "val_loss": self._val_loss,
                "curve": [dict(item) for item in self._curve],
                "message": self._message,
                "elapsed_s": round(float(elapsed), 3),
                "model_path": self._model_path,
                "device": str(self._device),
            }

    # ---------------------------------------------------------- 后台主流程
    def _run_safe(self) -> None:
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 - 后台线程必须把失败暴露到 status
            logger.exception("行为克隆训练失败")
            with self._lock:
                elapsed = (time.monotonic() - self._started_at) if self._started_at is not None else 0.0
                self._final_elapsed = elapsed
                self._state = "failed"
                self._message = f"训练失败：{exc}"
                self._result = {
                    "model_path": None,
                    "train_loss": self._train_loss,
                    "val_loss": self._val_loss,
                    "epochs": int(self._epoch),
                    "curve": [dict(item) for item in self._curve],
                    "n_train": 0,
                    "n_val": 0,
                    "device": str(self._device),
                    "error": str(exc),
                    "elapsed_s": round(float(elapsed), 3),
                }

    def _run(self) -> None:
        cfg = self.config
        seed = int(cfg["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if self._stop_event.is_set():
            self._finish_stopped_before_start()
            return

        self._set_running_message("正在读取示教数据")
        frames, episodes_meta = load_episodes(self.demo_paths)
        if not frames:
            raise ValueError("示教文件中没有可用帧，无法训练（所有帧均缺失或格式非法）")

        self._set_running_message("正在构造观测/动作数组")
        X, Y, data_meta = build_arrays(
            frames,
            include_velocity=bool(cfg["include_velocity"]),
            obs_mode=str(cfg["obs_mode"]),
            action_mode=str(cfg["action_mode"]),
            policy_hz=float(cfg["policy_hz"]),
            stride=int(cfg["stride"]),
            filter_idle=bool(cfg["filter_idle"]),
            episodes_meta=episodes_meta,
        )

        self._set_running_message("正在按 episode 切分训练/验证集")
        X_train, Y_train, X_val, Y_val, split_info = split_train_val_with_info(
            X,
            Y,
            val_ratio=float(cfg["val_ratio"]),
            seed=seed,
            episodes=data_meta["episodes"],
        )
        n_train = int(X_train.shape[0])
        n_val = int(X_val.shape[0])

        normalizer = Normalizer.fit(X_train)  # 只用训练集统计量，避免泄漏
        action_normalizer = (
            Normalizer.fit(Y_train, min_std=1e-3)
            if bool(cfg["normalize_actions"])
            else None
        )
        X_train_t = torch.from_numpy(normalizer.transform(X_train)).to(dtype=torch.float32)
        Y_train_arr = action_normalizer.transform(Y_train) if action_normalizer is not None else Y_train
        Y_train_t = torch.from_numpy(np.ascontiguousarray(Y_train_arr, dtype=np.float32))
        X_val_t = torch.from_numpy(normalizer.transform(X_val)).to(dtype=torch.float32)
        Y_val_arr = action_normalizer.transform(Y_val) if action_normalizer is not None else Y_val
        Y_val_t = torch.from_numpy(np.ascontiguousarray(Y_val_arr, dtype=np.float32))

        policy_kwargs: dict[str, Any] = {
            "obs_dim": int(X_train.shape[1]),
            "act_dim": int(Y_train.shape[1]),
            "hidden": cfg["hidden"],
        }
        if bool(cfg["use_layernorm"]):
            policy_kwargs["use_layernorm"] = True
        model = BCPolicy(**policy_kwargs).to(self._device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        epochs = int(cfg["epochs"])
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs), eta_min=float(cfg["lr"]) * 0.05
            )
            if bool(cfg["lr_cosine"])
            else None
        )
        loss_fn = nn.MSELoss()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        with self._lock:
            self._model = model
            self._normalizer = normalizer
            self._initial_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        batch_size = int(cfg["batch_size"])
        patience = cfg["early_stopping_patience"]
        obs_noise_std = float(cfg["obs_noise_std"])
        save_best_val = bool(cfg["save_best_val"])
        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        patience_counter = 0
        early_stopped = False
        user_stopped = False

        for epoch in range(1, epochs + 1):
            if self._stop_event.is_set():
                user_stopped = True
                break

            model.train()
            permutation = torch.randperm(n_train, generator=generator)
            train_sum = 0.0
            train_count = 0
            epoch_interrupted = False

            for start in range(0, n_train, batch_size):
                if self._stop_event.is_set():
                    user_stopped = True
                    epoch_interrupted = True
                    break
                idx = permutation[start:start + batch_size]
                xb = X_train_t[idx]
                if obs_noise_std > 0.0:
                    xb = xb + torch.randn(xb.shape, generator=generator, dtype=xb.dtype) * obs_noise_std
                yb = Y_train_t[idx]
                optimizer.zero_grad(set_to_none=True)
                prediction = model(xb)
                loss = loss_fn(prediction, yb)
                loss_value = float(loss.detach().item())
                if not math.isfinite(loss_value):
                    raise FloatingPointError(
                        f"第 {epoch} 轮训练出现 NaN/Inf 损失（loss={loss_value}），训练已中止。"
                        "常见原因：示教数据含异常值或学习率过大。"
                    )
                loss.backward()
                for name, param in model.named_parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        raise FloatingPointError(
                            f"第 {epoch} 轮参数 {name} 的梯度出现 NaN/Inf，训练已中止。"
                            "常见原因：学习率过大或输入数据异常。"
                        )
                optimizer.step()
                batch_n = int(xb.shape[0])
                train_sum += loss_value * batch_n
                train_count += batch_n

            if epoch_interrupted:
                break

            if scheduler is not None:
                scheduler.step()

            train_loss = train_sum / max(1, train_count)
            val_loss = self._evaluate(model, loss_fn, X_val_t, Y_val_t)
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise FloatingPointError(
                    f"第 {epoch} 轮损失不是有限数（train={train_loss}, val={val_loss}），训练已中止"
                )

            if val_loss < best_val - 1e-9:
                best_val = val_loss
                patience_counter = 0
                if save_best_val:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            with self._lock:
                self._epoch = epoch
                self._train_loss = float(train_loss)
                self._val_loss = float(val_loss)
                self._curve.append({
                    "epoch": epoch,
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                })
                self._message = f"第 {epoch}/{epochs} 轮完成（train={train_loss:.6f}, val={val_loss:.6f}）"

            self._emit_progress()

            if patience is not None and patience_counter >= int(patience):
                early_stopped = True
                logger.info("早停：验证损失连续 %s 轮未改善", patience)
                break

        # ------------------------------------------------------------ 收尾
        completed_epochs = int(self._epoch)
        saved_path: str | None = None
        if completed_epochs > 0:
            if save_best_val and best_state is not None:
                model.load_state_dict(best_state)
            self._set_running_message("正在保存模型")
            target = self._next_model_path()
            meta = {
                "kind": "behavior_cloning",
                "state": "stopped" if user_stopped else "done",
                "early_stopped": bool(early_stopped),
                "created_at": time.time(),
                "torch_version": torch.__version__,
                "device": str(self._device),
                "demo_paths": [str(p) for p in self.demo_paths],
                "n_episodes": len(episodes_meta),
                "n_frames_total": int(X.shape[0]),
                "n_frames_raw": int(data_meta.get("n_raw_frames", X.shape[0])),
                "n_train": n_train,
                "n_val": n_val,
                "obs_dim": int(X.shape[1]),
                "act_dim": int(Y.shape[1]),
                "obs_mode": str(data_meta.get("obs_mode", cfg["obs_mode"])),
                "action_mode": str(data_meta.get("action_mode", cfg["action_mode"])),
                "policy_hz": float(data_meta.get("policy_hz", cfg["policy_hz"])),
                "lookahead_steps": int(data_meta.get("lookahead_steps", 0)),
                "task_binding": dict(data_meta.get("task_binding") or {}),
                "split_info": dict(split_info),
                "feature_names": list(data_meta["feature_names"]),
                "include_velocity": bool(cfg["include_velocity"]),
                "config": dict(cfg),
                "epochs_completed": completed_epochs,
                "epochs_configured": epochs,
                "train_loss": float(self._train_loss) if self._train_loss is not None else None,
                "val_loss": float(self._val_loss) if self._val_loss is not None else None,
                "best_val_loss": float(best_val) if math.isfinite(best_val) else None,
                "curve": [dict(item) for item in self._curve],
            }
            saved_path = save_policy(target, model, normalizer, meta, action_normalizer=action_normalizer)

        with self._lock:
            self._model_path = saved_path
            elapsed = (time.monotonic() - self._started_at) if self._started_at is not None else 0.0
            self._final_elapsed = elapsed
            self._result = {
                "model_path": saved_path,
                "train_loss": float(self._train_loss) if self._train_loss is not None else None,
                "val_loss": float(self._val_loss) if self._val_loss is not None else None,
                "best_val_loss": float(best_val) if math.isfinite(best_val) else None,
                "epochs": completed_epochs,
                "curve": [dict(item) for item in self._curve],
                "n_train": n_train,
                "n_val": n_val,
                "device": str(self._device),
                "configured_epochs": epochs,
                "early_stopped": bool(early_stopped),
                "stopped": bool(user_stopped),
                "n_episodes": len(episodes_meta),
                "obs_dim": int(X.shape[1]),
                "act_dim": int(Y.shape[1]),
                "obs_mode": str(data_meta.get("obs_mode", cfg["obs_mode"])),
                "action_mode": str(data_meta.get("action_mode", cfg["action_mode"])),
                "policy_hz": float(data_meta.get("policy_hz", cfg["policy_hz"])),
                "split_info": dict(split_info),
                "elapsed_s": round(float(elapsed), 3),
                "callback_errors": list(self._callback_errors),
            }
            if user_stopped:
                self._state = "stopped"
                self._message = (
                    f"训练已停止：完成 {completed_epochs}/{epochs} 轮"
                    + (f"，已保存部分模型 {saved_path}" if saved_path else "，未生成模型文件")
                )
            elif early_stopped:
                self._state = "done"
                self._message = (
                    f"早停完成：完成 {completed_epochs}/{epochs} 轮（验证损失连续 "
                    f"{patience} 轮未改善），模型已保存到 {saved_path}"
                )
            else:
                self._state = "done"
                self._message = f"训练完成：{completed_epochs}/{epochs} 轮，模型已保存到 {saved_path}"

    # -------------------------------------------------------------- 辅助
    def _set_running_message(self, message: str) -> None:
        with self._lock:
            if self._state == "running":
                self._message = message

    def _finish_stopped_before_start(self) -> None:
        with self._lock:
            elapsed = (time.monotonic() - self._started_at) if self._started_at is not None else 0.0
            self._final_elapsed = elapsed
            self._state = "stopped"
            self._message = "训练在开始前被停止"
            self._result = {
                "model_path": None,
                "train_loss": None,
                "val_loss": None,
                "epochs": 0,
                "curve": [],
                "n_train": 0,
                "n_val": 0,
                "device": str(self._device),
                "stopped": True,
                "elapsed_s": round(float(elapsed), 3),
            }

    @staticmethod
    def _evaluate(
        model: nn.Module,
        loss_fn: nn.Module,
        X_val: torch.Tensor,
        Y_val: torch.Tensor,
    ) -> float:
        if X_val.shape[0] == 0:
            return float("nan")
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for start in range(0, X_val.shape[0], 512):
                xb = X_val[start:start + 512]
                yb = Y_val[start:start + 512]
                loss = loss_fn(model(xb), yb)
                loss_value = float(loss.item())
                if not math.isfinite(loss_value):
                    raise FloatingPointError(
                        f"验证集出现 NaN/Inf 损失（loss={loss_value}），训练已中止"
                    )
                total += loss_value * int(xb.shape[0])
                count += int(xb.shape[0])
        return total / max(1, count)

    def _emit_progress(self) -> None:
        callback = self._on_progress
        if callback is None:
            return
        snapshot = self.status()
        try:
            callback(snapshot)
        except Exception as exc:  # 回调失败不应中断训练，但要记录
            logger.exception("on_progress 回调异常")
            with self._lock:
                self._callback_errors.append(str(exc))

    def _next_model_path(self) -> Path:
        model_dir = self.config["model_dir"]
        if model_dir is None:
            from ..config import SETTINGS, MODEL_DIR  # 延迟导入：环境变量可在导入前覆盖
            directory = Path(MODEL_DIR)
        else:
            directory = Path(model_dir).expanduser()
        directory.mkdir(parents=True, exist_ok=True)

        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        candidate = directory / f"bc_{stamp}.pt"
        suffix = 1
        while candidate.exists():
            candidate = directory / f"bc_{stamp}_{suffix}.pt"
            suffix += 1
        return candidate


__all__ = ["BCTrainer", "DEFAULT_CONFIG", "RECOMMENDED_BC_CONFIG", "VALID_STATES"]
