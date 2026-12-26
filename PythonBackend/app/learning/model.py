"""行为克隆策略网络与模型文件（.pt）的保存/加载。

模型文件是一个 torch 字典检查点，包含：

* 网络结构信息（obs_dim / act_dim / hidden）；
* ``state_dict``（真实训练得到的权重）；
* 观测归一化参数（mean / std）；
* 训练元数据（示教路径、损失、曲线、配置等，均为可 JSON 序列化的值）。

``load_policy`` 使用 ``weights_only=True``（若当前 torch 支持）读取，避免执行
未知 pickle；加载后模型处于 ``eval()`` 状态，供 :class:`PolicyRunner` 推理。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from .dataset import Normalizer

FORMAT_NAME = "eai_bc_policy"
FORMAT_VERSION = 1
SUPPORTED_FORMAT_VERSIONS = (1, 2)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须是整数，实际为 {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} 必须为正整数，实际为 {value}")
    return int(value)


def _normalise_hidden(hidden: Sequence[int]) -> tuple[int, ...]:
    try:
        values = tuple(hidden)
    except TypeError as exc:
        raise TypeError("hidden 必须是整数序列，例如 (256, 256)") from exc
    out: list[int] = []
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"hidden[{i}] 必须是整数，实际为 {type(value).__name__}")
        if value <= 0:
            raise ValueError(f"hidden[{i}] 必须为正整数，实际为 {value}")
        out.append(int(value))
    return tuple(out)


def _to_builtin(value: Any) -> Any:
    """把 numpy / Path / str 子类等转换为 torch 检查点可安全读取的基础类型。"""
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        # torch.__version__ 是 str 子类（TorchVersion），直接 pickle 会要求
        # torch.load(weights_only=True) 允许该全局类，因此压平成普通 str。
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, np.generic):
        return _to_builtin(value.item())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_builtin(v) for v in value]
    raise TypeError(f"模型元数据包含无法序列化的类型: {type(value).__name__}")


class BCPolicy(nn.Module):
    """行为克隆 MLP：obs_dim -> hidden... -> act_dim，ReLU（可选 LayerNorm），最后一层线性回归。"""

    def __init__(
        self,
        obs_dim: int = 13,
        act_dim: int = 7,
        hidden: Sequence[int] = (256, 256),
        use_layernorm: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = _positive_int(obs_dim, "obs_dim")
        self.act_dim = _positive_int(act_dim, "act_dim")
        self.hidden = _normalise_hidden(hidden)
        self.use_layernorm = bool(use_layernorm)

        layers: list[nn.Module] = []
        prev = self.obs_dim
        for width in self.hidden:
            layers.append(nn.Linear(prev, width))
            if self.use_layernorm:
                layers.append(nn.LayerNorm(width))
            layers.append(nn.ReLU())
            prev = width
        layers.append(nn.Linear(prev, self.act_dim))  # 回归输出，无激活
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def save_policy(
    path: str | Path,
    model: BCPolicy,
    normalizer: Normalizer,
    meta: dict[str, Any] | None,
    *,
    action_normalizer: Normalizer | None = None,
) -> str:
    """保存策略、归一化参数与元数据，返回实际写入路径。

    参数缺失或类型错误会立即抛异常；不会静默写出不完整检查点。
    """
    if not isinstance(model, BCPolicy):
        raise TypeError(f"model 必须是 BCPolicy，实际为 {type(model).__name__}")
    if not isinstance(normalizer, Normalizer):
        raise TypeError(f"normalizer 必须是 Normalizer，实际为 {type(normalizer).__name__}")
    if action_normalizer is not None and not isinstance(action_normalizer, Normalizer):
        raise TypeError(f"action_normalizer 必须是 Normalizer 或 None，实际为 {type(action_normalizer).__name__}")
    if meta is not None and not isinstance(meta, dict):
        raise TypeError(f"meta 必须是 dict 或 None，实际为 {type(meta).__name__}")

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)

    use_v2 = bool(getattr(model, "use_layernorm", False) or action_normalizer is not None)
    meta_clean = dict(meta or {})
    if use_v2 or meta_clean.get("obs_mode") == "task_state" or meta_clean.get("action_mode") in ("delta_q", "next_q"):
        version = 2
    else:
        version = FORMAT_VERSION

    checkpoint: dict[str, Any] = {
        "format": FORMAT_NAME,
        "format_version": version,
        "created_at": time.time(),
        "obs_dim": int(model.obs_dim),
        "act_dim": int(model.act_dim),
        "hidden": list(model.hidden),
        "use_layernorm": bool(getattr(model, "use_layernorm", False)),
        "state_dict": {k: v.detach().to("cpu") for k, v in model.state_dict().items()},
        "normalizer": {
            "mean": torch.as_tensor(normalizer.mean, dtype=torch.float32),
            "std": torch.as_tensor(normalizer.std, dtype=torch.float32),
        },
        "meta": _to_builtin(meta_clean),
    }
    if action_normalizer is not None:
        checkpoint["action_normalizer"] = {
            "mean": torch.as_tensor(action_normalizer.mean, dtype=torch.float32),
            "std": torch.as_tensor(action_normalizer.std, dtype=torch.float32),
        }
    try:
        torch.save(checkpoint, target)
    except OSError as exc:
        raise OSError(f"模型保存失败（路径 {target}）: {exc}") from exc
    return str(target)


def _torch_load_cpu(path: Path) -> Any:
    """优先以 weights_only=True 读取；兼容不支持该参数的旧版 torch。"""
    try:
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            # torch < 2.0 没有 weights_only 参数
            return torch.load(path, map_location="cpu")
    except Exception as exc:
        raise ValueError(f"模型文件无法读取或已损坏（{path}）: {exc}") from exc


def load_policy(path: str | Path) -> tuple[BCPolicy, Normalizer, dict[str, Any]]:
    """加载策略模型、归一化参数与元数据。返回 ``(model, normalizer, meta)``。

    文件不存在时抛 FileNotFoundError；格式不符、结构不匹配或权重损坏时抛
    ValueError，绝不返回一个随机初始化的模型。
    """
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"模型文件不存在: {source}")
    if source.is_dir():
        raise IsADirectoryError(f"模型路径是目录而不是文件: {source}")

    checkpoint = _torch_load_cpu(source)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"模型文件格式不正确（顶层不是 dict）: {source}")
    if checkpoint.get("format") != FORMAT_NAME:
        raise ValueError(
            f"模型文件格式不正确（期望 format={FORMAT_NAME!r}，"
            f"实际为 {checkpoint.get('format')!r}）: {source}"
        )
    missing = [k for k in ("obs_dim", "act_dim", "hidden", "state_dict", "normalizer") if k not in checkpoint]
    if missing:
        raise ValueError(f"模型文件缺少字段 {missing}: {source}")
    fmt_ver = checkpoint.get("format_version")
    if fmt_ver not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"模型文件版本不受支持: {fmt_ver!r}（支持 {SUPPORTED_FORMAT_VERSIONS}）"
        )

    use_layernorm = bool(checkpoint.get("use_layernorm", False))
    try:
        model = BCPolicy(
            obs_dim=checkpoint["obs_dim"],
            act_dim=checkpoint["act_dim"],
            hidden=checkpoint["hidden"],
            use_layernorm=use_layernorm,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"模型文件中的网络结构信息非法: {exc}") from exc

    try:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"模型权重与网络结构不匹配: {exc}") from exc
    model.eval()

    normalizer_data = checkpoint["normalizer"]
    if not isinstance(normalizer_data, dict) or "mean" not in normalizer_data or "std" not in normalizer_data:
        raise ValueError(f"模型文件中的归一化参数不完整: {source}")
    try:
        mean = normalizer_data["mean"]
        std = normalizer_data["std"]
        mean_np = mean.detach().cpu().numpy() if isinstance(mean, torch.Tensor) else np.asarray(mean)
        std_np = std.detach().cpu().numpy() if isinstance(std, torch.Tensor) else np.asarray(std)
        normalizer = Normalizer(mean_np, std_np)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"模型文件中的归一化参数非法: {exc}") from exc
    if normalizer.dim != model.obs_dim:
        raise ValueError(
            f"归一化维度 {normalizer.dim} 与模型观测维度 {model.obs_dim} 不一致: {source}"
        )

    meta_raw = checkpoint.get("meta", {})
    if not isinstance(meta_raw, dict):
        raise ValueError(f"模型文件中的 meta 必须是字典: {source}")
    meta = dict(meta_raw)
    meta.setdefault("obs_dim", int(model.obs_dim))
    meta.setdefault("act_dim", int(model.act_dim))
    meta.setdefault("hidden", list(model.hidden))
    meta.setdefault("format_version", int(fmt_ver))
    meta.setdefault("use_layernorm", use_layernorm)
    meta.setdefault("obs_mode", "task_state" if model.obs_dim in (32, 38) else "proprio")
    meta.setdefault("action_mode", "raw")
    meta.setdefault("policy_hz", 10.0)

    act_norm_raw = checkpoint.get("action_normalizer")
    if isinstance(act_norm_raw, dict) and "mean" in act_norm_raw and "std" in act_norm_raw:
        amean = act_norm_raw["mean"]
        astd = act_norm_raw["std"]
        amean_np = amean.detach().cpu().numpy() if isinstance(amean, torch.Tensor) else np.asarray(amean)
        astd_np = astd.detach().cpu().numpy() if isinstance(astd, torch.Tensor) else np.asarray(astd)
        act_norm = Normalizer(amean_np, astd_np)
        if act_norm.dim != model.act_dim:
            raise ValueError(
                f"动作归一化维度 {act_norm.dim} 与动作维度 {model.act_dim} 不一致: {source}"
            )
        meta["action_normalizer"] = act_norm.to_dict()
    return model, normalizer, meta


__all__ = [
    "BCPolicy",
    "save_policy",
    "load_policy",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "SUPPORTED_FORMAT_VERSIONS",
]
