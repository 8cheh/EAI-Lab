"""行为克隆示教数据的读取、观测/动作数组构造、切分与归一化。

示教文件格式（gzip 压缩的 JSON Lines，后缀 ``.jsonl.gz``）::

    header: {"type": "header", "task": "pick_place", "created_at": 1700000000.0,
             "scene": {...}, "robot": {"joints": ["J1", ..., "J6"]}, "n_hint": 600}
    frame : {"type": "frame", "t": 0.01, "q": [6], "qd": [6],
             "tcp": {"pos": [3], "quat": [4], "euler": [3]},
             "gripper": 0.04, "action_q": [6], "action_gripper": 0.04,
             "objects": [{"id": "cube", "pos": [3], "quat": [4]}]}
    footer: {"type": "footer", "success": true, "n": 600}

本模块只依赖 numpy，不导入 torch；真正的网络与训练在 model.py / trainer.py。
解析时对损坏的行（非法 JSON、字段缺失、维度不符、NaN/Inf）采取“跳过并记录”
的策略，但 header 缺失、文件不存在、路径类型错误等结构性错误会抛出明确异常。
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# 观测与动作的维度约定（与仿真器 snapshot 顺序严格一致）
OBS_DIM_BASE = 13           # q(6) + tcp.pos(3) + tcp.euler(3) + gripper(1)
OBS_DIM_VELOCITY = 19       # 额外追加 qd(6)
ACT_DIM = 7                 # action_q(6) + action_gripper(1)

BASE_FEATURE_NAMES = [
    "q1", "q2", "q3", "q4", "q5", "q6",
    "tcp_x", "tcp_y", "tcp_z",
    "tcp_roll", "tcp_pitch", "tcp_yaw",
    "gripper",
]
VELOCITY_FEATURE_NAMES = [f"qd{i}" for i in range(1, 7)]
ACTION_NAMES = [f"action_q{i}" for i in range(1, 7)] + ["action_gripper"]

#: 每帧必须携带的字段（tcp.quat / qd / objects 不参与默认观测，可缺省）
REQUIRED_FRAME_FIELDS = ("t", "q", "tcp", "gripper", "action_q", "action_gripper")


# --------------------------------------------------------------------- 基础校验
def _is_real_number(value: Any) -> bool:
    """是否为有限实数（显式排除 bool，JSON 的 true/false 不能当数值）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _coerce_float(value: Any, field: str) -> float:
    if not _is_real_number(value):
        raise ValueError(f"字段 {field} 必须是有限数值，实际为 {value!r}")
    return float(value)


def _coerce_vector(value: Any, length: int, field: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"字段 {field} 必须是长度为 {length} 的数组，实际为 {value!r}")
    out: list[float] = []
    for i, item in enumerate(value):
        if not _is_real_number(item):
            raise ValueError(f"字段 {field}[{i}] 必须是有限数值，实际为 {item!r}")
        out.append(float(item))
    return out


def _validate_header(obj: dict[str, Any], path: Path) -> None:
    if obj.get("type") != "header":
        raise ValueError(f"示教文件 {path} 的第一条有效记录不是 header（type={obj.get('type')!r}）")
    if "task" in obj and not isinstance(obj["task"], str):
        raise ValueError(f"示教文件 {path} 的 header.task 必须是字符串")
    robot = obj.get("robot")
    if robot is not None:
        if not isinstance(robot, dict):
            raise ValueError(f"示教文件 {path} 的 header.robot 必须是对象")
        joints = robot.get("joints")
        if joints is not None:
            if not isinstance(joints, (list, tuple)) or len(joints) != 6 or not all(
                isinstance(name, str) and name for name in joints
            ):
                raise ValueError(f"示教文件 {path} 的 header.robot.joints 必须是 6 个关节名")
    n_hint = obj.get("n_hint")
    if n_hint is not None and not (isinstance(n_hint, int) and not isinstance(n_hint, bool) and n_hint >= 0):
        raise ValueError(f"示教文件 {path} 的 header.n_hint 必须是非负整数")


def _validate_frame(obj: dict[str, Any], path: Path, line_no: int) -> None:
    """校验一帧的关键字段；不合法时抛 ValueError（调用方会跳过该行并记录）。"""
    missing = [k for k in REQUIRED_FRAME_FIELDS if k not in obj]
    if missing:
        raise ValueError(f"缺少字段 {missing}")
    _coerce_float(obj["t"], "t")
    _coerce_vector(obj["q"], 6, "q")
    _coerce_vector(obj["action_q"], 6, "action_q")
    _coerce_float(obj["gripper"], "gripper")
    _coerce_float(obj["action_gripper"], "action_gripper")

    tcp = obj["tcp"]
    if not isinstance(tcp, dict):
        raise ValueError("字段 tcp 必须是对象")
    _coerce_vector(tcp.get("pos"), 3, "tcp.pos")
    _coerce_vector(tcp.get("euler"), 3, "tcp.euler")
    if "quat" in tcp:
        _coerce_vector(tcp["quat"], 4, "tcp.quat")
    # qd 在合同里有，但默认观测不用；若提供则必须是 6 维有限数
    if "qd" in obj:
        _coerce_vector(obj["qd"], 6, "qd")
    objects = obj.get("objects")
    if objects is not None and not isinstance(objects, list):
        raise ValueError("字段 objects 必须是数组")


# ------------------------------------------------------------------- 示教读取
def _normalise_paths(paths: Iterable[str | Path] | str | Path) -> list[Path]:
    if paths is None:
        raise TypeError("load_episodes 的 paths 不能为 None，应传入示教文件路径列表")
    if isinstance(paths, (str, Path)):
        raw: list[str | Path] = [paths]
    else:
        try:
            raw = list(paths)
        except TypeError as exc:
            raise TypeError(f"load_episodes 的 paths 必须是路径列表，实际为 {type(paths).__name__}") from exc
    out: list[Path] = []
    for item in raw:
        if not isinstance(item, (str, Path)):
            raise TypeError(f"示教路径必须是 str 或 Path，实际为 {type(item).__name__}")
        out.append(Path(item).expanduser())
    return out


def _read_episode(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取单个 episode，返回 (frames, meta)。

    坏行（JSON 解析失败、字段非法、重复 header/footer）被跳过并计入
    ``meta["n_skipped_lines"]``；header 缺失或压缩包无法读取会抛异常。
    """
    if not path.exists():
        raise FileNotFoundError(f"示教文件不存在: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"示教路径是目录而不是文件: {path}")

    header: dict[str, Any] | None = None
    footer: dict[str, Any] | None = None
    raw_frames: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except json.JSONDecodeError as exc:
                    skipped.append({"line": line_no, "reason": f"JSON 解析失败: {exc.msg}"})
                    continue
                if not isinstance(obj, dict):
                    skipped.append({"line": line_no, "reason": f"记录不是 JSON 对象: {type(obj).__name__}"})
                    continue
                kind = obj.get("type")
                if kind == "header":
                    if header is not None:
                        skipped.append({"line": line_no, "reason": "重复的 header"})
                        continue
                    _validate_header(obj, path)
                    header = obj
                elif kind == "footer":
                    success = obj.get("success")
                    if not isinstance(success, bool):
                        skipped.append({"line": line_no, "reason": "footer.success 必须是布尔值"})
                        continue
                    n = obj.get("n")
                    if n is not None and not (isinstance(n, int) and not isinstance(n, bool) and n >= 0):
                        skipped.append({"line": line_no, "reason": "footer.n 必须是非负整数"})
                        continue
                    footer = obj
                elif kind == "frame":
                    if header is None:
                        skipped.append({"line": line_no, "reason": "frame 出现在 header 之前"})
                        continue
                    try:
                        _validate_frame(obj, path, line_no)
                    except ValueError as exc:
                        skipped.append({"line": line_no, "reason": str(exc)})
                        continue
                    raw_frames.append(obj)
                else:
                    skipped.append({"line": line_no, "reason": f"未知记录类型 {kind!r}"})
    except (OSError, EOFError, UnicodeDecodeError) as exc:
        # gzip.BadGzipFile 是 OSError 的子类；非 gzip 文件、损坏压缩包都落到这里
        raise ValueError(f"无法读取示教文件 {path}: {exc}") from exc

    if header is None:
        raise ValueError(f"示教文件 {path} 缺少有效的 header 记录")

    return raw_frames, {
        "header": header,
        "footer": footer,
        "path": str(path),
        "task": header.get("task"),
        "success": footer.get("success") if footer is not None else None,
        "n_skipped_lines": len(skipped),
        "skipped": skipped[:100],
    }


def load_episodes(paths: list[str | Path] | str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """解析一个或多个示教文件。

    参数
    ----
    paths:
        示教文件路径列表（``str`` / ``pathlib.Path`` 均可；为方便调试也接受单个路径）。

    返回
    ----
    (frames, episodes_meta)
        ``frames`` 是全部 episode 的有效帧，按文件顺序与行顺序排列。每帧是原始
        JSON 字典的浅拷贝，并额外带有以下内部字段：

        * ``_episode``：episode 唯一标识（来自 header.name，缺省用文件名）；
        * ``_episode_index``：episode 在输入中的序号（0 起）；
        * ``_frame_index``：该帧在所属 episode 中的序号（0 起）。

        ``episodes_meta`` 每项包含 ``header``、``footer``（可能为 None）、
        ``path``、``task``、``success``、``n_frames``、``n_skipped_lines``、
        ``skipped``（最多 100 条坏行原因）、``episode_id``。

    异常
    ----
    TypeError: paths 为 None 或包含非路径对象。
    FileNotFoundError: 文件不存在。
    IsADirectoryError: 传入目录。
    ValueError: 不是合法 gzip/JSONL 文件，或缺少 header。
    """
    path_list = _normalise_paths(paths)
    if not path_list:
        raise ValueError("load_episodes 至少需要一个示教文件路径")

    frames: list[dict[str, Any]] = []
    episodes_meta: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for episode_index, path in enumerate(path_list):
        raw_frames, meta = _read_episode(path)

        # episode 唯一标识：优先使用 recorder 写入的 header.name，否则用文件名
        base_id = meta["header"].get("name")
        if not isinstance(base_id, str) or not base_id.strip():
            base_id = path.stem
            for suffix in (".jsonl", ".json"):
                if base_id.endswith(suffix):
                    base_id = base_id[: -len(suffix)]
        episode_id = base_id
        suffix_no = 1
        while episode_id in used_ids:
            episode_id = f"{base_id}#{suffix_no}"
            suffix_no += 1
        used_ids.add(episode_id)

        for frame_index, raw in enumerate(raw_frames):
            frame = dict(raw)
            frame["_episode"] = episode_id
            frame["_episode_index"] = episode_index
            frame["_frame_index"] = frame_index
            frames.append(frame)

        meta.update({
            "episode_id": episode_id,
            "n_frames": len(raw_frames),
        })
        episodes_meta.append(meta)

    return frames, episodes_meta


# --------------------------------------------------------------- 数组构造
def _extract_frame(frame: dict[str, Any], index: int, include_velocity: bool) -> tuple[list[float], list[float]]:
    if not isinstance(frame, dict):
        raise ValueError(f"第 {index} 帧不是 dict，而是 {type(frame).__name__}")
    missing = [k for k in REQUIRED_FRAME_FIELDS if k not in frame]
    if missing:
        raise ValueError(f"第 {index} 帧缺少字段 {missing}")

    q = _coerce_vector(frame["q"], 6, f"第 {index} 帧 q")
    tcp = frame["tcp"]
    if not isinstance(tcp, dict):
        raise ValueError(f"第 {index} 帧 tcp 必须是对象")
    pos = _coerce_vector(tcp.get("pos"), 3, f"第 {index} 帧 tcp.pos")
    euler = _coerce_vector(tcp.get("euler"), 3, f"第 {index} 帧 tcp.euler")
    gripper = _coerce_float(frame["gripper"], f"第 {index} 帧 gripper")

    obs = q + pos + euler + [gripper]
    if include_velocity:
        if "qd" not in frame:
            raise ValueError(f"第 {index} 帧缺少 qd，但 include_velocity=True")
        obs += _coerce_vector(frame["qd"], 6, f"第 {index} 帧 qd")

    action_q = _coerce_vector(frame["action_q"], 6, f"第 {index} 帧 action_q")
    action_gripper = _coerce_float(frame["action_gripper"], f"第 {index} 帧 action_gripper")
    return obs, action_q + [action_gripper]


def build_arrays(
    frames: list[dict[str, Any]] | Sequence[dict[str, Any]],
    *,
    include_velocity: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """把帧列表转换为行为克隆训练数组。

    * ``X``：观测，默认 13 维 = ``q(6) + tcp.pos(3) + tcp.euler(3) + gripper(1)``；
      ``include_velocity=True`` 时追加 ``qd(6)``，共 19 维。顺序与
      :meth:`app.learning.inference.PolicyRunner.build_obs` 完全一致。
    * ``Y``：动作，7 维 = ``action_q(6) + action_gripper(1)``。
    * ``meta``：包含 ``obs_dim``、``act_dim``、``feature_names``、
      ``action_names``、``episodes``（逐帧 episode 标识，供分组切分）、
      ``n_frames``、``include_velocity``。

    两者均为 ``numpy.float32``。空输入或任一帧缺字段会抛 ValueError，
    绝不返回形状不明的空数组。
    """
    if frames is None:
        raise TypeError("build_arrays 的 frames 不能为 None")
    if not isinstance(frames, Sequence) or isinstance(frames, (str, bytes)):
        raise TypeError(f"build_arrays 的 frames 必须是帧列表，实际为 {type(frames).__name__}")
    if len(frames) == 0:
        raise ValueError("build_arrays 收到空帧列表，无法构造训练数据")

    obs_rows: list[list[float]] = []
    act_rows: list[list[float]] = []
    episode_ids: list[str | None] = []

    for i, frame in enumerate(frames):
        obs, action = _extract_frame(dict(frame) if isinstance(frame, dict) else frame, i, include_velocity)
        obs_rows.append(obs)
        act_rows.append(action)
        if isinstance(frame, dict):
            raw_episode = frame.get("_episode")
            episode_ids.append(str(raw_episode) if raw_episode is not None else None)
        else:
            episode_ids.append(None)

    X = np.asarray(obs_rows, dtype=np.float32)
    Y = np.asarray(act_rows, dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("观测数组包含 NaN/Inf，请检查示教数据")
    if not np.isfinite(Y).all():
        raise ValueError("动作数组包含 NaN/Inf，请检查示教数据")

    feature_names = BASE_FEATURE_NAMES + (VELOCITY_FEATURE_NAMES if include_velocity else [])
    meta = {
        "obs_dim": int(X.shape[1]),
        "act_dim": int(Y.shape[1]),
        "feature_names": feature_names,
        "action_names": list(ACTION_NAMES),
        "episodes": episode_ids,
        "n_frames": int(X.shape[0]),
        "include_velocity": bool(include_velocity),
    }
    return X, Y, meta


# ------------------------------------------------------------------- 数据切分
def _as_2d_float32(array: Any, name: str) -> np.ndarray:
    if array is None:
        raise TypeError(f"{name} 不能为 None")
    try:
        arr = np.asarray(array, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是数值矩阵") from exc
    if arr.size == 0:
        raise ValueError(f"{name} 不能为空（样本数为 0）")
    if arr.ndim != 2:
        raise ValueError(f"{name} 必须是二维数组，实际形状为 {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} 包含 NaN/Inf")
    return arr


def split_train_val(
    X: np.ndarray,
    Y: np.ndarray,
    val_ratio: float = 0.2,
    seed: int = 0,
    *,
    episodes: Sequence[str | None] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按 episode 分组切分训练/验证集，返回 ``(X_train, Y_train, X_val, Y_val)``。

    同一段示教的所有帧只会进入训练集或验证集之一，避免相邻帧泄漏把验证损失
    压得过低。规则：

    * ``episodes`` 给出每帧的 episode 标识（通常传 ``build_arrays`` 返回的
      ``meta["episodes"]``）。用 ``seed`` 打乱 episode 顺序，按帧数累计到
      ``val_ratio`` 附近；至少保留 1 个验证 episode 和 1 个训练 episode。
    * 如果调用方没有传 ``episodes``、标识全为 None、或只有 1 个 episode，
      则退化为“顺序分段”：把末尾 ``round(N * val_ratio)`` 帧作为验证集。
      这种退化方式不能防止相邻帧泄漏，仅用于没有 episode 信息的原始帧。

    返回的四个数组保持原始帧顺序，dtype 为 float32。
    """
    X_arr = _as_2d_float32(X, "X")
    Y_arr = _as_2d_float32(Y, "Y")
    if X_arr.shape[0] != Y_arr.shape[0]:
        raise ValueError(f"X 与 Y 样本数不一致: {X_arr.shape[0]} != {Y_arr.shape[0]}")
    if isinstance(val_ratio, bool) or not isinstance(val_ratio, (int, float)):
        raise TypeError("val_ratio 必须是 0 到 1 之间的数值")
    val_ratio = float(val_ratio)
    if not (0.0 < val_ratio < 1.0) or not math.isfinite(val_ratio):
        raise ValueError(f"val_ratio 必须在 (0, 1) 区间内，实际为 {val_ratio}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed 必须是整数")

    n = X_arr.shape[0]
    episode_list: list[str | None] | None = None
    if episodes is not None:
        try:
            episode_list = [None if e is None else str(e) for e in episodes]
        except TypeError as exc:
            raise TypeError("episodes 必须是可迭代的 episode 标识序列") from exc
        if len(episode_list) != n:
            raise ValueError(f"episodes 长度 {len(episode_list)} 与样本数 {n} 不一致")

    unique_ids = list(dict.fromkeys(e for e in (episode_list or []) if e is not None))
    use_group_split = episode_list is not None and len(unique_ids) >= 2 and all(e is not None for e in episode_list)

    if use_group_split:
        assert episode_list is not None
        rng = np.random.default_rng(seed)
        shuffled = list(unique_ids)
        rng.shuffle(shuffled)
        ids = np.asarray(episode_list, dtype=object)
        counts = {eid: int(np.sum(ids == eid)) for eid in unique_ids}
        target_val = max(1, int(round(n * val_ratio)))
        val_episodes: list[str] = []
        val_count = 0
        for eid in shuffled:
            # 永远给训练集留下至少一个 episode
            if len(val_episodes) >= len(unique_ids) - 1:
                break
            val_episodes.append(eid)
            val_count += counts[eid]
            if val_count >= target_val:
                break
        val_mask = np.isin(ids, np.asarray(val_episodes, dtype=object))
        train_mask = ~val_mask
    else:
        n_val = max(1, int(round(n * val_ratio)))
        n_val = min(n_val, n - 1)
        if n_val <= 0:
            raise ValueError("样本数为 1，无法切分出训练集与验证集；请提供更多示教帧")
        train_mask = np.zeros(n, dtype=bool)
        train_mask[: n - n_val] = True
        val_mask = ~train_mask

    X_train = np.ascontiguousarray(X_arr[train_mask], dtype=np.float32)
    Y_train = np.ascontiguousarray(Y_arr[train_mask], dtype=np.float32)
    X_val = np.ascontiguousarray(X_arr[val_mask], dtype=np.float32)
    Y_val = np.ascontiguousarray(Y_arr[val_mask], dtype=np.float32)
    if X_train.shape[0] == 0 or X_val.shape[0] == 0:
        raise ValueError(
            f"切分后训练集或验证集为空（训练 {X_train.shape[0]} 帧，验证 {X_val.shape[0]} 帧）"
        )
    return X_train, Y_train, X_val, Y_val


# --------------------------------------------------------------------- 归一化
class Normalizer:
    """逐维 z-score 归一化：``(x - mean) / std``。

    ``fit`` 只应在训练集上调用，避免验证集统计量泄漏。标准差过小的维度按 1.0
    处理（该维归一化后恒为 0），避免除零。``save`` / ``load`` 使用 ``.npz``。
    """

    def __init__(self, mean: Any, std: Any) -> None:
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(-1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(-1)
        if mean_arr.size == 0 or mean_arr.size != std_arr.size:
            raise ValueError(
                f"Normalizer 的 mean/std 维度不匹配: mean={mean_arr.size}, std={std_arr.size}"
            )
        if not np.isfinite(mean_arr).all():
            raise ValueError("Normalizer 的 mean 包含 NaN/Inf")
        if not np.isfinite(std_arr).all() or (std_arr <= 0).any():
            raise ValueError("Normalizer 的 std 必须全部为正的有限数")
        self.mean = mean_arr
        self.std = std_arr

    # ------------------------------------------------------------------ 拟合
    @classmethod
    def fit(cls, X: np.ndarray | Sequence[Sequence[float]]) -> "Normalizer":
        arr = _as_2d_float32(X, "Normalizer.fit 的 X")
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        # 常数/近常数维：直接把该维按单位尺度处理，否则除以极小 std 会把
        # 微小差异放大成巨大的归一化误差（实测会让 val_loss 爆到 4.6e4）。
        std = np.where(std < 1e-2, np.float32(1.0), std)
        return cls(mean, std)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    # ---------------------------------------------------------------- 变换
    def _check_features(self, array: np.ndarray, name: str) -> None:
        if array.ndim == 0 or array.shape[-1] != self.dim:
            raise ValueError(f"{name} 的最后一维必须是 {self.dim}，实际形状为 {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} 包含 NaN/Inf")

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        self._check_features(arr, "Normalizer.transform 的输入")
        return ((arr - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        self._check_features(arr, "Normalizer.inverse_transform 的输入")
        return (arr * self.std + self.mean).astype(np.float32)

    # ------------------------------------------------------------ 保存/加载
    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Normalizer":
        if not isinstance(data, dict) or "mean" not in data or "std" not in data:
            raise ValueError("Normalizer 字典必须包含 mean 和 std")
        return cls(data["mean"], data["std"])

    def save(self, path: str | Path) -> str:
        target = Path(path).expanduser()
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, mean=self.mean, std=self.std)
        return str(target)

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        source = Path(path).expanduser()
        if not source.exists():
            raise FileNotFoundError(f"归一化参数文件不存在: {source}")
        try:
            with np.load(source, allow_pickle=False) as data:
                if "mean" not in data or "std" not in data:
                    raise ValueError("npz 中缺少 mean/std")
                return cls(data["mean"], data["std"])
        except (ValueError, OSError) as exc:
            raise ValueError(f"无法读取归一化参数文件 {source}: {exc}") from exc

    def __repr__(self) -> str:  # pragma: no cover - 仅调试
        return f"Normalizer(dim={self.dim})"


__all__ = [
    "OBS_DIM_BASE",
    "OBS_DIM_VELOCITY",
    "ACT_DIM",
    "BASE_FEATURE_NAMES",
    "ACTION_NAMES",
    "load_episodes",
    "build_arrays",
    "split_train_val",
    "Normalizer",
]
