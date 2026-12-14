extends RefCounted
## 时间戳状态插值器（StateInterpolator）。
##
## 消除 15 Hz / 30 Hz WebSocket 推送在 60/120 FPS 屏幕上的阶梯状卡顿：
## - 维护容量为 8 的 sim_time 环形状态缓冲，仅做历史帧间 Lerp / Slerp，绝不做物理预测；
## - 自动按包到达间隔估算插值缓冲延迟（约 1.15× 包间隔，30 Hz ≈ 38 ms，15 Hz ≈ 75 ms）；
## - sim_time 回退（sim.reset）、scene_revision 变更、暂停或回放帧立即清空缓冲并 Snap，零拖影；
## - 可一键切换「插值平滑」与「零延迟直通」。

const Coord = preload("res://render/coordinate_bridge.gd")

const BUFFER_CAPACITY := 8

var enabled: bool = true

var _frames: Array[Dictionary] = []
var _latest_bodies: Dictionary = {}   # body_name -> {pos: Vector3, quat: Quaternion}
var _interval_ema: float = 0.045
var _last_recv_s: float = -1.0
var _last_sim_time: float = -1.0
var _last_revision: int = -1
var _clock_sim_anchor: float = 0.0
var _clock_real_anchor: float = 0.0
var _paused: bool = false
var _dirty: bool = false
var _last_output: Dictionary = {}


func reset() -> void:
	_frames.clear()
	_latest_bodies.clear()
	_last_recv_s = -1.0
	_last_sim_time = -1.0
	_dirty = false
	_last_output = {}


func set_enabled(on: bool) -> void:
	if enabled == on:
		return
	enabled = on
	_dirty = true


func frame_count() -> int:
	return _frames.size()


func current_delay_s() -> float:
	return clampf(_interval_ema * 1.15, 0.020, 0.115)


## 压入一帧后端状态（支持完整 bodies 或 dynamic_bodies_only 增量帧）。
## snap=true 用于回放帧或场景刚重建时的瞬间定位。
func push_state(state: Dictionary, now_s: float = -1.0, snap: bool = false) -> void:
	if state.is_empty():
		return
	if now_s < 0.0:
		now_s = Time.get_ticks_msec() / 1000.0

	var has_sim_time := state.has("sim_time")
	var sim_time := float(state.get("sim_time", now_s))
	var rev := int(state.get("scene_revision", _last_revision))
	var paused := bool(state.get("paused", false))

	# 跳变检测：reset（时间回退）、场景 revision 变化、暂停态或显式 snap
	var jumped := snap or (not has_sim_time) \
		or (_last_revision >= 0 and rev != _last_revision) \
		or (_last_sim_time >= 0.0 and sim_time < _last_sim_time - 1e-4) \
		or (_last_sim_time >= 0.0 and sim_time - _last_sim_time > 1.0)

	if jumped:
		_frames.clear()
		if _last_revision >= 0 and rev != _last_revision:
			_latest_bodies.clear()

	# 更新包间隔平滑估计（用于自适应缓冲延迟）
	if _last_recv_s > 0.0 and not jumped:
		var dt := now_s - _last_recv_s
		if dt > 0.004 and dt < 0.25:
			_interval_ema = lerpf(_interval_ema, dt, 0.20)
	_last_recv_s = now_s
	_last_sim_time = sim_time
	_last_revision = rev
	_paused = paused

	# 预转换所有刚体位姿到 Godot 空间并合并入最新字典（兼容 dynamic_bodies_only）
	var bodies_in: Array = state.get("bodies", [])
	for item in bodies_in:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var b: Dictionary = item
		var bname := str(b.get("name", ""))
		if bname == "":
			continue
		_latest_bodies[bname] = {
			"pos": Coord.mj_pos_to_godot(b.get("pos", [0.0, 0.0, 0.0])),
			"quat": Coord.mj_quat_to_godot_quat(b.get("quat", [1.0, 0.0, 0.0, 0.0])),
		}

	var tcp_v = state.get("tcp", null)
	var has_tcp := typeof(tcp_v) == TYPE_DICTIONARY and (tcp_v as Dictionary).has("pos")
	var tcp_pos := Vector3.ZERO
	if has_tcp:
		tcp_pos = Coord.mj_pos_to_godot((tcp_v as Dictionary).get("pos", [0.0, 0.0, 0.0]))

	var frame := {
		"sim_time": sim_time,
		"recv_time": now_s,
		"bodies": _latest_bodies.duplicate(false),
		"tcp_pos": tcp_pos,
		"has_tcp": has_tcp,
	}

	# 若 sim_time 未推进（如暂停时重复快照），覆写末帧即可
	if not _frames.is_empty() and absf(sim_time - float(_frames[_frames.size() - 1]["sim_time"])) < 1e-6:
		_frames[_frames.size() - 1] = frame
	else:
		_frames.append(frame)
		while _frames.size() > BUFFER_CAPACITY:
			_frames.pop_front()

	_clock_sim_anchor = sim_time
	_clock_real_anchor = now_s
	_dirty = true


## 在渲染帧时刻 now_s 采样插值位姿；返回空字典表示暂无数据或无需更新。
func sample(now_s: float = -1.0) -> Dictionary:
	if _frames.is_empty():
		return {}
	if now_s < 0.0:
		now_s = Time.get_ticks_msec() / 1000.0

	# 零延迟直通 / 缓冲不足 2 帧 / 暂停态：直接输出最新帧
	if not enabled or _frames.size() < 2 or _paused:
		if not _dirty:
			return {}
		_dirty = false
		var latest: Dictionary = _frames[_frames.size() - 1]
		_last_output = {
			"bodies": latest["bodies"],
			"tcp_pos": latest["tcp_pos"],
			"has_tcp": latest["has_tcp"],
			"alpha": 1.0,
		}
		return _last_output

	var elapsed := clampf(now_s - _clock_real_anchor, 0.0, 0.25)
	var est_sim := _clock_sim_anchor + elapsed
	var delay := current_delay_s()
	var render_t := est_sim - delay

	var oldest: Dictionary = _frames[0]
	var newest: Dictionary = _frames[_frames.size() - 1]
	var t_min := float(oldest["sim_time"])
	var t_max := float(newest["sim_time"])
	render_t = clampf(render_t, t_min, t_max)

	# 查找包围 render_t 的相邻两帧 [A, B]
	var a_frame: Dictionary = oldest
	var b_frame: Dictionary = newest
	for i in range(_frames.size() - 1):
		var f0: Dictionary = _frames[i]
		var f1: Dictionary = _frames[i + 1]
		if float(f0["sim_time"]) <= render_t and render_t <= float(f1["sim_time"]):
			a_frame = f0
			b_frame = f1
			break

	var ta := float(a_frame["sim_time"])
	var tb := float(b_frame["sim_time"])
	var span := tb - ta
	var alpha := clampf((render_t - ta) / span, 0.0, 1.0) if span > 1e-6 else 1.0

	var bodies_a: Dictionary = a_frame["bodies"]
	var bodies_b: Dictionary = b_frame["bodies"]
	var out_bodies: Dictionary = {}
	for bname in bodies_b.keys():
		var pb: Dictionary = bodies_b[bname]
		if not bodies_a.has(bname):
			out_bodies[bname] = pb
			continue
		var pa: Dictionary = bodies_a[bname]
		var pos_a: Vector3 = pa["pos"]
		var pos_b: Vector3 = pb["pos"]
		var qa: Quaternion = pa["quat"]
		var qb: Quaternion = pb["quat"]
		if qa.dot(qb) < 0.0:
			qb = -qb
		out_bodies[bname] = {
			"pos": pos_a.lerp(pos_b, alpha),
			"quat": qa.slerp(qb, alpha).normalized(),
		}

	var has_tcp := bool(b_frame["has_tcp"])
	var tcp_pos: Vector3 = b_frame["tcp_pos"]
	if has_tcp and bool(a_frame["has_tcp"]):
		tcp_pos = (a_frame["tcp_pos"] as Vector3).lerp(tcp_pos, alpha)

	_dirty = false
	_last_output = {
		"bodies": out_bodies,
		"tcp_pos": tcp_pos,
		"has_tcp": has_tcp,
		"alpha": alpha,
	}
	return _last_output
