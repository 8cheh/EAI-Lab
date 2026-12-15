extends Node
## 全局应用状态（Autoload 名：AppState）。
## 只保存后端发来的真实数据：机器人模型、场景、scene_revision、最新状态快照、设置与调试标记。

signal state_changed(state: Dictionary)
signal model_changed(model: Dictionary)
signal scene_changed(scene: Dictionary)
signal settings_changed(settings: Dictionary, from_live_update: bool)
signal debug_markers_changed(markers: Dictionary)
signal object_selected(object_id: String)
signal logs_changed()
signal replay_frame_requested(frame: Dictionary)
signal replay_mode_changed(active: bool)

var state: Dictionary = {}
var model: Dictionary = {}
var scene: Dictionary = {}
var settings: Dictionary = {}
var debug_markers: Dictionary = {}
var scene_revision: int = 0
var selected_object_id: String = ""
var logs: Array[Dictionary] = []
var medals: Array = []
var last_medal: Dictionary = {}
var replay_active: bool = false

const MAX_LOGS := 300


func _ready() -> void:
	Api.state_received.connect(_on_state)
	Api.hello_received.connect(_on_hello)
	Api.scene_model_received.connect(_on_scene_model)
	Api.debug_received.connect(_on_debug)
	Api.settings_received.connect(_on_settings)
	Api.log_received.connect(_on_log)
	Api.medal_received.connect(_on_medal)


func _on_hello(payload: Dictionary) -> void:
	var robot: Dictionary = payload.get("robot", {})
	var rev := int(payload.get("scene_revision", robot.get("scene_revision", 0)))
	if rev > 0:
		scene_revision = rev
	model = robot
	scene = robot.get("scene", {})
	settings = payload.get("settings", {})
	model_changed.emit(model)
	scene_changed.emit(scene)
	settings_changed.emit(settings, false)


func _on_scene_model(robot_model: Dictionary, revision: int) -> void:
	if revision > 0:
		scene_revision = revision
	elif robot_model.has("scene_revision"):
		scene_revision = int(robot_model.get("scene_revision", scene_revision))
	model = robot_model
	scene = robot_model.get("scene", {})
	model_changed.emit(model)
	scene_changed.emit(scene)


func _on_settings(new_settings: Dictionary) -> void:
	for k in new_settings.keys():
		settings[k] = new_settings[k]
	settings_changed.emit(settings, true)


func _on_debug(payload: Dictionary) -> void:
	var m = payload.get("markers", null)
	if typeof(m) == TYPE_DICTIONARY:
		debug_markers = (m as Dictionary).duplicate(true)
		debug_markers_changed.emit(debug_markers)


func low_end_mode() -> bool:
	return bool(settings.get("low_end_mode", false))

## /api/perf、/api/settings 等 REST 返回里带有 low_end_mode 时，同步进 settings 并通知画质档位切换。
func update_low_end_mode(low_end: bool) -> void:
	var had_key := settings.has("low_end_mode")
	if had_key and bool(settings["low_end_mode"]) == low_end:
		return
	settings["low_end_mode"] = low_end
	settings_changed.emit(settings, had_key)

func _on_state(data: Dictionary) -> void:
	state = data
	var dm = data.get("debug_markers", null)
	if typeof(dm) == TYPE_DICTIONARY and dm != debug_markers:
		debug_markers = (dm as Dictionary).duplicate(true)
		debug_markers_changed.emit(debug_markers)
	state_changed.emit(state)


func _on_log(entry: Dictionary) -> void:
	logs.append(entry)
	while logs.size() > MAX_LOGS:
		logs.pop_front()
	logs_changed.emit()


func _on_medal(entry: Dictionary) -> void:
	last_medal = entry
	medals.append(entry)


func select_object(object_id: String) -> void:
	if selected_object_id == object_id:
		return
	selected_object_id = object_id
	object_selected.emit(object_id)


func set_local_debug_marker(key: String, value) -> void:
	if value == null:
		debug_markers.erase(key)
	else:
		debug_markers[key] = value
	debug_markers_changed.emit(debug_markers)


func tcp_pos() -> Vector3:
	var tcp: Dictionary = state.get("tcp", {})
	var p: Array = tcp.get("pos", [0, 0, 0])
	return Vector3(float(p[0]), float(p[1]), float(p[2]))


func joints() -> Array:
	return state.get("joints", [])


func gripper_opening() -> float:
	return float((state.get("gripper", {}) as Dictionary).get("opening_m", 0.0))


func objects() -> Array:
	return state.get("objects", [])


func motion() -> Dictionary:
	return state.get("motion", {})


func collision_count() -> int:
	return int((state.get("collision", {}) as Dictionary).get("count", 0))


func scene_objects() -> Array:
	return scene.get("objects", [])


## 回放模式：进入后 3D 视图冻结在回放帧，不再跟随实时状态。
func set_replay_mode(active: bool) -> void:
	if replay_active == active:
		return
	replay_active = active
	replay_mode_changed.emit(active)


## 把一帧回放数据交给 3D 视图显示（帧里带 bodies 世界位姿）。
func show_replay_frame(frame: Dictionary) -> void:
	replay_frame_requested.emit(frame)
