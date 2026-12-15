extends Node3D
## 专业仿真相机系统（CameraRig）。
##
## - 平滑阻尼 Orbit / Pan（中键或 Shift+右键）/ Zoom / Focus（F 键）/ Reset（0 键）；
## - 仅在脏标志或阻尼未收敛时更新相机矩阵，静止帧零开销；
## - 按后端 DisplayModel v2 的 cameras 动态挂载全部 MuJoCo 相机（wrist_cam / top_cam /
##   side_cam 及外置模型自定义相机），零硬编码位姿与 FOV。

signal cameras_changed(camera_names: Array)

const Coord = preload("res://render/coordinate_bridge.gd")

const DEFAULT_TARGET := Vector3(0.30, 0.21, 0.0)
const DEFAULT_YAW := 2.32
const DEFAULT_PITCH := 0.46
const DEFAULT_DISTANCE := 1.24
const DEFAULT_TOP_HEIGHT := 1.55
const DAMP_RATE := 14.0

var camera: Camera3D = null
var wrist_cam: Camera3D = null
var cam_mode: String = "orbit"
var free_speed: float = 1.2

# 当前渲染值（公开保持兼容）
var orbit_target: Vector3 = DEFAULT_TARGET
var orbit_yaw: float = DEFAULT_YAW
var orbit_pitch: float = DEFAULT_PITCH
var orbit_distance: float = DEFAULT_DISTANCE

# 阻尼目标值
var _tgt_target: Vector3 = DEFAULT_TARGET
var _tgt_yaw: float = DEFAULT_YAW
var _tgt_pitch: float = DEFAULT_PITCH
var _tgt_distance: float = DEFAULT_DISTANCE
var _top_height: float = DEFAULT_TOP_HEIGHT
var _tgt_top_height: float = DEFAULT_TOP_HEIGHT

var _orbit_dirty: bool = true
var _dragging_orbit: bool = false
var _dragging_pan: bool = false
var _mj_cameras: Dictionary = {}   # camera_name -> Camera3D
var _mj_camera_order: Array[String] = []


func _ready() -> void:
	camera = Camera3D.new()
	camera.name = "Camera3D"
	camera.fov = 48.0
	camera.near = 0.02
	camera.far = 30.0
	camera.current = true
	add_child(camera)
	_apply_orbit_immediate()


func active_camera() -> Camera3D:
	if cam_mode == "wrist" and wrist_cam != null and is_instance_valid(wrist_cam):
		return wrist_cam
	if _mj_cameras.has(cam_mode):
		var mc: Camera3D = _mj_cameras[cam_mode]
		if mc != null and is_instance_valid(mc):
			return mc
	return camera


func mujoco_camera_names() -> Array[String]:
	return _mj_camera_order.duplicate()


func clear_mujoco_cameras() -> void:
	for c in _mj_cameras.values():
		if c != null and is_instance_valid(c):
			(c as Camera3D).queue_free()
	_mj_cameras.clear()
	_mj_camera_order.clear()
	wrist_cam = null


## 按后端 display.cameras 动态挂载全部 MuJoCo 相机到对应刚体或场景根。
func mount_mujoco_cameras(
	display_cameras: Array,
	body_nodes: Dictionary,
	world_parent: Node3D
) -> void:
	clear_mujoco_cameras()
	for c_v in display_cameras:
		if typeof(c_v) != TYPE_DICTIONARY:
			continue
		var c: Dictionary = c_v
		var cname := str(c.get("name", ""))
		if cname == "":
			continue
		var body_name := str(c.get("body", "world"))
		var parent: Node3D = world_parent
		if body_name != "" and body_name != "world":
			var bnode: Node3D = body_nodes.get(body_name, null)
			if bnode != null:
				parent = bnode
		var cam := Camera3D.new()
		cam.name = "MjCam_" + cname
		cam.fov = clampf(float(c.get("fovy", 48.0)), 10.0, 140.0)
		cam.near = 0.01
		cam.far = 20.0
		cam.transform = Coord.mj_camera_local_transform(
			c.get("pos", [0.0, 0.0, 0.0]),
			c.get("quat", [1.0, 0.0, 0.0, 0.0]))
		parent.add_child(cam)
		_mj_cameras[cname] = cam
		_mj_camera_order.append(cname)
		if cname == "wrist_cam":
			wrist_cam = cam
	cameras_changed.emit(_mj_camera_order.duplicate())


func set_mode(mode: String) -> void:
	cam_mode = mode
	if camera == null:
		return
	if mode == "wrist":
		if wrist_cam != null and is_instance_valid(wrist_cam):
			wrist_cam.current = true
			return
	elif _mj_cameras.has(mode):
		var mc: Camera3D = _mj_cameras[mode]
		if mc != null and is_instance_valid(mc):
			mc.current = true
			return
	camera.current = true
	if mode == "top":
		_top_height = _tgt_top_height
		camera.position = Vector3(0.34, _top_height, 0.0)
		camera.look_at(Vector3(0.34, 0.0, 0.02), Vector3(0.0, 0.0, -1.0))
	elif mode == "free":
		camera.position = Vector3(1.1, 0.9, 1.2)
		camera.look_at(Vector3(0.32, 0.2, 0.0))
	else:
		_orbit_dirty = true
		_apply_orbit_immediate()


func mode_label() -> String:
	match cam_mode:
		"orbit": return "第三人称环绕"
		"top": return "俯视"
		"free": return "自由相机"
		"wrist": return "腕部第一人称"
		"top_cam": return "MuJoCo 顶视"
		"side_cam": return "MuJoCo 侧视"
		"wrist_cam": return "MuJoCo 腕部"
		_: return cam_mode


## 一键复位默认视角（快捷键 0）。
func reset_view() -> void:
	_tgt_target = DEFAULT_TARGET
	_tgt_yaw = DEFAULT_YAW
	_tgt_pitch = DEFAULT_PITCH
	_tgt_distance = DEFAULT_DISTANCE
	_tgt_top_height = DEFAULT_TOP_HEIGHT
	_orbit_dirty = true
	if cam_mode != "orbit":
		set_mode("orbit")


## 平滑聚焦到指定 Godot 世界点（快捷键 F）。
func focus_point(point_godot: Vector3, distance: float = 0.72) -> void:
	_tgt_target = point_godot
	_tgt_distance = clampf(distance, 0.35, 3.0)
	_orbit_dirty = true
	if cam_mode != "orbit":
		cam_mode = "orbit"
		if camera != null:
			camera.current = true


func tick(delta: float) -> void:
	if camera == null:
		return
	if cam_mode == "free":
		var v := Vector3.ZERO
		if Input.is_key_pressed(KEY_W): v.z -= 1.0
		if Input.is_key_pressed(KEY_S): v.z += 1.0
		if Input.is_key_pressed(KEY_A): v.x -= 1.0
		if Input.is_key_pressed(KEY_D): v.x += 1.0
		if Input.is_key_pressed(KEY_E): v.y += 1.0
		if Input.is_key_pressed(KEY_Q): v.y -= 1.0
		if v != Vector3.ZERO and not _text_input_focused():
			camera.position += camera.global_transform.basis * v.normalized() * free_speed * delta
	elif cam_mode == "top":
		if absf(_top_height - _tgt_top_height) > 0.0005:
			var t := 1.0 - exp(-DAMP_RATE * delta)
			_top_height = lerpf(_top_height, _tgt_top_height, t)
			camera.position.y = _top_height
	elif cam_mode == "orbit" and _orbit_dirty:
		var t := 1.0 - exp(-DAMP_RATE * delta)
		orbit_target = orbit_target.lerp(_tgt_target, t)
		orbit_yaw = lerpf(orbit_yaw, _tgt_yaw, t)
		orbit_pitch = lerpf(orbit_pitch, _tgt_pitch, t)
		orbit_distance = lerpf(orbit_distance, _tgt_distance, t)
		_write_orbit_transform()
		# 收敛后清除脏标志，静止时零矩阵重算
		if orbit_target.distance_squared_to(_tgt_target) < 1e-7 \
				and absf(orbit_yaw - _tgt_yaw) < 1e-4 \
				and absf(orbit_pitch - _tgt_pitch) < 1e-4 \
				and absf(orbit_distance - _tgt_distance) < 1e-4:
			orbit_target = _tgt_target
			orbit_yaw = _tgt_yaw
			orbit_pitch = _tgt_pitch
			orbit_distance = _tgt_distance
			_write_orbit_transform()
			_orbit_dirty = false


func _apply_orbit_immediate() -> void:
	orbit_target = _tgt_target
	orbit_yaw = _tgt_yaw
	orbit_pitch = _tgt_pitch
	orbit_distance = _tgt_distance
	_write_orbit_transform()
	_orbit_dirty = false


func _write_orbit_transform() -> void:
	if camera == null:
		return
	var dir := Vector3(
		sin(orbit_yaw) * cos(orbit_pitch),
		sin(orbit_pitch),
		cos(orbit_yaw) * cos(orbit_pitch)
	)
	camera.position = orbit_target + dir * orbit_distance
	camera.look_at(orbit_target, Vector3.UP)


func handle_global_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_RIGHT and not mb.pressed:
			_dragging_orbit = false
			_dragging_pan = false
		elif mb.button_index == MOUSE_BUTTON_MIDDLE and not mb.pressed:
			_dragging_pan = false


func handle_viewport_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_RIGHT:
			if mb.pressed:
				if mb.shift_pressed and cam_mode == "orbit":
					_dragging_pan = true
					_dragging_orbit = false
				else:
					_dragging_orbit = true
					_dragging_pan = false
			else:
				_dragging_orbit = false
				_dragging_pan = false
		elif mb.button_index == MOUSE_BUTTON_MIDDLE:
			_dragging_pan = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			if cam_mode == "top":
				_tgt_top_height = maxf(0.60, _tgt_top_height * 0.9)
			elif cam_mode == "orbit":
				_tgt_distance = maxf(0.35, _tgt_distance * 0.9)
				_orbit_dirty = true
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			if cam_mode == "top":
				_tgt_top_height = minf(2.80, _tgt_top_height * 1.1)
			elif cam_mode == "orbit":
				_tgt_distance = minf(4.20, _tgt_distance * 1.1)
				_orbit_dirty = true
	elif event is InputEventMouseMotion:
		var mm := event as InputEventMouseMotion
		if _dragging_pan and cam_mode == "orbit" and camera != null:
			var scale := orbit_distance * 0.0014
			var right := camera.global_transform.basis.x
			var up := camera.global_transform.basis.y
			_tgt_target += (-right * mm.relative.x + up * mm.relative.y) * scale
			_tgt_target.y = clampf(_tgt_target.y, -0.5, 1.5)
			_orbit_dirty = true
		elif _dragging_orbit:
			if cam_mode == "free" and camera != null:
				camera.rotate_y(-mm.relative.x * 0.006)
				camera.rotate_object_local(Vector3.RIGHT, -mm.relative.y * 0.006)
			elif cam_mode == "orbit":
				_tgt_yaw -= mm.relative.x * 0.006
				_tgt_pitch = clampf(_tgt_pitch + mm.relative.y * 0.005, 0.05, 1.48)
				_orbit_dirty = true


func _text_input_focused() -> bool:
	var focus := get_viewport().gui_get_focus_owner()
	if focus == null and get_tree() != null:
		focus = get_tree().root.gui_get_focus_owner()
	return focus is LineEdit or focus is TextEdit or focus is CodeEdit or focus is SpinBox
