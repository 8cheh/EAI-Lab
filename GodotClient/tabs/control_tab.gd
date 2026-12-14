extends VBoxContainer
## 标签页：机器人控制（关节、笛卡尔、夹爪、暂停/重置、实时读数）。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")
const SceneEditor = preload("res://ui/scene_editor.gd")

var page_scroll: ScrollContainer
var scene_editor: VBoxContainer
var joint_sliders: Array[HSlider] = []
var joint_spins: Array[SpinBox] = []
var joint_readouts: Array[Label] = []
var joint_limits: Array[Label] = []
var tcp_label: Label
var gripper_label: Label
var motion_label: Label
var collision_label: Label
var cart_inputs: Dictionary = {}
var keep_orientation: CheckBox
var gripper_spin: SpinBox
var _applying := false
var live_check: CheckBox
var apply_btn: Button
var mode_hint: Label
var _live_enabled := true
var _live_pending: int = -1
var _live_timer := 0.0
var _held_until: Dictionary = {}
var _loading_model := false
var _manual_dirty := false
var _edit_revision := 0

func _cancel_pending() -> void:
	_live_pending = -1
	_live_timer = 0.0
	_held_until.clear()
	_manual_dirty = false
	_edit_revision += 1

func _set_live(on: bool) -> void:
	_live_enabled = on
	apply_btn.visible = not on
	mode_hint.text = "调整后立即执行" if on else "编辑目标后点击应用"
	# 开启实时模式时不发送先前暂存的手动目标。
	_sync_from_state()

func _process(delta: float) -> void:
	# 实时拖动：把滑块目标以 ~7 Hz 的频率发给后端，避免每个像素都规划一条轨迹
	if _live_pending < 0:
		return
	_live_timer += delta
	if _live_timer < 0.15:
		return
	_live_timer = 0.0
	var idx := _live_pending
	_live_pending = -1
	if not _live_enabled or idx < 0 or idx >= 6:
		return
	var q: Array = []
	for j in min(6, joint_spins.size()):
		q.append(deg_to_rad(joint_spins[j].value))
	Api.cmd("robot.move_j", {"q": q, "speed": 2.5})

func _queue_live(index: int) -> void:
	if _loading_model:
		return
	_edit_revision += 1
	if _live_enabled:
		_live_pending = index
		_held_until[index] = Time.get_ticks_msec() + 1500
	else:
		_manual_dirty = true

func _run_drag_diag() -> void:
	var mode := OS.get_environment("EAI_DRAG_TEST")
	var interval := 0.15
	if mode == "slow":
		interval = 1.0
	elif mode == "none":
		interval = 0.0
	await get_tree().create_timer(4.0).timeout
	Api.connection_changed.connect(func(c: bool):
		print("DRAG conn=", c, " err=", Api.last_error))
	for i in range(40):
		if interval > 0.0:
			var v := joint_spins[0].value + 2.0
			joint_spins[0].value = clampf(v, -160.0, 160.0)
			_queue_live(0)
		await get_tree().create_timer(maxf(interval, 0.5)).timeout
		if i % 5 == 0:
			print("DRAG mode=", mode, " i=", i, " connected=", Api.connected,
				" err=", Api.last_error, " slider=", snappedf(joint_spins[0].value, 0.1))
	print("DRAG done mode=", mode, " connected=", Api.connected, " err=", Api.last_error)

func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	AppState.state_changed.connect(_on_state)
	AppState.model_changed.connect(_on_model)
	Api.motion_interrupted.connect(_cancel_pending)
	_on_state(AppState.state)
	# 若 hello 在本页创建之前就已到达，补一次模型数据（限位/范围来自后端）。
	if not AppState.model.is_empty():
		_on_model(AppState.model)
	# 诊断/验收用：EAI_SCENE_FOCUS=1 时把本页滚到最底部的「场景与实验物体」，便于截图核对。
	if OS.get_environment("EAI_SCENE_FOCUS") == "1":
		_scroll_to_scene()
	if OS.get_environment("EAI_DRAG_TEST") != "":
		_run_drag_diag()

func _build() -> void:
	page_scroll = UiKit.scroll()
	add_child(page_scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	page_scroll.add_child(root)

	# ---- 关节控制
	var joints_box := VBoxContainer.new()
	joints_box.add_theme_constant_override("separation", 10)
	root.add_child(UiKit.panel(joints_box, 14))
	var joint_title := UiKit.bold("关节控制", 16, UiKit.TEXT)
	joint_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	live_check = CheckBox.new()
	live_check.text = "实时控制"
	live_check.tooltip_text = "勾选后，拖动或输入角度会直接控制机械臂。关闭后可以一次设置多个关节。"
	live_check.button_pressed = true
	live_check.toggled.connect(_set_live)
	mode_hint = UiKit.label("调整后立即执行", 12, UiKit.TEXT_DIM)
	joints_box.add_child(UiKit.hbox([joint_title, live_check, mode_hint], 10))
	var grid := GridContainer.new()
	grid.columns = 5
	grid.add_theme_constant_override("h_separation", 14)
	grid.add_theme_constant_override("v_separation", 7)
	joints_box.add_child(grid)
	grid.add_child(UiKit.label("关节", 12, UiKit.TEXT_DIM))
	grid.add_child(UiKit.label("目标角度", 12, UiKit.TEXT_DIM))
	grid.add_child(UiKit.label("拖动调节", 12, UiKit.TEXT_DIM))
	grid.add_child(UiKit.label("当前角度 / 角速度", 12, UiKit.TEXT_DIM))
	grid.add_child(UiKit.label("角度范围", 12, UiKit.TEXT_DIM))
	for i in 6:
		var name_label := UiKit.bold("J%d" % (i + 1), 14, UiKit.TEXT)
		name_label.custom_minimum_size = Vector2(30, 0)
		grid.add_child(name_label)
		var spin := UiKit.spin(0.0, -180.0, 180.0, 0.5, "°")
		spin.custom_minimum_size = Vector2(96, 28)
		grid.add_child(spin)
		var slider := HSlider.new()
		slider.min_value = -180.0
		slider.max_value = 180.0
		slider.step = 0.5
		slider.custom_minimum_size = Vector2(120, 24)
		slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		grid.add_child(slider)
		slider.value_changed.connect(func(v: float):
			spin.set_value_no_signal(v)
			_queue_live(i))
		spin.value_changed.connect(func(v: float):
			slider.set_value_no_signal(v)
			_queue_live(i))
		var ro := UiKit.mono("—", 13, UiKit.TEXT)
		ro.custom_minimum_size = Vector2(150, 0)
		grid.add_child(ro)
		var lim := UiKit.mono("±180°", 12, UiKit.TEXT_DIM)
		grid.add_child(lim)
		joint_sliders.append(slider)
		joint_spins.append(spin)
		joint_readouts.append(ro)
		joint_limits.append(lim)

	apply_btn = UiKit.button("应用全部关节", _apply_all, UiKit.ACCENT_GREEN)
	apply_btn.hide()
	var read_btn := UiKit.button("读取当前角度", _sync_from_state)
	read_btn.tooltip_text = "放弃未应用的目标，重新读取关节角度"
	joints_box.add_child(UiKit.hbox([apply_btn, read_btn,
		UiKit.button("回初始位姿", func(): Api.cmd("robot.home", {}))], 8))

	# ---- 夹爪 & 仿真
	var grip_row := HBoxContainer.new()
	grip_row.add_theme_constant_override("separation", 8)
	grip_row.add_child(UiKit.bold("夹爪", 14, UiKit.TEXT))
	grip_row.add_child(UiKit.button("张开", func(): Api.cmd("robot.gripper", {"action": "open"})))
	grip_row.add_child(UiKit.button("闭合", func(): Api.cmd("robot.gripper", {"action": "close"})))
	var grip_space := Control.new()
	grip_space.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	grip_row.add_child(grip_space)
	gripper_spin = UiKit.spin(30.0, 0.0, 56.0, 1.0, " mm")
	grip_row.add_child(gripper_spin)
	grip_row.add_child(UiKit.button("设置开口", func(): Api.cmd("robot.gripper",
		{"opening_m": gripper_spin.value / 1000.0}), UiKit.ACCENT_GREEN))

	var sim_row := HBoxContainer.new()
	sim_row.add_theme_constant_override("separation", 8)
	sim_row.add_child(UiKit.bold("仿真", 14, UiKit.TEXT))
	sim_row.add_child(UiKit.button("前进一步", func(): Api.cmd("sim.step", {"n": 1})))
	sim_row.add_child(UiKit.button("重置仿真", func(): Api.cmd("sim.reset", {}), UiKit.ERROR))
	root.add_child(UiKit.panel(UiKit.vbox([grip_row, UiKit.separator(), sim_row], 8), 14))

	# ---- 笛卡尔控制
	var cart_box := VBoxContainer.new()
	cart_box.add_theme_constant_override("separation", 10)
	var cart_title := UiKit.bold("末端控制", 16, UiKit.TEXT)
	cart_title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	keep_orientation = CheckBox.new()
	keep_orientation.text = "保持当前姿态"
	keep_orientation.button_pressed = true
	cart_box.add_child(UiKit.hbox([cart_title, keep_orientation]))
	for key in ["x", "y", "z", "roll", "pitch", "yaw"]:
		var e := UiKit.line_edit("0", key)
		e.custom_minimum_size = Vector2(90, 28)
		e.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		cart_inputs[key] = e
	var r1 := UiKit.hbox([UiKit.label("X"), cart_inputs["x"], UiKit.label("Y"), cart_inputs["y"],
		UiKit.label("Z"), cart_inputs["z"], UiKit.label("mm", 13, UiKit.TEXT_DIM)], 10)
	var r2 := UiKit.hbox([UiKit.label("Roll"), cart_inputs["roll"], UiKit.label("Pitch"),
		cart_inputs["pitch"], UiKit.label("Yaw"), cart_inputs["yaw"], UiKit.label("°")], 10)
	cart_box.add_child(r1)
	cart_box.add_child(r2)
	r2.hide()
	keep_orientation.toggled.connect(func(keep: bool): r2.visible = not keep)
	cart_box.add_child(UiKit.hbox([
		UiKit.button("执行末端运动", _apply_cartesian, UiKit.ACCENT_GREEN),
		UiKit.button("读取当前位姿", _sync_cart_from_state),
	]))
	root.add_child(UiKit.panel(cart_box, 14))

	# ---- 实时状态（2×2 指标卡片）
	root.add_child(UiKit.section("实时状态"))
	var stat_grid := GridContainer.new()
	stat_grid.columns = 2
	stat_grid.add_theme_constant_override("h_separation", 8)
	stat_grid.add_theme_constant_override("v_separation", 8)
	stat_grid.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var c_tcp := UiKit.kv_card("末端位姿 (TCP)", "—", UiKit.ACCENT_GREEN)
	var c_grip := UiKit.kv_card("夹爪状态", "—", UiKit.ACCENT)
	var c_mot := UiKit.kv_card("运动状态", "空闲", UiKit.ACCENT_GREEN)
	var c_coll := UiKit.kv_card("碰撞检测", "无", UiKit.TEXT_DIM)
	tcp_label = c_tcp["value"]
	gripper_label = c_grip["value"]
	motion_label = c_mot["value"]
	collision_label = c_coll["value"]
	stat_grid.add_child(c_tcp["panel"])
	stat_grid.add_child(c_grip["panel"])
	stat_grid.add_child(c_mot["panel"])
	stat_grid.add_child(c_coll["panel"])
	root.add_child(stat_grid)

	# ---- 场景与实验物体（任务 A：页面底部）
	scene_editor = SceneEditor.new()
	scene_editor.name = "SceneEditor"
	root.add_child(scene_editor)


## 只在 EAI_SCENE_FOCUS=1 时使用：等布局稳定后滚到页面底部，让场景编辑器进入视口。
## （列表是异步填充的，内容会变高，所以连续几次把滚动位置压到底。）
func _scroll_to_scene() -> void:
	for i in 14:
		await get_tree().create_timer(0.25).timeout
		if page_scroll != null:
			page_scroll.scroll_vertical = 1_000_000

func _on_model(model: Dictionary) -> void:
	_loading_model = true
	var robot: Dictionary = model.get("robot", {})
	var joints: Array = robot.get("joints", [])
	for i in min(6, joints.size()):
		var j: Dictionary = joints[i]
		# Range 从 min_value 开始按步长取整。消除弧度截断导致的微小偏移和负零。
		var lo := snappedf(rad_to_deg(float(j.get("min_rad", -PI))), 0.001)
		var hi := snappedf(rad_to_deg(float(j.get("max_rad", PI))), 0.001)
		joint_sliders[i].min_value = lo
		joint_sliders[i].max_value = hi
		joint_spins[i].min_value = lo
		joint_spins[i].max_value = hi
		# 修复：限位文字原来固定写「±180°」，与模型真实限位（如 J2 -160°~85°）不符。
		if i < joint_limits.size():
			joint_limits[i].text = "%d~%d°" % [int(round(lo)), int(round(hi))]
	_loading_model = false
	_sync_from_state()

func _on_state(state: Dictionary) -> void:
	if state.is_empty():
		return
	var js: Array = state.get("joints", [])
	for i in min(6, js.size()):
		var j: Dictionary = js[i]
		var deg := rad_to_deg(float(j.get("pos", 0.0)))
		# 避免 -0.04° 被显示成「-0.0° / -0°」。
		if absf(deg) < 0.05:
			deg = 0.0
		var vel := rad_to_deg(float(j.get("vel", 0.0)))
		if absf(vel) < 0.05:
			vel = 0.0
		joint_readouts[i].text = "%7.1f° / %6.1f°/s" % [deg, vel]
		# 用户正在拖动某个关节时，不要用后端状态把滑块/输入框拽回去（否则会“归位”）。
		var held := Time.get_ticks_msec() < int(_held_until.get(i, 0))
		if not _applying and not _manual_dirty and not held and not joint_spins[i].get_line_edit().has_focus():
			joint_spins[i].set_value_no_signal(deg)
			joint_sliders[i].set_value_no_signal(deg)
	var tcp: Dictionary = state.get("tcp", {})
	var p: Array = tcp.get("pos", [0, 0, 0])
	var e: Array = tcp.get("euler", [0, 0, 0])
	tcp_label.text = "x=%.0f y=%.0f z=%.0f mm\nRPY %.1f° %.1f° %.1f°" % [
		float(p[0]) * 1000.0, float(p[1]) * 1000.0, float(p[2]) * 1000.0,
		rad_to_deg(float(e[0])), rad_to_deg(float(e[1])), rad_to_deg(float(e[2]))]
	var g: Dictionary = state.get("gripper", {})
	gripper_label.text = "开口 %.1f mm（目标 %.1f mm）" % [
		float(g.get("opening_m", 0.0)) * 1000.0, float(g.get("command_m", 0.0)) * 1000.0]
	var m: Dictionary = state.get("motion", {})
	if bool(m.get("active", false)):
		motion_label.text = "%s · %.0f%%" % [str(m.get("label", "")),
			float(m.get("progress", 0.0)) * 100.0]
	else:
		# 修复：后端 idle 时 error 为 null，str(null) 会显示成 "<null>"。
		var err_value = m.get("error", null)
		var err := "" if err_value == null else str(err_value)
		motion_label.text = "空闲" + ("\n上次错误：%s" % err if err != "" else "")
	var coll: Dictionary = state.get("collision", {})
	var pairs: Array = coll.get("pairs", [])
	if pairs.is_empty():
		collision_label.text = "无碰撞"
		collision_label.add_theme_color_override("font_color", UiKit.TEXT_DIM)
	else:
		var txt := "%d 处碰撞：" % pairs.size()
		for i in min(3, pairs.size()):
			var pr: Dictionary = pairs[i]
			txt += "[%s↔%s] " % [str(pr.get("a", "")), str(pr.get("b", ""))]
		collision_label.text = txt
		collision_label.add_theme_color_override("font_color", UiKit.WARN)

func _sync_from_state() -> void:
	_cancel_pending()
	var js: Array = AppState.joints()  # 纯访问器，循环外取一次即可
	for i in min(6, joint_spins.size()):
		if i < js.size():
			var deg := rad_to_deg(float(js[i].get("pos", 0.0)))
			if absf(deg) < 0.05:
				deg = 0.0
			joint_spins[i].set_value_no_signal(deg)
			joint_sliders[i].set_value_no_signal(deg)

func _sync_cart_from_state() -> void:
	var tcp: Dictionary = AppState.state.get("tcp", {})
	var p: Array = tcp.get("pos", [0, 0, 0])
	var e: Array = tcp.get("euler", [0, 0, 0])
	cart_inputs["x"].text = "%.1f" % (float(p[0]) * 1000.0)
	cart_inputs["y"].text = "%.1f" % (float(p[1]) * 1000.0)
	cart_inputs["z"].text = "%.1f" % (float(p[2]) * 1000.0)
	cart_inputs["roll"].text = "%.1f" % rad_to_deg(float(e[0]))
	cart_inputs["pitch"].text = "%.1f" % rad_to_deg(float(e[1]))
	cart_inputs["yaw"].text = "%.1f" % rad_to_deg(float(e[2]))

func _apply_all() -> void:
	if _applying:
		return
	_live_pending = -1
	var revision := _edit_revision
	_applying = true
	var q: Array = []
	for i in 6:
		q.append(deg_to_rad(joint_spins[i].value))
	var r: Dictionary = await Api.post_json("/api/robot/joints", {"q": q, "speed": 0.8})
	_applying = false
	if revision == _edit_revision and bool(r.get("ok", false)):
		_manual_dirty = false
	_show_result(r)

func _apply_cartesian() -> void:
	var pos: Array = []
	for axis in ["x", "y", "z"]:
		var v := ApiUtil.parse_float(cart_inputs[axis])
		if is_nan(v):
			_show_result({"ok": false, "error": {
				"message": "笛卡尔目标 %s 不是有效数字（当前：%s）" % [
					axis.to_upper(), str(cart_inputs[axis].text)],
				"code": "bad_input"}})
			return
		pos.append(v / 1000.0)
	var body := {"position": pos, "speed": 0.1}
	if not keep_orientation.button_pressed:
		var euler: Array = []
		for axis in ["roll", "pitch", "yaw"]:
			var deg := ApiUtil.parse_float(cart_inputs[axis])
			if is_nan(deg):
				_show_result({"ok": false, "error": {
					"message": "姿态角 %s 不是有效数字（当前：%s）" % [
						axis, str(cart_inputs[axis].text)],
					"code": "bad_input"}})
				return
			euler.append(deg_to_rad(deg))
		body["euler"] = euler
	var r: Dictionary = await Api.post_json("/api/robot/cartesian", body)
	_show_result(r)

func _show_result(r: Dictionary) -> void:
	if bool(r.get("ok", false)):
		return
	var err: Dictionary = r.get("error", {})
	push_warning(str(err.get("message", "操作失败")))
	UiKit.notice(self, "操作失败",
		"%s\n\n错误码：%s" % [str(err.get("message", "")), str(err.get("code", ""))])
