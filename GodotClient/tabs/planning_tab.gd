extends VBoxContainer
## 标签页：轨迹规划（关节/笛卡尔规划、执行、进度、中断）。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

var joint_inputs: Array[SpinBox] = []
var joint_speed: SpinBox
var cart_inputs: Dictionary = {}
var cart_speed: SpinBox
var plan_result: Label
var motion_label: Label
var progress: ProgressBar
var status_label: Label
var _last_plan: Dictionary = {}

func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	AppState.state_changed.connect(_on_state)
	AppState.model_changed.connect(_on_model)
	if not AppState.model.is_empty():
		_on_model(AppState.model)

func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	root.add_child(UiKit.section("关节空间轨迹（五次多项式，速度/加速度受限）"))
	var jb := VBoxContainer.new()
	jb.add_theme_constant_override("separation", 4)
	var grid := GridContainer.new()
	grid.columns = 6
	grid.add_theme_constant_override("h_separation", 6)
	# 修复：6 个 82 px 的 SpinBox 总宽超过右栏可用宽度（约 490 px），最右侧 J6 会被裁掉；
	# 同时原来没有关节标签。改为「J1..J6 标签行 + 74 px 数值行」，6 个全部可见。
	for i in 6:
		var jl := UiKit.label("J%d" % (i + 1), 11, UiKit.TEXT_DIM)
		jl.custom_minimum_size = Vector2(74, 0)
		grid.add_child(jl)
	for i in 6:
		var s := UiKit.spin(0.0, -180.0, 180.0, 1.0, "°")
		s.custom_minimum_size = Vector2(74, 28)
		grid.add_child(s)
		joint_inputs.append(s)
	jb.add_child(grid)
	joint_speed = UiKit.spin(1.0, 0.1, 2.0, 0.1, "×")
	jb.add_child(UiKit.hbox([
		UiKit.label("速度倍率"), joint_speed,
		UiKit.button("读取当前角度", _sync_joints, UiKit.ACCENT_GREEN),
		UiKit.button("规划", _plan_joint),
		UiKit.button("执行", _exec_last, UiKit.ACCENT_GREEN),
	]))
	root.add_child(UiKit.panel(jb))

	root.add_child(UiKit.section("笛卡尔空间直线运动（逐点 IK）"))
	var cb := VBoxContainer.new()
	cb.add_theme_constant_override("separation", 4)
	for key in ["x", "y", "z"]:
		var e := UiKit.line_edit("0", key)
		cart_inputs[key] = e
	cart_inputs["x"].text = "380"
	cart_inputs["y"].text = "0"
	cart_inputs["z"].text = "200"
	cart_speed = UiKit.spin(0.08, 0.01, 0.3, 0.01, " m/s")
	cb.add_child(UiKit.hbox([UiKit.label("X"), cart_inputs["x"], UiKit.label("Y"),
		cart_inputs["y"], UiKit.label("Z"), cart_inputs["z"]]))
	cb.add_child(UiKit.hbox([UiKit.label("直线速度"), cart_speed,
		UiKit.button("读取末端", _sync_cart, UiKit.ACCENT_GREEN),
		UiKit.button("规划", _plan_cart),
		UiKit.button("执行", _exec_last, UiKit.ACCENT_GREEN)]))
	cb.add_child(UiKit.dim("笛卡尔规划会对路径上每个采样点求解 IK；若某点不可达或出现关节跳变，会拒绝整条轨迹并给出原因。"))
	root.add_child(UiKit.panel(cb))

	root.add_child(UiKit.section("轨迹与执行状态"))
	var inf := VBoxContainer.new()
	inf.add_theme_constant_override("separation", 4)
	plan_result = UiKit.mono("尚未规划", 13)
	plan_result.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	motion_label = UiKit.label("运动：空闲", 13)
	status_label = UiKit.label("", 12, UiKit.TEXT_DIM)
	progress = ProgressBar.new()
	progress.min_value = 0
	progress.max_value = 100
	progress.value = 0
	progress.custom_minimum_size = Vector2(0, 16)
	progress.show_percentage = true
	inf.add_child(plan_result)
	inf.add_child(motion_label)
	inf.add_child(progress)
	inf.add_child(status_label)
	inf.add_child(UiKit.hbox([
		UiKit.button("中断运动", func(): Api.cmd("robot.stop", {}), UiKit.WARN),
		UiKit.button("暂停仿真", func(): Api.cmd("sim.pause", {"paused": true}), UiKit.WARN),
		UiKit.button("恢复仿真", func(): Api.cmd("sim.pause", {"paused": false}), UiKit.ACCENT_GREEN),
	]))
	root.add_child(UiKit.panel(inf))

func _on_model(model: Dictionary) -> void:
	var robot: Dictionary = model.get("robot", {})
	var joints: Array = robot.get("joints", [])
	for i in min(6, joints.size()):
		var j: Dictionary = joints[i]
		if i < joint_inputs.size():
			joint_inputs[i].min_value = rad_to_deg(float(j.get("min_rad", -PI)))
			joint_inputs[i].max_value = rad_to_deg(float(j.get("max_rad", PI)))


func _sync_joints() -> void:
	var js: Array = AppState.joints()
	for i in min(6, js.size()):
		joint_inputs[i].set_value_no_signal(rad_to_deg(float(js[i].get("pos", 0.0))))

func _sync_cart() -> void:
	var p: Vector3 = AppState.tcp_pos()
	cart_inputs["x"].text = "%.0f" % (p.x * 1000.0)
	cart_inputs["y"].text = "%.0f" % (p.y * 1000.0)
	cart_inputs["z"].text = "%.0f" % (p.z * 1000.0)

func _plan_joint() -> void:
	var q: Array = []
	for s in joint_inputs:
		q.append(deg_to_rad(s.value))
	var cur_js: Array = AppState.joints()
	while q.size() < cur_js.size():
		q.append(float((cur_js[q.size()] as Dictionary).get("pos", 0.0)))
	var r: Dictionary = await Api.post_json("/api/plan/joint", {"q": q, "speed": joint_speed.value})
	_on_plan(r, "关节轨迹")

func _plan_cart() -> void:
	var pos: Array = []
	for axis in ["x", "y", "z"]:
		var v := ApiUtil.parse_float(cart_inputs[axis])
		if is_nan(v):
			plan_result.text = "笛卡尔规划失败：%s 坐标不是有效数字（当前：%s）" % [
				axis.to_upper(), str(cart_inputs[axis].text)]
			plan_result.add_theme_color_override("font_color", UiKit.ERROR)
			return
		pos.append(v / 1000.0)
	var body := {"position": pos, "speed": cart_speed.value}
	var r: Dictionary = await Api.post_json("/api/plan/cartesian", body)
	_on_plan(r, "笛卡尔轨迹")

func _on_plan(r: Dictionary, kind: String) -> void:
	if not bool(r.get("ok", false)):
		var err: Dictionary = r.get("error", {})
		plan_result.text = "%s规划失败：%s" % [kind, str(err.get("message", ""))]
		plan_result.add_theme_color_override("font_color", UiKit.ERROR)
		_last_plan = {}
		return
	var res: Dictionary = r.get("result", {})
	_last_plan = res
	var tcp_path = res.get("tcp_path", [])
	if typeof(tcp_path) == TYPE_ARRAY and (tcp_path as Array).size() >= 2:
		AppState.set_local_debug_marker("trajectory", tcp_path)
	var warns: Array = res.get("warnings", [])
	plan_result.text = "%s已生成：时长 %.2f s，路点数 %d%s" % [
		kind, float(res.get("duration", 0.0)), int(res.get("waypoints", 0)),
		("，警告：" + ", ".join(warns)) if not warns.is_empty() else ""]
	plan_result.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)

func _exec_last() -> void:
	if _last_plan.is_empty():
		plan_result.text = "没有可执行的轨迹，请先规划"
		plan_result.add_theme_color_override("font_color", UiKit.ERROR)
		return
	status_label.text = "正在按规划轨迹执行…"
	status_label.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/plan/execute", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		status_label.text = "执行失败：%s" % err
		status_label.add_theme_color_override("font_color", UiKit.ERROR)
		return
	var res: Dictionary = r.get("result", {})
	status_label.text = "已下发完整规划轨迹（%d 路点，时长 %.2f s）" % [
		int(res.get("waypoints", 0)), float(res.get("duration", 0.0))]
	status_label.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)

func _on_state(state: Dictionary) -> void:
	var m: Dictionary = state.get("motion", {})
	var active := bool(m.get("active", false))
	# 空闲时不要把后端上次运动的 progress=1 显示成 100%（还没规划就 100% 会误导）。
	progress.value = clampf(float(m.get("progress", 0.0)) * 100.0, 0.0, 100.0) if active else 0.0
	if active:
		motion_label.text = "运动：%s（%s）" % [str(m.get("label", "")), str(m.get("kind", ""))]
		motion_label.add_theme_color_override("font_color", UiKit.ACCENT)
	else:
		motion_label.text = "运动：空闲"
		motion_label.add_theme_color_override("font_color", UiKit.TEXT_DIM)
		# 修复：后端 idle 时 error 为 null，旧代码 str(null) 会显示成 "<null>"。
		var err_value = m.get("error", null)
		if err_value != null and str(err_value) != "":
			status_label.text = "上次错误：" + str(err_value)
			status_label.add_theme_color_override("font_color", UiKit.ERROR)
