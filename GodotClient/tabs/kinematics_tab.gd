extends VBoxContainer
## 标签页：运动学（FK / IK / 奇异与可操作度）。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

var fk_result: Label
var ik_q: Label
var ik_err: Label
var ik_status: Label
var ik_inputs: Dictionary = {}
var use_orientation: CheckBox
var _ik_solution: Array = []

func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()

func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	# ---- FK
	root.add_child(UiKit.section("正运动学 FK（Forward Kinematics）"))
	var fk_box := VBoxContainer.new()
	fk_box.add_theme_constant_override("separation", 4)
	fk_box.add_child(UiKit.dim("由当前 6 个关节角计算机械臂末端（TCP）在基座坐标系下的位置与姿态。"))
	fk_result = UiKit.mono("尚未计算", 13)
	fk_result.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	fk_box.add_child(fk_result)
	fk_box.add_child(UiKit.button("计算当前位姿 FK", _do_fk, UiKit.ACCENT_GREEN))
	root.add_child(UiKit.panel(fk_box))

	# ---- IK
	root.add_child(UiKit.section("逆运动学 IK（Inverse Kinematics）"))
	var ik_box := VBoxContainer.new()
	ik_box.add_theme_constant_override("separation", 4)
	ik_box.add_child(UiKit.dim("输入目标末端位置（mm）；可选姿态约束（度）。求解使用阻尼最小二乘迭代，并检查关节限位与奇异位形。"))
	for key in ["x", "y", "z", "roll", "pitch", "yaw"]:
		var e := UiKit.line_edit("0", key)
		ik_inputs[key] = e
	ik_inputs["x"].text = "350"
	ik_inputs["y"].text = "-100"
	ik_inputs["z"].text = "160"
	ik_inputs["roll"].text = "180"
	ik_box.add_child(UiKit.hbox([UiKit.label("X"), ik_inputs["x"], UiKit.label("Y"),
		ik_inputs["y"], UiKit.label("Z"), ik_inputs["z"]]))
	ik_box.add_child(UiKit.hbox([UiKit.label("Roll"), ik_inputs["roll"], UiKit.label("Pitch"),
		ik_inputs["pitch"], UiKit.label("Yaw"), ik_inputs["yaw"]]))
	use_orientation = CheckBox.new()
	use_orientation.text = "同时约束末端姿态"
	use_orientation.button_pressed = true
	ik_box.add_child(use_orientation)
	var row := HFlowContainer.new()
	row.add_theme_constant_override("h_separation", 8)
	row.add_theme_constant_override("v_separation", 6)
	row.add_child(UiKit.button("读取当前末端", _sync_ik_target))
	row.add_child(UiKit.button("求解 IK", _do_ik, UiKit.ACCENT))
	row.add_child(UiKit.button("执行 IK 结果", _exec_ik, UiKit.ACCENT_GREEN))
	row.add_child(UiKit.button("测试不可达目标", _test_unreachable, UiKit.WARN))
	ik_box.add_child(row)
	ik_status = UiKit.label("等待求解", 13, UiKit.TEXT_DIM)
	ik_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	ik_q = UiKit.mono("", 13)
	ik_q.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	ik_err = UiKit.mono("", 12, UiKit.TEXT_DIM)
	ik_box.add_child(ik_status)
	ik_box.add_child(ik_q)
	ik_box.add_child(ik_err)
	root.add_child(UiKit.panel(ik_box))

	root.add_child(UiKit.section("说明"))
	root.add_child(UiKit.dim(
		"· FK 读取的是 MuJoCo 模型的真实刚体运动学结果，不是前端估算。\n" +
		"· IK 失败时会给出原因：超出臂展、关节限位、奇异位形或未收敛（含末端误差）。\n" +
		"· 可操作度（manipulability）越小、条件数越大，说明越接近奇异位形。"))

func _do_fk() -> void:
	var r: Dictionary = await Api.post_json("/api/kinematics/fk", {})
	if not bool(r.get("ok", false)):
		fk_result.text = "FK 失败：%s" % str((r.get("error", {}) as Dictionary).get("message", ""))
		return
	var res: Dictionary = r.get("result", {})
	var p: Array = res.get("pos", [0, 0, 0])
	var e: Array = res.get("euler", [0, 0, 0])
	var q: Array = res.get("q", [])
	fk_result.text = "关节角：%s\n位置：x=%.1f  y=%.1f  z=%.1f mm\n姿态 RPY：%.1f°  %.1f°  %.1f°\n可操作度：%.5f   条件数：%.1f" % [
		_str_q(q), float(p[0]) * 1000.0, float(p[1]) * 1000.0, float(p[2]) * 1000.0,
		rad_to_deg(float(e[0])), rad_to_deg(float(e[1])), rad_to_deg(float(e[2])),
		float(res.get("manipulability", 0.0)), float(res.get("condition", 0.0))]

func _do_ik() -> void:
	var pos: Array = []
	for axis in ["x", "y", "z"]:
		var v := ApiUtil.parse_float(ik_inputs[axis])
		if is_nan(v):
			ik_status.text = "IK 失败：%s 坐标不是有效数字（当前：%s）" % [
				axis.to_upper(), str(ik_inputs[axis].text)]
			ik_status.add_theme_color_override("font_color", UiKit.ERROR)
			return
		pos.append(v / 1000.0)
	var body := {"position": pos}
	if use_orientation.button_pressed:
		var euler: Array = []
		for axis in ["roll", "pitch", "yaw"]:
			var deg := ApiUtil.parse_float(ik_inputs[axis])
			if is_nan(deg):
				ik_status.text = "IK 失败：姿态角 %s 不是有效数字（当前：%s）" % [
					axis, str(ik_inputs[axis].text)]
				ik_status.add_theme_color_override("font_color", UiKit.ERROR)
				return
			euler.append(deg_to_rad(deg))
		body["euler"] = euler
	ik_status.text = "求解中…"
	var r: Dictionary = await Api.post_json("/api/kinematics/ik", body)
	if bool(r.get("ok", false)):
		var res: Dictionary = r.get("result", {})
		_ik_solution = res.get("q", [])
		ik_status.text = "IK 收敛 ✓  位置误差 %.2f mm  姿态误差 %.3f rad  迭代 %d 次  种子 %s" % [
			float(res.get("pos_error_m", 0.0)) * 1000.0, float(res.get("rot_error_rad", 0.0)),
			int(res.get("iterations", 0)), str(res.get("seed", ""))]
		ik_status.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)
		ik_q.text = "解：%s" % _str_q(_ik_solution)
		ik_err.text = "可执行性：关节角全部在限位内" if bool(res.get("ok")) else ""
	else:
		_ik_solution = []
		var err: Dictionary = r.get("error", {})
		var detail: Dictionary = err.get("detail", {})
		ik_status.text = "IK 失败：%s" % str(err.get("message", ""))
		ik_status.add_theme_color_override("font_color", UiKit.ERROR)
		ik_q.text = ""
		ik_err.text = "可达性：%s   奇异：%s   末端误差：%.1f mm" % [
			"可达" if bool(detail.get("reachable", false)) else "超出工作空间",
			"是" if bool(detail.get("singular", false)) else "否",
			float(detail.get("pos_error_m", 0.0)) * 1000.0]

func _exec_ik() -> void:
	if _ik_solution.is_empty():
		ik_status.text = "没有可执行的 IK 解，请先成功求解"
		return
	Api.cmd("robot.move_j", {"q": _ik_solution, "speed": 0.8})

func _sync_ik_target() -> void:
	var p: Vector3 = AppState.tcp_pos()
	ik_inputs["x"].text = "%.1f" % (p.x * 1000.0)
	ik_inputs["y"].text = "%.1f" % (p.y * 1000.0)
	ik_inputs["z"].text = "%.1f" % (p.z * 1000.0)


func _test_unreachable() -> void:
	ik_inputs["x"].text = "1600"
	ik_inputs["y"].text = "0"
	ik_inputs["z"].text = "500"
	await _do_ik()

func _str_q(q: Array) -> String:
	var parts: PackedStringArray = []
	for v in q:
		parts.append("%.1f°" % rad_to_deg(float(v)))
	return " ".join(parts)
