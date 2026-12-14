extends VBoxContainer
## 标签页：RGB-D 视觉。
## 图像、检测框、深度伪彩色与三维定位全部来自后端 /api/vision/capture 的真实渲染结果，
## 本页只负责解码显示与发起真实抓取/伺服请求。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

const COLOR_NAMES_ZH := {
	"red": "红色", "green": "绿色", "blue": "蓝色", "yellow": "黄色",
	"orange": "橙色", "purple": "紫色", "gray": "灰色",
}
const DEFAULT_COLORS := ["red", "green", "blue", "yellow", "orange", "purple", "gray"]
const SHAPE_NAMES_ZH := {"cube": "立方体", "sphere": "球体", "cylinder": "圆柱体"}
const RESOLUTIONS := [[320, 240], [640, 480]]

var camera_opt: OptionButton
var res_opt: OptionButton
var color_opt: OptionButton
var shape_opt: OptionButton
var iter_spin: SpinBox
var tol_spin: SpinBox

var rgb_rect: TextureRect
var depth_rect: TextureRect
var image_info: Label
var depth_stats: Label
var det_box: VBoxContainer
var det_summary: Label
var pick_box: VBoxContainer
var servo_box: VBoxContainer
var status_label: Label
var color_source: Label

var capture_btn: Button
var pick_btn: Button
var servo_btn: Button

var _colors: Array = []
var _busy := false


func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	await _load_colors()


# ------------------------------------------------------------------ 构建
func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	# ---- 相机与采集
	root.add_child(UiKit.section("相机与采集（MuJoCo 真实 RGB-D 渲染）"))
	var cam_box := VBoxContainer.new()
	cam_box.add_theme_constant_override("separation", 4)
	camera_opt = OptionButton.new()
	camera_opt.add_item("顶视相机 top_cam")
	camera_opt.add_item("腕部相机 wrist_cam")
	camera_opt.add_item("侧视相机 side_cam（57°）")
	camera_opt.custom_minimum_size = Vector2(150, 28)
	res_opt = OptionButton.new()
	res_opt.add_item("320 × 240（默认）")
	res_opt.add_item("640 × 480")
	res_opt.custom_minimum_size = Vector2(130, 28)
	capture_btn = UiKit.button("抓取 RGB-D 图像", _capture)
	cam_box.add_child(UiKit.hbox([
		UiKit.label("相机", 13, UiKit.TEXT_DIM), camera_opt,
		UiKit.label("分辨率", 13, UiKit.TEXT_DIM), res_opt,
	]))
	cam_box.add_child(UiKit.hbox([capture_btn]))
	status_label = UiKit.label("尚未采集图像", 12, UiKit.TEXT_DIM)
	status_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	cam_box.add_child(status_label)
	root.add_child(UiKit.panel(cam_box))

	# ---- 图像（并排双栏对比：RGB 彩色 + 深度伪彩色）
	root.add_child(UiKit.section("RGB-D 视觉成像"))
	var img_box := VBoxContainer.new()
	img_box.add_theme_constant_override("separation", 6)
	var img_cols := HBoxContainer.new()
	img_cols.add_theme_constant_override("separation", 8)
	img_cols.size_flags_horizontal = Control.SIZE_EXPAND_FILL

	var rgb_col := VBoxContainer.new()
	rgb_col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	rgb_col.add_theme_constant_override("separation", 4)
	rgb_col.add_child(UiKit.label("RGB 彩色图像（含检测框）", 12, UiKit.TEXT_DIM))
	rgb_rect = _make_image_rect()
	rgb_col.add_child(UiKit.panel(rgb_rect, 4))

	var depth_col := VBoxContainer.new()
	depth_col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	depth_col.add_theme_constant_override("separation", 4)
	depth_col.add_child(UiKit.label("深度伪彩色（近蓝远红）", 12, UiKit.TEXT_DIM))
	depth_rect = _make_image_rect()
	depth_col.add_child(UiKit.panel(depth_rect, 4))

	img_cols.add_child(rgb_col)
	img_cols.add_child(depth_col)
	img_box.add_child(img_cols)
	image_info = UiKit.mono("—", 12, UiKit.TEXT_DIM)
	image_info.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	img_box.add_child(image_info)
	depth_stats = UiKit.mono("", 12, UiKit.TEXT_DIM)
	depth_stats.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	img_box.add_child(depth_stats)
	root.add_child(UiKit.panel(img_box))

	# ---- 检测结果
	root.add_child(UiKit.section("检测结果（颜色分割 + 轮廓形状 + 深度三维定位）"))
	var det_panel := VBoxContainer.new()
	det_panel.add_theme_constant_override("separation", 3)
	det_summary = UiKit.label("尚未检测", 13, UiKit.TEXT_DIM)
	det_panel.add_child(det_summary)
	det_box = VBoxContainer.new()
	det_box.add_theme_constant_override("separation", 2)
	det_panel.add_child(det_box)
	root.add_child(UiKit.panel(det_panel))

	# ---- 视觉引导抓取
	root.add_child(UiKit.section("视觉引导抓取（识别 → IK → 接近 → 夹取 → 抬升 → 校验）"))
	var pick_panel := VBoxContainer.new()
	pick_panel.add_theme_constant_override("separation", 4)
	color_opt = OptionButton.new()
	color_opt.custom_minimum_size = Vector2(140, 28)
	shape_opt = OptionButton.new()
	shape_opt.custom_minimum_size = Vector2(110, 28)
	pick_btn = UiKit.button("视觉引导抓取", _pick, UiKit.ACCENT_GREEN)
	pick_panel.add_child(UiKit.hbox([
		UiKit.label("颜色", 13, UiKit.TEXT_DIM), color_opt,
		UiKit.label("形状", 13, UiKit.TEXT_DIM), shape_opt, pick_btn,
	]))
	pick_panel.add_child(UiKit.dim("抓取会在真实仿真中运动机械臂（约十几秒），期间不要重复点击。"))
	pick_box = VBoxContainer.new()
	pick_box.add_theme_constant_override("separation", 2)
	pick_panel.add_child(pick_box)
	root.add_child(UiKit.panel(pick_panel))

	# ---- 视觉伺服
	root.add_child(UiKit.section("视觉伺服（用图像反馈迭代减小末端与目标的误差）"))
	var servo_panel := VBoxContainer.new()
	servo_panel.add_theme_constant_override("separation", 4)
	iter_spin = UiKit.spin(4.0, 1.0, 10.0, 1.0, " 轮")
	tol_spin = UiKit.spin(10.0, 5.0, 50.0, 5.0, " mm")
	servo_btn = UiKit.button("视觉伺服", _servo, UiKit.WARN)
	servo_panel.add_child(UiKit.hbox([
		UiKit.label("最大迭代", 13, UiKit.TEXT_DIM), iter_spin,
		UiKit.label("容差", 13, UiKit.TEXT_DIM), tol_spin, servo_btn,
	]))
	servo_box = VBoxContainer.new()
	servo_box.add_theme_constant_override("separation", 2)
	servo_panel.add_child(servo_box)
	root.add_child(UiKit.panel(servo_panel))

	color_source = UiKit.label("", 11, UiKit.TEXT_DIM)
	color_source.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	root.add_child(color_source)


func _make_image_rect() -> TextureRect:
	var rect := TextureRect.new()
	rect.custom_minimum_size = Vector2(0, 200)
	rect.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	return rect


# ------------------------------------------------------------------ 颜色选项
func _load_colors() -> void:
	var r: Dictionary = await Api.get_json("/api/settings")
	var err := ApiUtil.api_error(r)
	if err != "":
		_colors = DEFAULT_COLORS.duplicate()
		color_source.text = "无法读取 /api/settings 的颜色列表（%s），下拉框改用 API 文档中的颜色名。" % err
	else:
		var raw = r.get("colors", [])
		if typeof(raw) == TYPE_ARRAY:
			for c in (raw as Array):
				_colors.append(str(c))
		if _colors.is_empty():
			_colors = DEFAULT_COLORS.duplicate()
		color_source.text = "颜色列表已从后端同步（%d 种）。" % _colors.size()
	_fill_options()


func _fill_options() -> void:
	color_opt.clear()
	color_opt.add_item("（不限）")
	color_opt.set_item_metadata(0, "")
	for c in _colors:
		var key := str(c)
		color_opt.add_item("%s（%s）" % [COLOR_NAMES_ZH.get(key, key), key])
		color_opt.set_item_metadata(color_opt.item_count - 1, key)
	var red_index := 0
	for i in range(color_opt.item_count):
		if str(color_opt.get_item_metadata(i)) == "red":
			red_index = i
	color_opt.selected = red_index

	shape_opt.clear()
	shape_opt.add_item("（不限）")
	shape_opt.set_item_metadata(0, "")
	for key in ["cube", "sphere", "cylinder"]:
		shape_opt.add_item(str(SHAPE_NAMES_ZH.get(key, key)))
		shape_opt.set_item_metadata(shape_opt.item_count - 1, key)
	shape_opt.selected = 1


func _option_key(opt: OptionButton) -> String:
	var idx := opt.selected
	if idx < 0 or idx >= opt.item_count:
		return ""
	var meta = opt.get_item_metadata(idx)
	return "" if meta == null else str(meta)


func _camera_value() -> String:
	match camera_opt.selected:
		1: return "wrist_cam"
		2: return "side_cam"
		_: return "top_cam"


func _swatch(color_key: String) -> Color:
	var c: Color = UiKit.SWATCHES.get(color_key, UiKit.TEXT)
	return c


func _resolution_value() -> Array:
	var idx := clampi(res_opt.selected, 0, RESOLUTIONS.size() - 1)
	return RESOLUTIONS[idx]


# ------------------------------------------------------------------ 采集
func _capture() -> void:
	if _busy:
		return
	_set_busy(true, "正在渲染 RGB-D 并检测…")
	var res: Array = _resolution_value()
	var width := int(res[0])
	var height := int(res[1])
	var camera := _camera_value()
	var r: Dictionary = await Api.get_json(
		"/api/vision/capture?camera=%s&width=%d&height=%d&detect=true" % [camera, width, height])
	_set_busy(false, "")
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("采集失败：%s" % err, UiKit.ERROR)
		return
	var result: Dictionary = r.get("result", {})
	var cam_idx := clampi(camera_opt.selected, 0, camera_opt.item_count - 1)
	var cam_txt := camera_opt.get_item_text(cam_idx)
	_set_status("采集成功：%s %d×%d" % [cam_txt, int(result.get("width", width)),
		int(result.get("height", height))], UiKit.ACCENT_GREEN)

	var rgb_err := _show_png(rgb_rect, str(result.get("rgb_png_b64", "")))
	var depth_err := _show_png(depth_rect, str(result.get("depth_png_b64", "")))

	var dets: Array = []
	if typeof(result.get("detections", null)) == TYPE_ARRAY:
		dets = result.get("detections", [])
	var info := "相机 %s · 分辨率 %d×%d · 检测到 %d 个物体" % [
		camera, int(result.get("width", width)), int(result.get("height", height)), dets.size()]
	var intr: Dictionary = {}
	if typeof(result.get("intrinsics", null)) == TYPE_DICTIONARY:
		intr = result.get("intrinsics", {})
	if not intr.is_empty():
		info += "\n内参 fx=%s fy=%s cx=%s cy=%s（像素）" % [
			ApiUtil.fmt_num(intr.get("fx", null), 1), ApiUtil.fmt_num(intr.get("fy", null), 1),
			ApiUtil.fmt_num(intr.get("cx", null), 1), ApiUtil.fmt_num(intr.get("cy", null), 1)]
	if rgb_err != "":
		info += "\nRGB 图：%s" % rgb_err
	if depth_err != "":
		info += "\n深度图：%s" % depth_err
	image_info.text = info

	var stats: Dictionary = {}
	if typeof(result.get("depth_stats", null)) == TYPE_DICTIONARY:
		stats = result.get("depth_stats", {})
	if stats.is_empty():
		depth_stats.text = "深度统计：后端未返回（depth_stats 缺失）"
	else:
		depth_stats.text = "深度范围 %s ~ %s · 有效像素占比 %s%%" % [
			ApiUtil.fmt_mm(float(stats.get("min_m", 0.0)), 0),
			ApiUtil.fmt_mm(float(stats.get("max_m", 0.0)), 0),
			ApiUtil.fmt_num(float(stats.get("valid_ratio", 0.0)) * 100.0, 1)]

	_fill_detections(dets)


func _fill_detections(dets: Array) -> void:
	_clear(det_box)
	det_summary.text = "共 %d 个检测结果" % dets.size() if not dets.is_empty() else "没有检测到物体（画面中没有符合颜色特征的物体）"
	det_summary.add_theme_color_override("font_color",
		UiKit.TEXT_DIM if dets.is_empty() else UiKit.TEXT)
	if dets.is_empty():
		return
	for i in range(dets.size()):
		if typeof(dets[i]) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = dets[i]
		var ckey := str(d.get("color", ""))
		var skey := str(d.get("shape", ""))
		var pixel: Array = d.get("pixel", [])
		var bbox: Array = d.get("bbox", [])
		var world: Array = d.get("pos_world", [])
		var line := "%d. %s%s　像素 (%s, %s)　深度 %s　世界坐标 (%s, %s, %s) m　面积 %s px　置信度 %s" % [
			i + 1,
			str(COLOR_NAMES_ZH.get(ckey, ckey)), str(SHAPE_NAMES_ZH.get(skey, skey)),
			ApiUtil.fmt_num(pixel[0] if pixel.size() > 0 else null, 1),
			ApiUtil.fmt_num(pixel[1] if pixel.size() > 1 else null, 1),
			ApiUtil.fmt_mm(float(d.get("depth_m", 0.0)), 1),
			ApiUtil.fmt_num(world[0] if world.size() > 0 else null, 3),
			ApiUtil.fmt_num(world[1] if world.size() > 1 else null, 3),
			ApiUtil.fmt_num(world[2] if world.size() > 2 else null, 3),
			ApiUtil.fmt_num(d.get("area_px", null), 0),
			ApiUtil.fmt_num(d.get("confidence", null), 2)]
		var l := UiKit.label(line, 12, _swatch(ckey))
		l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		det_box.add_child(l)
		var extra := "    bbox %s" % str(bbox)
		det_box.add_child(UiKit.dim(extra, 11))


func _show_png(rect: TextureRect, b64: String) -> String:
	if b64.strip_edges() == "":
		rect.texture = null
		return "后端未返回图像数据（字段为空）"
	var raw := Marshalls.base64_to_raw(b64)
	if raw.is_empty():
		rect.texture = null
		return "base64 解码结果为空"
	var img := Image.new()
	var err := img.load_png_from_buffer(raw)
	if err != OK:
		err = img.load_jpg_from_buffer(raw)
	if err != OK:
		rect.texture = null
		return "图像解码失败（PNG/JPEG，错误码 %d）" % err
	var tex := ImageTexture.create_from_image(img)
	if tex == null:
		rect.texture = null
		return "无法创建纹理"
	rect.texture = tex
	return ""


# ------------------------------------------------------------------ 抓取
func _pick() -> void:
	if _busy:
		return
	var color := _option_key(color_opt)
	var shape := _option_key(shape_opt)
	_set_busy(true, "正在进行视觉引导抓取（真实运动，可能需要十几秒）…")
	var body := {
		"color": null if color == "" else color,
		"shape": null if shape == "" else shape,
		"camera": _camera_value(),
		"approach_h": 0.12,
	}
	var r: Dictionary = await Api.post_json("/api/vision/pick", body)
	_set_busy(false, "")
	var err := ApiUtil.api_error(r)
	_clear(pick_box)
	if err != "":
		_set_status("视觉引导抓取失败：%s" % err, UiKit.ERROR)
		pick_box.add_child(UiKit.label("失败原因：%s" % err, 12, UiKit.ERROR))
		return
	var result: Dictionary = r.get("result", {})
	_set_status("视觉引导抓取流程已完成（是否抓起见下方校验）", UiKit.ACCENT_GREEN)

	var target: Dictionary = {}
	if typeof(result.get("target", null)) == TYPE_DICTIONARY:
		target = result.get("target", {})
	if not target.is_empty():
		var world: Array = target.get("pos_world", [])
		var target_label := UiKit.label("目标：%s%s　世界坐标 (%s, %s, %s) m　置信度 %s" % [
			str(COLOR_NAMES_ZH.get(str(target.get("color", "")), str(target.get("color", "")))),
			str(SHAPE_NAMES_ZH.get(str(target.get("shape", "")), str(target.get("shape", "")))),
			ApiUtil.fmt_num(world[0] if world.size() > 0 else null, 3),
			ApiUtil.fmt_num(world[1] if world.size() > 1 else null, 3),
			ApiUtil.fmt_num(world[2] if world.size() > 2 else null, 3),
			ApiUtil.fmt_num(target.get("confidence", null), 2)], 13)
		target_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		pick_box.add_child(target_label)

	var obj: Dictionary = {}
	if typeof(result.get("object", null)) == TYPE_DICTIONARY:
		obj = result.get("object", {})
	if not obj.is_empty():
		pick_box.add_child(UiKit.label("匹配物体：%s（id %s，kind %s）" % [
			str(obj.get("name", "—")), str(obj.get("object_id", obj.get("id", "—"))),
			str(obj.get("kind", "—"))], 12, UiKit.TEXT_DIM))

	var check: Dictionary = {}
	if typeof(result.get("grasp_check", null)) == TYPE_DICTIONARY:
		check = result.get("grasp_check", {})
	if not check.is_empty():
		var lifted := bool(check.get("lifted", false))
		var lift_raw = check.get("lift_m", null)
		var lift_m := float(lift_raw) if lift_raw != null else 0.0
		var check_label := UiKit.label(
			"夹取校验：接触 %s · 抓取物体 %s · 夹持力 %s N · 抬升 %s · 抬升高度 %s" % [
				"是" if bool(check.get("contact", false)) else "否",
				str(check.get("object_ids", [])),
				ApiUtil.fmt_num(check.get("force_n", null), 2),
				"是" if lifted else "否",
				ApiUtil.fmt_mm(lift_m, 1) if lift_raw != null else "—"],
			13, UiKit.ACCENT_GREEN if lifted else UiKit.WARN)
		check_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		pick_box.add_child(check_label)

	if typeof(result.get("log", null)) == TYPE_ARRAY:
		var logs: Array = result.get("log", [])
		pick_box.add_child(UiKit.dim("执行日志：" + (" → ".join(logs) if not logs.is_empty() else "（无）"), 12))


# ------------------------------------------------------------------ 伺服
func _servo() -> void:
	if _busy:
		return
	var color := _option_key(color_opt)
	var shape := _option_key(shape_opt)
	_clear(servo_box)
	if color == "":
		_set_status("视觉伺服必须指定颜色（后端按颜色分割目标）", UiKit.ERROR)
		return
	var iterations := int(iter_spin.value)
	var tolerance_mm := float(tol_spin.value)
	_set_busy(true, "视觉伺服进行中（%d 轮，每轮重新成像）…" % iterations)
	var body := {
		"color": color,
		"shape": null if shape == "" else shape,
		"camera": _camera_value(),
		"iterations": iterations,
		"tolerance": tolerance_mm / 1000.0,
	}
	var r: Dictionary = await Api.post_json("/api/vision/servo", body)
	_set_busy(false, "")
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("视觉伺服失败：%s" % err, UiKit.ERROR)
		servo_box.add_child(UiKit.label("失败原因：%s" % err, 12, UiKit.ERROR))
		return
	var result: Dictionary = r.get("result", {})
	var converged := bool(result.get("converged", false))
	_set_status("视觉伺服%s" % ("已收敛" if converged else "结束但未收敛"), 
		UiKit.ACCENT_GREEN if converged else UiKit.WARN)
	var final_mm := "—"
	if result.get("final_error_m", null) != null:
		final_mm = ApiUtil.fmt_mm(float(result.get("final_error_m", 0.0)), 1)
	servo_box.add_child(UiKit.label("收敛：%s　最终误差 %s　容差 %s" % [
		"是" if converged else "否", final_mm, ApiUtil.fmt_mm(tolerance_mm / 1000.0, 1)],
		13, UiKit.ACCENT_GREEN if converged else UiKit.WARN))
	var history: Array = []
	if typeof(result.get("history", null)) == TYPE_ARRAY:
		history = result.get("history", [])
	if history.is_empty():
		servo_box.add_child(UiKit.dim("后端未返回迭代记录。", 12))
	for i in range(history.size()):
		if typeof(history[i]) != TYPE_DICTIONARY:
			continue
		var h: Dictionary = history[i]
		var tcp: Array = h.get("tcp", [])
		var tgt: Array = h.get("target", [])
		servo_box.add_child(UiKit.label("第 %s 轮　误差 %s　末端 (%s, %s, %s) m → 目标 (%s, %s, %s) m" % [
			ApiUtil.fmt_num(h.get("iteration", i), 0),
			ApiUtil.fmt_mm(float(h.get("error_m", 0.0)), 1),
			ApiUtil.fmt_num(tcp[0] if tcp.size() > 0 else null, 3),
			ApiUtil.fmt_num(tcp[1] if tcp.size() > 1 else null, 3),
			ApiUtil.fmt_num(tcp[2] if tcp.size() > 2 else null, 3),
			ApiUtil.fmt_num(tgt[0] if tgt.size() > 0 else null, 3),
			ApiUtil.fmt_num(tgt[1] if tgt.size() > 1 else null, 3),
			ApiUtil.fmt_num(tgt[2] if tgt.size() > 2 else null, 3)], 12))


# ------------------------------------------------------------------ 工具
func _set_busy(busy: bool, message: String) -> void:
	_busy = busy
	for b in [capture_btn, pick_btn, servo_btn]:
		if b != null:
			(b as Button).disabled = busy
	if message != "":
		_set_status(message, UiKit.WARN)


func _set_status(text: String, color: Color) -> void:
	status_label.text = text
	status_label.add_theme_color_override("font_color", color)


func _clear(parent: Node) -> void:
	for c in parent.get_children():
		parent.remove_child(c)
		c.queue_free()
