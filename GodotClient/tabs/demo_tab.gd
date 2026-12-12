extends VBoxContainer
## 标签页：示教系统。
## 录制、暂停、保存、取消与列表/删除全部走后端真实接口；
## 录制过程中每 0.5 秒轮询 /api/demos/status 显示真实帧数与时长。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

var task_edit: LineEdit
var meta_edit: LineEdit
var success_check: CheckBox
var status_label: Label
var list_box: VBoxContainer
var list_summary: Label
var detail_box: VBoxContainer

var start_btn: Button
var pause_btn: Button
var resume_btn: Button
var stop_btn: Button
var cancel_btn: Button

var _recording := false
var _paused := false
var _polling := false
var _poll_accum := 0.0
var _selected_id := -1
var _demos: Array = []


func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	Api.connection_changed.connect(_on_connection)
	await _refresh_list()
	await _refresh_status()


# ------------------------------------------------------------------ 构建
func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	# ---- 录制
	root.add_child(UiKit.section("示教录制（逐帧记录真实关节 / 末端 / 夹爪状态）"))
	var rec := VBoxContainer.new()
	rec.add_theme_constant_override("separation", 4)
	task_edit = UiKit.line_edit("pick_place", "任务名，例如 pick_place / free")
	task_edit.custom_minimum_size = Vector2(150, 28)
	meta_edit = UiKit.line_edit("", "可选：meta JSON，例如 {\"note\":\"第一次\"}")
	meta_edit.custom_minimum_size = Vector2(200, 28)
	rec.add_child(UiKit.hbox([
		UiKit.label("任务", 13, UiKit.TEXT_DIM), task_edit,
		UiKit.label("meta", 13, UiKit.TEXT_DIM), meta_edit,
	]))
	start_btn = UiKit.button("开始录制", _start, UiKit.ACCENT_GREEN)
	pause_btn = UiKit.button("暂停", _pause, UiKit.WARN)
	resume_btn = UiKit.button("继续", _resume, UiKit.ACCENT_GREEN)
	success_check = CheckBox.new()
	success_check.text = "标记为成功"
	success_check.button_pressed = true
	stop_btn = UiKit.button("结束并保存", _stop, UiKit.ACCENT)
	cancel_btn = UiKit.button("取消（丢弃）", _cancel, UiKit.ERROR)
	rec.add_child(UiKit.hbox([start_btn, pause_btn, resume_btn]))
	rec.add_child(UiKit.hbox([
		success_check, stop_btn, cancel_btn,
		UiKit.button("刷新状态", _refresh_status),
	]))
	status_label = UiKit.label("未在录制", 13, UiKit.TEXT_DIM)
	status_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	rec.add_child(status_label)
	rec.add_child(UiKit.dim(
		"· 录制期间机械臂的运动会被逐帧写入示教文件（jsonl.gz），保存后出现在下方列表并可被 AI 训练使用。\n" +
		"· 若录制期间仿真处于暂停状态，后端会因为没有采到帧而拒绝保存（会如实报错）。"))
	root.add_child(UiKit.panel(rec))

	# ---- 列表
	root.add_child(UiKit.section("示教数据集"))
	var list_panel := VBoxContainer.new()
	list_panel.add_theme_constant_override("separation", 4)
	list_summary = UiKit.label("尚未读取", 13, UiKit.TEXT_DIM)
	list_summary.clip_text = true
	list_summary.custom_minimum_size = Vector2(120, 0)
	list_summary.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	list_panel.add_child(UiKit.hbox([
		UiKit.button("刷新列表", _refresh_list),
		list_summary,
	]))
	list_box = VBoxContainer.new()
	list_box.add_theme_constant_override("separation", 2)
	list_panel.add_child(list_box)
	root.add_child(UiKit.panel(list_panel))

	# ---- 详情
	root.add_child(UiKit.section("示教详情"))
	var detail_panel := VBoxContainer.new()
	detail_panel.add_theme_constant_override("separation", 2)
	detail_box = VBoxContainer.new()
	detail_box.add_theme_constant_override("separation", 2)
	detail_panel.add_child(detail_box)
	root.add_child(UiKit.panel(detail_panel))
	_fill_detail({})


# ------------------------------------------------------------------ 录制控制
func _start() -> void:
	if _recording:
		_set_status("已经在录制中。", UiKit.WARN)
		return
	var meta: Dictionary = {}
	var meta_text := meta_edit.text.strip_edges()
	if meta_text != "":
		var parsed = JSON.parse_string(meta_text)
		if typeof(parsed) != TYPE_DICTIONARY:
			_set_status("meta 不是合法的 JSON 对象：%s" % meta_text, UiKit.ERROR)
			return
		meta = parsed
	var task := task_edit.text.strip_edges()
	if task == "":
		task = "free"
	_set_status("正在开始录制…", UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/demos/start", {"task": task, "meta": meta})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("开始录制失败：%s" % err, UiKit.ERROR)
		return
	var st: Dictionary = r.get("result", {})
	_apply_status(st)
	_set_status("已开始录制（任务 %s）。录制中每 0.5 秒刷新帧数与时长。" % str(st.get("task", task)),
		UiKit.ACCENT_GREEN)


func _pause() -> void:
	var r: Dictionary = await Api.post_json("/api/demos/pause", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("暂停失败：%s" % err, UiKit.ERROR)
		return
	_apply_status(r.get("result", {}))
	_set_status("录制已暂停（暂停期间的帧不会被记录）。", UiKit.WARN)


func _resume() -> void:
	var r: Dictionary = await Api.post_json("/api/demos/resume", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("继续失败：%s" % err, UiKit.ERROR)
		return
	_apply_status(r.get("result", {}))
	_set_status("录制已继续。", UiKit.ACCENT_GREEN)


func _stop() -> void:
	var success := success_check.button_pressed
	_set_status("正在结束并保存…", UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/demos/stop", {"success": success})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("结束录制失败：%s" % err, UiKit.ERROR)
		return
	var info: Dictionary = r.get("result", {})
	_recording = false
	_paused = false
	_apply_status({"recording": false, "paused": false, "task": str(info.get("task", "")),
		"frames": int(info.get("n_frames", 0)), "duration_s": float(info.get("duration_s", 0.0)),
		"last_path": str(info.get("path", ""))})
	_set_status("示教已保存：%s（id %s，%d 帧，%s，成功=%s）" % [
		str(info.get("name", "—")), ApiUtil.fmt_id(info.get("id", null)), int(info.get("n_frames", 0)),
		ApiUtil.fmt_duration(float(info.get("duration_s", 0.0))),
		"是" if bool(info.get("success", false)) else "否"], UiKit.ACCENT_GREEN)
	await _refresh_list()


func _cancel() -> void:
	if not _recording:
		_perform_cancel()
		return
	UiKit.confirm(self, "取消示教录制",
		"本次录制尚未保存，取消后已采集的帧将全部丢弃。确定继续吗？", _perform_cancel)


func _perform_cancel() -> void:
	var r: Dictionary = await Api.post_json("/api/demos/cancel", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("取消失败：%s" % err, UiKit.ERROR)
		return
	_recording = false
	_paused = false
	_apply_status({"recording": false, "paused": false, "frames": 0, "duration_s": 0.0})
	_set_status("已取消本次录制（数据未保存）。", UiKit.WARN)
	await _refresh_status()


# ------------------------------------------------------------------ 状态
func _refresh_status() -> void:
	if _polling:
		return
	_polling = true
	var r: Dictionary = await Api.get_json("/api/demos/status")
	_polling = false
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("读取录制状态失败：%s" % err, UiKit.ERROR)
		return
	_apply_status(r)


func _apply_status(st: Dictionary) -> void:
	_recording = bool(st.get("recording", false))
	_paused = bool(st.get("paused", false))
	start_btn.disabled = _recording
	pause_btn.disabled = not _recording or _paused
	resume_btn.disabled = not _recording or not _paused
	stop_btn.disabled = not _recording
	cancel_btn.disabled = not _recording
	if _recording:
		var text := "录制中：任务 %s · 帧数 %d · 时长 %s%s" % [
			str(st.get("task", "")), int(st.get("frames", 0)),
			ApiUtil.fmt_duration(float(st.get("duration_s", 0.0))),
			"（已暂停）" if _paused else ""]
		status_label.text = text
		status_label.add_theme_color_override("font_color", UiKit.WARN if _paused else UiKit.ACCENT_GREEN)
	else:
		var last := str(st.get("last_path", "")) if st.get("last_path", null) != null else ""
		status_label.text = "未在录制" + ("· 上次保存：%s" % last if last != "" else "")
		status_label.add_theme_color_override("font_color", UiKit.TEXT_DIM)


func _process(delta: float) -> void:
	if not _recording:
		return
	_poll_accum += delta
	if _poll_accum >= 0.5 and not _polling:
		_poll_accum = 0.0
		_refresh_status()


# ------------------------------------------------------------------ 列表
func _refresh_list() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/demos")
	if not bool(r.get("ok", false)):
		list_summary.text = "读取失败：%s" % ApiUtil.error_text(r)
		list_summary.add_theme_color_override("font_color", UiKit.ERROR)
		return
	_demos = r.get("items", [])
	list_summary.text = "共 %d 条示教记录" % _demos.size()
	list_summary.add_theme_color_override("font_color", UiKit.TEXT_DIM)
	for c in list_box.get_children():
		list_box.remove_child(c)
		c.queue_free()
	if _demos.is_empty():
		list_box.add_child(UiKit.dim("后端还没有示教数据：先用上方按钮录制一段。", 12))
		return
	for item in _demos:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var row := HBoxContainer.new()
		row.add_theme_constant_override("separation", 6)
		var demo_id := int(d.get("id", 0))
		var info_box := VBoxContainer.new()
		info_box.add_theme_constant_override("separation", 0)
		info_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var title_label := UiKit.label("#%d  %s　任务 %s" % [
			demo_id, str(d.get("name", "")), str(d.get("task", ""))], 12, UiKit.TEXT)
		title_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		var meta_label := UiKit.label("%d 帧　%s　%s　%s" % [
			int(d.get("n_frames", 0)),
			ApiUtil.fmt_duration(float(d.get("duration_s", 0.0))),
			"成功" if bool(d.get("success", false)) else "未标记成功",
			ApiUtil.fmt_time(float(d.get("created_at", 0.0)))], 11, UiKit.TEXT_DIM)
		meta_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		info_box.add_child(title_label)
		info_box.add_child(meta_label)
		row.add_child(info_box)
		row.add_child(UiKit.button("详情", func() -> void: _show_detail(demo_id), UiKit.ACCENT))
		row.add_child(UiKit.button("删除", func() -> void: _delete(demo_id), UiKit.ERROR))
		list_box.add_child(row)


func _find_demo(demo_id: int) -> Dictionary:
	for item in _demos:
		if typeof(item) == TYPE_DICTIONARY and int((item as Dictionary).get("id", -1)) == demo_id:
			return item
	return {}


func _show_detail(demo_id: int) -> void:
	_selected_id = demo_id
	_fill_detail(_find_demo(demo_id))


func _fill_detail(d: Dictionary) -> void:
	for c in detail_box.get_children():
		detail_box.remove_child(c)
		c.queue_free()
	if d.is_empty():
		detail_box.add_child(UiKit.dim("点击列表中某条示教的「详情」查看完整元数据。", 12))
		return
	var scene: Dictionary = {}
	if typeof(d.get("scene", null)) == TYPE_DICTIONARY:
		scene = d.get("scene", {})
	var objects: Array = []
	if typeof(scene.get("objects", null)) == TYPE_ARRAY:
		objects = scene.get("objects", [])
	if typeof(d.get("meta", null)) == TYPE_DICTIONARY:
		var meta: Dictionary = d.get("meta", {})
		if not meta.is_empty():
			for key in meta.keys():
				detail_box.add_child(UiKit.label("meta.%s = %s" % [str(key), ApiUtil.fmt_num(meta[key])],
					12, UiKit.TEXT_DIM))
	detail_box.add_child(UiKit.label("记录时间：%s　成功标记：%s" % [
		ApiUtil.fmt_time(float(d.get("created_at", 0.0))),
		"是" if bool(d.get("success", false)) else "否"], 12, UiKit.TEXT_DIM))
	detail_box.add_child(UiKit.label("场景：%s · 物体 %d 个" % [
		str(scene.get("name", "—")), objects.size()], 12, UiKit.TEXT_DIM))
	var file_label := UiKit.label("文件：%s" % str(d.get("file_path", "—")), 12, UiKit.TEXT_DIM)
	file_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	detail_box.add_child(file_label)


func _delete(demo_id: int) -> void:
	UiKit.confirm(self, "删除示教数据",
		"确定永久删除示教 #%d 及对应的轨迹记录吗？此操作不可撤销。" % demo_id,
		func() -> void: _do_delete(demo_id))


func _do_delete(demo_id: int) -> void:
	var r: Dictionary = await ApiUtil.request("DELETE", "/api/demos/%d" % demo_id)
	if not bool(r.get("ok", false)):
		_set_status("删除示教 %d 失败：%s" % [demo_id, ApiUtil.error_text(r)], UiKit.ERROR)
		return
	var result := ApiUtil.result_of(r)
	_set_status("已删除示教 %d（%s）" % [demo_id, str(result.get("deleted", "—"))], UiKit.ACCENT_GREEN)
	if _selected_id == demo_id:
		_selected_id = -1
		_fill_detail({})
	await _refresh_list()


# ------------------------------------------------------------------ 工具
func _on_connection(connected: bool) -> void:
	if connected:
		# 客户端可能比后端先启动：连上后自动补一次数据。
		await _refresh_list()
		await _refresh_status()


func _set_status(text: String, color: Color) -> void:
	status_label.text = text
	status_label.add_theme_color_override("font_color", color)
