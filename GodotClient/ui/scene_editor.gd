extends VBoxContainer
## 场景与实验物体编辑器（挂在「机器人控制」页最底部）。
##
## 只调用后端 REST，不碰几何：场景重建后 3D 视图由 state.bodies 自动跟随。
##   GET  /api/scene          当前场景（name / table / objects / zones）
##   GET  /api/scene/presets  预设名列表
##   POST /api/scene/preset   {name} 重建场景
##   POST /api/scene/object   {op:"add"|"remove"|"move", ...}
## 所有操作失败时显示后端返回的中文错误（error.message），成功后按返回的场景刷新列表。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

const KIND_LABELS := {
	"cube": "立方体", "sphere": "球体", "cylinder": "圆柱体", "stack_cube": "堆叠块",
}
const COLOR_LABELS := {
	"red": "红色", "green": "绿色", "blue": "蓝色", "yellow": "黄色",
	"orange": "橙色", "purple": "紫色", "gray": "灰色",
}
## 默认落点（毫米）：机械臂基座在 x≈0、y≈0 附近，物体放这里会撞到臂身。
const DEFAULT_X_MM := 400.0
const DEFAULT_Y_MM := 100.0

var preset_opt: OptionButton
var scene_label: Label
var task_label: Label
var seed_spin: SpinBox
var randomize_check: CheckBox
var rows_grid: GridContainer
var sel_label: Label
var move_x: LineEdit
var move_y: LineEdit
var add_kind_opt: OptionButton
var add_color_opt: OptionButton
var add_x: LineEdit
var add_y: LineEdit
var status_label: Label

var _objects: Array = []
var _presets: Array = []
var _scene_name := ""
var _sel_id := ""
var _busy := false
var _status_error := false
var _last_task_text := ""
var _task_meta: Dictionary = {}


func _ready() -> void:
	_build()
	_rebuild_rows()
	Api.connection_changed.connect(_on_connection)
	AppState.scene_changed.connect(_on_external_scene_changed)
	AppState.state_changed.connect(_on_external_state_changed)
	AppState.object_selected.connect(_on_external_object_selected)
	await _load_presets()
	await _refresh_scene(false)


func _on_external_scene_changed(sc: Dictionary) -> void:
	if not sc.is_empty() and not _busy:
		_apply_scene(sc)


func _on_external_state_changed(st: Dictionary) -> void:
	if st.is_empty() or task_label == null:
		return
	var ev_v = st.get("task_eval", null)
	if typeof(ev_v) == TYPE_DICTIONARY and not (ev_v as Dictionary).is_empty():
		_update_task_label(ev_v as Dictionary)


func _on_external_object_selected(oid: String) -> void:
	if oid == _sel_id:
		return
	if oid == "" or not _find(oid).is_empty():
		_select(oid, false)


## 后端重启/断线重连后自动补一次读取，避免界面停在「无法连接后端」。
func _on_connection(connected: bool) -> void:
	if not connected:
		return
	if _presets.is_empty():
		await _load_presets()
	await _refresh_scene(false)


# ------------------------------------------------------------------ 构建
func _build() -> void:
	add_theme_constant_override("separation", 6)
	add_child(UiKit.section("场景与实验物体（后端 /api/scene · 场景重建后 3D 视图自动跟随）"))
	var body := VBoxContainer.new()
	body.add_theme_constant_override("separation", 6)
	add_child(UiKit.panel(body))

	# ---- 预设与刷新
	preset_opt = OptionButton.new()
	preset_opt.custom_minimum_size = Vector2(126, 28)
	var top := UiKit.hbox([
		UiKit.label("场景预设", 12, UiKit.TEXT_DIM), preset_opt,
		UiKit.button("应用预设", _on_apply_preset, UiKit.ACCENT_GREEN),
		UiKit.button("刷新场景", _on_refresh_scene),
	])
	body.add_child(top)
	scene_label = UiKit.label("场景 —（尚未读取）", 12, UiKit.TEXT_DIM)
	# 注意：autowrap 的 Label 不能再设 clip_text，否则最小高度变 0、整行不显示。
	scene_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	scene_label.custom_minimum_size = Vector2(0, 18)
	body.add_child(scene_label)

	# ---- 声明式任务状态与按种子重置（/api/task/reset）
	task_label = UiKit.label("任务目标：—", 12, UiKit.TEXT_DIM)
	task_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	task_label.custom_minimum_size = Vector2(0, 18)
	body.add_child(task_label)
	seed_spin = UiKit.spin(0.0, 0.0, 99999.0, 1.0, "")
	seed_spin.custom_minimum_size = Vector2(78, 26)
	randomize_check = CheckBox.new()
	randomize_check.text = "随机扰动"
	randomize_check.button_pressed = true
	body.add_child(UiKit.hbox([
		UiKit.label("任务种子", 11, UiKit.TEXT_DIM), seed_spin,
		randomize_check,
		UiKit.button("按种子重置任务", _on_reset_task, UiKit.ACCENT),
	]))

	# ---- 物体列表（表头 + 数据行用同宽列，保证对齐）
	body.add_child(UiKit.label("物体列表（点击行尾「选中」后可移动/删除）", 12, UiKit.TEXT_DIM))
	var head := GridContainer.new()
	head.columns = 5
	head.add_theme_constant_override("h_separation", 10)
	head.add_theme_constant_override("v_separation", 2)
	for spec in [["名称", 150], ["类型", 64], ["颜色", 56], ["位置 (mm)", 168], ["操作", 118]]:
		var h := UiKit.label(str(spec[0]), 11, UiKit.ACCENT)
		h.custom_minimum_size = Vector2(float(spec[1]), 0)
		head.add_child(h)
	body.add_child(head)
	rows_grid = GridContainer.new()
	rows_grid.columns = 5
	rows_grid.add_theme_constant_override("h_separation", 10)
	rows_grid.add_theme_constant_override("v_separation", 3)
	body.add_child(rows_grid)

	# ---- 选中物体的移动/删除
	sel_label = UiKit.label("选中：—（点上面任意一行的「选中」）", 12, UiKit.TEXT_DIM)
	sel_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	sel_label.tooltip_text = "移动时 Z 保持物体当前高度，只改 X/Y。"
	body.add_child(sel_label)
	move_x = UiKit.line_edit("%.0f" % DEFAULT_X_MM, "X mm")
	move_x.custom_minimum_size = Vector2(62, 26)
	move_y = UiKit.line_edit("%.0f" % DEFAULT_Y_MM, "Y mm")
	move_y.custom_minimum_size = Vector2(62, 26)
	body.add_child(UiKit.hbox([
		UiKit.label("X(mm)", 11, UiKit.TEXT_DIM), move_x,
		UiKit.label("Y(mm)", 11, UiKit.TEXT_DIM), move_y,
		UiKit.button("移动选中物体", _on_move_selected),
		UiKit.button("删除选中物体", _on_delete_selected, UiKit.ERROR),
	]))

	# ---- 新增物体
	add_kind_opt = OptionButton.new()
	add_kind_opt.custom_minimum_size = Vector2(92, 26)
	for kind in KIND_LABELS:
		add_kind_opt.add_item(str(KIND_LABELS.get(kind, kind)))
		add_kind_opt.set_item_metadata(add_kind_opt.item_count - 1, kind)
	add_color_opt = OptionButton.new()
	add_color_opt.custom_minimum_size = Vector2(84, 26)
	for color in COLOR_LABELS:
		add_color_opt.add_item(str(COLOR_LABELS.get(color, color)))
		add_color_opt.set_item_metadata(add_color_opt.item_count - 1, color)
	add_x = UiKit.line_edit("%.0f" % DEFAULT_X_MM, "X mm")
	add_x.custom_minimum_size = Vector2(58, 26)
	add_y = UiKit.line_edit("%.0f" % DEFAULT_Y_MM, "Y mm")
	add_y.custom_minimum_size = Vector2(58, 26)
	body.add_child(UiKit.hbox([
		UiKit.label("新增物体", 12, UiKit.TEXT_DIM), add_kind_opt,
		UiKit.label("颜色", 11, UiKit.TEXT_DIM), add_color_opt,
		UiKit.label("X(mm)", 11, UiKit.TEXT_DIM), add_x,
		UiKit.label("Y(mm)", 11, UiKit.TEXT_DIM), add_y,
		UiKit.button("添加物体", _on_add_object, UiKit.ACCENT_GREEN),
	]))

	status_label = UiKit.label(
		"X/Y 为毫米；默认 400 / 100。X 与 Y 不能同时为 0：机械臂基座附近会碰撞。",
		11, UiKit.TEXT_DIM)
	status_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	body.add_child(status_label)


# ------------------------------------------------------------------ 接口
func _load_presets() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/scene/presets")
	if not bool(r.get("ok", false)):
		_set_status("读取场景预设失败：%s" % ApiUtil.error_text(r), UiKit.ERROR)
		return
	_presets = r.get("items", [])
	preset_opt.clear()
	for p in _presets:
		preset_opt.add_item(str(p))
		preset_opt.set_item_metadata(preset_opt.item_count - 1, str(p))
	if not _presets.is_empty():
		preset_opt.selected = 0


func _refresh_scene(announce: bool) -> void:
	var r: Dictionary = await ApiUtil.get_dict("/api/scene")
	if not bool(r.get("ok", false)):
		_set_status("刷新场景失败：%s" % ApiUtil.error_text(r), UiKit.ERROR)
		return
	_apply_scene(r.get("data", {}))
	if announce:
		_set_status("场景已刷新：%s，共 %d 个物体。" % [_scene_name, _objects.size()],
			UiKit.ACCENT_GREEN)
	elif _status_error:
		# 启动时后端可能还没起来（自动重连后补读），这里把旧的错误提示换掉。
		_set_status("已连接后端：场景 %s，共 %d 个物体。" % [_scene_name, _objects.size()],
			UiKit.ACCENT_GREEN)


func _on_refresh_scene() -> void:
	await _refresh_scene(true)


func _on_apply_preset() -> void:
	if _busy:
		return
	var idx := preset_opt.selected
	if idx < 0 or idx >= preset_opt.item_count:
		_set_status("请先选择场景预设。", UiKit.WARN)
		return
	var name := _opt_meta(preset_opt, "")
	_busy = true
	_set_status("正在应用场景预设「%s」…" % name, UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/scene/preset", {"name": name})
	_busy = false
	if not bool(r.get("ok", false)):
		_set_status("应用场景预设「%s」失败：%s" % [name, ApiUtil.error_text(r)], UiKit.ERROR)
		return
	_sel_id = ""
	_apply_scene(ApiUtil.result_of(r))
	_set_status("已应用场景预设「%s」：%d 个物体。3D 视图会随 state.bodies 自动重建。" %
		[name, _objects.size()], UiKit.ACCENT_GREEN)


func _on_reset_task() -> void:
	if _busy:
		return
	var seed_val := int(seed_spin.value) if seed_spin != null else 0
	var do_rand := randomize_check.button_pressed if randomize_check != null else true
	_busy = true
	_set_status("正在按种子 %d 重置当前任务（随机扰动=%s）…" % [
		seed_val, "开" if do_rand else "关"], UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/task/reset", {
		"seed": seed_val,
		"randomize": do_rand,
	})
	_busy = false
	if not bool(r.get("ok", false)):
		_set_status("任务重置失败：%s" % ApiUtil.error_text(r), UiKit.ERROR)
		return
	var res := ApiUtil.result_of(r)
	var sc_v = res.get("scene", null)
	if typeof(sc_v) == TYPE_DICTIONARY and not (sc_v as Dictionary).is_empty():
		_apply_scene(sc_v as Dictionary)
	var task_v = res.get("task", null)
	if typeof(task_v) == TYPE_DICTIONARY:
		var ev_v = (task_v as Dictionary).get("eval", null)
		if typeof(ev_v) == TYPE_DICTIONARY and not (ev_v as Dictionary).is_empty():
			_update_task_label(ev_v as Dictionary)
	_set_status("任务已按种子 %d 重置（场景 %s）。" % [seed_val, _scene_name], UiKit.ACCENT_GREEN)


func _on_add_object() -> void:
	if _busy:
		return
	var kind := _opt_meta(add_kind_opt, "cube")
	var color := _opt_meta(add_color_opt, "red")
	var x_mm := _read_mm(add_x)
	var y_mm := _read_mm(add_y)
	if is_nan(x_mm) or is_nan(y_mm):
		_set_status("新增物体的 X/Y 必须是数字（毫米）。", UiKit.ERROR)
		return
	if _near_base(x_mm, y_mm):
		_set_status("新增失败：X/Y 不能同时为 0（机械臂基座附近会碰撞），请改用 400 / 100 mm。",
			UiKit.ERROR)
		return
	_busy = true
	_set_status("正在新增 %s%s（x %.0f / y %.0f mm）…" % [
		str(COLOR_LABELS.get(color, color)), str(KIND_LABELS.get(kind, kind)), x_mm, y_mm],
		UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/scene/object", {
		"op": "add", "kind": kind, "color": color,
		"x": x_mm / 1000.0, "y": y_mm / 1000.0,
	})
	_busy = false
	if not bool(r.get("ok", false)):
		_set_status("新增物体失败：%s" % ApiUtil.error_text(r), UiKit.ERROR)
		return
	_apply_scene(ApiUtil.result_of(r))
	_set_status("已新增 %s%s（x %.0f / y %.0f mm）：场景共 %d 个物体。" % [
		str(COLOR_LABELS.get(color, color)), str(KIND_LABELS.get(kind, kind)),
		x_mm, y_mm, _objects.size()], UiKit.ACCENT_GREEN)


func _on_move_selected() -> void:
	if _busy:
		return
	var obj := _find(_sel_id)
	if obj.is_empty():
		_set_status("请先在物体列表点「选中」，再填 X/Y 移动。", UiKit.WARN)
		return
	var x_mm := _read_mm(move_x)
	var y_mm := _read_mm(move_y)
	if is_nan(x_mm) or is_nan(y_mm):
		_set_status("移动的 X/Y 必须是数字（毫米）。", UiKit.ERROR)
		return
	if _near_base(x_mm, y_mm):
		_set_status("移动失败：X/Y 不能同时为 0（机械臂基座附近会碰撞），请改用 400 / 100 mm。",
			UiKit.ERROR)
		return
	var pos: Array = obj.get("pos", [0.0, 0.0, 0.0])
	var z := float(pos[2]) if pos.size() >= 3 else 0.025
	_busy = true
	_set_status("正在移动 %s → x %.0f / y %.0f mm（Z 保持 %.0f mm）…" % [
		str(obj.get("name", "")), x_mm, y_mm, z * 1000.0], UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/scene/object", {
		"op": "move", "object_id": _sel_id,
		"pos": [x_mm / 1000.0, y_mm / 1000.0, z],
	})
	_busy = false
	if not bool(r.get("ok", false)):
		_set_status("移动物体失败：%s" % ApiUtil.error_text(r), UiKit.ERROR)
		return
	var moved := str(obj.get("name", _sel_id))
	_apply_scene(ApiUtil.result_of(r))
	_set_status("已移动 %s → x %.0f / y %.0f / z %.0f mm。" % [
		moved, x_mm, y_mm, z * 1000.0], UiKit.ACCENT_GREEN)


func _on_delete_selected() -> void:
	await _remove_object(_sel_id)


func _remove_object(object_id: String) -> void:
	if _busy:
		return
	if object_id == "":
		_set_status("请先在物体列表点「选中」，再删除。", UiKit.WARN)
		return
	var obj := _find(object_id)
	if obj.is_empty():
		_set_status("请先在物体列表点「选中」，再删除。", UiKit.WARN)
		return
	UiKit.confirm(self, "删除场景物体",
		"确定从场景删除「%s」吗？该操作会立即下发到 MuJoCo 仿真。" % str(obj.get("name", object_id)),
		func() -> void: _perform_remove_object(object_id, obj))


func _perform_remove_object(object_id: String, obj: Dictionary) -> void:
	if _busy or _find(object_id).is_empty():
		return
	_busy = true
	_set_status("正在删除 %s …" % str(obj.get("name", object_id)), UiKit.WARN)
	var r: Dictionary = await ApiUtil.post("/api/scene/object", {
		"op": "remove", "object_id": object_id,
	})
	_busy = false
	if not bool(r.get("ok", false)):
		_set_status("删除物体失败：%s" % ApiUtil.error_text(r), UiKit.ERROR)
		return
	if _sel_id == object_id:
		_sel_id = ""
	_apply_scene(ApiUtil.result_of(r))
	_set_status("已删除 %s：场景还剩 %d 个物体。" % [
		str(obj.get("name", object_id)), _objects.size()], UiKit.ACCENT_GREEN)


# ------------------------------------------------------------------ 列表
func _apply_scene(scene: Dictionary) -> void:
	if scene.is_empty():
		return
	_scene_name = str(scene.get("name", ""))
	var objs = scene.get("objects", [])
	_objects = objs if typeof(objs) == TYPE_ARRAY else []
	# 预设重建会生成新的 object_id：选中的物体若已不存在就清空选择。
	if _sel_id != "" and _find(_sel_id).is_empty():
		_sel_id = ""
	_update_scene_label(scene)
	_sync_preset_selection()
	_rebuild_rows()
	_sync_selection_label()
	_keep_bottom_focus()


## 仅诊断用（EAI_SCENE_FOCUS=1）：列表高度变化后把本页重新滚到底，便于截图核对。
## 普通使用时本函数什么都不做，不会打断用户自己的滚动位置。
func _keep_bottom_focus() -> void:
	if OS.get_environment("EAI_SCENE_FOCUS") != "1":
		return
	var n: Node = get_parent()
	while n != null and not (n is ScrollContainer):
		n = n.get_parent()
	if not (n is ScrollContainer):
		return
	await get_tree().process_frame
	(n as ScrollContainer).scroll_vertical = 1_000_000


func _update_scene_label(scene: Dictionary) -> void:
	var table_v = scene.get("table", null)
	var table: Dictionary = table_v if typeof(table_v) == TYPE_DICTIONARY else {}
	var half_v = table.get("half", null)
	var half: Array = half_v if typeof(half_v) == TYPE_ARRAY else []
	var size_txt := ""
	if half.size() >= 2:
		size_txt = " · 桌面 %.0f×%.0f mm" % [float(half[0]) * 2000.0, float(half[1]) * 2000.0]
	var zones_v = scene.get("zones", null)
	var zones: Array = zones_v if typeof(zones_v) == TYPE_ARRAY else []
	var zone_txt := "" if zones.is_empty() else " · 目标区 %d" % zones.size()
	var fix_v = scene.get("fixtures", null)
	var fixtures: Array = fix_v if typeof(fix_v) == TYPE_ARRAY else []
	var fix_txt := "" if fixtures.is_empty() else " · 障碍 %d" % fixtures.size()
	scene_label.text = "当前场景：%s%s%s%s · 物体 %d 个" % [
		_scene_name if _scene_name != "" else "未命名", size_txt, zone_txt, fix_txt, _objects.size()]
	var task_v = scene.get("task", null)
	_task_meta = task_v if typeof(task_v) == TYPE_DICTIONARY else {}
	var live_ev = AppState.state.get("task_eval", null)
	var live_matches := false
	if not _task_meta.is_empty() and typeof(live_ev) == TYPE_DICTIONARY and not (live_ev as Dictionary).is_empty():
		var want_tid := str(_task_meta.get("task_id", ""))
		var got_tid := str((live_ev as Dictionary).get("task_id", ""))
		live_matches = want_tid == "" or want_tid == got_tid
	if live_matches:
		_update_task_label(live_ev as Dictionary)
	else:
		_update_task_label({})


func _update_task_label(ev: Dictionary) -> void:
	if task_label == null:
		return
	var title := str(_task_meta.get("title", ev.get("title", "")))
	var txt := ""
	var col := UiKit.TEXT_DIM
	if ev.is_empty() or not bool(ev.get("has_task", title != "")):
		if title == "":
			txt = "任务目标：无声明式任务（自由场景）"
		else:
			txt = "任务目标：%s（待评估）" % title
	else:
		var prog := int(round(float(ev.get("progress", 0.0)) * 100.0))
		var ok := bool(ev.get("satisfied", ev.get("success", false)))
		var state_txt := "已完成" if ok else "进行中"
		txt = "任务目标：%s · %s（%d%%）" % [
			title if title != "" else str(ev.get("task_id", "任务")), state_txt, prog]
		var preds = ev.get("predicates", [])
		if typeof(preds) == TYPE_ARRAY and not (preds as Array).is_empty():
			var first_p = (preds as Array)[0]
			if typeof(first_p) == TYPE_DICTIONARY:
				var det := str((first_p as Dictionary).get("detail", ""))
				if det != "":
					txt += " — " + det
		col = UiKit.ACCENT_GREEN if ok else UiKit.ACCENT
	if txt != _last_task_text:
		_last_task_text = txt
		task_label.text = txt
		task_label.add_theme_color_override("font_color", col)


func _sync_preset_selection() -> void:
	if preset_opt == null or _scene_name == "":
		return
	for i in preset_opt.item_count:
		if str(preset_opt.get_item_metadata(i)) == _scene_name:
			preset_opt.selected = i
			return


func _rebuild_rows() -> void:
	for c in rows_grid.get_children():
		rows_grid.remove_child(c)
		c.queue_free()
	rows_grid.columns = 5
	if _objects.is_empty():
		rows_grid.columns = 1
		var empty := UiKit.label("场景里没有实验物体：用下方「新增物体」添加。", 12, UiKit.TEXT_DIM)
		empty.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		rows_grid.add_child(empty)
		return
	for item in _objects:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var o: Dictionary = item
		var oid := str(o.get("object_id", ""))
		var picked := oid != "" and oid == _sel_id
		var name_l := UiKit.label(str(o.get("name", oid)), 12, UiKit.ACCENT if picked else UiKit.TEXT)
		name_l.custom_minimum_size = Vector2(150, 0)
		name_l.clip_text = true
		name_l.tooltip_text = "%s（id %s）" % [str(o.get("name", "")), oid]
		rows_grid.add_child(name_l)
		var kind_l := UiKit.label(_kind_zh(o), 12, UiKit.TEXT_DIM)
		kind_l.custom_minimum_size = Vector2(64, 0)
		rows_grid.add_child(kind_l)
		var color_l := UiKit.label(_color_zh(o), 12, _color_of(o))
		color_l.custom_minimum_size = Vector2(56, 0)
		rows_grid.add_child(color_l)
		var pos_l := UiKit.mono(_fmt_pos_mm(o.get("pos", [])), 12, UiKit.TEXT)
		pos_l.custom_minimum_size = Vector2(168, 0)
		pos_l.clip_text = true
		rows_grid.add_child(pos_l)
		var ops := HBoxContainer.new()
		ops.add_theme_constant_override("separation", 4)
		var sel_btn := UiKit.button("已选" if picked else "选中",
			func() -> void: _select(oid), UiKit.ACCENT_GREEN if picked else UiKit.ACCENT)
		sel_btn.custom_minimum_size = Vector2(54, 24)
		ops.add_child(sel_btn)
		var del_btn := UiKit.button("删除", func() -> void: _remove_object(oid), UiKit.ERROR)
		del_btn.custom_minimum_size = Vector2(54, 24)
		ops.add_child(del_btn)
		rows_grid.add_child(ops)


func _select(oid: String, notify_app: bool = true) -> void:
	_sel_id = oid
	var obj := _find(oid)
	if not obj.is_empty():
		var pos: Array = obj.get("pos", [])
		if pos.size() >= 2:
			move_x.text = "%.0f" % (float(pos[0]) * 1000.0)
			move_y.text = "%.0f" % (float(pos[1]) * 1000.0)
	_sync_selection_label()
	_rebuild_rows()
	if notify_app:
		AppState.select_object(oid)


func _sync_selection_label() -> void:
	var obj := _find(_sel_id)
	if obj.is_empty():
		sel_label.text = "选中：—（点上面任意一行的「选中」）"
		sel_label.add_theme_color_override("font_color", UiKit.TEXT_DIM)
		return
	var pos: Array = obj.get("pos", [])
	var z_mm := float(pos[2]) * 1000.0 if pos.size() >= 3 else 0.0
	sel_label.text = "选中：%s（%s%s）· Z 保持 %.0f mm" % [
		str(obj.get("name", _sel_id)), _color_zh(obj), _kind_zh(obj), z_mm]
	sel_label.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)
	sel_label.tooltip_text = "object_id = %s" % _sel_id


# ------------------------------------------------------------------ 工具
func _find(object_id: String) -> Dictionary:
	if object_id == "":
		return {}
	for item in _objects:
		if typeof(item) == TYPE_DICTIONARY and str((item as Dictionary).get("object_id", "")) == object_id:
			return item
	return {}


func _kind_zh(o: Dictionary) -> String:
	var zh := str(o.get("kind_zh", ""))
	if zh != "":
		return zh
	var kind := str(o.get("kind", ""))
	return str(KIND_LABELS.get(kind, kind))


func _color_zh(o: Dictionary) -> String:
	var zh := str(o.get("color_zh", ""))
	if zh != "":
		return zh
	var color := str(o.get("color", ""))
	return str(COLOR_LABELS.get(color, color))


func _color_of(o: Dictionary) -> Color:
	return UiKit.SWATCHES.get(str(o.get("color", "")), UiKit.TEXT)


func _fmt_pos_mm(pos) -> String:
	if typeof(pos) != TYPE_ARRAY or (pos as Array).size() < 3:
		return "—"
	var p: Array = pos
	return "x %.0f  y %.0f  z %.0f" % [float(p[0]) * 1000.0, float(p[1]) * 1000.0,
		float(p[2]) * 1000.0]


func _read_mm(edit: LineEdit) -> float:
	var t := edit.text.strip_edges()
	if t == "" or not t.is_valid_float():
		return NAN
	return t.to_float()


func _near_base(x_mm: float, y_mm: float) -> bool:
	# 机械臂基座在 x≈0、y≈0：两者同时为 0 会撞到臂身/立柱。
	return absf(x_mm) < 1.0 and absf(y_mm) < 1.0


func _opt_meta(opt: OptionButton, fallback: String) -> String:
	if opt == null:
		return fallback
	var idx := opt.selected
	if idx < 0 or idx >= opt.item_count:
		return fallback
	var meta = opt.get_item_metadata(idx)
	return fallback if meta == null else str(meta)


func _set_status(text: String, color: Color) -> void:
	if status_label == null:
		return
	status_label.text = text
	status_label.add_theme_color_override("font_color", color)
	_status_error = color == UiKit.ERROR
