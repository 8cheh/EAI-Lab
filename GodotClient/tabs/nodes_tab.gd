extends VBoxContainer
## 标签页：图形化节点编程。
## 左侧是从 /api/flows/node_defs 读到的真实节点类型，中间是自绘节点画布，
## 右侧是后端通过 WebSocket 推来的执行日志。保存/加载/运行都走后端接口。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")
const NodeCanvas = preload("res://ui/node_canvas.gd")

const COLOR_NAMES_ZH := {
	"red": "红色", "green": "绿色", "blue": "蓝色", "yellow": "黄色",
	"orange": "橙色", "purple": "紫色", "gray": "灰色",
}

var canvas
var defs: Dictionary = {}

var palette_box: HFlowContainer
var flow_name_edit: LineEdit
var flow_list_opt: OptionButton
var status_label: Label
var log_view: RichTextLabel
var param_panel: PanelContainer
var param_title: Label
var param_form: VBoxContainer
var py_panel: PanelContainer
var py_code: RichTextLabel
var run_btn: Button
var stop_btn: Button
var delete_btn: Button

var _editing_id := ""
var _param_widgets: Dictionary = {}
var _flow_running := false


func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	Api.flow_event_received.connect(_on_flow_event)
	Api.connection_changed.connect(_on_connection)
	await _load_defs()
	await _refresh_flow_list()


# ------------------------------------------------------------------ 构建
func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	# ---- 流程文件
	root.add_child(UiKit.section("流程管理"))
	var file_box := VBoxContainer.new()
	file_box.add_theme_constant_override("separation", 4)
	flow_name_edit = UiKit.line_edit("我的流程", "流程名称")
	flow_name_edit.custom_minimum_size = Vector2(150, 28)
	flow_list_opt = OptionButton.new()
	flow_list_opt.custom_minimum_size = Vector2(170, 28)
	file_box.add_child(UiKit.hbox([
		UiKit.label("名称", 13, UiKit.TEXT_DIM), flow_name_edit,
		UiKit.button("保存", _save_flow, UiKit.ACCENT_GREEN),
		UiKit.button("新建", _new_flow, UiKit.WARN),
	]))
	file_box.add_child(UiKit.hbox([
		UiKit.label("已保存", 13, UiKit.TEXT_DIM), flow_list_opt,
		UiKit.button("加载", _load_flow),
		UiKit.button("删除", _delete_flow, UiKit.ERROR),
		UiKit.button("刷新列表", _refresh_flow_list),
	]))
	file_box.add_child(UiKit.dim("保存或加载流程图配置；流程在后端运行，并实时反馈节点状态。"))
	status_label = UiKit.label("尚未读取节点定义", 12, UiKit.TEXT_DIM)
	status_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	file_box.add_child(status_label)
	root.add_child(UiKit.panel(file_box))

	# ---- 运行控制
	root.add_child(UiKit.section("运行控制"))
	var run_box := VBoxContainer.new()
	run_box.add_theme_constant_override("separation", 4)
	run_btn = UiKit.button("运行流程", _run_flow, UiKit.ACCENT_GREEN)
	stop_btn = UiKit.button("停止", _stop_flow, UiKit.ERROR)
	stop_btn.disabled = true
	delete_btn = UiKit.button("删除选中节点", _delete_selected, UiKit.WARN)
	run_box.add_child(UiKit.hbox([
		run_btn, stop_btn, delete_btn,
	]))
	run_box.add_child(UiKit.hbox([
		UiKit.button("生成 Python 代码", _to_python),
		UiKit.button("刷新执行状态", _refresh_flow_status),
		UiKit.button("重置视角", func() -> void: canvas.reset_view()),
		UiKit.button("清空日志", _clear_log),
	]))
	run_box.add_child(UiKit.dim("运行会在 MuJoCo 中真实执行节点动作；节点状态由后端 WebSocket 的 flow 消息实时着色。"))
	root.add_child(UiKit.panel(run_box))

	# ---- 画布区：节点面板横排在上，画布占满整行宽度，执行日志放在画布下方。
	# 修复：原来是「左面板130 + 中画布 + 右日志160」三列，右栏总宽仅约 500 px，
	# 画布被挤到约 150 px，节点和连线几乎全部被裁掉。改为单列后画布可用宽度翻倍。
	root.add_child(UiKit.section("节点编辑器"))

	var palette := VBoxContainer.new()
	palette.add_theme_constant_override("separation", 4)
	var palette_head := HBoxContainer.new()
	palette_head.add_theme_constant_override("separation", 8)
	palette_head.add_child(UiKit.label("节点面板", 13, UiKit.ACCENT))
	var palette_tip := UiKit.dim("点击类型即可在画布中央添加节点。", 11)
	palette_tip.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	palette_head.add_child(palette_tip)
	palette.add_child(palette_head)
	palette_box = HFlowContainer.new()
	palette_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	palette_box.add_theme_constant_override("h_separation", 4)
	palette_box.add_theme_constant_override("v_separation", 3)
	palette.add_child(palette_box)
	root.add_child(UiKit.panel(palette, 6))

	canvas = NodeCanvas.new()
	canvas.custom_minimum_size = Vector2(0, 460)
	canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	canvas.node_activated.connect(_open_params)
	canvas.node_clicked.connect(_on_node_clicked)
	root.add_child(canvas)

	var log_panel := VBoxContainer.new()
	log_panel.add_theme_constant_override("separation", 4)
	log_panel.add_child(UiKit.label("执行日志", 13, UiKit.ACCENT))
	log_view = UiKit.mono_label(11)
	log_view.custom_minimum_size = Vector2(0, 150)
	log_panel.add_child(log_view)
	root.add_child(UiKit.panel(log_panel, 6))

	# ---- 参数面板
	param_panel = PanelContainer.new()
	var param_box := VBoxContainer.new()
	param_box.add_theme_constant_override("separation", 4)
	param_title = UiKit.label("节点参数", 14, UiKit.ACCENT)
	param_box.add_child(param_title)
	param_form = VBoxContainer.new()
	param_form.add_theme_constant_override("separation", 4)
	param_box.add_child(param_form)
	param_box.add_child(UiKit.hbox([
		UiKit.button("应用参数", _apply_params, UiKit.ACCENT_GREEN),
		UiKit.button("关闭", _close_params, UiKit.WARN),
	]))
	var sb := StyleBoxFlat.new()
	sb.bg_color = UiKit.BG_PANEL
	sb.border_color = UiKit.ACCENT
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(6)
	sb.set_content_margin_all(8)
	param_panel.add_theme_stylebox_override("panel", sb)
	param_panel.add_child(param_box)
	param_panel.visible = false
	root.add_child(param_panel)

	# ---- 生成的 Python 代码
	py_panel = PanelContainer.new()
	var py_box := VBoxContainer.new()
	py_box.add_theme_constant_override("separation", 4)
	py_box.add_child(UiKit.label("等价 Python 代码", 14, UiKit.ACCENT))
	# 修复：原来用 CodeEdit 显示只读代码，在这台机器上 SystemFont 行高异常（约 36 px/行），
	# 6 行代码被撑满面板、文字稀疏；只读展示用 RichTextLabel 行高正常。
	py_code = RichTextLabel.new()
	py_code.bbcode_enabled = false
	py_code.custom_minimum_size = Vector2(0, 220)
	py_code.scroll_following = false
	var mono := SystemFont.new()
	mono.font_names = PackedStringArray(["Consolas", "Cascadia Mono", "Courier New", "monospace"])
	mono.allow_system_fallback = true
	py_code.add_theme_font_override("normal_font", mono)
	py_code.add_theme_font_size_override("normal_font_size", 13)
	py_code.add_theme_color_override("default_color", Color(0.80, 0.88, 0.98))
	py_box.add_child(py_code)
	py_box.add_child(UiKit.hbox([
		UiKit.button("关闭", func() -> void: py_panel.visible = false, UiKit.WARN),
	]))
	py_panel.add_child(py_box)
	py_panel.visible = false
	root.add_child(py_panel)


# ------------------------------------------------------------------ 节点定义
func _load_defs() -> void:
	var r: Dictionary = await Api.get_json("/api/flows/node_defs")
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("读取节点定义失败：%s" % err, UiKit.ERROR)
		_log("system", "读取节点定义失败：%s" % err)
		return
	defs = r
	canvas.set_defs(defs)
	_build_palette()
	if canvas.nodes.is_empty():
		_build_default_graph()
	_set_status("已加载 %d 种节点类型。" % defs.size(), UiKit.ACCENT_GREEN)


func _build_palette() -> void:
	for c in palette_box.get_children():
		palette_box.remove_child(c)
		c.queue_free()
	for type_key in defs.keys():
		var d: Dictionary = defs[type_key]
		var label := str(d.get("label", type_key))
		var btn := UiKit.button(label, func() -> void: _add_node(str(type_key)), UiKit.ACCENT)
		btn.custom_minimum_size = Vector2(88, 26)
		btn.tooltip_text = "类型：%s\n输入：%s\n输出：%s\n默认参数：%s" % [
			str(type_key), str(d.get("inputs", [])), str(d.get("outputs", [])),
			JSON.stringify(d.get("params", {}))]
		palette_box.add_child(btn)


func _build_default_graph() -> void:
	var start_id := str(canvas.add_node("start"))
	var end_id := str(canvas.add_node("end"))
	var n1: Dictionary = canvas.node_by_id(start_id)
	var n2: Dictionary = canvas.node_by_id(end_id)
	if not n1.is_empty():
		n1["x"] = 50.0
		n1["y"] = 70.0
	if not n2.is_empty():
		n2["x"] = 300.0
		n2["y"] = 70.0
	canvas.add_edge(start_id, "out", end_id)
	canvas.select_node("")
	_log("system", "已新建最小流程：开始 → 结束。从左侧面板添加节点开始编程。")


func _add_node(type_key: String) -> void:
	if defs.is_empty():
		_set_status("节点定义尚未加载，无法添加节点。", UiKit.ERROR)
		return
	canvas.add_node(type_key)
	_log("system", "新增节点：%s" % str((defs.get(type_key, {}) as Dictionary).get("label", type_key)))


# ------------------------------------------------------------------ 文件操作
func _refresh_flow_list() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/flows")
	if not bool(r.get("ok", false)):
		_set_status("读取流程列表失败：%s" % ApiUtil.error_text(r), UiKit.ERROR)
		return
	var items: Array = r.get("items", [])
	flow_list_opt.clear()
	for item in items:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var name := str(d.get("name", ""))
		flow_list_opt.add_item(name)
		flow_list_opt.set_item_metadata(flow_list_opt.item_count - 1, name)
	if flow_list_opt.item_count == 0:
		_log("system", "后端没有已保存的流程。")


func _selected_flow_name() -> String:
	var idx := flow_list_opt.selected
	if idx < 0 or idx >= flow_list_opt.item_count:
		return ""
	var meta = flow_list_opt.get_item_metadata(idx)
	return "" if meta == null else str(meta)


func _save_flow() -> void:
	var name := flow_name_edit.text.strip_edges()
	if name == "":
		_set_status("请先填写流程名称。", UiKit.ERROR)
		return
	var graph: Dictionary = canvas.to_graph()
	graph["name"] = name
	_set_status("正在保存…", UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/flows", {"name": name, "graph": graph})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("保存失败：%s" % err, UiKit.ERROR)
		return
	var result: Dictionary = r.get("result", {})
	var errors: Array = []
	if typeof(result.get("errors", null)) == TYPE_ARRAY:
		errors = result.get("errors", [])
	if errors.is_empty():
		_set_status("已保存流程「%s」（id %s），节点 %d 个、连线 %d 条。" % [
			name, ApiUtil.fmt_id(result.get("id", null)), canvas.nodes.size(), canvas.edges.size()],
			UiKit.ACCENT_GREEN)
		_log("system", "流程已保存：%s" % name)
	else:
		_set_status("已保存，但校验发现 %d 个问题：%s" % [errors.size(), "；".join(errors)],
			UiKit.WARN)
		_log("system", "流程保存后校验问题：%s" % "；".join(errors))
	await _refresh_flow_list()


func _load_flow() -> void:
	var name := _selected_flow_name()
	if name == "":
		_set_status("请先在「已保存」下拉框选择流程。", UiKit.ERROR)
		return
	_set_status("正在加载「%s」…" % name, UiKit.WARN)
	var r: Dictionary = await Api.get_json("/api/flows/%s" % name.uri_encode())
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("加载失败：%s" % err, UiKit.ERROR)
		return
	var graph: Dictionary = {}
	if typeof(r.get("json", null)) == TYPE_DICTIONARY:
		graph = r.get("json", {})
	canvas.load_graph(graph)
	flow_name_edit.text = str(r.get("name", name))
	_close_params()
	_set_status("已加载流程「%s」：节点 %d 个、连线 %d 条（更新时间 %s）。" % [
		name, canvas.nodes.size(), canvas.edges.size(),
		ApiUtil.fmt_time(float(r.get("updated_at", 0.0)))], UiKit.ACCENT_GREEN)
	_log("system", "已加载流程：%s" % name)


func _delete_flow() -> void:
	var name := _selected_flow_name()
	if name == "":
		_set_status("请先选择要删除的流程。", UiKit.ERROR)
		return
	UiKit.confirm(self, "删除流程",
		"确定从后端数据库永久删除流程「%s」吗？" % name, func() -> void: _do_delete_flow(name))


func _do_delete_flow(name: String) -> void:
	var r: Dictionary = await ApiUtil.request("DELETE", "/api/flows/%s" % name.uri_encode())
	if not bool(r.get("ok", false)):
		_set_status("删除失败：%s" % ApiUtil.error_text(r), UiKit.ERROR)
		return
	var result := ApiUtil.result_of(r)
	_set_status("已删除流程「%s」：%s" % [name, str(result.get("deleted", false))],
		UiKit.ACCENT_GREEN)
	_log("system", "已删除流程：%s" % name)
	await _refresh_flow_list()


func _new_flow() -> void:
	canvas.load_graph({"nodes": [], "edges": []})
	_close_params()
	py_panel.visible = false
	_build_default_graph()
	flow_name_edit.text = "我的流程"
	_set_status("已清空画布并新建最小流程。", UiKit.ACCENT_GREEN)


# ------------------------------------------------------------------ 运行
func _run_flow() -> void:
	if _flow_running:
		_set_status("已有流程在运行，请先停止。", UiKit.WARN)
		return
	var graph: Dictionary = canvas.to_graph()
	if canvas.nodes.is_empty():
		_set_status("画布是空的，无法运行。", UiKit.ERROR)
		return
	_set_status("已提交运行请求…", UiKit.WARN)
	var r: Dictionary = await Api.post_json("/api/flows/run", {"graph": graph})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("运行失败：%s" % err, UiKit.ERROR)
		_log("error", "运行失败：%s" % err)
		return
	var st: Dictionary = r.get("result", {})
	canvas.clear_statuses()
	_flow_running = bool(st.get("running", false))
	run_btn.disabled = _flow_running
	stop_btn.disabled = not _flow_running
	_set_status("流程已开始执行（第 %s 步）。" % ApiUtil.fmt_id(st.get("step", null)), UiKit.ACCENT_GREEN)
	_log("system", "开始执行流程，节点 %d 个、连线 %d 条。" % [canvas.nodes.size(), canvas.edges.size()])


func _stop_flow() -> void:
	var r: Dictionary = await Api.post_json("/api/flows/stop", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("停止失败：%s" % err, UiKit.ERROR)
		return
	var st: Dictionary = r.get("result", {})
	if not bool(st.get("running", false)):
		_flow_running = false
		run_btn.disabled = false
		stop_btn.disabled = true
	_set_status("已请求停止流程。", UiKit.WARN)
	_log("system", "已请求停止流程")


func _refresh_flow_status() -> void:
	var r: Dictionary = await Api.get_json("/api/flows/status")
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("读取执行状态失败：%s" % err, UiKit.ERROR)
		return
	var st: Dictionary = r
	var running := bool(st.get("running", false))
	var executed: Array = []
	if typeof(st.get("executed", null)) == TYPE_ARRAY:
		executed = st.get("executed", [])
	_flow_running = running
	run_btn.disabled = running
	stop_btn.disabled = not running
	var text := "执行状态：%s · 已执行节点 %d 个 · 当前节点 %s" % [
		"运行中" if running else "空闲", executed.size(),
		_node_label(str(st.get("current_node", ""))) if st.get("current_node", null) != null else "—"]
	var flow_err = st.get("error", null)
	if flow_err != null and str(flow_err) != "":
		text += " · 错误：%s" % str(flow_err)
		_set_status(text, UiKit.ERROR)
	else:
		_set_status(text, UiKit.TEXT_DIM)


func _to_python() -> void:
	var graph: Dictionary = canvas.to_graph()
	var r: Dictionary = await Api.post_json("/api/flows/to_python", {"graph": graph})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_status("生成 Python 代码失败：%s" % err, UiKit.ERROR)
		return
	var result: Dictionary = r.get("result", {})
	py_code.text = str(result.get("code", ""))
	py_panel.visible = true
	_set_status("已生成等价 Python 代码（%d 行）。" % py_code.get_line_count(), UiKit.ACCENT_GREEN)


func _delete_selected() -> void:
	var sel := str(canvas.selected_id)
	if sel == "":
		_set_status("没有选中的节点。", UiKit.WARN)
		return
	canvas.remove_node(sel)
	_close_params()
	_log("system", "删除节点：%s" % sel)


# ------------------------------------------------------------------ 参数
func _on_node_clicked(node_id: String) -> void:
	if param_panel.visible and _editing_id == node_id:
		return
	_set_status("已选中节点：%s（双击打开参数面板，Delete 删除）" % _node_label(node_id),
		UiKit.TEXT_DIM)


func _open_params(node_id: String) -> void:
	var n: Dictionary = canvas.node_by_id(node_id)
	if n.is_empty():
		return
	_editing_id = node_id
	for c in param_form.get_children():
		param_form.remove_child(c)
		c.queue_free()
	_param_widgets.clear()
	var type_key := str(n.get("type", ""))
	var label := str((defs.get(type_key, {}) as Dictionary).get("label", type_key)) if defs.has(type_key) else type_key
	param_title.text = "节点参数：%s（%s）" % [label, node_id]
	var params: Dictionary = {}
	if typeof(n.get("params", null)) == TYPE_DICTIONARY:
		params = (n.get("params", {}) as Dictionary).duplicate(true)
	if defs.has(type_key):
		var def_params = (defs[type_key] as Dictionary).get("params", {})
		if typeof(def_params) == TYPE_DICTIONARY:
			for key in (def_params as Dictionary).keys():
				if not params.has(key):
					params[key] = (def_params as Dictionary)[key]
	if params.is_empty():
		param_form.add_child(UiKit.dim("该节点没有可调参数。"))
	for key in params.keys():
		_add_param_row(str(key), params[key])
	param_panel.visible = true


func _add_param_row(key: String, value) -> void:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 6)
	var key_label := UiKit.label(key, 12, UiKit.TEXT_DIM)
	key_label.custom_minimum_size = Vector2(90, 0)
	row.add_child(key_label)
	var widget: Dictionary = {}
	if key == "action":
		var opt := OptionButton.new()
		opt.add_item("open")
		opt.set_item_metadata(0, "open")
		opt.add_item("close")
		opt.set_item_metadata(1, "close")
		opt.selected = 1 if str(value) == "close" else 0
		opt.custom_minimum_size = Vector2(130, 28)
		row.add_child(opt)
		widget = {"kind": "option", "control": opt}
	elif key == "camera":
		var opt := OptionButton.new()
		opt.add_item("top_cam")
		opt.set_item_metadata(0, "top_cam")
		opt.add_item("wrist_cam")
		opt.set_item_metadata(1, "wrist_cam")
		opt.selected = 1 if str(value) == "wrist_cam" else 0
		opt.custom_minimum_size = Vector2(130, 28)
		row.add_child(opt)
		widget = {"kind": "option", "control": opt}
	elif key == "op":
		var opt := OptionButton.new()
		var ops := ["==", "!=", ">", ">=", "<", "<="]
		for o in ops:
			opt.add_item(o)
			opt.set_item_metadata(opt.item_count - 1, o)
		opt.selected = maxi(0, ops.find(str(value)))
		opt.custom_minimum_size = Vector2(90, 28)
		row.add_child(opt)
		widget = {"kind": "option", "control": opt}
	elif key == "color" or key == "shape":
		var opt := OptionButton.new()
		opt.add_item("（不设置）")
		opt.set_item_metadata(0, null)
		var keys: Array = []
		if key == "color":
			keys = ["red", "green", "blue", "yellow", "orange", "purple", "gray"]
		else:
			keys = ["cube", "sphere", "cylinder"]
		for k in keys:
			var shown := str(COLOR_NAMES_ZH.get(k, k)) if key == "color" else str(k)
			opt.add_item(shown)
			opt.set_item_metadata(opt.item_count - 1, k)
		var want = null if value == null else str(value)
		for i in range(opt.item_count):
			if opt.get_item_metadata(i) == want:
				opt.selected = i
				break
		opt.custom_minimum_size = Vector2(140, 28)
		row.add_child(opt)
		widget = {"kind": "option", "control": opt}
	elif typeof(value) == TYPE_BOOL:
		var cb := CheckBox.new()
		cb.button_pressed = bool(value)
		row.add_child(cb)
		widget = {"kind": "check", "control": cb}
	elif typeof(value) == TYPE_INT:
		var spin := UiKit.spin(float(value), -100000.0, 100000.0, 1.0)
		row.add_child(spin)
		widget = {"kind": "spin_int", "control": spin}
	elif typeof(value) == TYPE_FLOAT:
		var spin := UiKit.spin(float(value), -10000.0, 10000.0, 0.01)
		row.add_child(spin)
		widget = {"kind": "spin_float", "control": spin}
	elif typeof(value) == TYPE_ARRAY:
		var line := UiKit.line_edit(_join_numbers(value as Array), "逗号分隔的数字")
		line.custom_minimum_size = Vector2(260, 28)
		row.add_child(line)
		widget = {"kind": "array", "control": line}
	elif typeof(value) == TYPE_STRING:
		var line := UiKit.line_edit(str(value))
		line.custom_minimum_size = Vector2(260, 28)
		row.add_child(line)
		widget = {"kind": "string", "control": line}
	else:
		var line := UiKit.line_edit("", "留空 = null；也可填数字或字符串")
		line.custom_minimum_size = Vector2(260, 28)
		row.add_child(line)
		widget = {"kind": "string", "control": line}
	param_form.add_child(row)
	_param_widgets[key] = widget


func _join_numbers(arr: Array) -> String:
	var parts := PackedStringArray()
	for v in arr:
		parts.append(str(v))
	return ", ".join(parts)


func _apply_params() -> void:
	if _editing_id == "":
		return
	var out: Dictionary = {}
	for key in _param_widgets.keys():
		var w: Dictionary = _param_widgets[key]
		var kind := str(w.get("kind", ""))
		var control: Control = w.get("control", null)
		match kind:
			"check":
				out[key] = (control as CheckBox).button_pressed
			"spin_int":
				out[key] = int((control as SpinBox).value)
			"spin_float":
				out[key] = float((control as SpinBox).value)
			"option":
				var opt := control as OptionButton
				if opt.selected < 0:
					out[key] = null
				else:
					out[key] = opt.get_item_metadata(opt.selected)
			"array":
				var parsed := _parse_numbers((control as LineEdit).text)
				if parsed["ok"] == false:
					_set_status("参数 %s 解析失败：%s" % [key, str(parsed.get("error", ""))], UiKit.ERROR)
					return
				out[key] = parsed.get("value", [])
			_:
				var text := (control as LineEdit).text.strip_edges()
				if text == "":
					out[key] = null
				elif text.begins_with("[") or text.begins_with("{"):
					var parsed_json = JSON.parse_string(text)
					if parsed_json == null:
						_set_status("参数 %s 的 JSON 无法解析：%s" % [key, text], UiKit.ERROR)
						return
					out[key] = parsed_json
				elif text.is_valid_float():
					out[key] = text.to_float()
				elif text == "true" or text == "false":
					out[key] = text == "true"
				else:
					out[key] = text
	canvas.set_node_params(_editing_id, out)
	_set_status("已更新节点 %s 的参数。" % _editing_id, UiKit.ACCENT_GREEN)


func _parse_numbers(text: String) -> Dictionary:
	var arr: Array = []
	for part in text.split(",", false):
		var s := str(part).strip_edges()
		if s == "":
			continue
		if not s.is_valid_float():
			return {"ok": false, "error": "「%s」不是数字" % s}
		arr.append(s.to_float())
	return {"ok": true, "value": arr}


func _close_params() -> void:
	param_panel.visible = false
	_editing_id = ""


# ------------------------------------------------------------------ 执行事件
func _on_flow_event(entry: Dictionary) -> void:
	var raw_id = entry.get("node_id", null)
	var node_id := "" if raw_id == null else str(raw_id)
	var status := str(entry.get("status", ""))
	var message := str(entry.get("message", ""))
	var step := int(entry.get("step", 0))
	match status:
		"running":
			if node_id != "":
				canvas.set_status(node_id, "running")
			_log("running", "第 %d 步 · %s 执行中%s" % [step, _node_label(node_id),
				("：" + message) if message != "" else ""])
		"done":
			if node_id != "":
				canvas.set_status(node_id, "done")
			_log("done", "第 %d 步 · %s 完成%s" % [step, _node_label(node_id),
				("：" + message) if message != "" else ""])
		"error":
			if node_id != "":
				canvas.set_status(node_id, "error")
			_log("error", "第 %d 步 · %s 失败：%s" % [step, _node_label(node_id), message])
			_set_status("流程执行出错：%s" % message, UiKit.ERROR)
			_flow_running = false
			run_btn.disabled = false
			stop_btn.disabled = true
		"finished":
			_flow_running = false
			run_btn.disabled = false
			stop_btn.disabled = true
			_log("system", "流程执行结束%s" % (("：" + message) if message != "" else ""))
			_set_status("流程执行结束%s" % (("：%s" % message) if message != "" else ""),
				UiKit.ACCENT_GREEN)
		"stopped":
			_flow_running = false
			run_btn.disabled = false
			stop_btn.disabled = true
			_log("stopped", "流程已停止：%s" % message)
			_set_status("流程已停止。", UiKit.WARN)
		_:
			_log("system", "flow 事件：%s %s" % [status, message])


func _node_label(node_id: String) -> String:
	if node_id == "":
		return "流程"
	var n: Dictionary = canvas.node_by_id(node_id)
	if n.is_empty():
		return node_id
	var type_key := str(n.get("type", ""))
	if defs.has(type_key):
		return "%s（%s）" % [str((defs[type_key] as Dictionary).get("label", type_key)), node_id]
	return node_id


# ------------------------------------------------------------------ 工具
func _set_status(text: String, color: Color) -> void:
	status_label.text = text
	status_label.add_theme_color_override("font_color", color)


func _log(kind: String, text: String) -> void:
	if log_view == null:
		return
	var color := UiKit.TEXT_DIM
	match kind:
		"running":
			color = UiKit.WARN
		"done":
			color = UiKit.ACCENT_GREEN
		"error":
			color = UiKit.ERROR
		"stopped":
			color = UiKit.WARN
		_:
			color = Color(0.68, 0.78, 0.92)
	log_view.push_color(color)
	log_view.add_text("[%s] %s" % [Time.get_time_string_from_system(), text])
	log_view.pop()
	log_view.newline()


func _clear_log() -> void:
	log_view.clear()


func _on_connection(connected: bool) -> void:
	if connected:
		# 客户端可能比后端先启动：连上后补上节点定义与流程列表。
		if defs.is_empty():
			await _load_defs()
		if flow_list_opt.item_count == 0:
			await _refresh_flow_list()
		return
	if _flow_running:
		_log("error", "后端连接断开（%s），执行状态可能不再更新。" % Api.last_error)
		_flow_running = false
		run_btn.disabled = false
		stop_btn.disabled = true
