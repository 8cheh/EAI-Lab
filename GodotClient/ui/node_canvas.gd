extends Control
## 图形化编程画布：自绘圆角节点框、标题、端口圆点与贝塞尔连线。
##
## 交互：
##   · 左键拖动节点移动；单击选中；双击打开参数面板（由 nodes_tab 响应）；
##   · 从节点右侧输出端口按下并拖到另一个节点上松开 → 建立连线；
##   · Delete 删除选中节点及它的所有连线；
##   · 中键拖动平移视图。
## 图结构与后端 /api/flows 完全一致：nodes[{id,type,x,y,params}] + edges[{id,from,from_port,to}]。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

signal node_clicked(node_id: String)
signal node_activated(node_id: String)
signal graph_changed()

const NODE_W := 172.0
const HEADER_H := 26.0
const PORT_GAP := 22.0
const PORT_R := 5.0
const HIT_PORT := 10.0

var nodes: Array = []          # [{id, type, x, y, params}]
var edges: Array = []          # [{id, from, from_port, to}]
var defs: Dictionary = {}      # 节点类型 -> {label, color, inputs, outputs, params}
var statuses: Dictionary = {}  # node_id -> "running" | "done" | "error"
var selected_id := ""

var _pan := Vector2.ZERO
var _panning := false
var _pan_start := Vector2.ZERO
var _drag_id := ""
var _drag_moved := false
var _drag_offset := Vector2.ZERO
var _link_from := ""
var _link_port := ""
var _link_pos := Vector2.ZERO
var _serial := 0
var _edge_serial := 0
var _body_styles: Dictionary = {}
var _head_styles: Dictionary = {}


func _ready() -> void:
	focus_mode = Control.FOCUS_ALL
	mouse_filter = Control.MOUSE_FILTER_STOP
	clip_contents = true


# ------------------------------------------------------------------ 数据
func set_defs(new_defs: Dictionary) -> void:
	defs = new_defs
	queue_redraw()


func node_by_id(node_id: String) -> Dictionary:
	for n in nodes:
		var d: Dictionary = n
		if str(d.get("id", "")) == node_id:
			return d
	return {}


func _node_def(n: Dictionary) -> Dictionary:
	var t := str(n.get("type", ""))
	var d = defs.get(t, null)
	if d is Dictionary and not (d as Dictionary).is_empty():
		return d
	return {"label": t, "color": "#7a7f87", "inputs": ["in"], "outputs": ["out"], "params": {}}


func to_graph() -> Dictionary:
	var out_nodes: Array = []
	for n in nodes:
		var d: Dictionary = n
		out_nodes.append({
			"id": str(d.get("id", "")),
			"type": str(d.get("type", "")),
			"x": float(d.get("x", 0.0)),
			"y": float(d.get("y", 0.0)),
			"params": (d.get("params", {}) as Dictionary),
		})
	var out_edges: Array = []
	for e in edges:
		var d: Dictionary = e
		out_edges.append({
			"id": str(d.get("id", "")),
			"from": str(d.get("from", "")),
			"from_port": str(d.get("from_port", "out")),
			"to": str(d.get("to", "")),
		})
	return {"nodes": out_nodes, "edges": out_edges}


func load_graph(graph: Dictionary) -> void:
	nodes.clear()
	edges.clear()
	statuses.clear()
	selected_id = ""
	_drag_id = ""
	_link_from = ""
	var raw_nodes = graph.get("nodes", [])
	if typeof(raw_nodes) == TYPE_ARRAY:
		for item in (raw_nodes as Array):
			if typeof(item) != TYPE_DICTIONARY:
				continue
			var d: Dictionary = item
			var ntype := str(d.get("type", "start"))
			var params: Dictionary = {}
			if typeof(d.get("params", null)) == TYPE_DICTIONARY:
				params = (d.get("params", {}) as Dictionary).duplicate(true)
			nodes.append({
				"id": str(d.get("id", "n_%d" % (nodes.size() + 1))),
				"type": ntype,
				"x": float(d.get("x", 40.0 + 40.0 * nodes.size())),
				"y": float(d.get("y", 60.0 + 20.0 * nodes.size())),
				"params": params,
			})
	var raw_edges = graph.get("edges", [])
	if typeof(raw_edges) == TYPE_ARRAY:
		for item in (raw_edges as Array):
			if typeof(item) != TYPE_DICTIONARY:
				continue
			var d: Dictionary = item
			var from_id := str(d.get("from", ""))
			var to_id := str(d.get("to", ""))
			if node_by_id(from_id).is_empty() or node_by_id(to_id).is_empty():
				continue
			_edge_serial += 1
			edges.append({
				"id": str(d.get("id", "e_%d" % _edge_serial)),
				"from": from_id,
				"from_port": str(d.get("from_port", "out")),
				"to": to_id,
			})
	queue_redraw()


func reset_view() -> void:
	_pan = Vector2.ZERO
	queue_redraw()


func add_node(type_name: String) -> String:
	var def := _node_def({"type": type_name, "params": {}})
	var params: Dictionary = {}
	if typeof(def.get("params", null)) == TYPE_DICTIONARY:
		params = (def.get("params", {}) as Dictionary).duplicate(true)
	var node_id := _new_node_id(type_name)
	var base := size * 0.5 - _pan - Vector2(NODE_W * 0.5, 40.0) + Vector2(24.0, 18.0) * Vector2(nodes.size() % 6, nodes.size() % 6)
	nodes.append({
		"id": node_id,
		"type": type_name,
		"x": clampf(base.x, -400.0, 4000.0),
		"y": clampf(base.y, -400.0, 4000.0),
		"params": params,
	})
	selected_id = node_id
	queue_redraw()
	graph_changed.emit()
	return node_id


func remove_selected() -> void:
	if selected_id == "":
		return
	remove_node(selected_id)


func remove_node(node_id: String) -> void:
	var kept: Array = []
	for n in nodes:
		if str((n as Dictionary).get("id", "")) != node_id:
			kept.append(n)
	nodes = kept
	var kept_edges: Array = []
	for e in edges:
		var ed: Dictionary = e
		if str(ed.get("from", "")) != node_id and str(ed.get("to", "")) != node_id:
			kept_edges.append(e)
	edges = kept_edges
	if selected_id == node_id:
		selected_id = ""
	statuses.erase(node_id)
	queue_redraw()
	graph_changed.emit()


func add_edge(from_id: String, from_port: String, to_id: String) -> bool:
	if from_id == "" or to_id == "" or from_id == to_id:
		return false
	if node_by_id(from_id).is_empty() or node_by_id(to_id).is_empty():
		return false
	for e in edges:
		var ed: Dictionary = e
		if str(ed.get("from", "")) == from_id and str(ed.get("from_port", "")) == from_port \
				and str(ed.get("to", "")) == to_id:
			return false
	_edge_serial += 1
	edges.append({"id": "e_%d" % _edge_serial, "from": from_id,
		"from_port": from_port, "to": to_id})
	queue_redraw()
	graph_changed.emit()
	return true


func set_node_params(node_id: String, params: Dictionary) -> void:
	var n := node_by_id(node_id)
	if n.is_empty():
		return
	n["params"] = params.duplicate(true)
	queue_redraw()
	graph_changed.emit()


func set_status(node_id: String, status: String) -> void:
	if node_id == "":
		return
	statuses[node_id] = status
	queue_redraw()


func clear_statuses() -> void:
	statuses.clear()
	queue_redraw()


func select_node(node_id: String) -> void:
	selected_id = node_id
	queue_redraw()


func _new_node_id(type_name: String) -> String:
	_serial += 1
	var candidate := "n_%s_%d" % [type_name, _serial]
	while not node_by_id(candidate).is_empty():
		_serial += 1
		candidate = "n_%s_%d" % [type_name, _serial]
	return candidate


# ------------------------------------------------------------------ 几何
func _node_height(n: Dictionary) -> float:
	var d := _node_def(n)
	var in_count := 0
	var out_count := 0
	if typeof(d.get("inputs", null)) == TYPE_ARRAY:
		in_count = (d.get("inputs", []) as Array).size()
	if typeof(d.get("outputs", null)) == TYPE_ARRAY:
		out_count = (d.get("outputs", []) as Array).size()
	var rows := maxi(maxi(in_count, out_count), 1)
	return HEADER_H + maxf(40.0, float(rows) * PORT_GAP + 12.0)


func _node_rect(n: Dictionary) -> Rect2:
	return Rect2(Vector2(float(n.get("x", 0.0)), float(n.get("y", 0.0))) + _pan,
		Vector2(NODE_W, _node_height(n)))


func _input_port_pos(n: Dictionary) -> Vector2:
	return _node_rect(n).position + Vector2(0.0, HEADER_H + 15.0)


func _output_port_pos(n: Dictionary, index: int) -> Vector2:
	return _node_rect(n).position + Vector2(NODE_W, HEADER_H + 15.0 + float(index) * PORT_GAP)


func _hit_node(p: Vector2) -> String:
	for i in range(nodes.size() - 1, -1, -1):
		var n: Dictionary = nodes[i]
		if _node_rect(n).has_point(p):
			return str(n.get("id", ""))
	return ""


func _hit_output_port(p: Vector2) -> Dictionary:
	for i in range(nodes.size() - 1, -1, -1):
		var n: Dictionary = nodes[i]
		var outs = _node_def(n).get("outputs", [])
		if typeof(outs) != TYPE_ARRAY:
			continue
		var list: Array = outs
		for k in range(list.size()):
			if p.distance_to(_output_port_pos(n, k)) <= HIT_PORT:
				return {"id": str(n.get("id", "")), "port": str(list[k])}
	return {}


# ------------------------------------------------------------------ 绘制
func _draw() -> void:
	# 背景与点阵
	draw_rect(Rect2(Vector2.ZERO, size), Color("#0c111a"), true)
	var grid_col := Color(1.0, 1.0, 1.0, 0.04)
	var step := 28.0
	var x := fmod(_pan.x, step)
	while x < size.x:
		draw_line(Vector2(x, 0.0), Vector2(x, size.y), grid_col, 1.0)
		x += step
	var y := fmod(_pan.y, step)
	while y < size.y:
		draw_line(Vector2(0.0, y), Vector2(size.x, y), grid_col, 1.0)
		y += step

	_draw_edges()
	for n in nodes:
		_draw_node(n as Dictionary)

	# 正在拖出的连线
	if _link_from != "":
		var src := node_by_id(_link_from)
		if not src.is_empty():
			var outs = _node_def(src).get("outputs", [])
			var idx := 0
			if typeof(outs) == TYPE_ARRAY:
				var at := (outs as Array).find(_link_port)
				if at >= 0:
					idx = at
			_draw_bezier(_output_port_pos(src, idx), _link_pos, Color(0.55, 0.75, 0.95), 2.0)

	var font := get_theme_default_font()
	if font != null:
		draw_string(font, Vector2(10.0, size.y - 10.0),
			"左键拖动节点 · 从右侧端口拖到目标节点连线 · Delete 删除选中 · 中键拖动视图",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 11, UiKit.TEXT_DIM)


func _draw_edges() -> void:
	for e in edges:
		var ed: Dictionary = e
		var a := node_by_id(str(ed.get("from", "")))
		var b := node_by_id(str(ed.get("to", "")))
		if a.is_empty() or b.is_empty():
			continue
		var outs = _node_def(a).get("outputs", [])
		var idx := 0
		if typeof(outs) == TYPE_ARRAY:
			var at := (outs as Array).find(str(ed.get("from_port", "out")))
			if at >= 0:
				idx = at
		var start := _output_port_pos(a, idx)
		var end := _input_port_pos(b)
		var color := Color(0.42, 0.47, 0.55)
		match str(statuses.get(str(a.get("id", "")), "")):
			"running":
				color = Color(0.93, 0.68, 0.25)
			"done":
				color = Color(0.30, 0.70, 0.47)
			"error":
				color = Color(0.90, 0.36, 0.32)
		if str(a.get("id", "")) == selected_id:
			color = color.lightened(0.25)
		_draw_bezier(start, end, color, 2.0)


func _draw_bezier(a: Vector2, b: Vector2, color: Color, width: float) -> void:
	var dx := maxf(40.0, absf(b.x - a.x) * 0.5)
	var p1 := a + Vector2(dx, 0.0)
	var p2 := b - Vector2(dx, 0.0)
	var pts := PackedVector2Array()
	for i in range(25):
		var t := float(i) / 24.0
		pts.append(_cubic(a, p1, p2, b, t))
	draw_polyline(pts, color, width, true)


func _cubic(a: Vector2, b: Vector2, c: Vector2, d: Vector2, t: float) -> Vector2:
	var u := 1.0 - t
	return a * (u * u * u) + b * (3.0 * u * u * t) + c * (3.0 * u * t * t) + d * (t * t * t)


func _draw_node(n: Dictionary) -> void:
	var rect := _node_rect(n)
	var d := _node_def(n)
	var type_color := ApiUtil.hex_color(str(d.get("color", "")), Color(0.31, 0.60, 0.88))
	var node_id := str(n.get("id", ""))
	var status := str(statuses.get(node_id, ""))
	var border := type_color
	match status:
		"running":
			border = Color(0.93, 0.68, 0.25)
		"done":
			border = Color(0.24, 0.68, 0.44)
		"error":
			border = Color(0.90, 0.36, 0.32)
	var selected := node_id == selected_id
	if selected:
		border = Color(0.95, 0.96, 0.98)

	var bkey := "%s_%d" % [border.to_html(false), 2 if selected else 1]
	var body: StyleBoxFlat = _body_styles.get(bkey, null)
	if body == null:
		body = StyleBoxFlat.new()
		body.bg_color = UiKit.BG_CARD
		body.border_color = border
		body.set_border_width_all(2 if selected else 1)
		body.set_corner_radius_all(8)
		_body_styles[bkey] = body
	draw_style_box(body, rect)

	var hkey := type_color.to_html(false)
	var head: StyleBoxFlat = _head_styles.get(hkey, null)
	if head == null:
		head = StyleBoxFlat.new()
		head.bg_color = type_color.darkened(0.32)
		head.corner_radius_top_left = 8
		head.corner_radius_top_right = 8
		_head_styles[hkey] = head
	draw_style_box(head, Rect2(rect.position, Vector2(rect.size.x, HEADER_H)))

	var font := get_theme_default_font()
	if font == null:
		return
	draw_string(font, rect.position + Vector2(10.0, HEADER_H - 8.0),
		str(d.get("label", n.get("type", ""))),
		HORIZONTAL_ALIGNMENT_LEFT, rect.size.x - 26.0, 13, Color(0.96, 0.97, 0.99))
	if status != "":
		var dot := Color(0.93, 0.68, 0.25)
		match status:
			"done":
				dot = Color(0.30, 0.75, 0.50)
			"error":
				dot = Color(0.95, 0.42, 0.38)
		draw_circle(rect.position + Vector2(rect.size.x - 13.0, HEADER_H * 0.5), 4.0, dot)

	var inputs: Array = []
	var outputs: Array = []
	if typeof(d.get("inputs", null)) == TYPE_ARRAY:
		inputs = d.get("inputs", [])
	if typeof(d.get("outputs", null)) == TYPE_ARRAY:
		outputs = d.get("outputs", [])
	for i in range(inputs.size()):
		var ip := _input_port_pos(n)
		if i > 0:
			ip = rect.position + Vector2(0.0, HEADER_H + 15.0 + float(i) * PORT_GAP)
		draw_circle(ip, PORT_R, type_color)
		draw_string(font, ip + Vector2(9.0, 4.0), str(inputs[i]),
			HORIZONTAL_ALIGNMENT_LEFT, -1, 10, UiKit.TEXT_DIM)
	for i in range(outputs.size()):
		var op := _output_port_pos(n, i)
		draw_circle(op, PORT_R, type_color.lightened(0.18))
		draw_string(font, op + Vector2(-64.0, 4.0), str(outputs[i]),
			HORIZONTAL_ALIGNMENT_RIGHT, 54.0, 10, UiKit.TEXT_DIM)


# ------------------------------------------------------------------ 交互
func _gui_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		_handle_mouse_button(event as InputEventMouseButton)
	elif event is InputEventMouseMotion:
		_handle_mouse_motion(event as InputEventMouseMotion)
	elif event is InputEventKey:
		var k := event as InputEventKey
		if k.pressed and not k.echo and k.keycode == KEY_DELETE:
			if selected_id != "":
				remove_node(selected_id)
				accept_event()


func _handle_mouse_button(mb: InputEventMouseButton) -> void:
	if mb.button_index == MOUSE_BUTTON_MIDDLE:
		_panning = mb.pressed
		_pan_start = mb.position - _pan
		accept_event()
		return
	if mb.button_index == MOUSE_BUTTON_RIGHT and mb.pressed:
		if _link_from != "":
			_link_from = ""
			queue_redraw()
		accept_event()
		return
	if mb.button_index != MOUSE_BUTTON_LEFT:
		return
	if mb.pressed:
		var port_hit := _hit_output_port(mb.position)
		if not port_hit.is_empty():
			_link_from = str(port_hit.get("id", ""))
			_link_port = str(port_hit.get("port", "out"))
			_link_pos = mb.position
			grab_focus()
			queue_redraw()
			accept_event()
			return
		var node_id := _hit_node(mb.position)
		if node_id != "":
			selected_id = node_id
			_drag_id = node_id
			_drag_moved = false
			var n := node_by_id(node_id)
			_drag_offset = mb.position - (Vector2(float(n.get("x", 0.0)), float(n.get("y", 0.0))) + _pan)
			grab_focus()
			node_clicked.emit(node_id)
			if mb.double_click:
				node_activated.emit(node_id)
			queue_redraw()
			accept_event()
			return
		selected_id = ""
		queue_redraw()
		accept_event()
		return
	# 松开左键
	if _link_from != "":
		var target := _hit_node(mb.position)
		if target != "" and target != _link_from:
			add_edge(_link_from, _link_port, target)
	_link_from = ""
	queue_redraw()
	if _drag_id != "" and _drag_moved:
		graph_changed.emit()
	_drag_id = ""
	_drag_moved = false
	accept_event()


func _handle_mouse_motion(mm: InputEventMouseMotion) -> void:
	if _panning:
		_pan = mm.position - _pan_start
		queue_redraw()
		accept_event()
		return
	if _drag_id != "":
		var n := node_by_id(_drag_id)
		if not n.is_empty():
			var p := mm.position - _drag_offset - _pan
			n["x"] = clampf(p.x, -600.0, 6000.0)
			n["y"] = clampf(p.y, -600.0, 6000.0)
			_drag_moved = true
			queue_redraw()
		accept_event()
		return
	if _link_from != "":
		_link_pos = mm.position
		queue_redraw()
		accept_event()
