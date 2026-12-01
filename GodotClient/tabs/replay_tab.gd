extends VBoxContainer
## 标签页：训练回放。
## 回放数据全部来自后端记录的真实逐帧状态；选中回放后按帧调用
## AppState.set_replay_mode(true) + AppState.show_replay_frame(frame) 把 bodies 显示到 3D 视图。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

const PAGE_SIZE := 1000
const SPEEDS := [[0.5, "0.5×"], [1.0, "1×"], [2.0, "2×"]]

var list_box: VBoxContainer
var list_summary: Label
var meta_box: VBoxContainer
var slider: HSlider
var frame_label: Label
var play_btn: Button
var more_btn: Button
var speed_opt: OptionButton
var frame_detail: VBoxContainer
var mode_label: Label
var note_label: Label

var _replays: Array = []
var _frames: Array = []
var _total := 0
var _current := 0
var _replay_id := -1
var _header: Dictionary = {}
var _meta: Dictionary = {}
var _playing := false
var _speed := 1.0
var _play_time := 0.0
var _loading_more := false
var _scanning := false


func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	AppState.replay_mode_changed.connect(_on_replay_mode)
	Api.connection_changed.connect(_on_connection)
	_on_replay_mode(AppState.replay_active)
	await _refresh_list()


# ------------------------------------------------------------------ 构建
func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	# ---- 列表
	root.add_child(UiKit.section("回放列表（GET /api/replays）"))
	var list_panel := VBoxContainer.new()
	list_panel.add_theme_constant_override("separation", 4)
	list_summary = UiKit.label("尚未读取回放列表", 13, UiKit.TEXT_DIM)
	list_summary.clip_text = true
	list_summary.custom_minimum_size = Vector2(120, 0)
	list_summary.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	list_panel.add_child(UiKit.hbox([
		UiKit.button("刷新列表", _refresh_list),
		UiKit.button("扫描已有回放编号", _scan_replays, UiKit.WARN),
		list_summary,
	]))
	list_box = VBoxContainer.new()
	list_box.add_theme_constant_override("separation", 2)
	list_panel.add_child(list_box)
	root.add_child(UiKit.panel(list_panel))

	# ---- 元数据
	root.add_child(UiKit.section("回放元数据"))
	var meta_panel := VBoxContainer.new()
	meta_panel.add_theme_constant_override("separation", 2)
	meta_box = VBoxContainer.new()
	meta_box.add_theme_constant_override("separation", 2)
	meta_panel.add_child(meta_box)
	mode_label = UiKit.label("回放模式：关闭（3D 视图显示实时状态）", 12, UiKit.TEXT_DIM)
	meta_panel.add_child(mode_label)
	root.add_child(UiKit.panel(meta_panel))
	_fill_meta()

	# ---- 播放控制
	root.add_child(UiKit.section("时间轴与播放控制"))
	var ctrl := VBoxContainer.new()
	ctrl.add_theme_constant_override("separation", 4)
	slider = HSlider.new()
	slider.min_value = 0
	slider.max_value = 0
	slider.step = 1
	slider.custom_minimum_size = Vector2(0, 24)
	slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	slider.value_changed.connect(_on_slider_changed)
	ctrl.add_child(slider)
	frame_label = UiKit.label("未载入回放", 12, UiKit.TEXT_DIM)
	frame_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	play_btn = UiKit.button("播放", _toggle_play, UiKit.ACCENT_GREEN)
	play_btn.disabled = true
	more_btn = UiKit.button("加载更多帧", _load_more, UiKit.ACCENT)
	more_btn.disabled = true
	speed_opt = OptionButton.new()
	for pair in SPEEDS:
		speed_opt.add_item(str(pair[1]))
		speed_opt.set_item_metadata(speed_opt.item_count - 1, float(pair[0]))
	speed_opt.selected = 1
	speed_opt.custom_minimum_size = Vector2(80, 28)
	speed_opt.item_selected.connect(_on_speed_changed)
	ctrl.add_child(UiKit.hbox([
		play_btn,
		UiKit.button("上一帧", func() -> void: _step(-1)),
		UiKit.button("下一帧", func() -> void: _step(1)),
		UiKit.label("速度", 12, UiKit.TEXT_DIM), speed_opt,
	]))
	ctrl.add_child(UiKit.hbox([
		more_btn,
		UiKit.button("退出回放", _exit_replay, UiKit.WARN),
	]))
	ctrl.add_child(frame_label)
	note_label = UiKit.label("", 12, UiKit.TEXT_DIM)
	note_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	ctrl.add_child(note_label)
	ctrl.add_child(UiKit.dim(
		"· 拖动时间轴或点上一帧/下一帧都会把该帧的 bodies、关节与物体位置显示到左侧 3D 视图。\n" +
		"· 一帧里包含关节角、夹爪开口、物体位姿与动作（action_q / action_gripper），全部是录制时的真实数据。"))
	root.add_child(UiKit.panel(ctrl))

	# ---- 当前帧
	root.add_child(UiKit.section("当前帧数据"))
	var detail_panel := VBoxContainer.new()
	detail_panel.add_theme_constant_override("separation", 2)
	frame_detail = VBoxContainer.new()
	frame_detail.add_theme_constant_override("separation", 2)
	detail_panel.add_child(frame_detail)
	root.add_child(UiKit.panel(detail_panel))
	_fill_frame_detail({})


# ------------------------------------------------------------------ 列表
func _refresh_list() -> void:
	var r: Dictionary = await ApiUtil.fetch_array("/api/replays")
	if not bool(r.get("ok", false)):
		list_summary.text = "读取 /api/replays 失败：%s" % ApiUtil.error_text(r)
		list_summary.add_theme_color_override("font_color", UiKit.ERROR)
		_clear(list_box)
		var tip := UiKit.label(
			"当前后端的列表接口返回错误。可点「扫描已有回放编号」：逐个请求 " +
			"/api/replays/{id}/frames，只显示真实存在、可读取的回放。", 11, UiKit.TEXT_DIM)
		tip.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		list_box.add_child(tip)
		return
	_replays = r.get("items", [])
	list_summary.text = "共 %d 条回放" % _replays.size()
	list_summary.add_theme_color_override("font_color", UiKit.TEXT_DIM)
	_render_list()


func _render_list() -> void:
	_clear(list_box)
	if _replays.is_empty():
		list_box.add_child(UiKit.dim("还没有回放文件：完成一次策略推理或 Benchmark 后会自动产生回放。", 12))
		return
	for item in _replays:
		if typeof(item) != TYPE_DICTIONARY:
			continue
		var d: Dictionary = item
		var replay_id := int(d.get("id", 0))
		var meta: Dictionary = {}
		if typeof(d.get("meta", null)) == TYPE_DICTIONARY:
			meta = d.get("meta", {})
		var row := HBoxContainer.new()
		row.add_theme_constant_override("separation", 6)
		var info_box := VBoxContainer.new()
		info_box.add_theme_constant_override("separation", 0)
		info_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var title_label := UiKit.label("#%d  %s" % [replay_id, str(d.get("name", ""))],
			12, UiKit.TEXT)
		title_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		var meta_label := UiKit.label("%d 帧　%s　%s" % [
			int(d.get("n_frames", 0)),
			ApiUtil.fmt_time(float(d.get("created_at", 0.0))),
			("成功" if bool(meta.get("success", false)) else "未成功") if meta.has("success") else "—"],
			11, UiKit.TEXT_DIM)
		meta_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		info_box.add_child(title_label)
		info_box.add_child(meta_label)
		row.add_child(info_box)
		row.add_child(UiKit.button("载入", func() -> void: _load_replay(replay_id), UiKit.ACCENT_GREEN))
		list_box.add_child(row)


## 兜底：后端 /api/replays 列表接口不可用时，用 frames 接口逐号探测真实存在的回放。
## 只采纳返回了 meta（数据库记录）的编号，绝不编造条目。
func _scan_replays() -> void:
	if _scanning:
		return
	_scanning = true
	list_summary.text = "正在扫描回放编号 1..40…"
	list_summary.add_theme_color_override("font_color", UiKit.WARN)
	var found: Array = []
	for i in range(1, 41):
		var r: Dictionary = await Api.get_json("/api/replays/%d/frames?start=0&count=1" % i)
		if ApiUtil.api_error(r) != "":
			continue
		var res: Dictionary = r.get("result", {})
		if typeof(res.get("meta", null)) != TYPE_DICTIONARY:
			continue
		var meta: Dictionary = (res.get("meta", {}) as Dictionary).duplicate(true)
		if meta.is_empty():
			continue
		meta["n_frames"] = int(res.get("total", meta.get("n_frames", 0)))
		if not meta.has("id"):
			meta["id"] = i
		found.append(meta)
	_scanning = false
	_replays = found
	list_summary.text = "扫描完成：找到 %d 条可读回放（列表接口仍不可用）" % found.size()
	list_summary.add_theme_color_override("font_color",
		UiKit.ACCENT_GREEN if not found.is_empty() else UiKit.WARN)
	_render_list()


func _find_replay(replay_id: int) -> Dictionary:
	for item in _replays:
		if typeof(item) == TYPE_DICTIONARY and int((item as Dictionary).get("id", -1)) == replay_id:
			return item
	return {}


# ------------------------------------------------------------------ 载入
func _load_replay(replay_id: int) -> void:
	_pause()
	_replay_id = replay_id
	_frames = []
	_total = 0
	_current = 0
	_header = {}
	_meta = _find_replay(replay_id)
	note_label.text = "正在读取回放 #%d 的前 %d 帧…" % [replay_id, PAGE_SIZE]
	note_label.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await Api.get_json(
		"/api/replays/%d/frames?start=0&count=%d" % [replay_id, PAGE_SIZE])
	var err := ApiUtil.api_error(r)
	if err != "":
		note_label.text = "读取回放失败：%s" % err
		note_label.add_theme_color_override("font_color", UiKit.ERROR)
		_clear(frame_detail)
		frame_detail.add_child(UiKit.label("读取失败：%s" % err, 12, UiKit.ERROR))
		return
	var result: Dictionary = r.get("result", {})
	_frames = []
	if typeof(result.get("frames", null)) == TYPE_ARRAY:
		_frames = result.get("frames", [])
	_total = int(result.get("total", _frames.size()))
	if typeof(result.get("header", null)) == TYPE_DICTIONARY:
		_header = result.get("header", {})
	if typeof(result.get("meta", null)) == TYPE_DICTIONARY and not (result.get("meta", {}) as Dictionary).is_empty():
		_meta = result.get("meta", {})
	_fill_meta()
	if _frames.is_empty():
		note_label.text = "回放 #%d 没有可显示的帧。" % replay_id
		note_label.add_theme_color_override("font_color", UiKit.WARN)
		slider.max_value = 0
		play_btn.disabled = true
		more_btn.disabled = true
		_clear(frame_detail)
		frame_detail.add_child(UiKit.dim("没有帧数据。", 12))
		return
	slider.max_value = maxf(0.0, float(_frames.size() - 1))
	slider.value = 0
	play_btn.disabled = _frames.size() <= 1
	more_btn.disabled = _frames.size() >= _total
	note_label.text = "已载入 #%d：%d / %d 帧%s" % [replay_id, _frames.size(), _total,
		"（可点「加载更多帧」继续读取）" if _frames.size() < _total else "（已全部载入）"]
	note_label.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)
	_play_time = float(_frames[0].get("t", 0.0))
	_show_frame(0)


func _load_more() -> void:
	if _replay_id < 0 or _loading_more or _frames.size() >= _total:
		return
	_loading_more = true
	more_btn.disabled = true
	var start := _frames.size()
	note_label.text = "正在读取第 %d 帧之后的 %d 帧…" % [start, PAGE_SIZE]
	note_label.add_theme_color_override("font_color", UiKit.WARN)
	var r: Dictionary = await Api.get_json(
		"/api/replays/%d/frames?start=%d&count=%d" % [_replay_id, start, PAGE_SIZE])
	_loading_more = false
	var err := ApiUtil.api_error(r)
	if err != "":
		note_label.text = "读取更多帧失败：%s" % err
		note_label.add_theme_color_override("font_color", UiKit.ERROR)
		more_btn.disabled = false
		return
	var result: Dictionary = r.get("result", {})
	var more: Array = []
	if typeof(result.get("frames", null)) == TYPE_ARRAY:
		more = result.get("frames", [])
	for f in more:
		_frames.append(f)
	_total = int(result.get("total", _total))
	slider.max_value = maxf(0.0, float(_frames.size() - 1))
	more_btn.disabled = _frames.size() >= _total
	note_label.text = "已载入 %d / %d 帧%s" % [_frames.size(), _total,
		"" if _frames.size() < _total else "（已全部载入）"]
	note_label.add_theme_color_override("font_color", UiKit.ACCENT_GREEN)
	_update_frame_label()


# ------------------------------------------------------------------ 播放
func _toggle_play() -> void:
	if _playing:
		_pause()
		return
	if _frames.size() <= 1:
		return
	if _current >= _frames.size() - 1:
		_show_frame(0)
	_play_time = float(_frames[_current].get("t", 0.0))
	_playing = true
	play_btn.text = "暂停"
	play_btn.add_theme_color_override("font_color", UiKit.WARN)


func _pause() -> void:
	_playing = false
	if play_btn != null:
		play_btn.text = "播放"
		play_btn.add_theme_color_override("font_color", UiKit.TEXT)


func _process(delta: float) -> void:
	if not _playing or _frames.size() < 2:
		return
	_play_time += delta * _speed
	var target := _current
	while target + 1 < _frames.size() and float(_frames[target + 1].get("t", 0.0)) <= _play_time:
		target += 1
	if target != _current:
		_show_frame(target)
	if _current >= _frames.size() - 1:
		if _frames.size() < _total:
			_pause()
			note_label.text = "已播放到已加载帧的末尾（%d / %d），点「加载更多帧」继续。" % [
				_frames.size(), _total]
			note_label.add_theme_color_override("font_color", UiKit.WARN)
		else:
			_pause()


func _step(delta: int) -> void:
	if _frames.is_empty():
		return
	_pause()
	_show_frame(_current + delta)


func _on_slider_changed(value: float) -> void:
	if _frames.is_empty():
		return
	_pause()
	_show_frame(int(round(value)))


func _on_speed_changed(index: int) -> void:
	var v = speed_opt.get_item_metadata(index)
	_speed = 1.0 if v == null else float(v)


func _show_frame(index: int) -> void:
	if _frames.is_empty():
		return
	_current = clampi(index, 0, _frames.size() - 1)
	var f: Dictionary = _frames[_current]
	AppState.set_replay_mode(true)
	AppState.show_replay_frame(f)
	slider.set_value_no_signal(float(_current))
	_frame_label_update(f)
	_fill_frame_detail(f)


func _frame_label_update(f: Dictionary) -> void:
	frame_label.text = "第 %d 帧 / 共 %d 帧（已加载 %d）· t = %s 秒" % [
		_current + 1, _total, _frames.size(), ApiUtil.fmt_num(f.get("t", null), 3)]


func _update_frame_label() -> void:
	if not _frames.is_empty():
		_frame_label_update(_frames[_current])


# ------------------------------------------------------------------ 显示
func _fill_meta() -> void:
	for c in meta_box.get_children():
		meta_box.remove_child(c)
		c.queue_free()
	if _replay_id < 0:
		meta_box.add_child(UiKit.dim("选择上方任意一条回放以载入。", 12))
		return
	var name := str(_meta.get("name", _header.get("name", "—")))
	meta_box.add_child(UiKit.label("回放 #%d　%s　%d 帧　创建于 %s" % [
		_replay_id, name, int(_meta.get("n_frames", _header.get("n_hint", 0))),
		ApiUtil.fmt_time(float(_meta.get("created_at", _header.get("created_at", 0.0))))], 13))
	var file_meta: Dictionary = {}
	if typeof(_header.get("meta", null)) == TYPE_DICTIONARY:
		file_meta = _header.get("meta", {})
	elif typeof(_meta.get("meta", null)) == TYPE_DICTIONARY:
		file_meta = _meta.get("meta", {})
	var parts := PackedStringArray()
	if file_meta.has("model_id"):
		parts.append("模型 id %s" % ApiUtil.fmt_id(file_meta.get("model_id")))
	if file_meta.has("success"):
		parts.append("成功：%s" % ("是" if bool(file_meta.get("success")) else "否"))
	if file_meta.has("steps"):
		parts.append("步数 %s" % ApiUtil.fmt_id(file_meta.get("steps")))
	if file_meta.has("hz"):
		parts.append("推理频率 %s Hz" % str(file_meta.get("hz")))
	if file_meta.has("task"):
		parts.append("任务 %s" % str(file_meta.get("task")))
	if parts.is_empty():
		meta_box.add_child(UiKit.label("元数据：文件头没有记录模型/成功/步数信息。", 12, UiKit.TEXT_DIM))
	else:
		meta_box.add_child(UiKit.label("元数据：" + "　".join(parts), 12, UiKit.TEXT_DIM))
	if file_meta.has("object_displacement") and typeof(file_meta.get("object_displacement")) == TYPE_DICTIONARY:
		var disp: Dictionary = file_meta.get("object_displacement")
		var dparts := PackedStringArray()
		for oid in disp.keys():
			dparts.append("%s: %s" % [str(oid), ApiUtil.fmt_mm(float(disp[oid]), 1)])
		meta_box.add_child(UiKit.label("物体位移：" + "　".join(dparts), 12, UiKit.TEXT_DIM))
	if _meta.has("file_path"):
		var file_label := UiKit.label("文件：%s" % str(_meta.get("file_path")), 11, UiKit.TEXT_DIM)
		file_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		meta_box.add_child(file_label)


func _fill_frame_detail(f: Dictionary) -> void:
	_clear(frame_detail)
	if f.is_empty():
		frame_detail.add_child(UiKit.dim("尚未选择帧。", 12))
		return
	var q: Array = f.get("q", [])
	var qd: Array = f.get("qd", [])
	var tcp: Dictionary = {}
	if typeof(f.get("tcp", null)) == TYPE_DICTIONARY:
		tcp = f.get("tcp", {})
	var pos: Array = tcp.get("pos", [])
	var euler: Array = tcp.get("euler", [])
	frame_detail.add_child(UiKit.label("关节角：%s" % _fmt_deg(q), 12, UiKit.TEXT))
	if not qd.is_empty():
		frame_detail.add_child(UiKit.label("关节速度：%s" % _fmt_deg(qd), 11, UiKit.TEXT_DIM))
	frame_detail.add_child(UiKit.label("末端 TCP：(%s, %s, %s) m　RPY (%s, %s, %s)°" % [
		ApiUtil.fmt_num(pos[0] if pos.size() > 0 else null, 3),
		ApiUtil.fmt_num(pos[1] if pos.size() > 1 else null, 3),
		ApiUtil.fmt_num(pos[2] if pos.size() > 2 else null, 3),
		ApiUtil.fmt_num(rad_to_deg(float(euler[0])) if euler.size() > 0 else null, 1),
		ApiUtil.fmt_num(rad_to_deg(float(euler[1])) if euler.size() > 1 else null, 1),
		ApiUtil.fmt_num(rad_to_deg(float(euler[2])) if euler.size() > 2 else null, 1)], 12))
	frame_detail.add_child(UiKit.label("夹爪开口：%s" % (
		ApiUtil.fmt_mm(float(f.get("gripper", 0.0)), 1) if f.has("gripper") else "—"), 12))

	var objects: Array = []
	if typeof(f.get("objects", null)) == TYPE_ARRAY:
		objects = f.get("objects", [])
	if objects.is_empty():
		frame_detail.add_child(UiKit.label("物体：该帧没有物体数据", 12, UiKit.TEXT_DIM))
	else:
		for o in objects:
			if typeof(o) != TYPE_DICTIONARY:
				continue
			var od: Dictionary = o
			var op: Array = od.get("pos", [])
			frame_detail.add_child(UiKit.label("物体 %s：(%s, %s, %s) m" % [
				str(od.get("id", "—")),
				ApiUtil.fmt_num(op[0] if op.size() > 0 else null, 3),
				ApiUtil.fmt_num(op[1] if op.size() > 1 else null, 3),
				ApiUtil.fmt_num(op[2] if op.size() > 2 else null, 3)], 12, UiKit.TEXT_DIM))

	var action_q: Array = f.get("action_q", [])
	if not action_q.is_empty():
		var action_label := UiKit.label("动作 action_q：%s　夹爪动作 %s" % [
			_fmt_deg(action_q),
			ApiUtil.fmt_mm(float(f.get("action_gripper", 0.0)), 1)
				if f.has("action_gripper") else "—"], 12, UiKit.ACCENT)
		action_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		frame_detail.add_child(action_label)
	var model_action: Array = f.get("model_action", [])
	if not model_action.is_empty():
		var model_label := UiKit.label("策略输出 model_action：%s" % ApiUtil.fmt_num(model_action, 3),
			11, UiKit.TEXT_DIM)
		model_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		frame_detail.add_child(model_label)


func _fmt_deg(values: Array) -> String:
	var parts := PackedStringArray()
	for v in values:
		parts.append("%s°" % ApiUtil.fmt_num(rad_to_deg(float(v)), 1))
	return " ".join(parts) if not parts.is_empty() else "—"


# ------------------------------------------------------------------ 模式
func _exit_replay() -> void:
	_pause()
	AppState.set_replay_mode(false)
	note_label.text = "已退出回放模式，左侧 3D 视图恢复显示实时仿真状态。"
	note_label.add_theme_color_override("font_color", UiKit.TEXT_DIM)


func _on_replay_mode(active: bool) -> void:
	if mode_label == null:
		return
	mode_label.text = "回放模式：%s（%s）" % [
		"开启" if active else "关闭",
		"3D 视图显示回放帧" if active else "3D 视图显示实时状态"]
	mode_label.add_theme_color_override("font_color", UiKit.WARN if active else UiKit.TEXT_DIM)


func _on_connection(connected: bool) -> void:
	if connected:
		await _refresh_list()


# ------------------------------------------------------------------ 工具
func _clear(parent: Node) -> void:
	for c in parent.get_children():
		parent.remove_child(c)
		c.queue_free()
