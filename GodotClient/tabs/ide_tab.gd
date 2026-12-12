extends VBoxContainer
## 标签页：Python IDE。
## 脚本在独立子进程中真实执行（不是沙箱），stdout/stderr 通过 WebSocket 实时回传给本页。

const UiKit = preload("res://ui/ui_kit.gd")
const ApiUtil = preload("res://ui/api_util.gd")

const COLOR_STDOUT := Color(0.78, 0.88, 1.0)

var code_edit: CodeEdit
var output: RichTextLabel
var run_btn: Button
var stop_btn: Button
var state_label: Label
var exit_label: Label
var note_label: Label

var _running := false
var _polling := false
var _poll_accum := 0.0
var _elapsed := 0.0


func _ready() -> void:
	add_theme_constant_override("separation", 8)
	_build()
	Api.ide_output_received.connect(_on_output)
	Api.connection_changed.connect(_on_connection)
	await _load_example()
	await _refresh_initial_status()


# ------------------------------------------------------------------ 构建
func _build() -> void:
	var scroll := UiKit.scroll()
	add_child(scroll)
	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 8)
	scroll.add_child(root)

	root.add_child(UiKit.section("Python 代码编辑器"))
	var code_box := VBoxContainer.new()
	code_box.add_theme_constant_override("separation", 4)
	code_edit = CodeEdit.new()
	code_edit.custom_minimum_size = Vector2(0, 300)
	code_edit.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	code_edit.wrap_mode = TextEdit.LINE_WRAPPING_NONE
	code_edit.gutters_draw_line_numbers = true
	code_edit.syntax_highlighter = _make_highlighter()
	code_edit.gui_input.connect(_on_code_input)
	var font := SystemFont.new()
	font.font_names = PackedStringArray([
		"Consolas", "Cascadia Mono", "Courier New", "DejaVu Sans Mono", "monospace"])
	font.allow_system_fallback = true
	code_edit.add_theme_font_override("font", font)
	code_edit.add_theme_font_size_override("font_size", 13)
	code_box.add_child(code_edit)

	run_btn = UiKit.button("运行 (Ctrl+Enter)", _run, UiKit.ACCENT_GREEN)
	stop_btn = UiKit.button("停止", _stop, UiKit.ERROR)
	stop_btn.disabled = true
	code_box.add_child(UiKit.hbox([
		run_btn, stop_btn,
		UiKit.button("重新载入示例", _confirm_reload_example),
		UiKit.button("清空输出", _clear_output, UiKit.WARN),
	]))
	var row := UiKit.hbox([
		UiKit.label("状态：", 12, UiKit.TEXT_DIM),
	])
	state_label = UiKit.label("空闲", 12, UiKit.TEXT_DIM)
	exit_label = UiKit.label("退出码：—", 12, UiKit.TEXT_DIM)
	row.add_child(state_label)
	row.add_child(exit_label)
	code_box.add_child(row)
	note_label = UiKit.label("", 12, UiKit.TEXT_DIM)
	note_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	code_box.add_child(note_label)
	root.add_child(UiKit.panel(code_box))

	root.add_child(UiKit.section("运行输出（stdout 蓝白 / stderr 红 / 系统消息黄）"))
	output = UiKit.mono_label(12)
	output.custom_minimum_size = Vector2(0, 240)
	output.size_flags_vertical = Control.SIZE_EXPAND_FILL
	root.add_child(UiKit.panel(output))

	root.add_child(UiKit.dim(
		"· 脚本通过 PYTHONPATH 找到后端提供的 robotics_api，可直接调用 robot.move_j / detect / vision_pick。\n" +
		"· 这是独立进程执行，不是安全沙箱：脚本以当前用户身份运行，可访问本机文件与网络。"))


# ------------------------------------------------------------------ 示例
func _confirm_reload_example() -> void:
	UiKit.confirm(self, "重新载入示例代码",
		"当前编辑器里的代码会被后端示例覆盖，尚未保存的修改将丢失。确定继续吗？", _load_example)


func _load_example() -> void:
	var r: Dictionary = await Api.get_json("/api/ide/example")
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_note("载入示例代码失败：%s" % err, UiKit.ERROR)
		_append("system", "载入示例代码失败：%s" % err)
		return
	var code := str(r.get("code", ""))
	if code.strip_edges() == "":
		_set_note("后端返回的示例代码为空", UiKit.WARN)
		return
	code_edit.text = code
	_set_note("已载入示例控制脚本（%d 行，按 Ctrl+Enter 或 F5 快速运行）。" % code_edit.get_line_count(),
		UiKit.TEXT_DIM)


func _make_highlighter() -> CodeHighlighter:
	var hl := CodeHighlighter.new()
	hl.number_color = Color("#fbbf24")
	hl.symbol_color = Color("#94a3b8")
	hl.function_color = Color("#60a5fa")
	hl.member_variable_color = Color("#34d399")
	for kw in [
		"def", "class", "import", "from", "as", "if", "elif", "else",
		"for", "while", "in", "return", "try", "except", "finally",
		"with", "True", "False", "None", "and", "or", "not", "is",
		"break", "continue", "pass", "raise", "yield", "lambda", "async", "await",
	]:
		hl.add_keyword_color(kw, Color("#c084fc"))
	for bi in ["print", "range", "len", "float", "int", "str", "list", "dict", "robot", "time", "math"]:
		hl.add_keyword_color(bi, Color("#38bdf8"))
	hl.add_color_region("#", "", Color("#64748b"), true)
	hl.add_color_region("\"", "\"", Color("#34d399"), false)
	hl.add_color_region("'", "'", Color("#34d399"), false)
	return hl


func _on_code_input(event: InputEvent) -> void:
	var k := event as InputEventKey
	if k == null or not k.pressed or k.echo:
		return
	if k.keycode == KEY_F5 or (k.ctrl_pressed and (k.keycode == KEY_ENTER or k.keycode == KEY_KP_ENTER)):
		_run()
		code_edit.accept_event()


# ------------------------------------------------------------------ 运行
func _run() -> void:
	if _running:
		return
	var code := code_edit.text
	if code.strip_edges() == "":
		_set_note("脚本内容为空，无法运行。", UiKit.ERROR)
		return
	_set_running(true)
	exit_label.text = "退出码：—"
	_set_state("运行中…", UiKit.WARN)
	_append("system", "==== 开始运行（独立进程，输出实时回传） ====")
	_set_note("已提交运行请求，等待后端启动脚本…", UiKit.TEXT_DIM)
	var r: Dictionary = await Api.post_json("/api/ide/run", {"code": code})
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_running(false)
		_set_state("启动失败", UiKit.ERROR)
		_append("stderr", "启动失败：%s" % err)
		_set_note("启动失败：%s" % err, UiKit.ERROR)
		return
	var res: Dictionary = r.get("result", {})
	_set_note("脚本已启动：%s" % str(res.get("script_path", "（后端未返回路径）")),
		UiKit.TEXT_DIM)
	_set_state("运行中 %s" % str(res.get("state", "")), UiKit.WARN)


## 启动时读一次后端状态：可能上一次会话还有脚本在跑。
func _refresh_initial_status() -> void:
	var r: Dictionary = await Api.get_json("/api/ide/status")
	if ApiUtil.api_error(r) != "":
		return
	var st := str(r.get("state", "idle"))
	var running := bool(r.get("running", false))
	if running:
		_set_running(true)
		_set_state("运行中（%s）" % st, UiKit.WARN)
		_set_note("后端已有脚本在运行：%s，输出会继续追加到这里。" %
			str(r.get("script_path", "—")), UiKit.WARN)
	elif st != "idle":
		var code = r.get("exit_code", null)
		exit_label.text = "退出码：%s" % ("—" if code == null else ApiUtil.fmt_id(code))
		_set_state(st, UiKit.ACCENT_GREEN if st == "done" else UiKit.WARN)


func _stop() -> void:
	if not _running:
		return
	var r: Dictionary = await Api.post_json("/api/ide/stop", {})
	var err := ApiUtil.api_error(r)
	if err != "":
		_append("stderr", "停止失败：%s" % err)
		_set_note("停止失败：%s" % err, UiKit.ERROR)
		return
	_append("system", "已向后端发送停止请求…")
	_set_note("已请求终止脚本进程。", UiKit.WARN)


func _on_output(entry: Dictionary) -> void:
	var stream := str(entry.get("stream", "stdout"))
	var line := str(entry.get("line", ""))
	_append(stream, line)
	if bool(entry.get("done", false)):
		_set_running(false)
		var code = entry.get("exit_code", null)
		exit_label.text = "退出码：%s" % ("—" if code == null else ApiUtil.fmt_id(code))
		var st := str(entry.get("state", ""))
		match st:
			"done":
				_set_state("运行完成", UiKit.ACCENT_GREEN)
			"stopped":
				_set_state("已被用户停止", UiKit.WARN)
			"timeout":
				_set_state("超时被强制结束", UiKit.ERROR)
			"failed":
				_set_state("运行失败", UiKit.ERROR)
			_:
				_set_state("已结束", UiKit.TEXT_DIM)
		_set_note("脚本结束：%s，退出码 %s" % [
			_state_zh(st),
			"—" if code == null else ApiUtil.fmt_id(code)],
			UiKit.ACCENT_GREEN if st == "done" else UiKit.WARN)


# ------------------------------------------------------------------ 状态轮询（兜底）
func _process(delta: float) -> void:
	if not _running:
		return
	_poll_accum += delta
	if _poll_accum >= 1.0 and not _polling:
		_poll_accum = 0.0
		_poll_status()


func _poll_status() -> void:
	_polling = true
	var r: Dictionary = await Api.get_json("/api/ide/status")
	_polling = false
	if not _running:
		return
	var err := ApiUtil.api_error(r)
	if err != "":
		_set_note("读取 /api/ide/status 失败：%s" % err, UiKit.ERROR)
		return
	_elapsed = float(r.get("elapsed_s", 0.0))
	var st := str(r.get("state", ""))
	_set_state("运行中（%s，%.1f 秒）" % [st, _elapsed], UiKit.WARN)
	if st != "running":
		# WebSocket 的 done 消息可能丢失，这里以 HTTP 状态兜底。
		_set_running(false)
		var code = r.get("exit_code", null)
		exit_label.text = "退出码：%s" % ("—" if code == null else ApiUtil.fmt_id(code))
		_set_state(st, UiKit.ACCENT_GREEN if st == "done" else UiKit.WARN)
		var last := str(r.get("last_error", ""))
		if last != "":
			_set_note("脚本结束：%s" % last, UiKit.WARN)


# ------------------------------------------------------------------ 工具
func _set_running(running: bool) -> void:
	_running = running
	_poll_accum = 0.0
	run_btn.disabled = running
	stop_btn.disabled = not running


func _set_state(text: String, color: Color) -> void:
	state_label.text = text
	state_label.add_theme_color_override("font_color", color)


func _set_note(text: String, color: Color) -> void:
	note_label.text = text
	note_label.add_theme_color_override("font_color", color)


func _append(stream: String, line: String) -> void:
	if output == null:
		return
	var color := COLOR_STDOUT
	match stream:
		"stderr":
			color = UiKit.ERROR
		"system":
			color = UiKit.WARN
	output.push_color(color)
	output.add_text(line)
	output.pop()
	output.newline()


func _clear_output() -> void:
	output.clear()


## 后端状态码 -> 中文（界面其余部分都用中文，避免直接显示 failed/timeout）。
func _state_zh(state: String) -> String:
	match state:
		"done": return "成功"
		"failed": return "失败"
		"stopped": return "已停止"
		"timeout": return "超时"
		"running": return "运行中"
		_: return state


func _on_connection(connected: bool) -> void:
	if not connected and _running:
		_set_note("后端连接已断开（%s），脚本输出可能中断。" % Api.last_error, UiKit.ERROR)
